"""Player props: project each stat from earlier games, compare with sportsbook prices, and
keep a paper log of unders.

    BALLDONTLIE_API_KEY=... python nfl_props.py    # updates props.csv

One under per player per game, logged at the first price seen with any edge. The next run
records whether that sportsbook still offers it, and grading comes from nflverse stats.
"""
import json
import os
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import nfl_data

HERE = Path(__file__).parent
LOG, MODELS, NAMES = HERE / "props.csv", HERE / "data" / "props.joblib", HERE / "data" / "prop_names.json"
DAYS = 7
BOX = {"receptions": "rec", "targets": "tgt", "receiving_yards": "ryd", "carries": "car", "rushing_yards": "ruyd",
       "attempts": "att", "completions": "cmp", "passing_yards": "pyd", "passing_tds": "ptd",
       "passing_interceptions": "int", "receiving_air_yards": "air"}
STATS = list(BOX.values())
# prop: (stats it adds up, other stats that help, usage stat, least recent usage to project a player)
PROPS = {"receiving_yards": (["ryd"], ["tgt", "rec", "air"], "tgt", 1.5), "receptions": (["rec"], ["tgt"], "tgt", 1.5),
         "rushing_yards": (["ruyd"], ["car"], "car", 2), "rushing_attempts": (["car"], [], "car", 2),
         "rushing_receiving_yards": (["ruyd", "ryd"], ["car", "tgt", "rec"], "car", 2),
         "passing_yards": (["pyd"], ["att", "cmp"], "att", 12), "passing_attempts": (["att"], ["cmp"], "att", 12),
         "passing_completions": (["cmp"], ["att"], "att", 12), "passing_tds": (["ptd"], ["att", "pyd"], "att", 12),
         "interceptions": (["int"], ["att"], "att", 12)}
COUNTS = ("receptions", "passing_tds", "interceptions")
LABEL = {"rushing_receiving_yards": "rush + rec yards", "passing_tds": "passing TDs"}
# Log-odds of the over: constant, weight on the sportsbook, extra weight on the model (fitted on 2025).
BLEND = (-0.062, 1.026, 0.172)
BOOKS = ("betmgm", "betrivers", "caesars", "draftkings", "fanatics", "fanduel")  # the ones tested
# Recent workload by position (0 QB, 1 RB, 2 WR, 3 TE) that can go missing from a lineup.
LOAD = [("car", 1), ("tgt", 1), ("tgt", 2), ("tgt", 3), ("att", 0), ("snap", 1), ("snap", 2), ("snap", 3)]
GONE = [f"d{h}_{c}{k}" for h in (2, 8) for c, k in LOAD]
GONE_STATUS = ["RES", "CUT", "RET", "EXE", "NFI", "PUP", "SUS"]
REGULAR = {0: ("att", 12), 1: ("car", 5), 2: ("tgt", 4), 3: ("tgt", 3.5)}  # usage that makes a teammate worth naming
CHANGED = .08  # projection change worth mentioning
SKILL = {"QB": 0, "RB": 1, "HB": 1, "FB": 1, "WR": 2, "TE": 3}
COLUMNS = ["game_id", "start", "game", "player_id", "player", "prop", "line", "price", "book", "model", "win_pct",
           "edge", "logged_at", "next_seen", "next_line", "next_price", "last_line", "last_price", "actual", "result",
           "note", "now_model"]


def plain(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    words = "".join(c for c in s if c.isalpha() or c == " ").split()
    return "".join(w for w in words if w not in ("jr", "sr", "ii", "iii", "iv", "v"))


def stat_lines(stats, snaps, ids):
    """One row per player and game. Players who were on the field but have no stats get zeros."""
    s = stats[["player_id", "player_display_name", "position", "season", "week", "team", *BOX]].rename(columns=BOX)
    s = s[s.position.isin(SKILL)]
    n = snaps[(snaps.offense_snaps > 0) & snaps.position.isin(SKILL)]
    n = n.assign(player_id=n.pfr_player_id.map(ids)).dropna(subset=["player_id"])
    n = n.drop_duplicates(["player_id", "season", "week"])[
        ["player_id", "season", "week", "team", "player", "position", "offense_pct"]]
    p = s.merge(n, on=["player_id", "season", "week"], how="outer", suffixes=("", "_n"))
    p["team"] = p.team.fillna(p.team_n).replace({**nfl_data.MOVED, **nfl_data.ODDS_TEAMS})
    p["name"], p["position"] = p.player_display_name.fillna(p.player), p.position.fillna(p.position_n)
    p[STATS] = p[STATS].astype(float).fillna(0)
    return p.assign(snap=p.offense_pct.astype(float), pos=p.position.map(SKILL))[
        ["player_id", "name", "pos", "season", "week", "team", "snap", *STATS]]


def add_games(p, games):
    """Attach each row's game. Rows with no scheduled game are dropped."""
    dome = games.roof.isin(["dome", "closed"]).astype(int)
    g = games.assign(dome=dome)
    sides = [g.assign(team=g[f"{a}_team"], opp=g[f"{b}_team"], home=int(a == "home"))
             for a, b in (("home", "away"), ("away", "home"))]
    return p.merge(pd.concat(sides)[["season", "week", "team", "opp", "home", "game_id", "start", "dome"]],
                   on=["season", "week", "team"])


def counted(p):
    """Games whose stats and snap counts have both arrived."""
    ready = p.groupby("game_id").agg(snaps=("snap", "count"), stats=("tgt", "sum"))
    return set(ready.index[(ready.snaps > 0) & (ready.stats > 0)])


def next_games(p, games, now):
    """Blank rows for each player's next game. A team waits until its last game is counted."""
    latest = p.sort_values("start").drop_duplicates("player_id", keep="last")[["player_id", "name", "pos", "team"]]
    ready, rows = counted(p), []
    season = games[games.season == games.season[games.start <= now].max()]
    for team in set(season.home_team) | set(season.away_team):
        g = season[(season.home_team == team) | (season.away_team == team)].sort_values("start")
        before, after = g[g.start <= now], g[g.start > now]
        if len(after) and after.start.iloc[0] <= now + pd.Timedelta(days=DAYS) and (
                before.empty or before.game_id.iloc[-1] in ready):
            rows.append(latest[latest.team == team].assign(season=after.season.iloc[0], week=after.week.iloc[0]))
    blank = pd.concat(rows, ignore_index=True) if rows else latest.iloc[:0].assign(season=0, week=0)
    return add_games(blank, games)


def absences(p, out):
    """How much teammates' workload is missing from each game, against the player's own recent games.

    `out` maps (season, week) to the players ruled out or not on the roster. Above zero means more is
    missing than usual (the starter is hurt), below zero means someone is back. `own_` is the player's
    share of the work left at his position. Needs whole seasons in date order.
    """
    cols, keep = ["car", "tgt", "att", "snap"], .5 ** (1 / 6)
    who, load, pos = p.player_id.values, p[cols].fillna(0).values.astype(float), p.pos.fillna(0).astype(int).values
    gone, left, season = np.zeros((len(p), 4, 4)), np.zeros((len(p), 4, 4)), None
    for (_, _, team), rows in p.groupby(["start", "game_id", "team"]).indices.items():
        if p.season.values[rows[0]] != season:
            season, squad, usual = p.season.values[rows[0]], {}, {}  # nobody counts until he has played this season
        missing = out.get((season, p.week.values[rows[0]]), ())
        a, b = np.zeros((4, 4)), np.zeros((4, 4))
        for i in squad.get(team, ()):
            _, total, weight, k = usual[i]
            (a if i in missing else b)[k] += total / weight
        gone[rows], left[rows] = a, b
        for j in rows:
            old, total, weight, _ = usual.get(who[j], (team, np.zeros(4), 0.0, 0))
            squad.setdefault(old, set()).discard(who[j])
            squad.setdefault(team, set()).add(who[j])
            usual[who[j]] = (team, total * keep + load[j], weight * keep + 1, pos[j])
    g = pd.DataFrame({f"{c}{k}": gone[:, k, cols.index(c)] for c, k in LOAD}, index=p.index)
    by = g.groupby(p.player_id, sort=False)
    parts = [(g - by.transform(lambda v, h=h: v.shift().ewm(halflife=h).mean())).add_prefix(f"d{h}_") for h in (2, 8)]
    mine = pd.DataFrame({"own_" + c: left[np.arange(len(p)), pos, cols.index(c)] for c in cols[:3]}, index=p.index)
    return pd.concat([*parts, mine], axis=1)


def features(p, out):
    """What was known about each player and opponent before each game."""
    p = p.sort_values(["start", "game_id", "player_id"], ignore_index=True)
    by = p.groupby("player_id", sort=False)
    for c in STATS + ["snap"]:
        for name, h in (("a2_", 2), ("a8_", 8)):
            p[name + c] = by[c].transform(lambda v: v.shift().ewm(halflife=h).mean())
    p = pd.concat([p, absences(p, out)], axis=1)
    for c in ("car", "tgt", "att"):
        p["own_" + c] = p["a8_" + c] / p["own_" + c].clip(lower=.5)
    p["l_snap"], p["n"], p["ns"] = by.snap.shift(), by.cumcount(), p.groupby(["player_id", "season"]).cumcount()
    p["rest"] = (p.start - by.start.shift()).dt.total_seconds().div(86400).clip(upper=30)
    p["moved"] = (p.team != by.team.shift()).astype(int)
    # What opponents allow, and what each offense produces, against the league average.
    t = p.groupby(["game_id", "start", "season", "team", "opp"], as_index=False)[STATS].sum(min_count=1)
    t = t.sort_values(["start", "game_id"])
    for c in STATS:
        league = t.groupby("season")[c].transform(lambda v: v.shift(40).expanding().mean())
        ratio = t[c] / league.fillna(t[c].shift(40).rolling(500, min_periods=50).mean())
        t["o_" + c] = ratio.groupby(t.opp).transform(lambda v: v.shift().ewm(halflife=6).mean())
        t["t_" + c] = ratio.groupby(t.team).transform(lambda v: v.shift().ewm(halflife=5).mean())
    return p.merge(t[["game_id", "team", *(x + c for x in ("o_", "t_") for c in STATS)]], on=["game_id", "team"])


def usable(p, prop):
    _, _, usage, least = PROPS[prop]
    return p[(p.n >= 3) & (p[["a2_" + usage, "a8_" + usage]].max(axis=1) >= least)]


def inputs(p, prop):
    parts, extra, _, _ = PROPS[prop]
    c = ["a2_snap", "a8_snap", "l_snap", "ns", "rest", "moved", "home", "dome", "pos"]
    c += [x + s for s in parts + extra for x in ("a2_", "a8_", "o_")] + ["t_att", "t_car", "t_pyd", "o_att", "o_car"]
    return p[list(dict.fromkeys(c)) + GONE + ["own_car", "own_tgt", "own_att"]].astype(float)


def project(p, models):
    out = []
    for k, m in models.items():
        d = usable(p, k)
        if len(d):
            out.append(d[["game_id", "player_id"]].assign(
                prop=k, model=np.mean([x.predict(inputs(d, k)) for x in m["fits"]], axis=0)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["game_id", "player_id", "prop", "model"])


def chance_over(mean, line, prop, past):
    """Chance of going over (ties left out), from players with similar past projections.

    `past` is (projections in order, what happened) for the two seasons before.
    """
    from scipy.stats import nbinom
    guess, real = past
    near = 250 if len(guess) < 3000 else 600
    c = max(0, min(np.searchsorted(guess, mean) - near, len(guess) - 2 * near))
    g, r = guess[c:c + 2 * near], real[c:c + 2 * near]
    if prop in COUNTS:
        var = max(((r - g) ** 2).mean() * mean / g.mean(), mean * 1.02)
        n = mean ** 2 / (var - mean)
        over = 1 - nbinom.cdf(np.floor(line), n, n / (n + mean))
        return over / (over + nbinom.cdf(np.ceil(line) - 1, n, n / (n + mean)))
    x = r / np.maximum(g, .01) * mean - line
    return ((x > 0).sum() + 1) / ((x != 0).sum() + 2)


STRONG = 2.0  # edge % when logged; bigger edges did better in both sports and both seasons tested


def pays(american):
    """Total returned per 1 risked."""
    a = pd.to_numeric(american).astype(float)
    return np.where(a > 0, 1 + a / 100, 1 + 100 / a.abs())


def price(q, models):
    """Add win chance and edge for the under. Keeps one main line per player, prop and book."""
    q = q[q.book.isin(BOOKS) & q["prop"].isin(PROPS)].copy()
    over, under = 1 / pays(q.over), 1 / pays(q.under)
    q["vig"], q["book_over"] = over + under - 1, over / (over + under)
    q = q[q.vig.between(.005, .15) & q.book_over.between(.35, .65)]
    key = ["game_id", "player_id", "prop"]
    q = q.assign(off=(q.book_over - .5).abs().round(3)).sort_values("off").drop_duplicates([*key, "book"])
    middle = q.groupby(key).line.transform("median")
    q = q[(middle < 5) | (q.line / middle).between(.65, 1.5)]  # mislabeled lines
    # Far above the projection means a new role we cannot see (a backup starting) or a bad line.
    q = q[~((q.line > 2 * q["model"]) & (q.line >= np.where(q["prop"].isin(COUNTS), 3.5, 8)))]
    odds = lambda x: np.log(x / (1 - x))
    alone = np.array([chance_over(m, x, k, models[k]["past"]) for m, x, k in zip(q["model"], q.line, q["prop"])], float)
    c, book, extra = BLEND
    win = 1 / (1 + np.exp(c + book * odds(q.book_over) + extra * (odds(alone.clip(.02, .98)) - odds(q.book_over))))
    return q.assign(win_pct=(100 * win).round(1), edge=(100 * (win * pays(q.under) - 1)).round(1))


def player_names(ids, key):
    known = {int(k): v for k, v in json.loads(NAMES.read_text()).items()}
    missing = sorted(set(ids) - set(known))
    for i in range(0, len(missing), 100):
        for x in nfl_data.fetch("players", key, [("player_ids[]", j) for j in missing[i:i + 100]]):
            known[x["id"]] = f"{x['first_name']} {x['last_name']}"
    return known


def quotes(ahead, games, key):
    """Current over/under prices for upcoming games, with nflverse player ids."""
    soon = games[games.game_id.isin(ahead.game_id)]
    rows = []
    if len(soon):
        days = pd.date_range(soon.start.min().normalize(), soon.start.max().normalize() + pd.Timedelta(days=1))
        listed = nfl_data.fetch("games", key, [("dates[]", f"{d:%Y-%m-%d}") for d in days])
        for theirs, ours in nfl_data.match_games(listed, soon).items():
            time.sleep(12.5)  # the plan allows five calls a minute
            rows += [(ours, x["player_id"], x["prop_type"], x["vendor"], float(x["line_value"]), x["market"]["over_odds"],
                      x["market"]["under_odds"]) for x in nfl_data.fetch("odds/player_props", key, [("game_id", theirs)])
                     if x["market"].get("type") == "over_under" and x["market"].get("over_odds")
                     and x["market"].get("under_odds")]
    q = pd.DataFrame(rows, columns=["game_id", "pid", "prop", "book", "line", "over", "under"])
    names = player_names(q.pid, key) if len(q) else {}
    ids = {(g, plain(n)): i for g, n, i in zip(ahead.game_id, ahead.name, ahead.player_id)}
    q["player_id"] = [ids.get((g, plain(names.get(i, "")))) for g, i in zip(q.game_id, q.pid)]
    return q.dropna(subset=["player_id"])


def read_log(path=LOG):
    return (pd.read_csv(path) if Path(path).exists() else pd.DataFrame()).reindex(columns=COLUMNS)


def ruled_out(seasons):
    """(season, week) to players ruled out or off the roster, from nflverse."""
    rows = []
    for y in seasons:
        for path, col, bad in (("weekly_rosters/roster_weekly", "status", GONE_STATUS),
                               ("injuries/injuries", "report_status", ["Out", "Doubtful"])):
            f = nfl_data.download(f"{nfl_data.STATS}/{path}_{y}.parquet")
            if f is not None:
                d = pd.read_parquet(f)
                rows.append(d.loc[d[col].isin(bad), ["season", "week", "gsis_id"]])
    return pd.concat(rows).dropna().groupby(["season", "week"]).gsis_id.apply(set).to_dict()


def add_latest(out, ahead, hurt, quoted_ids):
    """Update the coming week with balldontlie's injury list. Prices up means expected to play unless ruled out."""
    ids = dict(zip(ahead.name.map(plain), ahead.player_id))
    listed = {ids.get(plain(f"{x['player']['first_name']} {x['player']['last_name']}")): x["status"] for x in hurt}
    gone = {i for i, s in listed.items() if s in ("Out", "Doubtful", "IR") or (s.endswith("-R") and i not in quoted_ids)}
    out = dict(out)
    for week in set(zip(ahead.season, ahead.week)):
        out[week] = (out.get(week, set()) - (set(quoted_ids) - gone)) | gone
    return out


def changed_roles(table, models, out):
    """Why each upcoming player's role looks different, blank when it does not."""
    now = project(table, models).merge(
        project(table.assign(**{c: 0.0 for c in GONE}), models).rename(columns={"model": "usual"}),
        on=["game_id", "player_id", "prop"])
    news = {}
    for (game, team), d in table.groupby(["game_id", "team"]):
        week = (d.season.iloc[0], d.week.iloc[0])
        before = out.get((week[0], week[1] - 1), set())
        for r in d.sort_values("a8_snap", ascending=False).itertuples():
            use, least = REGULAR.get(r.pos, ("tgt", 99))
            if r.n and getattr(r, "a8_" + use) >= least and r.ns:
                now_out = r.player_id in out.get(week, ())
                if now_out != (r.player_id in before):
                    news.setdefault((game, team), []).append((r.player_id, r.pos, f"{r.name} {'out' if now_out else 'back'}", now_out))
    about = {(r.game_id, r.player_id): (r.team, r.pos) for r in table.itertuples()}
    notes = []
    for g, i, change in zip(now.game_id, now.player_id, now["model"] / now.usual - 1):
        team, pos = about[g, i]
        around = [x for x in news.get((g, team), []) if x[0] != i]
        parts = ["First game back"] if any(x[0] == i and not x[3] for x in news.get((g, team), [])) else []
        if abs(change) >= CHANGED:
            same = [x[2] for x in around if x[3] == (change > 0) and (x[1] == pos or {x[1], pos} == {2, 3})]
            parts.append(f"{', '.join(same[:3]) or 'Teammates changed'} ({change:+.0%})")
        notes.append("; ".join(parts))
    return now.assign(note=notes).drop(columns="usual")


def refresh_notes(log, roles, table, out):
    """Latest projection and role news for picks still open."""
    log, now = log.astype(object).copy(), roles.set_index(["game_id", "player_id", "prop"])
    gone = {(r.game_id, r.player_id) for r in table.itertuples() if r.player_id in out.get((r.season, r.week), ())}
    for i, r in log[log.result.isna()].iterrows():
        at = (r.game_id, r.player_id, r["prop"])
        if (r.game_id, r.player_id) in gone:
            log.at[i, "note"], log.at[i, "now_model"] = "Listed out", np.nan
        elif at in now.index:
            log.at[i, "note"], log.at[i, "now_model"] = now.at[at, "note"] or np.nan, round(now.at[at, "model"], 1)
    return log


def add_picks(log, priced, games, names, now):
    have = set(zip(log.game_id, log.player_id))
    new = priced[priced.edge > 0].sort_values("edge", ascending=False).drop_duplicates(["game_id", "player_id"])
    new = new[[k not in have for k in zip(new.game_id, new.player_id)]]
    if new.empty:
        return log
    g = games.set_index("game_id")
    new = new.assign(start=[f"{g.start[i]:%Y-%m-%dT%H:%MZ}" for i in new.game_id],
                     game=[f"{g.away_team[i]} at {g.home_team[i]}" for i in new.game_id],
                     player=new.player_id.map(names), price=new.under, model=new["model"].round(1),
                     logged_at=f"{now:%Y-%m-%dT%H:%MZ}")
    new = new.reindex(columns=COLUMNS).astype(object)
    return new if log.empty else pd.concat([log.astype(object), new], ignore_index=True)


def update(log, quoted, p, now):
    """See if each open pick can still be bet, and grade finished games."""
    log = log.astype(object).copy()
    finished, actual, asked = counted(p), p.set_index(["game_id", "player_id"]), set(quoted.game_id)
    for i, r in log[log.result.isna()].iterrows():
        if r.game_id in finished:
            if (r.game_id, r.player_id) not in actual.index:
                log.at[i, "result"] = "void"  # did not play
                continue
            x = float(sum(actual.at[(r.game_id, r.player_id), s] for s in PROPS[r["prop"]][0]))
            log.at[i, "actual"] = x
            log.at[i, "result"] = "win" if x < r.line else "loss" if x > r.line else "push"
        elif r.game_id in asked:
            q = quoted[(quoted.game_id == r.game_id) & (quoted.player_id == r.player_id)
                       & (quoted["prop"] == r["prop"]) & (quoted.book == r.book)]
            # The closest line this book has now, blank if it took the prop down.
            q = q.assign(d=(q.line - r.line).abs()).sort_values("d").head(1)
            line, under = (q.line.iloc[0], q.under.iloc[0]) if len(q) else (np.nan, np.nan)
            if pd.isna(r.next_seen):
                log.at[i, "next_seen"], log.at[i, "next_line"], log.at[i, "next_price"] = (
                    f"{now:%Y-%m-%dT%H:%MZ}", line, under)
            log.at[i, "last_line"], log.at[i, "last_price"] = line, under
    return log


def still_there(log):
    """Of the picks checked again on the next run, which had the same line at the same price or better."""
    d = log[log.next_seen.notna()]
    line, was = pd.to_numeric(d.next_line), pd.to_numeric(d.line)
    return pd.Series((line >= was) & (pays(d.next_price) >= pays(d.price) - 1e-9), index=d.index)


def strong(log):
    return pd.to_numeric(log.edge) >= STRONG


def line_moved(log):
    """How far the sportsbook's line has moved since the pick. Up is against an under."""
    return pd.to_numeric(log.last_line) - pd.to_numeric(log.line)


def records(log):
    """Paper record for every pick, then split by edge and by where the line went."""
    big, move = strong(log), line_moved(log)
    return pd.DataFrame([{"picks": name, **summary(part)} for name, part in
                         (("All", log), (f"⭐ Edge {STRONG:g}%+", log[big]), (f"Edge under {STRONG:g}%", log[~big]),
                          ("📈 Line went up", log[move > 0]), ("Line went down", log[move < 0]))])


def summary(log):
    done = log[log.result.isin(["win", "loss", "push"])]
    w, l = int((done.result == "win").sum()), int((done.result == "loss").sum())
    units = np.where(done.result == "win", pays(done.price) - 1, np.where(done.result == "loss", -1.0, 0.0)).sum()
    held = still_there(log)
    return {"open": int(log.result.isna().sum()), "record": f"{w}-{l}-{len(done) - w - l}",
            "win %": round(100 * w / (w + l), 1) if w + l else np.nan, "units": round(float(units), 1),
            "profit per bet %": round(100 * units / len(done), 1) if len(done) else np.nan,
            "still there next check %": round(100 * held.mean(), 0) if len(held) else np.nan}


def load(now, seasons=3):
    """(schedule, stat lines) for recent seasons."""
    games = nfl_data.schedule(pd.read_csv(nfl_data.download(nfl_data.SCHEDULE)))
    games["roof"] = games.roof.fillna("closed")
    last = int(games.season[games.start <= now].max())
    get = lambda path: (lambda f: None if f is None else pd.read_parquet(f))(nfl_data.download(f"{nfl_data.STATS}/{path}"))
    stats = [get(f"stats_player/stats_player_week_{y}.parquet") for y in range(last - seasons + 1, last + 1)]
    snaps = [get(f"snap_counts/snap_counts_{y}.parquet") for y in range(last - seasons + 1, last + 1)]
    who = get("players/players.parquet").dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id")
    p = stat_lines(pd.concat([x for x in stats if x is not None]), pd.concat([x for x in snaps if x is not None]),
                   who.set_index("pfr_id").gsis_id)
    return games, add_games(p, games)


def main():
    import joblib
    key, now = os.environ.get("BALLDONTLIE_API_KEY"), pd.Timestamp.now("UTC")
    if not nfl_data.clean_key(key):
        raise SystemExit("No balldontlie key saved.")
    games, p = load(now)
    ahead = next_games(p, games, now)
    try:
        quoted = quotes(ahead, games, key)
    except requests.RequestException as error:
        print(f"No prices: {getattr(error.response, 'status_code', 'no answer')}. Grading only.")
        quoted = quotes(ahead.iloc[:0], games, key)
    log = update(read_log(), quoted, p, now)
    if len(quoted):
        models = joblib.load(MODELS)
        out = add_latest(ruled_out(sorted(p.season.unique())), ahead, nfl_data.fetch("player_injuries", key, []),
                         set(quoted.player_id))
        table = features(pd.concat([p, ahead], ignore_index=True), out)
        table = table[table.game_id.isin(ahead.game_id)]
        roles = changed_roles(table, models, out)
        log = refresh_notes(log, roles, table, out)
        gone = [i in out.get((s, w), ()) for i, s, w in zip(table.player_id, table.season, table.week)]
        roles = roles.merge(table.loc[~np.array(gone), ["game_id", "player_id"]])
        priced = price(quoted.merge(roles, on=["game_id", "player_id", "prop"]), models)
        priced = priced.assign(now_model=priced["model"].round(1), note=priced.note.replace("", np.nan))
        log = add_picks(log, priced, games, dict(zip(ahead.player_id, ahead.name)), now)
        print(f"{ahead.game_id.nunique()} games ready, {len(quoted)} prices, {len(priced)} usable")
    log.to_csv(LOG, index=False)
    print(summary(log))


if __name__ == "__main__":
    main()
