"""NFL data: past seasons from data/, the rest from free nflverse files.

Live sportsbook lines and injuries come from balldontlie and are optional.
Without them the one line per game in the nflverse schedule is used.
"""
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

SCHEDULE = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
STATS = "https://github.com/nflverse/nflverse-data/releases/download"
ODDS = "https://api.balldontlie.io/nfl/v1"
DATA = Path(__file__).with_name("data")
GAMES, PASSERS = DATA / "games.parquet", DATA / "passers.parquet"
MOVED = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
ODDS_TEAMS = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX"}
NOT_BOOKS = ("kalshi", "polymarket")  # exchanges, priced differently
DAYS = 13  # how far ahead to look; the next week's openers post about 12 days out
KEEP = ["game_id", "season", "game_type", "week", "start", "date", "home_team", "away_team", "home_score",
        "away_score", "done", "neutral", "home_rest", "away_rest", "div_game", "roof", "temp", "wind",
        "spread_line", "total_line", "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name"]
SIDE = ["pass_epa", "rush_epa", "plays", "turnovers"]


def download(url):
    """File contents, or None if it is not published yet."""
    r = requests.get(url, timeout=90)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return io.BytesIO(r.content)


def schedule(raw):
    g = raw.replace({"home_team": MOVED, "away_team": MOVED})
    g["date"] = pd.to_datetime(g.gameday)
    clock = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00"))
    g["start"] = clock.dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    g["neutral"], g["done"] = g.location == "Neutral", g.home_score.notna() & g.away_score.notna()
    return g[KEEP].sort_values(["date", "game_id"], ignore_index=True)


def team_stats(t):
    t = t.assign(team=t.team.replace(MOVED), pass_epa=t.passing_epa, rush_epa=t.rushing_epa,
                 plays=t.attempts + t.sacks_suffered + t.carries,
                 turnovers=t.passing_interceptions + t.fumbles_lost_total)
    return t[["season", "week", "team", *SIDE]]


def passer_stats(p):
    p = p[p.attempts.fillna(0) >= 1].dropna(subset=["player_id", "team"]).copy()
    c = ["attempts", "sacks_suffered", "carries", "passing_epa", "rushing_epa"]
    p[c] = p[c].fillna(0)
    return p.assign(team=p.team.replace(MOVED), n=p.attempts + p.sacks_suffered + p.carries,
                    value=p.passing_epa + p.rushing_epa)[["player_id", "season", "week", "team", "n", "value"]]


def add_stats(games, stats):
    for side, col in (("h", "home_team"), ("a", "away_team")):
        names = {"team": col, **{c: f"{side}_{c}" for c in SIDE}}
        games = games.merge(stats.rename(columns=names), on=["season", "week", col], how="left")
    return games


def season_files(season):
    """(team stats, passer stats) for one season; empty before its first games."""
    out = []
    for path, clean in ((f"stats_team/stats_team_week_{season}.parquet", team_stats),
                        (f"stats_player/stats_player_week_{season}.parquet", passer_stats)):
        f = download(f"{STATS}/{path}")
        out.append(None if f is None else clean(pd.read_parquet(f)))
    return out


def fill_upcoming(games):
    """Unplayed games: last starter if none is listed, retractable roofs assumed shut."""
    games = games.copy()
    last = {}
    for r in games.itertuples():
        for side in ("home", "away"):
            team = getattr(r, f"{side}_team")
            if r.done:
                last[team] = getattr(r, f"{side}_qb_id"), getattr(r, f"{side}_qb_name")
            elif not isinstance(getattr(r, f"{side}_qb_id"), str) and team in last:
                games.loc[r.Index, [f"{side}_qb_id", f"{side}_qb_name"]] = last[team]
    games.loc[~games.done & games.roof.isna(), "roof"] = "closed"
    return games


def load():
    """(all games with stats, passer history)."""
    past, passers = pd.read_parquet(GAMES), pd.read_parquet(PASSERS)
    new = schedule(pd.read_csv(download(SCHEDULE)))
    new = new[new.season > past.season.max()]
    stats = [season_files(y) for y in sorted(new.season.unique())]
    teams = [t for t, _ in stats if t is not None]
    new = add_stats(new, pd.concat(teams)) if teams else new.reindex(columns=past.columns)
    games = pd.concat([past, new], ignore_index=True).sort_values(["date", "game_id"], ignore_index=True)
    return fill_upcoming(games), pd.concat([passers, *(p for _, p in stats if p is not None)], ignore_index=True)


def clean_key(key):
    return "".join((key or "").split()).strip("\"'“”‘’").removeprefix("Bearer")


def fetch(path, key, params):
    """Every page. Waits when the plan's calls-per-minute limit is reached."""
    rows, cursor = [], None
    while True:
        for attempt in range(6):
            r = requests.get(f"{ODDS}/{path}", timeout=60, headers={"Authorization": clean_key(key)},
                             params=[*params, ("per_page", 100), *([("cursor", cursor)] if cursor else [])])
            if r.status_code != 429:
                break
            time.sleep(15)
        r.raise_for_status()
        page = r.json()
        rows += page["data"]
        cursor = (page.get("meta") or {}).get("next_cursor")
        if not cursor:
            return rows


def match_games(listed, games):
    """{balldontlie game id: our game id}, matched on teams and date within a day."""
    ours = {}
    for r in games.itertuples():
        ours.setdefault((r.home_team, r.away_team), []).append((r.start, r.game_id))
    out = {}
    for x in listed:
        h, a = (x[k]["abbreviation"] for k in ("home_team", "visitor_team"))
        when = pd.Timestamp(x["date"])
        when = when.tz_localize("UTC") if when.tzinfo is None else when
        for start, i in ours.get((ODDS_TEAMS.get(h, h), ODDS_TEAMS.get(a, a)), []):
            if abs(start - when) <= pd.Timedelta(days=1.5):
                out[x["id"]] = i
    return out


def book_table(rows, ids):
    """One row per game and sportsbook. Spreads are the home team's number."""
    q = pd.DataFrame([{"game_id": ids[x["game_id"]], "book": x["vendor"], "spread": x["spread_home_value"],
                       "total": x["total_value"]} for x in rows
                      if x["game_id"] in ids and x["vendor"] not in NOT_BOOKS],
                     columns=["game_id", "book", "spread", "total"])
    q[["spread", "total"]] = q[["spread", "total"]].apply(pd.to_numeric, errors="coerce")
    return q


def upcoming(games, now):
    return games[~games.done & (games.start > now) & (games.start <= now + pd.Timedelta(days=DAYS))]


def live_lines(games, key, now):
    """Current lines by sportsbook for upcoming games."""
    soon = upcoming(games, now)
    if soon.empty:
        return book_table([], {})
    days = pd.date_range(soon.start.min().normalize(), soon.start.max().normalize() + pd.Timedelta(days=1))
    listed = fetch("games", key, [("dates[]", f"{d:%Y-%m-%d}") for d in days])
    ids = match_games(listed, soon)
    return book_table(fetch("odds", key, [("game_ids[]", i) for i in ids]), ids) if ids else book_table([], {})


def schedule_lines(games, now):
    """The schedule's single line per game, in the same shape. Its spread is the
    points the home team is favored by, so the sign flips."""
    g = upcoming(games, now)
    q = pd.DataFrame({"game_id": g.game_id, "book": "consensus", "spread": -g.spread_line, "total": g.total_line})
    return q.dropna(subset=["spread", "total"], how="all")


def lines(games, key, now):
    """(lines by book, problem). Games no sportsbook has use the schedule's line."""
    backup = schedule_lines(games, now)
    if not clean_key(key):
        return backup, "No balldontlie key saved."
    try:
        live = live_lines(games, key, now)
    except requests.RequestException as error:
        code = getattr(error.response, "status_code", None)
        return backup, "The balldontlie key was refused." if code in (401, 403) else "balldontlie did not respond."
    if live.empty:
        return backup, "balldontlie has no lines for these games."
    return pd.concat([live, backup[~backup.game_id.isin(live.game_id)]], ignore_index=True), None


def quarterback_injuries(key):
    rows = [{"team": ODDS_TEAMS.get(t, t), "quarterback": f"{p['first_name']} {p['last_name']}",
             "status": x["status"], "note": x.get("comment") or ""}
            for x in fetch("player_injuries", key, []) for p in [x["player"]]
            if "QB" in (p.get("position_abbreviation"), p.get("position")) or p.get("position") == "Quarterback"
            for t in [(p.get("team") or {}).get("abbreviation", "")]]
    return pd.DataFrame(rows, columns=["team", "quarterback", "status", "note"])
