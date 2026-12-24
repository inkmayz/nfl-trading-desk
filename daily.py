"""Compare the model to current lines and keep a paper-bet log of early spreads.

    BALLDONTLIE_API_KEY=... python daily.py    # updates picks.csv

A pick is logged once, at the first line seen with a big enough gap, and graded
against the closing line and the final score.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

import nfl_data
import nfl_model

LOG = Path(__file__).with_name("picks.csv")
MIN_GAP = 2.0
EARLY_DAYS = 5  # only lines this far before kickoff moved the model's way in testing
BREAK_EVEN = 52.4
MARKETS = ("spread", "total")
COLUMNS = ["game_id", "start", "away", "home", "market", "pick", "side", "line", "book", "model", "gap",
           "logged_at", "close", "clv", "away_score", "home_score", "result"]


def label(market, side, line, home, away):
    return {"home": f"{home} {line:+.1f}", "away": f"{away} {-line:+.1f}",
            "over": f"Over {line:.1f}", "under": f"Under {line:.1f}"}[side]


def board(predicted, books, now, costs=None):
    """One row per upcoming game and market.

    `costs`: {team: points lost} for listed quarterbacks who are out. Only the
    spread moves.
    """
    costs, rows = costs or {}, []
    quotes = {i: q.set_index("book") for i, q in books.groupby("game_id")}
    for r in nfl_data.upcoming(predicted, now).itertuples():
        for market in MARKETS:
            q = quotes[r.game_id][market].dropna() if r.game_id in quotes else pd.Series(dtype=float)
            if q.empty:
                continue
            mid = q.median()
            if market == "spread":  # a bigger home number is better for home
                model = -(r.pred_margin - costs.get(r.home_team, 0) + costs.get(r.away_team, 0))
                side = "home" if model < mid else "away"
                book = q.idxmax() if side == "home" else q.idxmin()
            else:
                model = r.pred_total
                side = "over" if model > mid else "under"
                book = q.idxmin() if side == "over" else q.idxmax()
            line = float(q[book])
            rows.append({"game_id": r.game_id, "start": r.start, "away": r.away_team, "home": r.home_team,
                         "market": market, "pick": label(market, side, line, r.home_team, r.away_team),
                         "side": side, "line": line, "book": book, "model": round(model, 1),
                         "gap": round(abs(model - mid), 1)})
    b = pd.DataFrame(rows, columns=COLUMNS[:11])
    return b.sort_values(["market", "gap"], ascending=[True, False], ignore_index=True)


def outcome(market, side, line, home_score, away_score):
    """Points by which a bet beat its line (negative: lost, zero: push)."""
    value = home_score - away_score if market == "spread" else -(home_score + away_score)
    return (value + line) * (1 if side in ("home", "under") else -1)


def read_log(path=LOG):
    return (pd.read_csv(path) if Path(path).exists() else pd.DataFrame()).reindex(columns=COLUMNS)


def worth_logging(b, now):
    """Early spreads only: totals did not reliably move the model's way."""
    return (b.market == "spread") & (b.gap >= MIN_GAP) & (b.start >= now + pd.Timedelta(days=EARLY_DAYS))


def add_picks(log, b, now):
    new = b[worth_logging(b, now) & ~b.game_id.isin(log.game_id)].copy()
    if new.empty:
        return log
    new["logged_at"] = f"{now:%Y-%m-%dT%H:%MZ}"
    new["start"] = [f"{t:%Y-%m-%dT%H:%MZ}" for t in new.start]
    new = new.reindex(columns=COLUMNS).astype(object)
    return new if log.empty else pd.concat([log.astype(object), new], ignore_index=True)


def grade(log, games):
    log, final = log.astype(object).copy(), games[games.done].set_index("game_id")
    for i, r in log[log.result.isna()].iterrows():
        if r.game_id not in final.index:
            continue
        g = final.loc[r.game_id]
        close = -g.spread_line if r.market == "spread" else g.total_line
        if pd.notna(close):
            log.at[i, "close"] = close
            log.at[i, "clv"] = (r.line - close) * (1 if r.side in ("home", "under") else -1)
        x = outcome(r.market, r.side, r.line, g.home_score, g.away_score)
        log.at[i, "home_score"], log.at[i, "away_score"] = int(g.home_score), int(g.away_score)
        log.at[i, "result"] = "win" if x > 0 else "loss" if x < 0 else "push"
    return log


def record(d):
    w, l = int((d.result == "win").sum()), int((d.result == "loss").sum())
    return {"record": f"{w}-{l}-{len(d) - w - l}", "win %": round(100 * w / (w + l), 1) if w + l else np.nan,
            "units at -110": round(w - 1.1 * l, 1)}


def summary(log):
    """Units assume risking 1.1 to win 1 on every pick."""
    done = log[log.result.notna()]
    clv = pd.to_numeric(done.clv, errors="coerce").dropna()
    return {"open": len(log) - len(done), **record(done), "avg line move (pts)": round(clv.mean(), 2),
            "line moved our way %": round(100 * (clv > 0).sum() / (clv != 0).sum(), 1) if (clv != 0).any() else np.nan}


def past_results(predicted):
    """Every finished game against its closing line."""
    rows = []
    for market in MARKETS:
        line = -predicted.spread_line if market == "spread" else predicted.total_line
        keep = predicted.done & line.notna()
        d, line = predicted[keep], line[keep]
        model = -d.pred_margin if market == "spread" else d.pred_total
        first, second = ("home", "away") if market == "spread" else ("under", "over")
        side = np.where(model < line, first, second)
        x = np.array([outcome(market, s, n, h, a) for s, n, h, a in zip(side, line, d.home_score, d.away_score)])
        rows.append(pd.DataFrame({
            "season": d.season, "week": d.week, "type": d.game_type, "market": market,
            "pick": [label(market, s, n, h, a) for s, n, h, a in zip(side, line, d.home_team, d.away_team)],
            "gap": (model - line).abs().round(1), "model": model.round(1),
            "score": [f"{a:.0f}-{h:.0f}" for a, h in zip(d.away_score, d.home_score)],
            "game": d.away_team + " @ " + d.home_team,
            "result": np.where(x > 0, "win", np.where(x < 0, "loss", "push"))}))
    return pd.concat(rows, ignore_index=True)


def main():
    now = pd.Timestamp.now("UTC")
    games, passers = nfl_data.load()
    predicted, info = nfl_model.run(games, passers)
    books, problem = nfl_data.lines(games, os.environ.get("BALLDONTLIE_API_KEY"), now)
    if problem:
        print(f"{problem} Using the schedule's lines.")
    b = board(predicted, books, now)
    log = add_picks(grade(read_log(), games), b, now)
    log.to_csv(LOG, index=False)
    print(f"Model through {info['day']}; {b.game_id.nunique()} games with lines from {books.book.nunique()} "
          f"sources; {len(log)} picks logged")
    print(summary(log))


if __name__ == "__main__":
    main()
