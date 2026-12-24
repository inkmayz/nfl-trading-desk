"""NFL score model: opponent-adjusted ratings, starting quarterback, rest and weather.

Every game is predicted from earlier dates only. Ratings are points scored and
allowed against an average team, blending actual points with the points a team's
play usually produces. Constants were tuned on 2008-2019 and checked on 2020-2026.
"""
import numpy as np
import pandas as pd

POINTS_WEIGHT = 0.7        # actual points; the rest is points expected from the stats
NET_PRIOR, SCORING_PRIOR = 8.0, 12.0  # games of weight on the preseason rating
HALF_LIFE = 250            # days
CARRY = 0.75               # share of last season's rating kept
QB_PRIOR, REPLACEMENT = 200.0, -0.10  # plays of weight on, and value of, an unknown passer
FIRST_FIT = 2003           # first season used to weigh ratings, quarterbacks, rest, weather
CALM, MILD = 8.0, 60.0     # weather assumed when it is not known
MARGIN = ["raw_margin", "qb_diff", "rest", "division"]
TOTAL = ["raw_total", "qb_sum", "dome", "windy", "cold", "division"]


def ridge(X, y, penalty):
    """(intercept, coefficients) in the original units."""
    m, s = X.mean(0), X.std(0) + 1e-9
    Z = (X - m) / s
    b = np.linalg.solve(Z.T @ Z + penalty * np.eye(X.shape[1]), Z.T @ (y - y.mean())) / s
    return y.mean() - m @ b, b


def _stats(g, side):
    return g[[f"{side}_pass_epa", f"{side}_rush_epa", f"{side}_plays", f"{side}_turnovers"]].values.astype(float)


def passer_value(career, pid):
    """Expected points added per play, pulled toward a replacement passer."""
    n, v = career.get(pid, (0.0, 0.0))
    return (v + QB_PRIOR * REPLACEMENT) / (n + QB_PRIOR)


def new_state():
    return {"last": {}, "career": {}, "level": 22.0, "home": 2.5}


def rate_season(games, history, plays, state):
    """Walk through one season. Returns (predictions, ratings) and updates `state`.

    `history`: finished games used to learn what stats are worth in points.
    `plays`: {(season, week, team): [(passer id, plays, value)]}.
    """
    s, season = games, games.season.iloc[0]
    X = np.r_[_stats(history, "h"), _stats(history, "a")]
    Y = np.r_[history.home_score, history.away_score].astype(float)
    ok = np.isfinite(X).all(1)
    c0, c = ridge(X[ok], Y[ok], 1.0)
    points = []
    for side, col in (("h", "home_score"), ("a", "away_score")):
        actual, expected = s[col].values.astype(float), c0 + _stats(s, side) @ c
        points.append(np.where(np.isfinite(expected),
                               POINTS_WEIGHT * actual + (1 - POINTS_WEIGHT) * expected, actual))
    teams = sorted(set(s.home_team) | set(s.away_team))
    ix, n = {t: i for i, t in enumerate(teams)}, len(teams)
    career, last = state["career"], state["last"]
    prior = np.zeros(2 * n + 2)
    for t in teams:
        if t in last:
            prior[ix[t]], prior[n + ix[t]] = CARRY * last[t][0], CARRY * 0.75 * last[t][1]
    prior[2 * n], prior[2 * n + 1] = state["level"], state["home"]
    i, P = np.arange(n), np.zeros((2 * n + 2,) * 2)
    P[i, i] = P[n + i, n + i] = (NET_PRIOR + SCORING_PRIOR) / 2
    P[i, n + i] = P[n + i, i] = (SCORING_PRIOR - NET_PRIOR) / 2
    P[2 * n, 2 * n], P[2 * n + 1, 2 * n + 1] = 60, 150
    A, b, x, day = np.zeros_like(P), np.zeros(2 * n + 2), prior.copy(), None
    h, a = s.home_team.map(ix).values, s.away_team.map(ix).values
    site = np.where(s.neutral, 0, 1.0)
    # Passer quality already baked into each team's rating.
    mix = {t: (last[t][2], 90 * CARRY) if t in last else (REPLACEMENT, 90.0) for t in teams}
    dates, done, weeks = s.date.values, s.done.values, s.week.values
    starters = s.home_qb_id.values, s.away_qb_id.values
    out = np.zeros((len(s), 4))
    for d in np.unique(dates):
        k = np.where(dates == d)[0]
        out[k, 0] = x[2 * n] + x[h[k]] + x[n + a[k]] + x[2 * n + 1] * site[k] / 2
        out[k, 1] = x[2 * n] + x[a[k]] + x[n + h[k]] - x[2 * n + 1] * site[k] / 2
        for j in k:
            for col, t, q in ((2, h[j], starters[0][j]), (3, a[j], starters[1][j])):
                if isinstance(q, str):
                    out[j, col] = passer_value(career, q) - mix[teams[t]][0]
        k = k[done[k]]
        if not len(k):
            continue
        if day is not None:
            fade = 0.5 ** ((d - day) / np.timedelta64(1, "D") / HALF_LIFE)
            A *= fade
            b *= fade
        day, r = d, np.arange(len(k))
        for off, dfn, sign, y in ((h[k], a[k], 0.5, points[0][k]), (a[k], h[k], -0.5, points[1][k])):
            Z = np.zeros((len(k), 2 * n + 2))
            Z[r, off] = Z[r, n + dfn] = Z[:, 2 * n] = 1
            Z[:, 2 * n + 1] = sign * site[k]
            A += Z.T @ Z
            b += Z.T @ y
        x = prior + np.linalg.solve(A + P, b - A @ prior)
        for j in k:
            for t in (teams[h[j]], teams[a[j]]):
                for q, count, value in plays.get((season, weeks[j], t), ()):
                    old = career.get(q, (0.0, 0.0))
                    career[q] = old[0] * 0.995 + count, old[1] * 0.995 + value
                    m, w = mix[t]
                    mix[t] = (m * w + passer_value(career, q) * count) / (w + count), w + count
    state["last"] = {t: (x[ix[t]], x[n + ix[t]], mix[t][0]) for t in teams}
    state["level"], state["home"] = x[2 * n], x[2 * n + 1]
    return pd.DataFrame(out, columns=["raw_home", "raw_away", "qb_home", "qb_away"], index=s.index), day


def features(g):
    g = g.copy()
    inside = g.roof.isin(["dome", "closed"])
    g["raw_margin"], g["raw_total"] = g.raw_home - g.raw_away, g.raw_home + g.raw_away
    g["qb_diff"], g["qb_sum"] = g.qb_home - g.qb_away, g.qb_home + g.qb_away
    g["rest"] = (g.home_rest - g.away_rest).clip(-7, 7)
    g["division"] = g.div_game * 1.0 * ~g.neutral
    g["dome"] = inside * 1.0
    g["windy"] = np.where(inside, 0, (g.wind.fillna(CALM).clip(0, 30) - 12).clip(lower=0))
    g["cold"] = np.where(inside, 0, (35 - g.temp.fillna(MILD)).clip(lower=0))
    return g


def weights(g, season):
    """What ratings, quarterbacks, rest and weather are worth, from earlier seasons."""
    past = g[(g.season >= FIRST_FIT) & (g.season < season) & g.done]
    return {name: ridge(past[f].values.astype(float), y.values.astype(float), 5.0)
            for name, f, y in (("margin", MARGIN, past.home_score - past.away_score),
                               ("total", TOTAL, past.home_score + past.away_score))}


def apply_weights(g, w):
    return [w[k][0] + g[f].values.astype(float) @ w[k][1] for k, f in (("margin", MARGIN), ("total", TOTAL))]


def run(games, passers):
    """(games with pred_margin and pred_total, everything needed to price a matchup)."""
    plays = {k: list(zip(d.player_id, d.n, d.value)) for k, d in passers.groupby(["season", "week", "team"])}
    state, parts, first = new_state(), [], games.season.min()
    for season, s in games.groupby("season"):
        history = games[games.done & ((games.season < season) if season > first else (games.season == season))]
        rated, day = rate_season(s, history, plays, state)
        parts.append(rated)
    g = features(games.join(pd.concat(parts)))
    g["pred_margin"], g["pred_total"] = g.raw_margin, g.raw_total
    for season in g.season.unique():
        if season >= FIRST_FIT + 3:
            w, k = weights(g, season), g.season == season
            g.loc[k, "pred_margin"], g.loc[k, "pred_total"] = apply_weights(g[k], w)
    return g, {"state": state, "weights": w, "day": day}


def qb_out_cost(info, team, passer):
    """Points a team loses if its listed starter is replaced by an unknown backup."""
    gain = passer_value(info["state"]["career"], passer) - REPLACEMENT
    return max(0.0, gain * info["weights"]["margin"][1][MARGIN.index("qb_diff")])


def ratings(info):
    return pd.DataFrame([(t, o - d, o, -d) for t, (o, d, _) in info["state"]["last"].items()],
                        columns=["team", "overall", "offense", "defense"]).sort_values("overall", ascending=False)


def matchup(info, home, away, home_qb=None, away_qb=None, neutral=False, division=False, inside=False):
    """(home margin, total) on equal rest in calm weather."""
    s = info["state"]
    H, A, edge = s["last"][home], s["last"][away], 0 if neutral else s["home"] / 2
    q = [passer_value(s["career"], p) - t[2] if p else 0.0 for p, t in ((home_qb, H), (away_qb, A))]
    row = pd.DataFrame([dict(raw_home=s["level"] + H[0] + A[1] + edge, raw_away=s["level"] + A[0] + H[1] - edge,
                             qb_home=q[0], qb_away=q[1], home_rest=7, away_rest=7, div_game=division,
                             neutral=neutral, roof="dome" if inside else "outdoors", wind=np.nan, temp=np.nan)])
    m, t = apply_weights(features(row), info["weights"])
    return float(m[0]), float(t[0])
