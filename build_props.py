"""Refit the player prop projections. Once a year, in August:

    python build_props.py 2027    # the season they will be used in
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import nfl_props


def fit(p, prop, before):
    d = nfl_props.usable(p[p.season < before], prop)
    y = d[nfl_props.PROPS[prop][0]].sum(axis=1).clip(lower=0)
    small = nfl_props.PROPS[prop][3] < 10
    return [HistGradientBoostingRegressor(loss="poisson", learning_rate=.04, max_iter=160, max_leaf_nodes=8,
                                          min_samples_leaf=150 if small else 60, l2_regularization=10,
                                          max_features=.5, random_state=r).fit(nfl_props.inputs(d, prop), y)
            for r in range(3)]


def build(p, season):
    out = {}
    for k in nfl_props.PROPS:
        seen = []
        for y in (season - 2, season - 1):  # each predicted from the seasons before it
            d = nfl_props.usable(p[p.season == y], k)
            guess = np.mean([m.predict(nfl_props.inputs(d, k)) for m in fit(p, k, y)], axis=0)
            seen.append(pd.DataFrame({"guess": guess, "real": d[nfl_props.PROPS[k][0]].sum(axis=1).values}))
        past = pd.concat(seen).sort_values("guess")
        out[k] = {"fits": fit(p, k, season),
                  "past": (past.guess.values.astype("float32"), past.real.values.astype("float32"))}
    return out


if __name__ == "__main__":
    season = int(sys.argv[1])
    _, lines = nfl_props.load(pd.Timestamp(season, 3, 1, tz="UTC"), season - 2013)
    joblib.dump(build(nfl_props.features(lines, nfl_props.ruled_out(range(2014, season))), season), nfl_props.MODELS, compress=9)
