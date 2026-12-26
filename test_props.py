import numpy as np
import pandas as pd
import pytest

import nfl_props as props

NOW = pd.Timestamp("2026-11-17 18:00", tz="UTC")


def league(weeks=14):
    rng, games, lines = np.random.default_rng(1), [], []
    for w in range(1, weeks + 1):
        for h, a in (("AA", "BB"), ("CC", "DD")):
            start = NOW + pd.Timedelta(days=7 * (w - weeks) + 5)
            games.append({"game_id": f"{w}_{h}", "season": 2026, "week": w, "start": start, "home_team": h,
                          "away_team": a, "roof": "outdoors"})
            for team in (h, a):
                for k in range(30):  # enough rows for league averages
                    lines.append({"player_id": f"{team}{k}", "name": f"{team} {k}", "pos": k % 4, "season": 2026,
                                  "week": w, "team": team, "snap": rng.uniform(.2, 1),
                                  **{s: float(rng.integers(13, 30)) for s in props.STATS}})
    games = pd.DataFrame(games)
    everything = props.add_games(pd.DataFrame(lines), games)
    return games, everything[everything.week < weeks].reset_index(drop=True), everything


def test_upcoming_features_match_what_the_finished_game_would_show():
    games, before, everything = league(24)
    ahead = props.next_games(before, games, NOW)
    assert len(ahead) == 120
    a, b = props.features(pd.concat([before, ahead], ignore_index=True), {}), props.features(everything, {})
    pick = lambda f: f[f.week == 24].sort_values("player_id", ignore_index=True)
    for k in props.PROPS:
        x, y = props.inputs(pick(a), k), props.inputs(pick(b), k)
        assert x.notna().all().all()
        np.testing.assert_allclose(x, y)


def test_teams_wait_until_snap_counts_arrive():
    games, before, _ = league()
    before.loc[before.game_id == "13_AA", "snap"] = np.nan
    assert set(props.next_games(before, games, NOW).team) == {"CC", "DD"}


def test_on_the_field_without_a_stat_is_zero_not_missing():
    stats = pd.DataFrame([{"player_id": "a", "player_display_name": "A", "position": "WR", "season": 2026, "week": 1,
                           "team": "LA", **{c: 1 for c in props.BOX}}])
    snaps = pd.DataFrame([{"pfr_player_id": i, "player": i, "position": "WR", "season": 2026, "week": 1, "team": "LA",
                           "offense_snaps": n, "offense_pct": .5} for i, n in (("pa", 9), ("pb", 9), ("pc", 0))])
    p = props.stat_lines(stats, snaps, pd.Series({"pa": "a", "pb": "b", "pc": "c"})).set_index("player_id")
    assert set(p.index) == {"a", "b"} and p.rec["b"] == 0 and p.rec["a"] == 1


MODELS = {k: {"past": (np.linspace(1, 100, 4000), np.random.default_rng(0).gamma(4, np.linspace(1, 100, 4000) / 4))}
          for k in props.PROPS}


def quoted(**k):
    return pd.DataFrame([{"game_id": "g", "player_id": "a", "prop": "receiving_yards", "book": "fanduel", "line": 50.5,
                          "over": -110, "under": -110, "model": 40.0, **k}])


def test_low_projections_favor_the_under_and_bad_lines_are_skipped():
    price = lambda **k: props.price(quoted(**k), MODELS)
    assert price().edge.iloc[0] > price(model=60.0).edge.iloc[0]
    assert price(book="betway").empty and price(over=-400, under=300).empty
    assert price(model=20.0).empty  # line more than twice the projection
    assert price(prop="receptions", line=7.5, model=2.0).empty


def test_logging_checking_and_grading():
    games = pd.DataFrame([{"game_id": "g", "start": NOW + pd.Timedelta(hours=5), "home_team": "H", "away_team": "A"}])
    log = props.add_picks(props.read_log("missing"), quoted(under=100, edge=4.0, win_pct=52.0), games, {"a": "Guy"}, NOW)
    assert len(log) == 1 and len(props.add_picks(log, quoted(edge=4.0, win_pct=52.0), games, {}, NOW)) == 1
    nobody = pd.DataFrame(columns=["game_id", "player_id", "snap", *props.STATS])
    moved = props.update(log, quoted(line=48.5), nobody, NOW)
    assert moved.next_line.iloc[0] == 48.5 and not props.still_there(moved).iloc[0]
    assert props.still_there(props.update(log, quoted(under=105), nobody, NOW)).iloc[0]
    assert not props.still_there(props.update(log, quoted(player_id="z"), nobody, NOW)).iloc[0]
    row = {"game_id": "g", "snap": .5, **{s: 30.0 for s in props.STATS}}
    done = props.update(moved, quoted().iloc[:0], pd.DataFrame([{**row, "player_id": "a"}]), NOW)
    assert done.result.iloc[0] == "win" and props.summary(done)["units"] == 1.0
    other = pd.DataFrame([{**row, "player_id": "z"}])
    assert props.update(moved, quoted().iloc[:0], other, NOW).result.iloc[0] == "void"
    # Stats without snap counts yet: wait.
    assert pd.isna(props.update(moved, quoted().iloc[:0], other.assign(snap=np.nan), NOW).result.iloc[0])


def test_an_absent_starter_leaves_more_work_and_a_return_takes_it_back():
    _, _, p = league()
    p = p.sort_values(["start", "game_id", "player_id"], ignore_index=True)
    out = {(2026, 12): {"AA1"}, (2026, 13): {"AA1"}}  # AA1 is a running back
    p = p[~((p.player_id == "AA1") & p.week.isin([12, 13]))].reset_index(drop=True)
    f = props.features(p, out).set_index(["week", "player_id"])
    assert f.d2_car1[12, "AA5"] > 12 and f.d2_car1[14, "AA5"] < -5
    assert f.own_car[12, "AA5"] > f.own_car[11, "AA5"]
    assert f.d2_car1[12, "BB5"] == 0 and f.d2_tgt2[12, "AA5"] == 0


def test_the_latest_injury_list_updates_the_coming_week():
    ahead = pd.DataFrame({"player_id": ["a", "b", "c", "d"], "name": ["A One", "B Two", "C Three", "D Four"], "season": 2026, "week": 5})
    hurt = [{"player": {"first_name": n.split()[0], "last_name": n.split()[1]}, "status": s}
            for n, s in (("A One", "Out"), ("B Two", "Questionable"), ("C Three", "IR-R"))]
    out = props.add_latest({(2026, 5): {"c", "d"}, (2026, 4): {"b"}}, ahead, hurt, {"a", "c"})
    assert out[(2026, 5)] == {"a", "d"} and out[(2026, 4)] == {"b"}  # c has prices up, so he is expected to play


def test_open_picks_get_the_latest_news():
    log = pd.DataFrame([{"game_id": "g", "player_id": i, "prop": "rushing_yards", "model": 10.0} for i in "ab"]).reindex(columns=props.COLUMNS)
    roles = pd.DataFrame([{"game_id": "g", "player_id": "a", "prop": "rushing_yards", "model": 14.0, "note": "Starter out (+40%)"}])
    table = pd.DataFrame({"game_id": "g", "player_id": ["a", "b"], "season": 2026, "week": 5})
    new = props.refresh_notes(log, roles, table, {(2026, 5): {"b"}})
    assert new.now_model[0] == 14.0 and new.note[0] == "Starter out (+40%)" and new.model[0] == 10.0
    assert new.note[1] == "Listed out"


def test_records_split_by_edge():
    log = pd.DataFrame({"edge": [2.0, 5.0, 1.9], "result": ["win", "loss", "win"], "price": [100, -110, 100]}).reindex(columns=props.COLUMNS)
    log["line"], log["last_line"] = 10.5, [11.5, 10.5, np.nan]
    r = props.records(log)
    assert r.record.tolist() == ["2-1-0", "1-1-0", "1-0-0", "1-0-0", "0-0-0"]
    assert r.units.tolist() == [1.0, 0.0, 1.0, 1.0, 0.0]
