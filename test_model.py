import numpy as np
import pandas as pd

import daily
import nfl_data
import nfl_model

NOW = pd.Timestamp("2026-11-20T12:00Z")


def history(last=2006):
    g, p = pd.read_parquet(nfl_data.GAMES), pd.read_parquet(nfl_data.PASSERS)
    return g[g.season <= last].reset_index(drop=True), p[p.season <= last]


def test_later_results_do_not_change_earlier_predictions():
    g, p = history()
    cut = pd.Timestamp("2006-10-15")
    late, changed = g.date >= cut, g.copy()
    changed.loc[late, ["home_score", "h_pass_epa"]] = changed.loc[late, ["home_score", "h_pass_epa"]] * 2 + 9
    a, b = nfl_model.run(g, p)[0], nfl_model.run(changed, p)[0]
    before = g.date <= cut
    assert (a.pred_margin - b.pred_margin)[before].abs().max() < 1e-9
    assert (a.pred_margin - b.pred_margin)[~before].abs().max() > 1


def test_unplayed_games_are_predicted_without_scores():
    g, p = history()
    last, pending = g.date == g.date.max(), g.copy()
    pending.loc[last, "done"] = False
    pending.loc[last, ["home_score", "away_score", "h_plays", "a_plays"]] = np.nan
    a, b = nfl_model.run(g, p)[0], nfl_model.run(pending, p)[0]
    assert b.pred_total.notna().all() and (a.pred_margin - b.pred_margin).abs().max() < 1e-9


def test_matchup_home_edge_and_quarterback():
    g, p = history(2007)
    info = nfl_model.run(g, p)[1]
    home, total = nfl_model.matchup(info, "NE", "IND")
    neutral, same = nfl_model.matchup(info, "NE", "IND", neutral=True)
    assert 0.5 < home - neutral < 4 and abs(total - same) < 1e-9
    brady = g[(g.home_team == "NE") & (g.season == 2007)].home_qb_id.iloc[0]
    assert 2 < nfl_model.qb_out_cost(info, "NE", brady) < 12


def one_game():
    p = pd.DataFrame([dict(game_id="g", start=NOW + pd.Timedelta(days=9), done=False, home_team="KC",
                           away_team="DEN", spread_line=7.0, total_line=50.0, pred_margin=3.0, pred_total=56.0)])
    books = pd.DataFrame([dict(game_id="g", book="A", spread=-7.5, total=49.5),
                          dict(game_id="g", book="B", spread=-6.5, total=50.5)])
    return p, books


def test_board_takes_the_best_line_and_applies_a_missing_quarterback():
    p, books = one_game()
    b = daily.board(p, books, NOW).set_index("market")
    assert b.loc["spread", "pick"] == "DEN +7.5" and b.loc["total", "pick"] == "Over 49.5"
    out = daily.board(p, books, NOW, {"DEN": 6.0}).set_index("market")
    assert out.loc["spread", "model"] == -9.0 and out.loc["spread", "pick"] == "KC -6.5"
    assert out.loc["total", "model"] == 56.0


def test_only_spreads_are_logged_once_and_graded():
    p, books = one_game()
    b = daily.board(p, books, NOW)
    log = daily.add_picks(daily.read_log("none.csv"), b, NOW)
    assert len(daily.add_picks(log, b, NOW)) == len(log) == 1 and log.market[0] == "spread"
    assert daily.add_picks(daily.read_log("none.csv"), b, NOW + pd.Timedelta(days=6)).empty  # too late
    g = daily.grade(log, p.assign(done=True, spread_line=5.0, home_score=30.0, away_score=23.0)).iloc[0]
    assert g.result == "win" and g.close == -5.0 and g.clv == 2.5  # lost by 7, getting 7.5
    s = daily.summary(daily.grade(log, p.assign(done=True, spread_line=5.0, home_score=30.0, away_score=23.0)))
    assert s["record"] == "1-0-0" and s["open"] == 0


def test_lines_fall_back_to_the_schedule(monkeypatch):
    p, _ = one_game()
    q, problem = nfl_data.lines(p, "", NOW)
    assert problem and q.spread[0] == -7.0  # favored by 7 is a home number of -7

    def refuse(*_):
        r = nfl_data.requests.Response()
        r.status_code = 401
        raise nfl_data.requests.HTTPError(response=r)
    monkeypatch.setattr(nfl_data, "fetch", refuse)
    q, problem = nfl_data.lines(p, "expired", NOW)
    assert "refused" in problem and len(q) == 1


def test_sportsbook_games_match_ours_and_exchanges_are_dropped():
    p = pd.DataFrame([dict(game_id="g", start=NOW, home_team="LA", away_team="WAS")])
    x = {"id": 5, "date": "2026-11-20T18:00:00.000Z", "home_team": {"abbreviation": "LAR"},
         "visitor_team": {"abbreviation": "WSH"}}
    ids = nfl_data.match_games([x, {**x, "id": 6, "date": "2026-10-01T18:00:00.000Z"}], p)
    assert ids == {5: "g"}
    row = {"game_id": 5, "vendor": "fanduel", "spread_home_value": "-3.5", "total_value": "44"}
    q = nfl_data.book_table([row, {**row, "vendor": "kalshi"}], ids)
    assert list(q.book) == ["fanduel"] and q.spread[0] == -3.5


def test_unlisted_starter_is_the_last_one():
    g = pd.DataFrame([dict(done=True, home_team="A", away_team="B", home_qb_id="1", home_qb_name="X",
                           away_qb_id="2", away_qb_name="Y", roof="dome"),
                      dict(done=False, home_team="B", away_team="A", home_qb_id=None, home_qb_name=None,
                           away_qb_id="3", away_qb_name="Z", roof=None)])
    f = nfl_data.fill_upcoming(g).iloc[1]
    assert f.home_qb_id == "2" and f.away_qb_id == "3" and f.roof == "closed"


def test_key_cleanup():
    assert nfl_data.clean_key(" Bearer abc\n123 ") == nfl_data.clean_key("“abc123”") == "abc123"
