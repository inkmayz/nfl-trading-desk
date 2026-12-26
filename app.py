import hashlib
import importlib
from pathlib import Path

import pandas as pd
import streamlit as st

import daily
import nfl_data
import nfl_model
import nfl_props

st.set_page_config(page_title="NFL Trading Desk", page_icon="🏈", layout="wide")

# After a merge, Streamlit can run the new app.py with old modules or saved
# tables still in memory. Reload both whenever the files have changed.
MODULES = (nfl_data, nfl_model, daily, nfl_props)
code_version = hashlib.sha256(b"".join(Path(m.__file__).read_bytes() for m in MODULES)).hexdigest()
if getattr(daily, "code_version", None) != code_version:
    for module in MODULES:
        importlib.reload(module)
    st.cache_data.clear()
    daily.code_version = code_version

st.title("🏈 NFL TRADING DESK")
st.caption("Predicted scores against the betting lines. Paper bets only: no edge has been proven.")


@st.cache_data(ttl=3600, show_spinner="Rating every team...")
def load_model():
    games, passers = nfl_data.load()
    return nfl_model.run(games, passers)


@st.cache_data(ttl=3600, show_spinner="Getting current lines (can take a minute)...")
def load_lines(_games, key, day):
    return nfl_data.lines(_games, key, pd.Timestamp.now("UTC"))


@st.cache_data(ttl=1800, show_spinner="Checking injuries (can take a minute)...")
def load_injuries(key):
    return nfl_data.quarterback_injuries(key)


try:
    key = st.secrets["BALLDONTLIE_API_KEY"]
except (KeyError, FileNotFoundError):  # key missing, or no secrets saved at all
    key = ""
try:
    predicted, info = load_model()
except Exception as error:
    st.error(f"Could not load the data: {error}")
    st.stop()
now = pd.Timestamp.now("UTC")
books, problem = load_lines(predicted, key, str(info["day"]))

screen, props, past, ratings = st.tabs(["This Week", "Props", "Past Results", "Ratings & Matchups"])

with screen:
    if info["day"] is not None:
        st.caption(f"Includes games through {pd.Timestamp(info['day']):%B %d, %Y}. Refreshes hourly.")
    if problem:
        st.warning(f"{problem} Showing one line per game from the free schedule instead of each sportsbook's.")
    soon = nfl_data.upcoming(predicted, now)
    starters = {t: (q, n) for r in soon.iloc[::-1].itertuples()
                for t, q, n in ((r.home_team, r.home_qb_id, r.home_qb_name),
                                (r.away_team, r.away_qb_id, r.away_qb_name)) if isinstance(q, str)}
    out = st.multiselect("Starting quarterbacks who are out", sorted(starters),
                         format_func=lambda t: f"{t}: {starters[t][1]}",
                         help="Replaces him with a typical backup. Only the spread changes.")
    costs = {t: nfl_model.qb_out_cost(info, t, starters[t][0]) for t in out}
    view = daily.board(predicted, books, now, costs)
    if view.empty:
        st.info("No upcoming games have lines yet.")
    else:
        if ((soon.week == 18) & (soon.game_type == "REG")).any():
            st.warning("Week 18: teams with nothing to play for often rest starters, and the model cannot see that.")
        games = soon.set_index("game_id")
        margin = games.pred_margin - games.home_team.map(costs).fillna(0) + games.away_team.map(costs).fillna(0)
        home, away = (games.pred_total + margin) / 2, (games.pred_total - margin) / 2
        scores = {i: f"{games.away_team[i]} {away[i]:.0f}, {games.home_team[i]} {home[i]:.0f}" for i in games.index}
        view = view.assign(
            flag=daily.worth_logging(view, now).map({True: "✅", False: ""}),
            when=view.start.dt.tz_convert("America/New_York").dt.strftime("%a %-m/%-d %-I:%M %p"),
            score=view.game_id.map(scores))
        for market, title in (("spread", "Spreads"), ("total", "Totals (no value found, for information only)")):
            st.subheader(title)
            columns = ["flag"] * (market == "spread") + ["pick", "gap", "model", "book", "score", "when"]
            st.dataframe(view.loc[view.market == market, columns], width="stretch", hide_index=True,
                         column_config={"flag": "", "score": "predicted score", "when": "start (ET)"})
        st.caption(
            f"✅ marks a spread {daily.MIN_GAP:.0f}+ points from the model and {daily.EARLY_DAYS}+ days before kickoff. "
            "Those go in the paper log. This season, "
            "lines like that moved about 1 point the model's way after the first line was posted, but the bets only "
            f"went 45-45. You need {daily.BREAK_EVEN}% at -110. By kickoff the model has no value.")

    st.subheader("Quarterback Check")
    if soon.empty:
        st.write("No upcoming games.")
    elif not key:
        st.write("Injuries need a balldontlie key.")
    elif st.button("Check quarterback injuries"):
        try:
            hurt = load_injuries(key)
            hurt = hurt[hurt.team.isin(set(soon.home_team) | set(soon.away_team))]
            hurt = hurt.assign(starter=[starters.get(t, ("", ""))[1] == q for t, q in zip(hurt.team, hurt.quarterback)])
            st.dataframe(hurt.sort_values("starter", ascending=False), width="stretch", hide_index=True)
            st.caption("If a listed starter is out, pick his team in the box at the top.")
        except Exception:
            st.warning("Could not get injuries from balldontlie.")

    st.subheader("Paper Bet Record")
    log = daily.read_log()
    if log.empty:
        st.info("No picks logged yet. The scheduled GitHub job adds them when a gap is big enough.")
    else:
        st.dataframe(pd.DataFrame([daily.summary(log)]), width="stretch", hide_index=True)
        with st.expander("All picks"):
            st.dataframe(log[["start", "away", "home", "pick", "book", "model", "gap", "close", "clv",
                              "result"]].iloc[::-1], width="stretch", hide_index=True)

with props:
    st.caption("Unders on player props. Paper bets only. GitHub checks prices twice a day "
               "and saves the first under it finds with an edge, one per player per game.")
    plog = nfl_props.read_log()
    plog = plog.assign(start=pd.to_datetime(plog.start, utc=True))
    odds = lambda a: "" if pd.isna(a) else f"{float(a):+.0f}"
    named = lambda d: [f"Under {x:g} {nfl_props.LABEL.get(k, k.replace("_", " "))}" for x, k in zip(d.line, d["prop"])]
    ahead = plog[plog.result.isna() & (plog.start > now)].sort_values(["start", "edge"], ascending=[True, False])
    if ahead.empty:
        st.info("No open props right now. They show up here once sportsbooks post them and the job has run.")
    else:
        latest = ["not checked again yet" if pd.isna(s) else "taken down" if pd.isna(x) else f"{x:g} at {odds(y)}"
                  for s, x, y in zip(ahead.next_seen, ahead.last_line, ahead.last_price)]
        # A new role, or a projection that has climbed since the pick, weakens an under.
        now_model, note = pd.to_numeric(ahead.now_model), ahead.note.fillna("").astype(str)
        alert = (now_model > 1.08 * ahead["model"]) | note.str.contains(r"First game|\+|out$")
        st.dataframe(ahead.assign(alert=nfl_props.strong(ahead).map({True: "⭐", False: ""})
                                  + (nfl_props.line_moved(ahead) > 0).map({True: "📈", False: ""}) + alert.map({True: "⚠️", False: ""}), note=note, now_model=now_model,
                                  pick=named(ahead), price=ahead.price.map(odds), now=latest,
                                  when=ahead.start.dt.tz_convert("America/New_York").dt.strftime("%a %-m/%-d %-I:%M %p"))[
            ["alert", "player", "pick", "price", "book", "now", "model", "now_model", "note", "edge", "game", "when"]],
            width="stretch", hide_index=True, column_config={
                "alert": "", "now": "latest at that book", "edge": "edge %", "model": "projection at pick",
                "now_model": st.column_config.NumberColumn("projection now", format="%.1f"), "note": "role change",
                "when": "start (ET)"})
    st.caption(f"⭐ marks an edge of {nfl_props.STRONG:g}% or more when the pick was saved. In testing, those did better in both "
               "seasons, but it is not proven live. With both marks, check the news before trusting the edge.")
    st.caption("📈 means that sportsbook has raised its line since the pick, so the market disagrees with the under. "
               "This season those lost money in testing, even at the new higher line. Best skipped.")
    st.caption("⚠️ means be careful: a regular teammate is out, the player is just back, or the projection has gone up "
               "since the pick. The role change column says why. Injuries are checked on every run. If the latest line is "
               "lower or the price is worse than the pick, the value may be gone.")
    st.subheader("Props Paper Record")
    if len(plog):
        st.dataframe(nfl_props.records(plog), width="stretch", hide_index=True)
        graded = plog[plog.result.notna()].iloc[::-1]
        if len(graded):
            with st.expander("Finished props"):
                st.dataframe(graded.assign(pick=named(graded), price=graded.price.map(odds),
                                           date=graded.start.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d"))[
                    ["result", "date", "player", "pick", "actual", "price", "book", "edge"]],
                    width="stretch", hide_index=True)
    st.caption("Still there next check is how often the same sportsbook had the same bet, or a better one, on the next "
               "run. In testing on opening prices, these made about 4% per bet, but nobody knows yet whether you could "
               "really get those prices. Void means the player did not play.")

with past:
    results = daily.past_results(predicted[predicted.season >= 2020])
    season = st.selectbox("Season", sorted(results.season.unique(), reverse=True))
    r = results[results.season == season]
    rounds = {"WC": "Wild card", "DIV": "Divisional", "CON": "Conference championships", "SB": "Super Bowl"}
    names = {"Whole season": None} | {rounds.get(t, f"Week {w}"): w for w, t in
                                      sorted(set(zip(r.week, r.type)), reverse=True)}
    chosen = names[st.selectbox("Week", list(names))]
    shown = r if chosen is None else r[r.week == chosen]
    rows = []
    for market in daily.MARKETS:
        d = shown[shown.market == market]
        rows.append({"picks": f"{market}s, gap {daily.MIN_GAP:.0f}+", **daily.record(d[d.gap >= daily.MIN_GAP])})
        rows.append({"picks": f"{market}s, every game", **daily.record(d)})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("Graded against closing lines, the hardest test. Each game is predicted from earlier dates only, and "
               "the model was tuned on seasons through 2019.")
    marks = {"win": "✅", "loss": "❌", "push": "➖"}
    for market in daily.MARKETS:
        st.write(f"**{market.title()}s, gap {daily.MIN_GAP:.0f}+**")
        d = shown[(shown.market == market) & (shown.gap >= daily.MIN_GAP)]
        st.dataframe(d.assign(mark=d.result.map(marks)).sort_values("gap", ascending=False)[
            ["mark", "pick", "score", "gap", "model", "week", "game"]], width="stretch", hide_index=True,
            column_config={"mark": "result", "score": "score (away-home)"})

with ratings:
    st.subheader("Price a matchup")
    table = nfl_model.ratings(info)
    teams = sorted(table.team)
    latest = {}
    for g in predicted[predicted.done & (predicted.season == predicted.season.max())].itertuples():
        latest[g.home_team], latest[g.away_team] = (g.home_qb_id, g.home_qb_name), (g.away_qb_id, g.away_qb_name)
    latest |= starters
    away, home = st.selectbox("Away", teams, index=0), st.selectbox("Home", teams, index=1)
    neutral, inside = st.checkbox("Neutral site"), st.checkbox("Dome or closed roof")
    if home == away:
        st.info("Pick two different teams.")
    else:
        h, a = latest.get(home, (None, "unknown")), latest.get(away, (None, "unknown"))
        margin, total = nfl_model.matchup(info, home, away, h[0], a[0], neutral, inside=inside)
        one, two = st.columns(2)
        one.metric("Fair spread", f"{home} {-margin:+.1f}")
        two.metric("Fair total", f"{total:.1f}")
        st.caption(f"Assumes {a[1]} and {h[1]} start, with equal rest and calm weather.")
    st.subheader("Team ratings")
    st.dataframe(table.round(1), width="stretch", hide_index=True)
    st.caption("Points better than an average team. Higher is better in every column.")
