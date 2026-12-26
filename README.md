# NFL Trading Desk

NFL score predictions compared with betting spreads and totals. Paper bets only.

- `nfl_model.py`: opponent-adjusted ratings, starting quarterback, rest, division games and weather.
- `nfl_data.py`: past seasons from `data/`, the current one from free nflverse files, sportsbook
  lines and injuries from balldontlie.
- `daily.py`: the paper log (`picks.csv`) and grading. GitHub runs it on a schedule.
- `nfl_props.py`: player prop projections and the paper log of unders (`props.csv`).
- `build_props.py`: refits the prop projections (`data/props.joblib`). Once a year, in August.
- `app.py`: the Streamlit app.

The balldontlie key goes in `BALLDONTLIE_API_KEY`, in Streamlit Secrets and in GitHub Actions
secrets. Without it, everything still runs on the schedule's one line per game.

## Results

Tuned on 2008-2019, then checked on 2020-2026 (1,917 games).

| Average miss | Model | Closing line |
|---|---|---|
| Margin | 10.05 | 9.72 |
| Total | 10.49 | 10.32 |

| Gap of 3+ points from the closing line | 2008-2019 | 2020-2026 |
|---|---|---|
| Spreads | 54.1% | 48.6% |
| Totals | 55.8% | 47.8% |

Break-even at -110 is 52.4%, so there is no edge against closing lines.

Early 2026 spreads, using only what was known when the line opened: when the model was 2+ points
from the first line posted, the line then moved 0.95 points its way (margin of error 0.5), but
the bets went 45-45. The paper log tracks this.

### Player props

Projections are fitted on earlier seasons and combined with the sportsbook's own price using weights
fitted on 2025. They account for teammates' missing workload by position: how much more (or less) is ruled
out than in the player's own recent games. Injury reports and rosters come from nflverse, and the coming
week is updated with balldontlie's injury list.

First under with any edge at opening prices, one per player per game, 2026 weeks 1-15: 1,792 bets,
968-824, +3.7% per bet (margin of error about 5). The earlier version without role changes made +6.4% on
1,321 bets. Fitted the same way and tested on two periods, the two versions came out about even (+5.5% with
role changes, +4.8% without). Where a role grew 15% or more, players averaged 20.8, the old projections
15.3 and these 20.2. The test uses final injury reports, some of which came out after the opening prices.
Betting every under lost 2-4%.

Edges of 2% or more made +9.1% per bet in the second half of 2025 (728 bets) and +6.8% in 2026 (1,029),
against +7.6% and +4.1% for all picks.
The app marks picks at 2% or more with a star and keeps a separate record. Of 246 ways of splitting the
NBA and NFL picks, edge was the only one that clearly held up in both seasons.

When the sportsbook later raised its line, picks with a 2%+ edge went 105-137 (-15.9% per bet) in 2026.
When it lowered the line they went 234-148 (+14.9%). Betting the new higher line while the model still
showed 2%+ went 154-153 (-6.2%). New lines were on record for only a minority of picks. The app marks
raised lines and keeps a separate record.

Several versions were tried, so expect less. Prices more than twice the projection are skipped as likely
mistakes or roles the projection still misses.
