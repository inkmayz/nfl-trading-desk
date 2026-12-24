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
fitted on 2025. First under with any edge at opening prices, one per player per game, 2026 weeks 1-15:
1,321 bets, 721-600, +6.4% per bet (margin of error about 6). With weights fitted on only the first
half of 2025, the second half gave +6.0% (about 7). Betting every under lost 2-4%. When a sportsbook
changed one of these lines later, it moved our way about 60% of the time, and betting the later price
gave about +3%.

Several versions were tried, so expect less. Prices far above the projection are skipped, because the
projection cannot see a new role such as a backup starting.
