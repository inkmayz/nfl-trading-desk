# NFL Trading Desk

NFL score predictions compared with betting spreads and totals. Paper bets only.

- `nfl_model.py`: opponent-adjusted ratings, starting quarterback, rest, division games and weather.
- `nfl_data.py`: past seasons from `data/`, the current one from free nflverse files, sportsbook
  lines and injuries from balldontlie.
- `daily.py`: the paper log (`picks.csv`) and grading. GitHub runs it on a schedule.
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
