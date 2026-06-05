# Advanced Feature Integration Plan

This plan describes the higher-signal data sources needed to improve the MLB sportsbook-benchmarking model. The goal is not to claim improvement from scaffolding. The goal is to make the pipeline ready for real pre-game data while preserving leakage safety.

## Design Principles

- Use only information available before the modeled betting decision.
- Do not use closing lines as model inputs for opening-line or pre-game betting decisions.
- Keep closing prices only as evaluation-only columns.
- Label each feature group as `real` or `placeholder`.
- Skip safely when raw data is missing.
- Do not claim model improvement unless real feature groups exist and walk-forward tests support it.

## Data Sources

| Data source | Expected raw path | Expected columns | Leakage risk | Pre-game safety rule | Output feature file | Selective mispricing value |
|---|---|---|---|---|---|---|
| Multiple sportsbook prices / best available line | `data/raw/odds/multi_book_odds.csv` | `game_date`, `home_team`, `away_team`, `sportsbook`, `timestamp`, `home_moneyline`, `away_moneyline`, `market_type` | Accidentally using stale post-game or closing prices as model inputs | Use only prices timestamped before bet time; include closing lines only as evaluation-only fields | `data/processed/odds_features.csv` | Finds stale or outlier books, improves breakeven estimates, and supports best-price selection |
| Verified opening and closing lines | `data/raw/odds/multi_book_odds.csv` | `opening_home_moneyline`, `opening_away_moneyline`, `closing_home_moneyline`, `closing_away_moneyline` | Closing odds reveal late market information | Opening/current odds can be model features; closing odds get `_evaluation_only` suffix | `data/processed/odds_features.csv` | Allows separate bet-price simulation and closing-line-value evaluation |
| Line movement | `data/raw/odds/multi_book_odds.csv` | Timestamped moneyline observations by book | Future line movement after bet time can leak | Calculate movement only from observations available before bet time | `data/processed/odds_features.csv` | Helps detect stale prices and market disagreement |
| Confirmed/projected lineups | `data/raw/lineups/lineups.csv` | `game_date`, `team`, `opponent`, `home_away`, `player_id`, `batting_order`, `timestamp`, projections | Confirmed lineups may be posted after some betting decisions | Use only timestamped lineups before bet time; mark missing timestamp data as unsafe | `data/processed/lineup_features.csv` | Identifies lineup strength, missing regulars, and last-minute lineup changes |
| Platoon splits vs LHP/RHP | `data/raw/platoon/player_platoon_splits.csv` | `season`, `player_id`, `vs_pitcher_hand`, `woba`, `xwoba`, `iso`, `k_rate`, `bb_rate` | Full-season splits include future games | Use prior-season or season-to-date splits only | `data/processed/platoon_features.csv` | Finds matchup-specific offensive advantages against probable pitcher handedness |
| Statcast quality metrics | `data/raw/statcast/statcast_YYYY.csv` | `game_date`, `game_pk`, `pitcher`, `batter`, `release_speed`, `launch_speed`, `launch_angle`, `estimated_woba_using_speedangle`, `events` | Same-game batted-ball data is post-game information | Rolling metrics must be shifted and use only previous games | `data/processed/statcast_features.csv` | Captures pitcher quality, velocity trends, contact quality, and team hitting form |
| Weather and park factors | `data/raw/weather/mlb_weather.csv`, `data/raw/parks/park_factors.csv` | Weather: `game_date`, `home_team`, `temperature`, `wind_speed`, `roof_status`; Park: `season`, `home_team`, `park_run_factor`, `altitude` | Historical actual weather may not equal available forecast | For live deployment use forecasts; historical actuals are retrospective unless forecast-equivalent | `data/processed/weather_park_features.csv` | Detects run environment changes that may affect win probability and line value |
| Injuries and news | `data/raw/injuries/injury_reports.csv`, `data/raw/news/news_events.csv` | `game_date`, `team`, `player_id`, `timestamp`, status/news fields, impact scores | News after betting decision leaks information | Use only timestamped events before bet time; mark missing timestamps unsafe | `data/processed/injury_news_features.csv` | Captures late scratches, key-player absences, and information gaps |

## Modeling Use

`src/build_master_feature_table_v2.py` merges all feature groups into `data/processed/features_model_v2.csv`. Any columns with `_evaluation_only` must be excluded from model training. `src/train_model_v2_selective.py` trains only when at least one advanced feature group is real rather than placeholder.

If every advanced group is placeholder, the v2 training step exits safely and writes a warning summary.
