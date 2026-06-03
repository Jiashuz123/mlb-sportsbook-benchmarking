# Real Odds Collection Guide

This project needs historical MLB sportsbook moneylines before it can make real sportsbook-benchmark claims.

## Required Columns

Real odds CSV files placed in `data/raw/odds/` should include:

| Column | Description |
| --- | --- |
| `game_date` | Game date in `YYYY-MM-DD` format. |
| `home_team` | Home team name, ideally matching MLB Stats API names. |
| `away_team` | Away team name, ideally matching MLB Stats API names. |
| `opening_home_moneyline` | Home team opening American moneyline. |
| `opening_away_moneyline` | Away team opening American moneyline. |
| `closing_home_moneyline` | Home team closing American moneyline. |
| `closing_away_moneyline` | Away team closing American moneyline. |
| `sportsbook` | Sportsbook or market source. |
| `timestamp` | Timestamp for the quoted odds, if available. |
| `source` | Data provider or file source. |

## Accepted Alias Columns

`src/odds.py` also accepts common aliases and standardizes them internally:

- `date` -> `game_date`
- `home` -> `home_team`
- `away` -> `away_team`
- `home_ml`, `home_moneyline` -> generic home moneyline
- `away_ml`, `away_moneyline` -> generic away moneyline
- `open_home_ml`, `opening_home_ml`, `opening_home_moneyline` -> opening home moneyline
- `open_away_ml`, `opening_away_ml`, `opening_away_moneyline` -> opening away moneyline
- `close_home_ml`, `closing_home_ml`, `closing_home_moneyline` -> closing home moneyline
- `close_away_ml`, `closing_away_ml`, `closing_away_moneyline` -> closing away moneyline

## Opening vs Closing Odds

Opening odds should be used for simulated bet decisions because they represent the price available before the market fully reacts.

Closing odds should be used only for evaluation, especially closing line value. Closing odds must not be used as model input for an opening-line prediction task because that would leak future market information.

## Synthetic Data Warning

Synthetic odds must not be mixed with real odds. Any file, source, sportsbook, or metadata containing `synthetic`, `fake`, `template`, or `test` is treated as synthetic/test data and blocked from real market evaluation.

Use synthetic rows only to test whether the ingestion, merge, and backtest plumbing works.

