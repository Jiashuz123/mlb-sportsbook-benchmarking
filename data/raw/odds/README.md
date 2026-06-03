# Odds Data Format

Place real historical odds CSV files in this folder.

## Required Columns

- `game_date`
- `home_team`
- `away_team`
- `home_moneyline`
- `away_moneyline`

## Preferred Columns

- `opening_home_moneyline`
- `opening_away_moneyline`
- `closing_home_moneyline`
- `closing_away_moneyline`
- `sportsbook`
- `timestamp`
- `source`

## Notes

- Synthetic odds are only for testing the merge and backtest pipeline.
- Real odds should not be mixed with synthetic odds in the same file.
- Opening odds should be used for pre-game betting simulations.
- Closing odds should be used for closing line value evaluation.
- Files with `source`, `sportsbook`, or filename values containing `synthetic`, `fake`, or `template` are treated as test data.
