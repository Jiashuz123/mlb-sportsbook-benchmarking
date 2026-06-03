# MLB Prediction Market Project

Clean project skeleton for predicting pre-game MLB win probabilities and later comparing them to market-implied probabilities.

## Project Structure

- `data/raw/`: Original source data.
- `data/processed/`: Cleaned and feature-ready datasets.
- `notebooks/`: Exploratory checks and baseline modeling notebooks.
- `src/`: Reusable project code.
- `outputs/`: Model outputs, charts, reports, and evaluation artifacts.

## Day 1 Results

Day 1 created a clean game-level MLB dataset, built a simple Elo baseline, and evaluated it against simple probability baselines.

- Dataset size: 13,045 completed regular season games from 2019-2024.
- Overall home win rate: 0.5302.
- Elo overall accuracy: 0.5683.
- Elo overall log loss: 0.6848.
- Elo overall Brier score: 0.2455.
- Elo test-period accuracy: 0.5565.
- Elo test-period log loss: 0.6908.
- Elo test-period Brier score: 0.2485.

Interpretation: the Elo baseline beats both the simple historical home-rate baseline and the 0.50 baseline overall and on the 2023-2024 test period. Calibration can be improved later.

## Day 1 Command Sequence

```bash
python src/collect_data.py --start-season 2019 --end-season 2024
python src/elo.py
python src/evaluate.py
```

## Current Status

Day 1 core modeling is complete. The project has a processed game dataset, Elo predictions, evaluation metrics, and basic calibration outputs.

## Day 3 Results

Day 3 added a simulated market backtesting layer using the Platt-calibrated logistic model probability as the model probability.

- Calibrated model recap on 2024 test: log loss 0.6835, Brier score 0.2453, accuracy 0.5574.
- Simulated market setup: Elo probability is used as the proxy market probability because real prediction-market prices are not available yet.
- This is not a real prediction-market backtest. It is a baseline strategy simulation designed so `market_home_prob` can be plugged in later.
- Best 2024 test result among thresholds with at least 50 trades: threshold 0.10, no fee, 309 trades, ROI 0.3473, total profit 107.31, final bankroll 207.31.
- Limitation: results may be inflated because the proxy market is Elo and the supervised model also uses Elo-derived features. Real market/odds data is required before drawing trading conclusions.

## Day 4 Results

Day 4 adds infrastructure for real market odds. The previous backtest used Elo as a proxy market probability, which is useful for testing the pipeline but is not a real prediction-market backtest.

- Place manual odds CSV files in `data/raw/odds/`.
- Each odds CSV should include `game_date`, `home_team`, `away_team`, `home_moneyline`, and `away_moneyline`.
- `src/odds.py` converts American moneyline odds into no-vig implied probabilities.
- The merge output `outputs/predictions_with_market.csv` keeps all prediction rows and adds `market_home_prob` where real odds are available.
- `src/backtest.py` can now run in proxy-only mode, real-odds-only mode, or mixed mode.

```bash
python src/odds.py
python src/backtest.py --use-real-market --no-proxy
python src/backtest.py --use-real-market --allow-proxy
```

Limitation: until real odds files are added, the project should not claim the model beats the real market.

## Testing the Odds Merge

`data/raw/odds/test_realistic_odds_small.csv` is a synthetic 30-game odds file used only to verify that odds ingestion, no-vig probability conversion, prediction merging, and real-market backtest plumbing work end to end.

Rows with `source` values containing `synthetic`, `template`, or `fake` are flagged in the backtest summary. Synthetic odds should never be interpreted as model performance or real trading performance.

## TODO

- Collect historical MLB game data.
- Clean and validate raw datasets.
- Build an Elo baseline model.
- Evaluate pre-game win probability predictions.
- Compare model probabilities with market-implied probabilities.
