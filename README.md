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

## TODO

- Collect historical MLB game data.
- Clean and validate raw datasets.
- Build an Elo baseline model.
- Evaluate pre-game win probability predictions.
- Compare model probabilities with market-implied probabilities.
