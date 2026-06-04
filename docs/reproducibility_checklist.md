# Reproducibility Checklist

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

## Required Python Packages

The project uses:

- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `requests`
- `joblib`

## Raw Data Placement

Raw data is not committed because of size and data-source restrictions.

Place Kaggle odds data here:

```text
data/raw/odds/oddsData.csv.zip
```

Place Retrosheet-style files here:

```text
data/raw/retrosheet/pitching.csv
data/raw/retrosheet/teamstats.csv
data/raw/retrosheet/gameinfo.csv
```

## Main Pipeline Commands

For the original 2019-2024 modeling path:

```bash
python src/collect_data.py --start-season 2019 --end-season 2024
python src/elo.py
python src/evaluate.py
python src/build_features.py
python src/train_model.py
python src/calibrate.py
```

For the Kaggle sportsbook benchmark path:

```bash
python src/standardize_kaggle_odds.py
python src/collect_data.py --start-season 2012 --end-season 2021
python src/elo.py
python src/evaluate.py
python src/build_features.py
python src/train_model_market_split.py
python src/calibrate_market_split.py
python src/evaluate_kaggle_market.py
python src/walk_forward_market_eval.py
python src/backtest_stability.py
```

For Retrosheet-enhanced features:

```bash
python src/build_retrosheet_logs.py
python src/build_real_pitcher_features.py
python src/build_real_bullpen_features.py
python src/build_features_market_enhanced.py
python src/train_enhanced_market_model.py
```

## Expected Output Files

- `data/processed/games_2012_2021_kaggle_benchmark.csv`
- `data/processed/kaggle_market_odds_standardized.csv`
- `data/processed/features_2012_2021_kaggle_benchmark.csv`
- `data/processed/pitcher_game_logs.csv`
- `data/processed/bullpen_game_logs.csv`
- `data/processed/features_market_enhanced.csv`
- `outputs/kaggle_market_evaluation_summary.txt`
- `outputs/walk_forward_summary.txt`
- `outputs/backtest_stability_summary.txt`
- `outputs/enhanced_market_model_summary.txt`

## Known Limitations

- Kaggle odds use a single moneyline column, so opening and closing lines are not separately verified.
- Closing line value is not evaluated from Kaggle odds.
- Raw data must be downloaded manually.
- 2020 is excluded from final benchmark claims because it was the shortened COVID season.
- The current results do not support a robust sportsbook-beating claim.

## Raw Data Git Hygiene

The following raw files should remain ignored:

- `data/raw/odds/*.zip`
- `data/raw/retrosheet/*.csv`
- `data/raw/retrosheet/*.zip`

