# MLB Prediction Market Modeling Project

## Project Overview

This project builds a pre-game MLB win-probability model and connects it to a prediction-market style backtesting framework.

The target is `home_win`, meaning whether the home team wins the game. The model output is a calibrated probability for the home team winning before the game starts. The market layer compares that model probability against a market-implied probability and uses the difference as a simulated trading edge.

The current real-market limitation is important: real historical odds are not included yet. The repository includes an odds integration framework and a synthetic odds merge test, but it does not claim real market performance.

## Motivation: Why I Built This

Prediction markets and sports betting markets rely on probability estimates. A raw win/loss prediction is not enough, because a model that says "home team wins" still needs to say how likely that outcome is. Calibrated probabilities matter because market decisions depend on whether a model thinks an event is 52%, 58%, or 65% likely.

The main bottlenecks I wanted to work through were:

- Building leakage-safe sports datasets.
- Converting model predictions into market-style decisions.
- Evaluating probabilities instead of only accuracy.
- Integrating real market odds reliably.

This project was inspired by previous NBA modeling experience. I wanted to adapt that workflow to MLB, where the season is long, teams play nearly every day, and pre-game context such as rest, rolling form, and pitching would eventually matter.

## How It Works

### 1. Research / Model Training

The dataset contains completed MLB regular season games from 2019-2024. The target variable is `home_win`.

The first baseline is an Elo model. It initializes teams at 1500 Elo, applies home-field advantage, predicts the home team win probability before each game, and updates ratings only after the game result is known.

The supervised feature set is leakage-safe. It includes:

- Elo features.
- Rolling win percentage.
- Rolling run differential.
- Average runs scored and allowed.
- Rest days.
- Games played so far.
- Calendar features.

The supervised models include logistic regression and a lightweight gradient boosting fallback. The best model so far is logistic regression with Platt-style calibration. Evaluation uses accuracy, log loss, Brier score, calibration tables, and calibration curves.

### 2. Application / Product Architecture

The pipeline is:

```text
data collection -> cleaning -> Elo baseline -> feature engineering -> supervised model -> calibration -> odds integration -> backtest
```

Main commands:

```bash
python src/collect_data.py --start-season 2019 --end-season 2024
python src/elo.py
python src/evaluate.py
python src/build_features.py
python src/train_model.py
python src/calibrate.py
python src/odds.py
python src/backtest.py
python src/backtest.py --use-real-market --no-proxy
```

### 3. Automation / Agent Systems

AI coding assistance was used to accelerate development. It helped with:

- Generating the project skeleton.
- Implementing modular scripts.
- Adding validation checks.
- Creating documentation.
- Debugging pipeline issues.

The agent did not independently decide the project direction or interpret results by itself. AI assisted with coding and iteration while the project decisions, evaluation design, interpretation, and validation were directed by the developer.

## Results So Far

Dataset:

- 13,045 completed MLB regular season games from 2019-2024.
- Home win rate: 0.5302.

Elo baseline:

- Overall accuracy: 0.5683.
- Overall log loss: 0.6848.
- Overall Brier score: 0.2455.
- 2024 test log loss: 0.6912.

Supervised model:

- Logistic regression validation log loss: 0.6825.
- Logistic regression 2024 test log loss: 0.6843.

Calibration:

- Platt calibrated 2024 test log loss: 0.6835.
- Platt calibrated 2024 test Brier score: 0.2453.

Backtest:

- A proxy-market backtest was built.
- Elo was used as a proxy market probability.
- A 30-row synthetic odds merge test confirms the real-market backtest plumbing works.
- Proxy and synthetic results are not real market performance.

## Potential Use Cases and Impact

This project can be useful as:

- A sports analytics education tool.
- A probability calibration learning project.
- A responsible market simulation framework.
- A way to compare model probabilities against market prices.
- A guide for understanding uncertainty instead of only predicting winners.

The likely users are analysts, students, fantasy or sports researchers, and prediction-market researchers.

The societal value is educational and practical: it improves probability literacy, demonstrates transparent model evaluation, and helps prevent blindly trusting uncalibrated models. It should be treated as a responsible decision-support and learning tool, not a guaranteed betting system.

## Limitations

- Real historical odds have not been merged yet.
- Synthetic odds are only for testing the merge and backtest pipeline.
- Proxy-market results can be inflated because Elo is not a real market and the supervised model uses Elo-derived features.
- The model currently does not include starting pitchers, injuries, weather, line movement, or park factors.
- There is no live deployment yet.
- There is no reinforcement learning layer yet.

## Future Work: What I Would Add

1. Real sportsbook or prediction-market odds.
2. Starting pitcher features.
3. Bullpen fatigue.
4. Park and weather features.
5. Market line movement.
6. A real deployment dashboard.
7. A contextual bandit or reinforcement learning layer for position sizing.
8. A live daily prediction pipeline.

## Repository Structure

```text
data/raw/                     Raw source data and manual odds CSVs
data/raw/odds/                Manual odds input folder
data/processed/               Processed modeling datasets
docs/                         Course deliverable documentation
notebooks/                    Exploratory notebooks
outputs/                      Predictions, metrics, plots, audits, and backtest outputs
src/collect_data.py           MLB game data collection
src/clean_data.py             Placeholder cleaning module
src/elo.py                    Elo baseline model
src/evaluate.py               Elo evaluation and plots
src/build_features.py         Leakage-safe feature engineering
src/train_model.py            Supervised model training
src/calibrate.py              Probability calibration
src/odds.py                   Manual odds ingestion and merge audit
src/backtest.py               Proxy and real-market backtesting
requirements.txt              Python dependencies
```

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows activation:

```bash
.venv\Scripts\activate
```

## Usage

Run the full pipeline in order:

```bash
python src/collect_data.py --start-season 2019 --end-season 2024
python src/elo.py
python src/evaluate.py
python src/build_features.py
python src/train_model.py
python src/calibrate.py
python src/odds.py
python src/backtest.py
```

To run the real-market path after adding real odds CSVs to `data/raw/odds/`:

```bash
python src/odds.py
python src/backtest.py --use-real-market --no-proxy
python src/backtest.py --use-real-market --allow-proxy
```

## Testing the Odds Merge

`data/raw/odds/test_realistic_odds_small.csv` is a synthetic 30-game odds file used only to verify that odds ingestion, no-vig probability conversion, prediction merging, and real-market backtest plumbing work end to end.

Rows with `source`, `sportsbook`, filename, or metadata values containing `synthetic`, `template`, `fake`, or `test` are flagged in the odds audit and backtest summary. Synthetic odds should never be interpreted as model performance or real trading performance.

Real odds should be placed in `data/raw/odds/`, then processed with:

```bash
python src/odds.py
python src/backtest.py --use-real-market --no-proxy
```

## Pivot Toward Sportsbook Benchmarking

The current model beats simple baselines, but that is not enough. The real benchmark is sportsbook-implied probability, because sportsbook prices represent the market that a model would need to improve on.

The next goal is to add real opening and closing moneylines, convert them into no-vig probabilities, and test whether the calibrated model can improve over market prices. The key questions are:

- Does the model have lower log loss than the sportsbook?
- Does the model have lower Brier score than the sportsbook?
- Does it produce positive Brier Skill Score versus the sportsbook?
- Does it show positive closing line value?
- Does it produce positive ROI after vig and realistic friction?

Proxy and synthetic results are not market-beating claims. Elo proxy backtests and synthetic odds tests only verify modeling and backtest infrastructure.

## Real Sportsbook Benchmark

The model is not market-ready until real historical sportsbook odds are merged. The true benchmark is not whether the model beats `0.50` or Elo; it is whether the calibrated model can add value beyond sportsbook-implied probabilities.

Opening odds should be used for simulated bet decisions because those are the prices the model is trying to evaluate before the game. Closing odds should be used only for evaluation, especially closing line value, and must not be used as model inputs for an opening-line prediction.

The next benchmark goals are:

- Lower log loss than sportsbook opening probabilities.
- Lower Brier score than sportsbook opening probabilities.
- Positive Brier Skill Score versus the sportsbook.
- Positive closing line value when closing odds are available.

Place real odds files in `data/raw/odds/` and run:

```bash
python src/odds.py
python src/market_evaluate.py
python src/evaluate_clv.py
```

See `docs/real_odds_collection_guide.md` for the expected schema and accepted column aliases.

## Kaggle MLB Vegas Odds Benchmark

Princeton odds data was preferred because it is documented as including opening and closing moneylines, which would support both bet simulation and closing line value analysis. The Princeton file server was not accessible during this project pass, so Kaggle `oddsData.csv` was used as a fallback real sportsbook odds benchmark.

The Kaggle file covers MLB odds from 2012-2021 and uses one row per team. The `line` column is treated as a single market moneyline. Because the file does not clearly separate opening and closing prices, it is not used for CLV evaluation.

The raw Kaggle zip is not committed to this repository because it is a third-party dataset. Download `oddsData.csv.zip` from Kaggle and place it manually at `data/raw/odds/oddsData.csv.zip` before running the Kaggle benchmark pipeline.

The benchmark split is:

- Train: 2012-2018
- Validation: 2019
- Test: 2021
- Excluded from final benchmark: 2020, because it was a shortened COVID season

Kaggle benchmark commands:

```bash
python src/collect_data.py --start-season 2012 --end-season 2021
python src/elo.py
python src/evaluate.py
python src/build_features.py
python src/standardize_kaggle_odds.py
python src/train_model_market_split.py
python src/calibrate_market_split.py
python src/evaluate_kaggle_market.py
python src/backtest_kaggle_market.py
```

Key caution: the calibrated model alone did not beat the Kaggle sportsbook benchmark on 2021 log loss. A validation-selected blend that is mostly sportsbook probability slightly improved 2021 log loss, but the backtest results are not stable enough to claim a robust sportsbook-beating edge.

See `docs/kaggle_benchmark_results.md` for the benchmark summary and caveats.

## Sportsbook Benchmark Stability

The one-year 2021 Kaggle result is not enough to claim a sportsbook edge. The project now uses walk-forward testing to check whether any marginal improvement over sportsbook probabilities is stable across multiple historical folds.

The current focus is not raw winner prediction accuracy. It is whether the model can improve a market-implied probability that is already strong. That means the key measures are log loss, Brier score, Brier Skill Score versus sportsbook, calibration, and whether any strategy result survives across validation and test years.

No robust market-beating claim should be made unless multiple walk-forward folds support it. The stability scripts are:

Current walk-forward results do not support a robust sportsbook edge.

```bash
python src/walk_forward_market_eval.py
python src/market_edge_diagnostics.py
python src/backtest_stability.py
```

## Pitcher and Bullpen Feature Upgrade

The next planned improvement is to replace neutral pitcher and bullpen placeholders with real historical usage logs. The current sportsbook benchmark did not stably beat the market, so the project now focuses on whether baseball-specific context can improve marginally over sportsbook probability.

Expected data sources are described in `docs/retrosheet_pitcher_bullpen_data_guide.md`. The scripts below inspect available Retrosheet-style files, build leakage-safe starter and bullpen features, merge them into the market feature table, and run the enhanced walk-forward benchmark:

```bash
python src/inspect_retrosheet_data.py
python src/build_real_pitcher_features.py
python src/build_real_bullpen_features.py
python src/build_features_market_enhanced.py
python src/train_enhanced_market_model.py
```

At the moment, real pitcher and bullpen logs are not included, so the enhanced feature table uses neutral placeholders. No improved-performance or sportsbook-beating claim should be made unless real logs are added and the enhanced model beats sportsbook across multiple folds.

## Data Needed To Compete Against Sportsbooks

The current model is not enough to claim sportsbook-beating performance. Real odds are the primary missing benchmark. Until real opening and closing moneylines are merged, the project can evaluate modeling quality but cannot evaluate true market edge.

Pitcher and bullpen feature columns now exist structurally in `data/processed/features_enhanced.csv`, but they currently use neutral placeholder values unless real pitcher and bullpen logs are added. These placeholder columns should not be used to claim improved predictive performance.

The next technical goal is market-residual modeling after real odds are merged. That means using sportsbook implied probability as the baseline and testing whether baseball context features can explain residual edges beyond the market.

See `docs/data_sources_needed.md` for the prioritized data roadmap.

## AI Usage Disclosure

AI assistance was used for code scaffolding, debugging, documentation drafting, and generating validation checks. Human decisions guided the project scope, evaluation design, interpretation, and final conclusions.

Synthetic data was clearly labeled and was not used to make real market claims.

## Citations / Acknowledgements

- MLB Stats API schedule endpoint used by `src/collect_data.py`: https://statsapi.mlb.com/api/v1/schedule
- MLB Stats API schedule endpoint reference: https://pymlb-statsapi.readthedocs.io/en/latest/schemas/schedule.html
- Python: https://www.python.org/
- pandas: https://pandas.pydata.org/
- NumPy: https://numpy.org/
- Matplotlib: https://matplotlib.org/
- scikit-learn: https://scikit-learn.org/
- OpenAI Codex / ChatGPT as AI coding assistant: https://openai.com/
