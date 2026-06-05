# MLB Prediction Market Modeling Project

## Project Overview

This project is an end-to-end MLB sportsbook-benchmarking pipeline. It began as a pre-game MLB win-probability model and evolved into a system for testing whether a model can add value beyond sportsbook-implied probabilities.

The prediction target is `home_win`, meaning whether the home team wins. The model output is a calibrated pre-game home win probability. The market layer converts sportsbook moneylines into no-vig implied probabilities, compares model probability against market probability, and evaluates whether any model edge is stable.

The most important current conclusion is conservative: the project beats simple baselines, but the current models do **not** support a robust sportsbook-beating claim.

## Motivation: Why I Built This

Sports prediction is not just picking winners. Sportsbooks and prediction markets are probability markets, so a model has to answer a harder question: does it estimate probability better than the market price?

This project was inspired by prior NBA modeling experience and an interest in prediction markets. Early versions focused on Elo and supervised pre-game prediction. The project then pivoted toward sportsbook benchmarking because beating `0.50`, home-field rate, or Elo is not enough for a market-facing model.

The main bottlenecks are:

- Building leakage-safe sports datasets.
- Producing calibrated probabilities instead of only binary predictions.
- Converting model predictions into market-style decisions.
- Evaluating against sportsbook-implied probability.
- Integrating high-quality real odds and contextual baseball data.

## How It Works

### Research / Model Training

The modeling pipeline includes:

- Completed MLB regular season games.
- A clean `home_win` target.
- Elo baseline with home-field advantage.
- Leakage-safe rolling team features.
- Logistic regression and gradient boosting experiments.
- Platt-style probability calibration.
- Market-residual and sportsbook/model blend experiments.
- Retrosheet-derived pitcher and bullpen feature integration.

Model evaluation uses:

- Accuracy.
- Log loss.
- Brier score.
- Brier Skill Score versus sportsbook probability.
- Calibration tables and curves.
- Walk-forward validation.
- Backtest stability diagnostics.

### Application / Product Architecture

The pipeline is:

```text
MLB results -> clean games -> Elo -> leakage-safe features -> supervised model
-> calibration -> odds ingestion -> no-vig market probability -> sportsbook benchmark
-> walk-forward stability -> backtest diagnostics -> enhanced pitcher/bullpen features
```

Main folders:

```text
data/raw/          Manual raw data inputs, not committed when large/licensed
data/processed/    Clean games, odds, features, logs, and benchmark datasets
docs/              Course-ready summaries, video outline, demo plan, and guides
notebooks/         Exploratory notebooks
outputs/           Metrics, predictions, plots, audits, and summaries
src/               Reproducible pipeline scripts
```

### Automation / Agent Systems

AI coding assistance was used for scaffolding, debugging, validation checks, documentation drafting, and iteration. Human decisions controlled the project framing, evaluation design, interpretation, and final claims.

The agent did not independently decide that the model beat the market. Synthetic odds, proxy odds, real odds, and placeholder features are clearly separated.

## Results

### Original 2019-2024 Modeling Results

- Dataset size: `13,045` completed MLB regular season games.
- Home win rate: `0.5302`.
- Elo overall accuracy: `0.5683`.
- Elo overall log loss: `0.6848`.
- Elo overall Brier score: `0.2455`.
- Logistic model 2024 test log loss: `0.6843`.
- Platt calibrated 2024 test log loss: `0.6835`.
- Platt calibrated 2024 test Brier score: `0.2453`.

These results beat simple baselines, but simple baselines are not the true market benchmark.

### Kaggle MLB Vegas Odds Benchmark

Kaggle MLB Vegas odds were used as the real sportsbook benchmark fallback after the preferred Princeton opening/closing odds source was unavailable. The Kaggle file covers 2012-2021 and contains a single moneyline column named `line`, so it is treated as one market moneyline. It is not treated as opening or closing odds.

Benchmark split:

- Train: 2012-2018
- Validation: 2019
- Test: 2021
- 2020 excluded from final benchmark because it was the shortened COVID season

Key results:

- Odds/prediction match rate: `97.31%`.
- 2021 sportsbook market log loss: `0.669462`.
- 2021 calibrated standalone model log loss: `0.675423`.
- 2021 blended model log loss: `0.669280`.
- Standalone model Brier Skill Score vs sportsbook: `-0.012194`.
- Blended model Brier Skill Score vs sportsbook: `0.000352`.

The standalone model did not beat sportsbook probability. The blended model slightly improved 2021 log loss, but the edge was extremely thin.

See [docs/kaggle_benchmark_results.md](docs/kaggle_benchmark_results.md).

### Sportsbook Benchmark Stability

Walk-forward evaluation showed:

- Blend beat sportsbook: `0 / 3` folds.
- Average blend Brier Skill Score vs sportsbook: `-0.000151`.
- No betting threshold was positive across all checked years.

The current results do not support a robust sportsbook edge.

### Retrosheet Pitcher And Bullpen Upgrade

Retrosheet raw pitching logs can now be parsed locally into real pitcher and bullpen logs:

- `data/processed/pitcher_game_logs.csv`
- `data/processed/bullpen_game_logs.csv`

Latest audits show:

- `pitcher_game_logs.csv`: `190,317` rows.
- `bullpen_game_logs.csv`: `45,452` rows.
- Pitcher feature source: `real_logs`.
- Bullpen feature source: `real_logs`.
- Retrosheet team-game match rate: `99.83%`.
- Enhanced feature rows: `22,765`.
- Leakage validation: passed.

The enhanced model still did not beat sportsbook consistently:

- Enhanced market residual beat sportsbook on `1 / 3` folds.
- Enhanced sportsbook blend beat sportsbook on `0 / 3` folds.
- Enhanced standalone model beat sportsbook on `0 / 3` folds.

No enhanced-performance or sportsbook-beating claim is supported yet.

### Selective Mispricing Detection

The model does not need to beat sportsbook probability on every game to be useful. A narrower research question is whether it can identify a smaller subset of games where the offered sportsbook moneyline appears mispriced enough to have positive expected value after vig.

The selective betting experiment uses real Kaggle moneylines as the offered price. It creates both home and away bet candidates, converts American odds to decimal odds, calculates breakeven probability, and estimates expected value from the model probability.

Final selective-edge result: all three walk-forward folds selected `no_bet` because no rule satisfied the validation requirements for positive ROI, positive average EV, and minimum bet count. This means the evidence does not support a stable selective sportsbook edge. That negative result is useful because it avoids test-year cherry-picking.

Important safeguards:

- Betting rules are selected on validation years only.
- Test years are used only once for evaluation.
- 2020 is excluded from final claims.
- Synthetic odds and Elo proxy odds are not used.
- Kaggle has one verified moneyline column, so CLV is not evaluated.
- No profitability claim is made unless multiple walk-forward folds are positive with enough bets and reasonable drawdown.

Commands:

```bash
python src/build_high_signal_retrosheet_features.py
python src/selective_edge_backtest.py
```

See [docs/selective_betting_strategy.md](docs/selective_betting_strategy.md) and [docs/advanced_data_roadmap.md](docs/advanced_data_roadmap.md).

### Advanced Data Integration Roadmap

The next model-improvement path is higher-signal pre-game data. The current repository has real Kaggle sportsbook odds and real Retrosheet pitcher/bullpen logs integrated. The following sources are scaffolded and will safely skip or create placeholder features until raw files are added:

- Multiple sportsbook prices and best available line.
- Verified opening and closing moneylines.
- Line movement.
- Confirmed/projected lineups.
- Platoon splits versus left- and right-handed pitchers.
- Statcast quality metrics such as xwOBA, hard-hit rate, barrel rate, and velocity trends.
- Weather and park factors.
- Injuries and news.

Raw files should be placed under the expected `data/raw/` subfolders described in [docs/advanced_feature_integration_plan.md](docs/advanced_feature_integration_plan.md). The v2 feature pipeline writes group-level source flags so model training can distinguish real feature groups from placeholders.

Commands:

```bash
python src/build_odds_features.py
python src/build_lineup_features.py
python src/build_platoon_features.py
python src/build_statcast_features.py
python src/build_weather_park_features.py
python src/build_injury_news_features.py
python src/build_master_feature_table_v2.py
python src/train_model_v2_selective.py
```

No model-improvement claim should be made unless real advanced data exists and walk-forward sportsbook benchmark results support it.

### Low-Vig Market Simulation

Standard sportsbook vig makes profitable betting difficult. This counterfactual experiment asks whether lower market friction would change the selective betting result. It starts from Kaggle no-vig market probabilities and re-prices each game into simulated markets with total overrounds from `1.00` to `1.05`, including a `1.02` market meant to approximate a lower-fee prediction-market setting.

The simulation creates home and away candidate bets, computes breakeven probability from the simulated decimal odds, estimates EV from the model probability, and selects rules using validation years only. This is not real Kalshi or exchange data because it does not include actual exchange prices, fees, liquidity, fills, or closing-line behavior.

Refined 1% result: strict validation selection found no qualifying test bets and `0 / 3` positive-ROI test folds. A diagnostic mode with smaller validation samples had `2 / 3` positive test folds, but only `7` bets in each positive fold and `0` bets in the remaining fold. This is a possible signal, not robust enough for a final profitability claim.

Ranked top-K extension: the project also tests whether ranking candidate bets creates a more meaningful sample than hard EV thresholds. The ranked strategy scores each candidate by EV, edge, conservative disagreement-adjusted score, and a calibration-adjusted fallback score. K values and filters are selected on validation years only, then applied unchanged to test years. These results remain counterfactual because the 1% low-vig prices are simulated from no-vig Kaggle market probabilities.

Ranked top-K result: the ranked strategy produced 97 total test bets across three folds. Two folds were positive (`0.2341` ROI in 2018 and `0.1536` ROI in 2019), while the 2021 fold was negative (`-0.1152` ROI). This is a more meaningful sample than the threshold strategy, but it remains exploratory and does not change the final conclusion.

Robustness result: across all ranked test bets, combined ROI was `0.1151` over 97 bets. However, the bootstrap 95% ROI confidence interval was `[-0.0983, 0.3264]`, which includes zero. The ranked strategy landed in the `87.6`th percentile versus random same-year betting samples, with a `12.4%` probability that random betting matched or exceeded the ranked ROI. This weakens the signal: the ranked strategy is interesting, but not statistically robust.

Profitability-constrained strategy: a stricter no-bet-first version only places bets when validation-year evidence passes profitability constraints. Strict mode produced 17 total test bets, combined ROI `0.1953`, and `2 / 3` positive test folds, but one fold had zero test bets and the bootstrap 95% ROI interval was `[-0.3358, 0.7241]`. Ultra-strict mode selected no real test bets. This remains exploratory and does not support a real profitability claim.

Line-shopping and reliability filter experiment: a sensitivity test applied symmetric best-available-line improvements and validation-only reliability buckets. The selected rules mostly favored a `0.0100` line improvement, produced 28 total test bets, combined ROI `0.2459`, and `2 / 3` positive test folds. The bootstrap 95% ROI interval was `[-0.2054, 0.6866]`, and random betting matched or exceeded the strategy ROI in `13.6%` of simulations. This looks better than the prior 17-bet strategy, but it is still only exploratory and depends on simulated better prices.

Monte Carlo simulation: using the 28 selected line-shopping/reliability bets as the empirical sample, the bootstrap simulation estimated probability of profit at `0.983` after 100 bets and `0.999` after 200 bets. Under a conservative half-edge scenario, those probabilities fell to `0.531` and `0.550`. This means the result only looks compelling if the observed edge generalizes; the conservative scenario shows how fragile it could be.

Command:

```bash
python src/low_vig_market_backtest.py
python src/low_vig_ranked_strategy.py
python src/low_vig_ranked_robustness.py
python src/profitability_constrained_strategy.py
python src/low_vig_line_shopping_reliability.py
python src/low_vig_monte_carlo_simulation.py
```

See [docs/low_vig_market_simulation.md](docs/low_vig_market_simulation.md).

## Final Conclusion

The final project claim is: this repository provides a reproducible MLB sportsbook-benchmarking pipeline that predicts and calibrates pre-game win probabilities, compares them against real sportsbook moneyline probabilities, and honestly tests whether the model adds value beyond the market. The current evidence does not support a robust sportsbook-beating claim.

## Potential Use Cases And Impact

This project is useful for:

- Sports analytics education.
- Probability calibration practice.
- Responsible betting-market research.
- Transparent model evaluation.
- Understanding why sportsbook markets are hard to beat.
- Building reusable benchmark pipelines for prediction-market research.

The societal value is educational: it improves probability literacy and shows why uncalibrated or weakly tested models should not be trusted for high-stakes decisions.

## Limitations

- Kaggle odds provide one moneyline column, not verified opening and closing prices.
- Closing line value is not evaluated from Kaggle odds.
- The standalone model does not beat sportsbook probabilities.
- The thin 2021 blended improvement is not stable across walk-forward folds.
- Backtest ROI is not stable across years or thresholds.
- The model still lacks confirmed lineups, injuries, weather, park factors, and line movement.
- Raw Kaggle and Retrosheet files are not committed because of size and data-source restrictions.
- There is no live deployment.
- There is no reinforcement learning layer, and one should not be added until a real probability edge is demonstrated.

## Future Work

1. Add verified opening and closing sportsbook odds.
2. Evaluate closing line value.
3. Add real-time starting pitcher confirmations.
4. Add bullpen workload and availability signals beyond Retrosheet summaries.
5. Add lineup, platoon, injury, weather, and park-factor features.
6. Add market line movement.
7. Build a dashboard for daily prediction and audit output.
8. Consider contextual bandit or RL position sizing only after a stable probability edge exists.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows activation:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Original 2019-2024 modeling path:

```bash
python src/collect_data.py --start-season 2019 --end-season 2024
python src/elo.py
python src/evaluate.py
python src/build_features.py
python src/train_model.py
python src/calibrate.py
```

Kaggle sportsbook benchmark path:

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

Retrosheet-enhanced feature path:

```bash
python src/build_retrosheet_logs.py
python src/build_real_pitcher_features.py
python src/build_real_bullpen_features.py
python src/build_features_market_enhanced.py
python src/train_enhanced_market_model.py
```

Do not run heavy data collection or Retrosheet processing during the final video demo. Show the scripts and output summaries instead.

## Data Sources And Reproducibility Notes

Raw data is not committed. Place files manually:

```text
data/raw/odds/oddsData.csv.zip
data/raw/retrosheet/pitching.csv
data/raw/retrosheet/teamstats.csv
data/raw/retrosheet/gameinfo.csv
```

The repository ignores raw odds zip files and Retrosheet CSV/zip files.

Synthetic odds in `data/raw/odds/test_realistic_odds_small.csv` are only for pipeline testing. Elo proxy odds were only used for early simulated-market backtests. Neither synthetic odds nor Elo proxy odds are real sportsbook performance.

See [docs/reproducibility_checklist.md](docs/reproducibility_checklist.md).

## Course Submission Docs

- [Final Project Summary](docs/final_project_summary.md)
- [Final Results Table](docs/final_results_table.md)
- [Final Video Outline](docs/video_outline_final.md)
- [Final Video Script](docs/video_script_final.md)
- [Demo Plan](docs/demo_plan.md)
- [Rubric Alignment](docs/rubric_alignment.md)
- [Reproducibility Checklist](docs/reproducibility_checklist.md)
- [Kaggle Benchmark Results](docs/kaggle_benchmark_results.md)
- [Sportsbook-Beating Plan](docs/sportsbook_beating_plan.md)
- [Selective Betting Strategy](docs/selective_betting_strategy.md)
- [Advanced Data Roadmap](docs/advanced_data_roadmap.md)
- [Advanced Feature Integration Plan](docs/advanced_feature_integration_plan.md)
- [Low-Vig Market Simulation](docs/low_vig_market_simulation.md)
- [AI Usage Disclosure](docs/ai_usage_disclosure.md)

## AI Usage Disclosure

AI assistance was used for code scaffolding, debugging, documentation drafting, validation checks, and iterative development. Human decisions guided the project scope, data-source choices, evaluation design, interpretation, and final conclusions.

Synthetic data was clearly labeled and was not used to make real market claims.

## Citations / Acknowledgements

- MLB Stats API schedule endpoint used by `src/collect_data.py`: https://statsapi.mlb.com/api/v1/schedule
- MLB Stats API Python schema reference: https://pymlb-statsapi.readthedocs.io/en/latest/schemas/schedule.html
- Kaggle MLB Vegas odds dataset, manually placed by the user as `data/raw/odds/oddsData.csv.zip`
- Retrosheet-style raw pitching files, manually placed by the user in `data/raw/retrosheet/`
- Python: https://www.python.org/
- pandas: https://pandas.pydata.org/
- NumPy: https://numpy.org/
- Matplotlib: https://matplotlib.org/
- scikit-learn: https://scikit-learn.org/
- OpenAI Codex / ChatGPT as AI coding assistant: https://openai.com/
