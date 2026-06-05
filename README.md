# MLB Sportsbook Benchmarking Project

## Project Overview

This project is an MLB pre-game win-probability and sportsbook-benchmarking pipeline. The target is `home_win`, the model output is a calibrated home-team win probability, and the market layer compares that probability against sportsbook-implied probabilities.

The final version focuses on a harder question than simply predicting winners:

> Can a model add useful information beyond sportsbook moneyline prices?

The most honest answer from the current evidence is mixed. The standard sportsbook benchmark did not show a robust edge. The strongest positive result came from a simulated 1% low-vig market with line-shopping, but that is exploratory and not proof of real profitability.

## Motivation

Sportsbooks and prediction markets are probability markets. A model is not useful just because it predicts the likely winner; it needs to estimate probability better than the price being offered.

This project was motivated by prior NBA modeling work and evolved into a reproducible MLB market-benchmarking system with:

- Real sportsbook odds benchmarking from the Kaggle MLB Vegas odds dataset.
- Real Retrosheet pitcher and bullpen feature integration.
- Market-residual and enhanced-model experiments.
- Simulated no-vig and low-vig strategy tests.
- Line-shopping sensitivity and Monte Carlo risk simulation.

## Pipeline

```text
MLB games
-> leakage-safe features
-> Retrosheet pitcher/bullpen features
-> supervised + market-residual models
-> Kaggle sportsbook odds merge
-> sportsbook benchmark
-> low-vig / line-shopping simulations
-> Monte Carlo risk analysis
```

Main folders:

```text
data/raw/          Manual raw data inputs, not committed when large/licensed
data/processed/    Clean games, odds, features, and benchmark datasets
docs/              Final reports, guides, video materials, and result summaries
outputs/           Predictions, metrics, audits, and simulation outputs
src/               Reproducible pipeline scripts
```

## Results

### A. Low-Vig Market Simulation

Standard sportsbook vig makes profitable betting difficult, so I added a counterfactual experiment to test whether lower market friction would change the result. The experiment starts from Kaggle no-vig market probabilities and re-prices each game into simulated markets with total overrounds from `1.00` to `1.05`. The main focus is the `1.01` market, which represents a simulated 1% total house edge.

This is not real Kalshi, exchange, or sportsbook data. It does not include actual exchange prices, liquidity, fills, fees, or closing-line behavior. Instead, it asks a narrower question:

> If the market had much lower friction, could the model identify a profitable subset of bets?

#### Threshold-Based Low-Vig Strategy

The initial low-vig strategy created home and away candidate bets, computed breakeven probability from simulated decimal odds, estimated expected value from the model probability, and selected rules using validation years only.

At 1% overround, strict validation selection found no robust qualifying strategy. A looser diagnostic mode found positive results in 2 of 3 test folds, but with only 7 bets in each positive fold and 0 bets in the remaining fold. This suggested possible signal, but the sample was too small to support a profitability claim.

#### Ranked Top-K Strategy

To produce a more meaningful sample, I tested a ranked top-K strategy. Instead of relying only on hard EV thresholds, this strategy ranked candidate bets by EV, edge, conservative disagreement-adjusted score, and calibration-adjusted score. K values and filters were selected on validation years only, then applied unchanged to future test years.

The ranked strategy produced `97` total test bets across three folds:

- 2018: `37` bets, ROI `23.41%`
- 2019: `35` bets, ROI `15.36%`
- 2021: `25` bets, ROI `-11.52%`

Combined ROI was `11.51%` over `97` bets. However, the bootstrap 95% ROI confidence interval was `[-9.83%, 32.64%]`, which includes zero. The strategy landed in the `87.6`th percentile versus random same-year betting samples, but random betting still matched or exceeded the ranked ROI in `12.4%` of simulations. This made the ranked strategy interesting, but not statistically robust.

#### Profitability-Constrained Strategy

I then tested a stricter no-bet-first strategy that only placed bets when validation-year evidence passed profitability constraints. The strict version produced:

- `17` total test bets
- Combined ROI: `19.53%`
- Positive test folds: `2 / 3`
- Bootstrap 95% ROI interval: `[-33.58%, 72.41%]`

Ultra-strict mode mostly refused to bet. This result was historically positive, but still too small and uncertain for a real profitability claim.

#### Line-Shopping And Reliability Filter

The strongest exploratory result came from adding line-shopping sensitivity and validation-only reliability filters. The strategy simulated a best-available-line improvement and only allowed rules that passed validation-year reliability checks.

Results:

- Total test bets: `28`
- Combined ROI: `24.59%`
- Positive ROI folds: `2 / 3`
- Bootstrap ROI CI: `[-20.54%, 68.66%]`
- Probability ROI > 0: `84.3%`
- Random baseline mean ROI: `1.96%`
- Probability random matched/exceeded strategy ROI: `13.6%`

This was the best-looking strategy, but it still depends heavily on simulated better prices. The line-shopping improvement is a sensitivity assumption, not observed multi-book pricing.

#### Monte Carlo Simulation

Finally, I ran a Monte Carlo simulation using the 28 selected line-shopping/reliability bets as the empirical sample.

Empirical bootstrap results:

- P(profit > 0) after 100 bets: `98.25%`
- P(profit > 0) after 200 bets: `99.86%`
- Median ROI after 100 bets: `24.48%`
- Median ROI after 200 bets: `24.64%`
- 5th percentile ROI after 100 bets: `5.27%`
- 5th percentile ROI after 200 bets: `11.10%`

However, this assumes the observed 28-bet edge generalizes. Under a conservative half-edge scenario, the probability of profit fell to:

- 100 bets: `53.10%`
- 200 bets: `54.97%`

This means the low-vig result is promising only if the observed edge is real and repeatable. Under conservative shrinkage, the strategy moves close to breakeven.

#### Low-Vig Interpretation

The standard sportsbook benchmark did not show a robust edge. The strongest positive result came from a simulated 1% low-vig market with line-shopping, where the model found a small exploratory profitable subset. Monte Carlo simulation suggests the strategy could be profitable if the observed edge generalizes, but the half-edge scenario shows that the result is fragile.

The takeaway is not that the model is proven profitable. The takeaway is that lower market friction and better prices may matter more than marginal model improvements. Real exchange or Kalshi-style data, multi-book prices, liquidity, fills, and more out-of-sample tests would be needed before making any real profitability claim.

### B. Final Enhanced Model Benchmark

The final market benchmark uses real Kaggle MLB Vegas odds as the sportsbook reference. The odds file covers 2012-2021 and contains a single moneyline column, so it is treated as one market price rather than verified opening or closing odds.

Real Retrosheet pitcher and bullpen logs were integrated:

- `pitcher_game_logs.csv`: `190,317` rows
- `bullpen_game_logs.csv`: `45,452` rows
- Retrosheet team-game merge match rate: `99.83%`
- Pitcher feature source: `real_logs`
- Bullpen feature source: `real_logs`
- Enhanced feature rows: `22,765`
- Leakage validation: passed

The enhanced model did not robustly beat sportsbook probabilities across standard market folds:

- Enhanced market residual beat sportsbook on `1 / 3` folds.
- Enhanced sportsbook blend beat sportsbook on `0 / 3` folds.
- Enhanced standalone model beat sportsbook on `0 / 3` folds.

This motivated the counterfactual low-vig and line-shopping experiments.

### C. Final Interpretation

The standard sportsbook benchmark did not show a robust edge. The strongest positive result came from a simulated 1% low-vig market with line-shopping, where the model found a small exploratory profitable subset. Monte Carlo simulation suggests the strategy could be profitable if the observed edge generalizes, but conservative shrinkage moves the result close to breakeven. Therefore, this is an exploratory signal, not proof of real profitability.

## Development History

Earlier versions built a clean MLB game dataset, Elo baseline, supervised logistic model, Platt calibration, and simple backtests. Those pieces were useful scaffolding, but the final project direction is sportsbook benchmarking rather than beating simple baselines.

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

Core sportsbook benchmark:

```bash
python src/standardize_kaggle_odds.py
python src/collect_data.py --start-season 2012 --end-season 2021
python src/build_retrosheet_logs.py
python src/build_real_pitcher_features.py
python src/build_real_bullpen_features.py
python src/build_features_market_enhanced.py
python src/train_enhanced_market_model.py
```

Low-vig and Monte Carlo analysis:

```bash
python src/low_vig_market_backtest.py
python src/low_vig_ranked_strategy.py
python src/low_vig_ranked_robustness.py
python src/profitability_constrained_strategy.py
python src/low_vig_line_shopping_reliability.py
python src/low_vig_monte_carlo_simulation.py
```

Optional advanced feature scaffolding:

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

Do not run heavy data collection or Retrosheet parsing during a short demo. Show the scripts and output summaries instead.

## Data Sources And Reproducibility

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

## Limitations

- Kaggle odds provide one moneyline column, not verified opening and closing prices.
- Closing line value is not evaluated from Kaggle odds.
- The standard sportsbook benchmark did not show a robust edge.
- The 0% and 1% low-vig results are simulated/counterfactual.
- The line-shopping result assumes better prices are available symmetrically.
- The Monte Carlo result depends on whether the observed 28-bet edge generalizes.
- Real exchange/Kalshi prices, fees, liquidity, and fill assumptions are not included.
- Raw Kaggle and Retrosheet files are not committed because of size and data-source restrictions.

## Future Work

1. Add verified opening and closing sportsbook odds.
2. Add real exchange or prediction-market prices.
3. Evaluate closing line value.
4. Add confirmed lineups, injuries, weather, park factors, and line movement.
5. Test whether the line-shopping edge survives more seasons and real prices.
6. Consider position sizing only after a stable probability edge exists.

## Course Submission Docs

- [Final Project Summary](docs/final_project_summary.md)
- [Final Results Table](docs/final_results_table.md)
- [Final Video Outline](docs/video_outline_final.md)
- [Final Video Script](docs/video_script_final.md)
- [Demo Plan](docs/demo_plan.md)
- [Rubric Alignment](docs/rubric_alignment.md)
- [Reproducibility Checklist](docs/reproducibility_checklist.md)
- [Kaggle Benchmark Results](docs/kaggle_benchmark_results.md)
- [Low-Vig Market Simulation](docs/low_vig_market_simulation.md)
- [Low-Vig Monte Carlo Simulation](docs/low_vig_monte_carlo_simulation.md)
- [AI Usage Disclosure](docs/ai_usage_disclosure.md)

## AI Usage Disclosure

AI assistance was used for code scaffolding, debugging, documentation drafting, validation checks, and iterative development. Human decisions guided the project scope, data-source choices, evaluation design, interpretation, and final conclusions.

Synthetic data was clearly labeled and was not used to make real market claims.

## Citations / Acknowledgements

- MLB Stats API schedule endpoint used by `src/collect_data.py`: https://statsapi.mlb.com/api/v1/schedule
- Kaggle MLB Vegas odds dataset, manually placed by the user as `data/raw/odds/oddsData.csv.zip`
- Retrosheet-style raw pitching files, manually placed by the user in `data/raw/retrosheet/`
- Python: https://www.python.org/
- pandas: https://pandas.pydata.org/
- NumPy: https://numpy.org/
- Matplotlib: https://matplotlib.org/
- scikit-learn: https://scikit-learn.org/
- OpenAI Codex / ChatGPT as AI coding assistant: https://openai.com/
