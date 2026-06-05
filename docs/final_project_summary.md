# Final Project Summary

## Problem & Insight

Sports prediction is not just picking winners. Sportsbooks and prediction markets are probability markets, so the harder question is whether a model can estimate win probabilities that add useful information beyond the market-implied probability already embedded in moneyline odds.

This project began as an MLB pre-game prediction model and evolved into a sportsbook-benchmarking pipeline. The key insight is that beating simple baselines such as `0.50`, home-field rate, or Elo is not enough. A useful market-facing model has to compete against sportsbook prices, which are already strong probability forecasts.

The main bottlenecks are:

- Avoiding data leakage in sports time series.
- Producing calibrated probabilities, not just classifications.
- Converting moneylines into no-vig market probabilities.
- Testing against the sportsbook benchmark rather than weak baselines.
- Handling missing or incomplete contextual data such as starting pitchers, bullpen fatigue, lineups, weather, and line movement.

## Execution & Technical Work

The project implements an end-to-end MLB modeling and sportsbook evaluation pipeline:

- MLB completed regular season game collection.
- Clean game-level `home_win` target construction.
- Elo baseline with home-field advantage.
- Leakage-safe rolling team features.
- Supervised model training with time-based splits.
- Platt-style probability calibration.
- Kaggle MLB Vegas odds ingestion as a real sportsbook benchmark fallback.
- American moneyline conversion into no-vig market probabilities.
- Sportsbook benchmark evaluation using log loss, Brier score, accuracy, and Brier Skill Score.
- Walk-forward evaluation across multiple seasons.
- Backtest stability diagnostics across years and thresholds.
- Market-residual modeling to test small adjustments around sportsbook probability.
- Retrosheet pitcher and bullpen log parsing.
- Real pitcher and bullpen feature integration into the enhanced market model.

The Retrosheet integration parses `pitching.csv` into:

- `data/processed/pitcher_game_logs.csv`
- `data/processed/bullpen_game_logs.csv`

The latest audit confirms real logs were used:

- `pitcher_game_logs.csv`: `190,317` rows
- `bullpen_game_logs.csv`: `45,452` rows
- Pitcher feature source: `real_logs`
- Bullpen feature source: `real_logs`
- Retrosheet benchmark merge match rate: `99.83%`
- Enhanced feature rows: `22,765`
- Leakage validation: passed

## Evaluation & Evidence

Early Elo and logistic models established the modeling pipeline, but the final evaluation focuses on whether the project adds value beyond sportsbook probabilities.

The standard sportsbook benchmark did not show a robust edge. The strongest positive result came from a simulated 1% low-vig market with line-shopping. Monte Carlo simulation looked strong if the observed edge generalizes, but the conservative half-edge scenario moved close to breakeven. No real profitability claim is supported without real exchange/Kalshi-style data, liquidity, fills, fees, and more out-of-sample tests.

The main real sportsbook benchmark uses the Kaggle MLB Vegas odds file, which covers 2012-2021. The benchmark split is:

- Train: 2012-2018
- Validation: 2019
- Test: 2021
- 2020 excluded from the final benchmark because it was the shortened COVID season

Key 2021 benchmark results:

- Sportsbook market log loss: `0.669462`
- Calibrated standalone model log loss: `0.675423`
- Blended sportsbook/model log loss: `0.669280`
- Standalone model Brier Skill Score vs sportsbook: `-0.012194`
- Blended model Brier Skill Score vs sportsbook: `0.000352`

Walk-forward stability results:

- Blend beat sportsbook: `0 / 3` folds
- Average blend Brier Skill Score vs sportsbook: `-0.000151`
- No threshold was positive across all checked years

Enhanced Retrosheet feature results:

- Real pitcher logs were used.
- Real bullpen logs were used.
- Enhanced market residual beat sportsbook on `1 / 3` folds.
- Enhanced sportsbook blend beat sportsbook on `0 / 3` folds.
- Enhanced standalone model beat sportsbook on `0 / 3` folds.

## Selective Mispricing Experiment

A final experiment tested whether the model could identify only a subset of high-confidence sportsbook mispricings. The backtest generated home and away betting candidates using actual Kaggle moneylines, breakeven probability, model edge, and expected value. Rules were selected on validation years only and then applied unchanged to test years. In all three folds, no rule satisfied the validation requirements for positive ROI, positive average EV, and minimum bet count, so the selected action was `no_bet`. This means no stable selective betting edge was found.

## Low-Vig Counterfactual

A low-vig simulation tested whether lower market friction would change the selective betting result. The refined version focuses on a simulated best-book or low-fee market with total overround `1.01`. Strict validation selection found no qualifying test bets and `0 / 3` positive-ROI test folds. A diagnostic mode with smaller validation samples had `2 / 3` positive test folds, but only `7` bets in each positive fold and `0` bets in the remaining fold. This is a possible signal, not robust enough for a final profitability claim, and it remains a counterfactual simulation rather than real exchange data.

## Ranked Top-K Low-Vig Experiment

The ranked top-K extension tests whether the model can produce a more meaningful number of bets by ranking simulated 1% low-vig candidates instead of relying only on hard EV thresholds. Candidate strategies choose top bets by EV, edge, conservative disagreement-adjusted score, or a calibration-adjusted fallback score. K values and filters are selected on validation years only and applied unchanged to test years. Results should be interpreted as exploratory unless they are stable across folds with meaningful bet counts, and they are still counterfactual because the prices are simulated rather than real exchange prices.

The ranked strategy produced 97 total test bets across three folds. Test ROI was positive in 2018 (`0.2341`) and 2019 (`0.1536`), but negative in 2021 (`-0.1152`). That is a more useful sample than the threshold diagnostic, but it is still only `2 / 3` positive folds and does not support a robust profitability claim.

Because that result is small-sample and one fold failed, a robustness check compares the selected ranked bets against random bets from the same test years and bootstraps the combined ROI. The combined ranked ROI was `0.1151`, but the bootstrap 95% ROI confidence interval was `[-0.0983, 0.3264]`, which includes zero. The ranked strategy was in the `87.6`th percentile versus random samples, and random betting matched or exceeded the ranked ROI in `12.4%` of simulations. This weakens the low-vig signal: it is interesting, but not statistically robust.

## Profitability-Constrained Strategy

A final low-vig experiment added stricter validation gates before any bet could be placed. The strict mode required positive validation ROI, positive average EV, positive average edge, controlled drawdown, and bootstrap evidence that ROI was likely positive. It produced 17 total test bets, combined ROI `0.1953`, and `2 / 3` positive test folds, but one fold had zero test bets and the bootstrap 95% ROI confidence interval was `[-0.3358, 0.7241]`. The ultra-strict mode mostly selected `no_bet` and placed no real test bets. The oracle hindsight diagnostic looked better in some years, but it is invalid because it chooses rules after seeing test results.

This result reinforces the final conclusion: disciplined validation-only rules can find small pockets of possible signal in the simulated 1% overround setting, but the evidence is not robust enough to claim profitability.

## Line-Shopping And Reliability Filters

A quick improvement experiment tested two realistic betting-market ideas: best-available-line sensitivity and validation-only reliability buckets. The line-shopping adjustment symmetrically lowered breakeven probability for every candidate by fixed amounts, so no test outcomes were used to decide who received better prices. Reliability buckets were built only from validation-year data.

The selected rules mostly favored a `0.0100` line improvement. The test result improved to 28 total bets, combined ROI `0.2459`, and `2 / 3` positive test folds. However, Fold 1 had zero matching test bets, the bootstrap 95% ROI confidence interval was `[-0.2054, 0.6866]`, and random betting matched or exceeded the strategy ROI in `13.6%` of simulations. This is a stronger exploratory result than the previous 17-bet constrained strategy, but it still depends on simulated better prices and is not robust enough for a profitability claim.

## Monte Carlo Low-Vig Strategy Simulation

A Monte Carlo simulation estimated what might happen if the selected line-shopping/reliability strategy were run for larger bet counts. The empirical bootstrap, which samples from the 28 observed test bets, estimated probability of profit at `0.983` after 100 bets and `0.999` after 200 bets. However, this assumes the observed edge generalizes. In the conservative half-edge parametric scenario, probability of profit fell to `0.531` after 100 bets and `0.550` after 200 bets. The simulation strengthens the result only as a conditional exploratory finding; it does not prove the edge is real.

Conclusion: the standard sportsbook benchmark did not show a robust edge. The strongest positive result came from a simulated 1% low-vig market with line-shopping, where the model found a small exploratory profitable subset. Monte Carlo simulation suggests the strategy could be profitable if the observed edge generalizes, but the half-edge scenario shows that the result is fragile. Therefore, this is an exploratory signal, not proof of real profitability.

## Communication & Presentation

The final demo should show:

- The README and project goal.
- The repository structure.
- The processed game, feature, odds, and prediction files.
- The source scripts that form the pipeline.
- The Kaggle sportsbook evaluation summary.
- The walk-forward stability summary.
- The backtest stability summary.
- The final conclusion that the project does not overclaim a sportsbook edge.

The main presentation message is: I built a system that can honestly test whether an MLB model adds value beyond sportsbook prices. The current evidence says the standalone model does not stably beat the sportsbook, and even small blended improvements are too thin to claim a robust edge.

## Process, Integrity & Disclosure

AI coding assistance was used for scaffolding, debugging, script generation, documentation, validation checks, and iteration. Human decisions controlled the project framing, evaluation design, interpretation, and final claims.

Synthetic odds were clearly labeled and excluded from real performance claims. Elo proxy odds were used only for early pipeline testing. Kaggle odds were used as the real sportsbook benchmark fallback after the preferred source with opening and closing lines was not available. Retrosheet raw files are not committed because of size and data-source management concerns.

No unsupported market-beating claim is made. The project's strongest finding is not that it beats sportsbooks; it is that it creates a reproducible and transparent framework for testing that question.
