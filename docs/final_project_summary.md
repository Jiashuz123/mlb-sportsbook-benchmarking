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

Early 2019-2024 model results:

- Dataset size: `13,045` MLB games
- Elo overall log loss: `0.6848`
- Logistic model 2024 test log loss: `0.6843`
- Platt calibrated 2024 test log loss: `0.6835`

The strongest real sportsbook benchmark uses the Kaggle MLB Vegas odds file, which covers 2012-2021. The benchmark split is:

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

Conclusion: the current model does not support a robust sportsbook-beating claim. The value of the project is the reproducible benchmark pipeline, the real market comparison, and the honest failure analysis showing how difficult it is to improve on sportsbook probabilities.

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
