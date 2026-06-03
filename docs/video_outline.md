# Video Outline

## Q1: Why did I build what I did?

I built an MLB prediction-market modeling pipeline. The goal was to predict pre-game home team win probability and connect that probability to a market-style backtesting system.

The motivation came from prior NBA modeling experience. I wanted to adapt sports prediction modeling to MLB and make the output more market-usable. Instead of only predicting a winner, the project focuses on calibrated probabilities and whether those probabilities differ from a market-implied price.

Key bottlenecks:

- Data leakage.
- Probability calibration.
- Converting predictions into trade decisions.
- Lack of real historical odds.
- Reproducibility.

## Q2: How exactly does the product work?

### Research / Model Training

The model uses completed MLB regular season games from 2019-2024. The target is `home_win`.

The project starts with an Elo baseline and then builds leakage-safe pre-game features: rolling win percentage, rolling run differential, average runs scored and allowed, rest days, Elo features, and calendar features.

The supervised models are logistic regression and a lightweight gradient boosting fallback. The best current probability is the logistic regression output after Platt-style calibration.

Current metrics:

- Dataset size: 13,045 games.
- Home win rate: 0.5302.
- Elo overall log loss: 0.6848.
- Logistic regression 2024 test log loss: 0.6843.
- Platt calibrated 2024 test log loss: 0.6835.

### Application / Product Architecture

The pipeline is:

```text
data collection -> cleaning -> Elo baseline -> feature engineering -> supervised model -> calibration -> odds integration -> backtest
```

The odds layer accepts manual odds CSV files, converts American moneylines into no-vig implied probabilities, merges them into model predictions, and creates an audit report.

The backtest compares:

- Model probability: calibrated logistic probability.
- Market probability: real `market_home_prob` when available.
- Fallback proxy: Elo probability, only when explicitly allowed or in default proxy mode.

### Automation / Agent Systems

AI coding assistance helped generate the project skeleton, implement modular scripts, add validation checks, write documentation, and debug pipeline issues.

The AI did not decide the project direction or conclusions by itself. The developer controlled the scope, evaluation design, interpretation, and final validation.

## Q3: Potential use cases and impact

Potential use cases:

- Educational sports analytics tool.
- Probability literacy project.
- Market simulation framework.
- Transparent model evaluation example.
- Responsible decision support for comparing model probabilities against prices.

The impact is not about claiming guaranteed profit. It is about showing how to evaluate uncertainty, avoid leakage, test calibration, and treat markets as probability systems.

## Q4: What more would I add?

Future additions:

- Real historical odds data.
- Starting pitcher features.
- Weather and park factors.
- Bullpen fatigue.
- Market line movement.
- A live dashboard.
- A contextual bandit or reinforcement learning layer for position sizing.
- Deployment as a daily prediction pipeline.
