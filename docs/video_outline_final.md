# Final Video Outline

## Opening: What I Built

I built an end-to-end MLB sportsbook-benchmarking pipeline that predicts pre-game win probabilities, calibrates them, compares them against sportsbook moneylines, and tests whether the model adds value beyond market prices.

## Q1: Why Did I Build This?

- I had prior NBA modeling experience and wanted to adapt that kind of workflow to MLB.
- I am interested in prediction markets because they are built around probabilities, not just binary predictions.
- Early in the project, I realized that beating random guessing or Elo is not enough.
- The real bottleneck is whether a model can beat sportsbook-implied probability.
- The motivation became building a reproducible system for testing market edges honestly.

## Q2: How Exactly Does The Product Work?

### Research / Model Training

- The target is `home_win`, or whether the home team wins before the game starts.
- The project collects MLB regular season results and builds leakage-safe pre-game features.
- Features include Elo, rolling win percentage, rolling run differential, average runs scored and allowed, rest days, calendar features, and Retrosheet-derived pitcher and bullpen features.
- Models include logistic regression, gradient boosting, market blends, and market-residual experiments.
- Probabilities are evaluated with accuracy, log loss, Brier score, Brier Skill Score, and calibration checks.

### Application / Product Architecture

- `data/raw/` stores manually downloaded odds and Retrosheet files.
- `data/processed/` stores clean games, features, odds, and logs.
- `src/` stores the pipeline scripts.
- `outputs/` stores predictions, metrics, audits, summaries, and backtest results.
- The sportsbook layer ingests Kaggle moneylines, converts them to no-vig probabilities, merges them with predictions, and evaluates whether the model improves on market probability.
- Backtest diagnostics test whether probability edges translate into stable simulated returns.
- The strongest positive result came from a simulated 1% low-vig line-shopping strategy. Monte Carlo simulations looked strong if the observed edge generalizes, but a conservative half-edge simulation collapses close to breakeven, so I treat it as exploratory.

### Automation / Agent Systems

- Codex and AI assistance helped create scripts, documentation, validation checks, and debugging passes.
- Human supervision guided project scope, model interpretation, data-source choices, and final claims.
- AI helped accelerate implementation, but it did not independently decide that the model beat the market.

## Q3: Potential Use Cases And Impact

- Sports analytics education.
- Probability calibration practice.
- Responsible betting-market research.
- Demonstrating why market prices are difficult to beat.
- Transparent failure analysis.
- A reusable benchmark framework for students, analysts, and prediction-market researchers.

## Q4: What More Would I Add?

- Verified opening and closing sportsbook odds.
- Closing line value evaluation.
- Real-time starting pitcher data.
- Bullpen fatigue with richer workload signals.
- Lineup and platoon splits.
- Weather and park factors.
- Market line movement.
- A dashboard for daily predictions and audits.
- Contextual bandit or reinforcement learning for position sizing only after a real probability edge is demonstrated.
