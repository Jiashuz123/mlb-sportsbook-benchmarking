# Video Script

Hi, my project is an MLB prediction-market modeling pipeline. The goal is to predict pre-game win probabilities for the home team and then connect those probabilities to a market-style backtesting framework.

I built this because prediction markets and sports betting markets are really probability problems. It is not enough to say "I think this team will win." If I want to compare a model to a market price, I need to know whether the model thinks the team has a 51 percent chance, a 58 percent chance, or a 70 percent chance. That is why this project focuses on calibrated probabilities, not just classification accuracy.

This was also inspired by previous NBA modeling work I had done. I wanted to adapt that kind of sports modeling workflow to MLB, where there are many games, teams play almost every day, and leakage can be easy to introduce if you accidentally use information from after the game.

The first part of the project is the research and modeling pipeline. I collected completed MLB regular season games from 2019 through 2024. The target variable is `home_win`, which is whether the home team won. I built an Elo baseline first, then created leakage-safe features like rolling win percentage, rolling run differential, average runs scored and allowed, rest days, Elo features, and calendar features. The key rule is that every feature must be based only on information available before the game.

For supervised modeling, I trained logistic regression and a lightweight gradient boosting fallback. Logistic regression performed best, and then I calibrated it with a Platt-style calibration step. The calibrated logistic model reached a 2024 test log loss of about 0.6835 and a Brier score of about 0.2453. Those are modest improvements, but they show the full probability modeling workflow working end to end.

The second part is the product architecture. The pipeline runs from data collection, to Elo, to feature engineering, to supervised modeling, to calibration, to odds integration, and then to backtesting. The backtest compares the calibrated model probability against a market-implied probability. If the model is higher than the market by enough, it takes the home side. If it is lower by enough, it takes the away side.

One important limitation is that I do not have real historical odds merged yet. Earlier backtests used Elo as a proxy market probability, which is useful for checking the system but is not a real market. I also added a synthetic 30-game odds file only to test the merge and backtest plumbing. That synthetic data is clearly labeled and should not be interpreted as real performance.

The third part is automation and agent systems. I used AI coding assistance to move faster on scaffolding, modular scripts, validation checks, debugging, and documentation. But the project decisions, what to evaluate, what not to claim, and how to interpret the results were directed by me. The agent helped with coding and iteration; it did not independently train the project or decide the conclusions.

The potential use cases are mostly educational and analytical. This could help students or analysts learn probability calibration, market simulation, and transparent model evaluation. It can also help people understand why uncertainty matters more than just picking winners. I think that is socially useful because it pushes against blindly trusting model outputs or treating predictions as guaranteed outcomes.

If I had more time, the next step would be adding real historical sportsbook or prediction-market odds. After that, I would add starting pitcher features, bullpen fatigue, weather, park factors, and market line movement. Eventually, I would like to build a live dashboard and maybe test a contextual bandit or reinforcement learning layer for position sizing. But I would only do that after real odds data is merged, because right now the project is a modeling and infrastructure pipeline, not proof of real market edge.
