# Final Video Script

Hi, my project is an MLB sportsbook-benchmarking pipeline. The short version is that it predicts pre-game win probabilities, calibrates those probabilities, compares them against sportsbook moneylines, and then tests whether the model adds value beyond the market price.

I built this because I had done some previous NBA modeling and wanted to adapt that kind of sports prediction workflow to MLB. At first, the goal was pretty straightforward: collect MLB games, build features, train a model, and predict whether the home team wins. But as the project developed, I realized that just predicting winners is not the real problem. Sportsbooks and prediction markets are probability markets. If the sportsbook thinks a team is 56 percent likely to win, then my model saying "that team will win" is not useful by itself. The important question is whether my model has a better probability estimate than the market.

That became the core insight of the project. Beating random guessing, a home-field baseline, or even an Elo model is interesting, but it does not mean the model can beat sportsbooks. The real benchmark is sportsbook-implied probability.

The system works as a full pipeline. First, I collect completed MLB regular season games and build a clean target called `home_win`, which is one if the home team wins and zero otherwise. Then I build an Elo baseline, where each team starts at 1500, home-field advantage is included, and ratings update only after each game. After that, I build leakage-safe rolling features, like recent win percentage, recent run differential, average runs scored and allowed, rest days, and calendar features.

I trained supervised models, including logistic regression and gradient boosting, using time-based splits instead of random splits. Then I calibrated the model using a Platt-style calibration step, because probability quality matters more here than just classification accuracy. A model can have okay accuracy but still be badly calibrated, and that would make it dangerous in a market setting.

The project then evolved into a sportsbook benchmark. I added odds ingestion and used a Kaggle MLB Vegas odds dataset as the real sportsbook benchmark fallback. The file gives a single moneyline column, so I treat it as one market moneyline. I do not treat it as opening or closing odds because the dataset does not clearly prove that distinction. I convert American moneylines into implied probabilities and then remove the vig so the sportsbook probability can be compared fairly against the model.

The benchmark split is train from 2012 to 2018, validation in 2019, and test in 2021. I exclude 2020 from the final benchmark because it was the shortened COVID season.

The results are honest and a little humbling. On the 2021 test set, the sportsbook market log loss was 0.669462. The standalone calibrated model had a worse log loss of 0.675423. A small blended model, mostly sportsbook probability with a little model probability, had a log loss of 0.669280, which is slightly better for that one year. But the standalone model's Brier Skill Score versus sportsbook was negative, at -0.012194, and the blended model's Brier Skill Score was only 0.000352. That is extremely thin.

To test whether that small signal was real, I ran walk-forward evaluation across multiple folds. The blend beat sportsbook on zero out of three folds, and the average blend Brier Skill Score versus sportsbook was negative. I also ran backtest stability checks across 2017, 2018, 2019, and 2021. No threshold produced positive ROI across every checked year. So the final conclusion is not that I beat sportsbooks. The conclusion is that I built a system that can test that claim honestly, and the current evidence does not support a robust sportsbook edge.

The strongest positive result came from a simulated 1% low-vig line-shopping strategy. Monte Carlo simulations looked strong if the observed edge generalizes, but a conservative half-edge simulation collapses close to breakeven, so I treat it as exploratory and not as a real profitability claim.

Later, I added Retrosheet pitcher and bullpen integration. The pipeline now parses real Retrosheet pitching logs into pitcher game logs and bullpen game logs, then builds leakage-safe starter and bullpen fatigue features. The audits show that real pitcher and bullpen logs were used, with a 99.83 percent match rate against the benchmark games. But even with those enhanced features, the model did not beat sportsbooks consistently across folds. The enhanced market residual model beat sportsbook in one fold, but not all three, so I still do not claim market-beating performance.

For impact, I think this project is most useful as a sports analytics and probability literacy tool. It shows how to evaluate probabilities, how to avoid leakage, how to benchmark against a real market, and how easy it is to overclaim when you only look at one test year or one backtest threshold. In that sense, the failure analysis is part of the value.

AI assistance was used during the project for coding scaffolds, debugging, validation checks, and documentation. But the project framing, evaluation choices, interpretation, and final claims were human-directed. I also clearly separated synthetic odds, Elo proxy odds, and real Kaggle odds, so synthetic or proxy results are not presented as real market performance.

If I had more time, the next step would be better real market data, especially verified opening and closing lines. That would allow proper closing line value analysis. I would also add real-time starting pitcher confirmations, lineups, platoon splits, weather, park factors, and line movement. Only after demonstrating a stable probability edge would I consider adding a contextual bandit or reinforcement learning layer for position sizing.

So the strongest claim of the project is not "I built a model that beats sportsbooks." It is: I built a reproducible sportsbook-benchmarking pipeline for MLB, tested it against real moneyline probabilities, and showed honestly that the current model does not yet have a stable market edge.
