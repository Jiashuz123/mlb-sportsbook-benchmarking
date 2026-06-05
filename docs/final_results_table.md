# Final Results Table

This table separates real sportsbook benchmarking from simulated low-vig sensitivity tests. The low-vig results are exploratory and do not prove real exchange profitability.

| Experiment | Data / Setting | Key Result | Interpretation |
|---|---|---:|---|
| Kaggle sportsbook benchmark | Real Kaggle MLB Vegas odds, 2021 test | Sportsbook log loss `0.669462`; calibrated model log loss `0.675423`; blended log loss `0.669280` | Standalone model did not beat sportsbook; blend improvement was very thin. |
| Walk-forward sportsbook stability | Folds ending in 2018, 2019, 2021 | Blend beat sportsbook on `0 / 3` folds | No robust sportsbook-beating claim supported. |
| Enhanced Retrosheet features | Real pitcher and bullpen logs | Enhanced market residual beat sportsbook on `1 / 3` folds | Real baseball context was integrated, but improvement was not stable. |
| Selective mispricing strategy | Real Kaggle moneylines | All folds selected `no_bet` | No stable selective edge against sportsbook prices. |
| 1% line-shopping strategy | Simulated 1% overround with validation-selected line-shopping/reliability rules | `28` test bets; combined ROI `24.59%`; bootstrap ROI CI `[-20.54%, 68.66%]` | Strongest exploratory positive result, but simulated and not statistically robust. |
| Monte Carlo empirical bootstrap | Resampling the 28 selected simulated low-vig bets | P(profit > 0) after 100 bets `0.9825`; after 200 bets `0.9986`; median ROI about `24.5%` | Looks strong if the observed 28-bet edge generalizes. |
| Monte Carlo half-edge scenario | Conservative shrinkage toward breakeven | P(profit > 0) after 100 bets `0.5310`; after 200 bets `0.5497` | Edge collapses close to breakeven under shrinkage, so profitability is not proven. |

Final claim: the project built a reproducible MLB sportsbook-benchmarking pipeline and found an interesting simulated low-vig signal, but it does not support a real or durable sportsbook-beating profitability claim without real exchange prices and more out-of-sample evidence.
