# Kaggle Sportsbook Benchmark Results

## Dataset

This benchmark uses the Kaggle MLB Vegas odds dataset from 2012-2021. The odds file uses one row per team and a single moneyline column named `line`.

The standardized odds matched the MLB game/prediction table at a 97.31% match rate.

## Benchmark Split

- Train: 2012-2018
- Validation: 2019
- Test: 2021
- Excluded from final benchmark: 2020, because it was the shortened COVID season

## 2021 Test Metrics

| Model | Log loss | Brier Skill Score vs sportsbook |
| --- | ---: | ---: |
| Sportsbook market | 0.669462 | 0.000000 |
| Calibrated standalone model | 0.675423 | -0.012194 |
| Blended model | 0.669280 | 0.000352 |

The standalone calibrated model did not beat the sportsbook benchmark. The blended model very slightly improved 2021 log loss, but the improvement is thin and exploratory.

## Backtest Result

Best 2021 no-fee threshold:

- Threshold: 0.07
- Trades: 748
- ROI: 0.0586

Important caveat: validation ROI was mostly negative, so the backtest is not stable enough to claim a robust edge.

## CLV Limitation

Closing line value was not evaluated because the Kaggle file has only one moneyline column. Without a verified opening and closing distinction, the `line` column should be treated as a single market moneyline, not as opening or closing odds.

## Conclusion

The standalone model did not beat the sportsbook. A sportsbook-heavy blended model very slightly improved log loss and Brier Skill Score versus the sportsbook on 2021, but the edge is small and should be treated as exploratory rather than robust sportsbook-beating performance.

## Pitcher/Bullpen Upgrade Status

The walk-forward stability pass showed that the current model does not stably beat sportsbook probabilities. The next improvement path is to add real starting pitcher and bullpen fatigue features.

As of the current run, real Retrosheet-style pitcher and bullpen logs are not available in the repository. The enhanced feature pipeline creates structurally valid placeholder features, but those placeholders cannot be used to claim improved predictive performance.

No sportsbook-beating claim should be made unless real pitcher/bullpen logs are added and the enhanced model beats sportsbook probabilities across multiple walk-forward folds.
