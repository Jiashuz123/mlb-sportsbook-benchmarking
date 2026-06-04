# Selective Betting Strategy

## Why All-Game Log Loss Is Not The Only Goal

An all-game probability model asks whether predictions are better on average across every game. A betting strategy asks a narrower question: can the model identify a smaller subset of games where the offered price appears meaningfully wrong?

A model can fail to beat sportsbook probability across all games and still be useful if it can reliably find a limited number of high-confidence positive-EV spots. The hard part is proving that the subset is real rather than cherry-picked noise.

## Validation-Only Rule Selection

Thresholds and filters must be selected on validation years only. Test years are used only once, after the rule has already been chosen. Choosing thresholds from the test year is invalid because it turns the test set into another training set.

This project uses walk-forward folds:

- Fold 1: train 2012-2016, validation 2017, test 2018
- Fold 2: train 2012-2017, validation 2018, test 2019
- Fold 3: train 2012-2018, validation 2019, test 2021

The shortened 2020 season is excluded from final claims.

## No-Vig Probability vs Betting Breakeven Probability

No-vig sportsbook probability is useful for model benchmarking because it estimates the market's fair probability after removing bookmaker margin.

Betting profitability is different. A bettor is paid according to the actual offered moneyline, which includes vig. Therefore, strategy backtests must use the actual moneyline payout and its breakeven probability, not only the no-vig probability.

## Betting Formulas

American odds to decimal odds:

- Positive odds: `decimal_odds = 1 + odds / 100`
- Negative odds: `decimal_odds = 1 + 100 / abs(odds)`

Breakeven probability:

```text
breakeven_prob = 1 / decimal_odds
```

Expected value:

```text
EV = model_prob * (decimal_odds - 1) - (1 - model_prob)
```

## Model Confidence And Uncertainty

Large model-market disagreement is not automatically trustworthy. Prior diagnostics showed that very large edge buckets can hurt performance, so selective rules should test both minimum edge thresholds and maximum edge caps.

Confidence proxies include:

- Absolute edge over breakeven probability.
- Expected value.
- Model-versus-market disagreement.
- Agreement or disagreement between model variants.
- Market probability buckets.
- Favorite versus underdog.
- Home versus away side.

## What Counts As Credible Evidence

A credible selective edge would require:

- Positive ROI in multiple walk-forward test folds.
- Enough bets to avoid tiny-sample overfitting.
- Reasonable max drawdown.
- Positive expected value after vig.
- Stable results across years.
- No threshold or rule selected using test-year results.

If only one fold is positive, the correct conclusion is that no stable selective edge was found. If two folds are positive but bet counts are small, the result is exploratory rather than a strong profitability claim. If all three folds are positive with reasonable bet counts and drawdown, the result is promising but still needs more odds data and closing-line validation.

## Current Experiment Result

The current selective-edge experiment generated home and away betting candidates using actual Kaggle moneylines, breakeven probability, model edge, and expected value. Rules were selected on validation years only. In all three walk-forward folds, no rule satisfied the requirements for positive validation ROI, positive average EV, and minimum bet count, so the selected action was `no_bet`.

Interpretation: no stable selective edge was found, and no profitability or sportsbook-beating claim is supported.
