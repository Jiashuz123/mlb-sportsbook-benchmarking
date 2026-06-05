# Low-Vig Market Simulation

This experiment asks a counterfactual question: could the MLB model find profitable selective bets if market friction were lower than a normal sportsbook?

Normal sportsbook odds include vig, or house edge. No-vig market probabilities remove that margin and sum to `1.00` across the two sides of a game. A low-vig prediction-market style setting might have a smaller total overround, such as `1.01`, meaning the implied probabilities sum to `1.01`.

For each game, the simulation starts from Kaggle no-vig market probabilities:

```text
market_home_prob + market_away_prob = 1.00
```

Then it applies a target overround:

```text
low_vig_home_implied = market_home_prob * target_overround
low_vig_away_implied = market_away_prob * target_overround
```

For a 1% total overround:

```text
target_overround = 1.01
low_vig_home_implied + low_vig_away_implied = 1.01
```

Decimal odds are:

```text
home_decimal_odds = 1 / low_vig_home_implied
away_decimal_odds = 1 / low_vig_away_implied
```

Breakeven probability is:

```text
breakeven_prob = 1 / decimal_odds
```

Expected value is:

```text
EV = model_prob * (decimal_odds - 1) - (1 - model_prob)
```

The strategy still uses validation-only rule selection. Test years are only used after a rule is chosen. The shortened 2020 season is excluded from final claims.

This is not real Kalshi or exchange data. It is a sensitivity analysis that simulates lower market friction from the Kaggle no-vig market center. Real exchange fees, spreads, liquidity, fill probability, and timing would need separate data.

## 1% House Edge / Best Sportsbook Simulation

The primary version of this experiment uses `target_overround = 1.01`, representing a simulated best-book or low-fee market where the two implied probabilities sum to 101%.

This does not modify the real Kaggle odds. The original Kaggle moneylines remain unchanged. Instead, the no-vig market probability is repriced into a separate synthetic 1% overround price layer:

```text
low_vig_home_implied = market_home_prob * 1.01
low_vig_away_implied = market_away_prob * 1.01
```

The script saves this synthetic price table to:

```text
data/processed/low_vig_1pct_market_prices.csv
```

It then creates home and away betting candidates using:

- model probability
- breakeven probability
- decimal odds
- edge
- expected value

Rules are selected on validation years only, then applied unchanged to test years. A diagnostic mode also tests smaller validation samples, but diagnostic results are not final profitability claims.

Results should not be treated as real Kalshi, exchange, or best-sportsbook results unless matched to actual market prices, fee schedules, fill assumptions, and timing.

## Ranked Top-K 1% Low-Vig Experiment

The threshold-based 1% low-vig experiment produced too few test bets to support a meaningful claim. A ranked top-K experiment adds a different question: instead of requiring hard EV thresholds, can the model rank candidate bets well enough that the highest-confidence spots are useful?

For each home and away candidate, the ranked strategy creates several scores:

- EV score
- edge score
- conservative score, which penalizes very large model-market disagreement and extreme market probabilities
- calibration-adjusted score, which safely falls back to the conservative score if no compatible calibration table is available

The strategy tests top-K policies such as top bets per season and top bets per month. K values, side filters, market probability filters, and score type are selected using validation years only. Test years are untouched until the final selected rule is applied.

This experiment is exploratory unless results are stable across folds with meaningful bet counts. Because the 1% prices are simulated from no-vig Kaggle market probabilities, ranked top-K results are not real exchange profitability claims.

Ranked top-K result:

- Fold 1 selected top 5 away bets per month in the 0.35-0.65 market probability range and had 37 test bets with `0.2341` ROI.
- Fold 2 selected top 5 bets per month in the 0.40-0.60 market probability range and had 35 test bets with `0.1536` ROI.
- Fold 3 selected top 25 away bets by edge and had 25 test bets with `-0.1152` ROI.
- Overall, `2 / 3` folds had positive test ROI, with 97 total test bets.

This creates a more meaningful sample than the threshold diagnostic strategy, but it still does not support a stable low-vig profitability claim because one fold was negative and the entire setup is a simulated 1% overround market.

## Profitability-Constrained Strategy

A stricter no-bet-first strategy tests whether validation evidence is strong enough before placing any simulated 1% low-vig bets. Rules are searched on validation years only, and a rule must satisfy profitability constraints before it can be applied to the test year.

Strict mode requires:

- At least 25 validation bets
- Positive validation ROI
- Positive average validation EV
- Positive average validation edge
- Max drawdown no worse than 15 units
- Bootstrap probability ROI > 0 of at least 0.75
- Bootstrap lower 10th percentile ROI greater than `-0.05`

Ultra-strict mode raises the bar to at least 50 validation bets, bootstrap probability ROI > 0 of at least 0.85, and bootstrap lower 10th percentile ROI at least `0`.

Result:

- Strict mode selected validation-approved rules in all three folds, but Fold 1 produced zero matching test bets.
- Strict test bets: `17`
- Strict combined ROI: `0.1953`
- Strict positive test folds: `2 / 3`
- Strict bootstrap 95% ROI confidence interval: `[-0.3358, 0.7241]`
- Ultra-strict mode placed no real test bets.

The result is exploratory only. The strict strategy had positive historical ROI on the small set of test bets, but the bootstrap interval includes zero and the sample is too small to support a profitability claim. The oracle diagnostic, which chooses the best rule after seeing test results, is explicitly invalid and not tradable.

## Line-Shopping And Reliability Filter Experiment

This experiment tests whether two realistic market-facing changes improve the simulated 1% low-vig strategy:

- Best-available-line sensitivity: every candidate receives the same symmetric line improvement, such as lowering breakeven probability by `0.0025`, `0.0050`, `0.0075`, or `0.0100`.
- Validation-only reliability buckets: buckets are built from side, favorite/underdog status, market probability, edge, and EV using validation-year results only.

The line-shopping adjustment is not real market data. It is a sensitivity test for what might happen if a bettor could consistently find better prices. The same improvement is applied to all candidates, so the experiment does not use outcomes to decide which bets get better odds.

Result:

- Most selected test-bet rules used a `0.0100` line improvement.
- Total test bets: `28`
- Combined ROI: `0.2459`
- Positive test folds: `2 / 3`
- Bootstrap 95% ROI confidence interval: `[-0.2054, 0.6866]`
- Bootstrap probability ROI > 0: `0.843`
- Random betting matched or exceeded the strategy ROI in `13.6%` of simulations.

This is better than the prior 17-bet constrained strategy, but it is still exploratory. The confidence interval includes zero, Fold 1 had zero matching test bets, and the improvement depends on simulated line shopping rather than observed real exchange prices.

## Monte Carlo Low-Vig Strategy Simulation

The Monte Carlo simulation asks what might happen if the current best exploratory low-vig strategy were run for 50, 100, 200, or 500 bets. It uses the 28 selected line-shopping/reliability test bets as the empirical sample.

Empirical bootstrap results:

- Probability profit > 0 after 100 bets: `0.983`
- Probability profit > 0 after 200 bets: `0.999`
- Median ROI after 100 bets: `0.2448`
- Median ROI after 200 bets: `0.2464`
- 5th percentile ROI after 100 bets: `0.0527`
- 5th percentile ROI after 200 bets: `0.1110`

Conservative half-edge scenario:

- Probability profit > 0 after 100 bets: `0.531`
- Probability profit > 0 after 200 bets: `0.550`

The difference between the empirical bootstrap and half-edge scenario is the main takeaway. If the observed 28-bet edge generalizes, the strategy looks promising in the simulation. If the edge is overstated and shrinks toward breakeven, the apparent advantage mostly disappears. This remains a simulation, not real profitability evidence.
