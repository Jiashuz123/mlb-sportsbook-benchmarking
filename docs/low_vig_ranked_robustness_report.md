# Ranked Top-K Low-Vig Robustness Report

This report audits the existing ranked top-K 1% low-vig strategy. It does not tune new rules or change selected bets.

## Combined Test Performance

- Total test bets: `97`
- Total profit: `11.160550`
- Weighted ROI: `0.115057`
- Win rate: `0.515464`
- Average decimal odds: `2.240849`
- Average EV: `-0.000861`
- Average edge: `-0.000396`
- Max drawdown: `7.049549`

## Random Baseline Comparison

For each fold, random baseline samples used the same test year and the same number of bets as the ranked strategy. The combined ranked strategy percentile versus random was `0.876`. The mean combined random ROI was `-0.010411`, and the probability that random ROI was at least as high as ranked ROI was `0.124`.

## Bootstrap Confidence Interval

- Combined ROI 95% CI: `[-0.098321, 0.326421]`
- Win-rate 95% CI: `[0.412371, 0.608247]`
- Bootstrap probability ROI > 0: `0.850`

The bootstrap confidence interval includes zero, so the result is not statistically robust.

## Why 2021 Failed

The 2021 fold failed mainly because the selected rule chose away-only bets with a 40.0% win rate, negative average EV, and negative average edge on the test set. The positive 2018/2019 folds had a higher combined win rate and positive total profit despite similarly small model-market edges.

## Final Interpretation

The ranked strategy is not clearly separated from random betting, so the low-vig signal is weak.

This is still simulated 1% overround pricing, not real exchange or Kalshi profitability. The result can be discussed as exploratory only, not as a real-market profit claim.
