# Profitability-Constrained Strategy

This experiment tests a stricter no-bet-first strategy for the simulated 1% total overround market. It does not use real exchange prices and does not prove real profitability.

The strategy searches rules on validation years only. A rule must pass profitability constraints before it can be applied to the test year. If no rule passes, the selected action is `no_bet`.

## Strict Mode

```text
  mode  fold train_years  validation_year  test_year selection  min_EV  min_edge  max_edge market_prob_range side_filter     rank_policy  top_k  validation_ROI  validation_n_bets  validation_bootstrap_prob_roi_gt_0  validation_bootstrap_roi_p10  test_ROI  test_n_bets                                                      selection_reason
strict     1   2012-2016             2017       2018  selected     0.0     0.005       NaN      0.40_to_0.60        home            none    NaN        0.122305                117                               0.915                      0.003841       NaN            0 Selected by validation profitability constraints and selection score.
strict     2   2012-2017             2018       2019  selected     0.0     0.000       0.1      0.40_to_0.60         all top_k_per_month   10.0        0.180530                 30                               0.855                     -0.048763  0.065815           10 Selected by validation profitability constraints and selection score.
strict     3   2012-2018             2019       2021  selected     0.0     0.000       NaN               all         all  top_k_per_year   25.0        0.341121                 25                               0.885                     -0.011479  0.380288            7 Selected by validation profitability constraints and selection score.
```

## Ultra-Strict Mode

```text
        mode  fold train_years  validation_year  test_year selection  min_EV  min_edge  max_edge market_prob_range side_filter rank_policy  top_k  validation_ROI  validation_n_bets  validation_bootstrap_prob_roi_gt_0  validation_bootstrap_roi_p10  test_ROI  test_n_bets                                                      selection_reason
ultra_strict     1   2012-2016             2017       2018  selected     0.0     0.005       NaN      0.40_to_0.60        home        none    NaN        0.122305                117                                0.92                      0.012136       NaN            0 Selected by validation profitability constraints and selection score.
ultra_strict     2   2012-2017             2018       2019    no_bet     NaN       NaN       NaN              none        none        none    NaN             NaN                  0                                 NaN                           NaN       NaN            0               No validation rule satisfied profitability constraints.
ultra_strict     3   2012-2018             2019       2021    no_bet     NaN       NaN       NaN              none        none        none    NaN             NaN                  0                                 NaN                           NaN       NaN            0               No validation rule satisfied profitability constraints.
```

## Test Results

```text
        mode  fold  year selection  n_bets      ROI  total_profit  win_rate  average_EV  average_edge  max_drawdown
      strict     1  2018  selected       0      NaN      0.000000       NaN         NaN           NaN      0.000000
      strict     2  2019  selected      10 0.065815      0.658147  0.500000    0.001730      0.000834      1.122781
      strict     3  2021  selected       7 0.380288      2.662016  0.571429    0.001768      0.000710      2.000000
ultra_strict     1  2018  selected       0      NaN      0.000000       NaN         NaN           NaN      0.000000
ultra_strict     2  2019    no_bet       0      NaN      0.000000       NaN         NaN           NaN      0.000000
ultra_strict     3  2021    no_bet       0      NaN      0.000000       NaN         NaN           NaN      0.000000
```

## Combined Evaluation

```text
        mode  total_bets  total_profit  combined_ROI  positive_ROI_folds  average_test_ROI  bootstrap_prob_roi_gt_0  bootstrap_roi_p10  bootstrap_roi_ci_low  bootstrap_roi_ci_high
      strict          17      3.320163      0.195304                   2          0.223051                    0.746          -0.169085             -0.335761               0.724072
ultra_strict           0      0.000000           NaN                   0               NaN                      NaN                NaN                   NaN                    NaN
```

## Random Baseline

```text
        mode  strategy_ROI  mean_random_ROI  median_random_ROI  random_roi_p05  random_roi_p95  probability_random_ROI_ge_strategy
      strict      0.195304        -0.021754          -0.028622       -0.431641        0.395264                                 0.2
ultra_strict           NaN              NaN                NaN             NaN             NaN                                 NaN
```

## Oracle Diagnostic

The oracle diagnostic chooses the best test rule after seeing test results. It is invalid and not tradable. It exists only to show how much better hindsight can look than validation-selected rules.

```text
 fold  test_year                    oracle_selection  min_EV  min_edge  max_edge market_prob_range side_filter     rank_policy  top_k  test_n_bets  test_ROI  test_total_profit                                             note
    1       2018 best_test_rule_after_seeing_results     0.0       0.0       NaN      0.35_to_0.65    underdog top_k_per_month    5.0         26.0  0.199240           5.180235 Invalid hindsight-only diagnostic; not tradable.
    2       2019 best_test_rule_after_seeing_results     0.0       0.0       NaN               all         all  top_k_per_year   25.0         25.0  0.341121           8.528017 Invalid hindsight-only diagnostic; not tradable.
    3       2021                             no_rule     NaN       NaN       NaN               NaN         NaN             NaN    NaN          NaN       NaN                NaN               Invalid hindsight-only diagnostic.
```

## Interpretation

No profitability claim should be made unless validation-selected rules are positive across folds and the bootstrap interval is convincingly above zero. This experiment keeps `no_bet` as an acceptable outcome to avoid forcing a strategy.
