# Low-Vig Monte Carlo Simulation

This simulation estimates what might happen if the current exploratory 1% low-vig line-shopping strategy were run for 50, 100, 200, or 500 bets. It uses only the 28 selected historical test bets, so all results are conditional on that observed edge generalizing.

The simulation does not prove real profitability. The prices are simulated 1% overround prices, not real exchange prices.

## Empirical Bootstrap

Historical selected-bet profits were sampled with replacement.

```text
 horizon  mean_profit  median_profit  mean_ROI  median_ROI  probability_profit_gt_0   ROI_p05  ROI_p25  ROI_p75  ROI_p95  expected_max_drawdown  probability_drawdown_worse_than_10  probability_drawdown_worse_than_20  median_longest_losing_streak
      50    12.142033      12.188004  0.242841    0.243760                   0.9283 -0.028557 0.129532 0.355549 0.516493               5.686060                              0.0586                              0.0003                           4.0
     100    24.462380      24.475504  0.244624    0.244755                   0.9825  0.052706 0.166521 0.322809 0.438134               7.234162                              0.1434                              0.0015                           5.0
     200    49.390341      49.284543  0.246952    0.246423                   0.9986  0.111007 0.192280 0.302511 0.381159               8.810127                              0.2729                              0.0053                           6.0
     500   123.238122     123.155433  0.246476    0.246311                   1.0000  0.160678 0.211136 0.281996 0.331699              11.155853                              0.5825                              0.0180                           7.0
```

## Conservative Shrinkage Scenarios

Parametric simulations used each bet's model probability and decimal odds. The edge was shrunk toward breakeven with shrink factors `1.0`, `0.5`, `0.25`, and `0.0`.

```text
 horizon  shrink_factor  mean_profit  median_profit  mean_ROI  median_ROI  probability_profit_gt_0   ROI_p05   ROI_p25  ROI_p75  ROI_p95  expected_max_drawdown  probability_drawdown_worse_than_10  probability_drawdown_worse_than_20  median_longest_losing_streak
      50           0.00    -0.045454      -0.024959 -0.000909   -0.000499                   0.4980 -0.266313 -0.108788 0.108535 0.261940               9.138930                              0.3470                              0.0169                           6.0
      50           0.25     0.253630       0.199437  0.005073    0.003989                   0.5087 -0.259096 -0.105047 0.114194 0.277442               9.030974                              0.3402                              0.0138                           6.0
      50           0.50     0.616825       0.602878  0.012336    0.012058                   0.5291 -0.251605 -0.098471 0.119495 0.281785               8.875320                              0.3278                              0.0128                           5.0
      50           1.00     1.021750       0.985118  0.020435    0.019702                   0.5526 -0.248961 -0.092708 0.132016 0.291023               8.740034                              0.3099                              0.0130                           5.0
     100           0.00    -0.101626      -0.302555 -0.001016   -0.003026                   0.4903 -0.187465 -0.077199 0.076313 0.187536              13.375220                              0.6715                              0.1328                           7.0
     100           0.25     0.668421       0.642557  0.006684    0.006426                   0.5224 -0.179986 -0.069589 0.082585 0.193755              13.048894                              0.6526                              0.1173                           7.0
     100           0.50     0.930481       0.930099  0.009305    0.009301                   0.5310 -0.179032 -0.067073 0.087855 0.195777              12.895823                              0.6423                              0.1142                           7.0
     100           1.00     2.265097       2.161609  0.022651    0.021616                   0.5736 -0.165557 -0.054475 0.100205 0.214015              12.495179                              0.6160                              0.0994                           7.0
     200           0.00     0.054301       0.039852  0.000272    0.000199                   0.5010 -0.133128 -0.055418 0.055162 0.133667              19.272018                              0.9147                              0.3871                           8.0
     200           0.25     0.853822       0.790007  0.004269    0.003950                   0.5194 -0.130049 -0.050919 0.060719 0.136008              18.978615                              0.9102                              0.3733                           8.0
     200           0.50     2.004021       2.076083  0.010020    0.010380                   0.5497 -0.122680 -0.044439 0.064997 0.144556              18.513731                              0.9049                              0.3531                           8.0
     200           1.00     4.500362       4.639079  0.022502    0.023195                   0.6059 -0.112102 -0.033435 0.078905 0.157923              17.621703                              0.8801                              0.3099                           8.0
     500           0.00     0.244595       0.120060  0.000489    0.000240                   0.5019 -0.083206 -0.034182 0.035270 0.085175              30.944349                              0.9989                              0.7934                          10.0
     500           0.25     2.776294       2.843299  0.005553    0.005687                   0.5395 -0.079431 -0.029998 0.040028 0.091240              29.963759                              0.9978                              0.7764                           9.0
     500           0.50     4.842829       5.110351  0.009686    0.010221                   0.5748 -0.074236 -0.025192 0.044122 0.093270              29.148848                              0.9976                              0.7547                           9.0
     500           1.00    10.155762      10.273088  0.020312    0.020546                   0.6558 -0.063464 -0.014017 0.053885 0.103371              27.311391                              0.9971                              0.7075                           9.0
```

## Bankroll Risk

Flat 1-unit staking was tested with starting bankrolls of 50, 100, and 200 units.

```text
 starting_bankroll  horizon  probability_bankroll_drops_25pct  probability_bankroll_drops_50pct  probability_ending_above_start  median_ending_bankroll  mean_ending_bankroll
                50       50                            0.0063                            0.0000                          0.9277               62.386788             62.270324
                50      100                            0.0081                            0.0000                          0.9801               74.920784             74.681866
                50      200                            0.0074                            0.0002                          0.9990               98.744884             98.984533
                50      500                            0.0082                            0.0002                          0.9999              173.611028            173.339432
               100       50                            0.0000                            0.0000                          0.9341              112.378708            112.327228
               100      100                            0.0000                            0.0000                          0.9825              124.577426            124.592561
               100      200                            0.0000                            0.0000                          0.9991              149.153666            149.100078
               100      500                            0.0000                            0.0000                          1.0000              222.362699            222.544660
               200       50                            0.0000                            0.0000                          0.9315              212.373025            212.314996
               200      100                            0.0000                            0.0000                          0.9839              224.520719            224.584322
               200      200                            0.0000                            0.0000                          0.9984              249.162065            249.228224
               200      500                            0.0000                            0.0000                          1.0000              322.920552            322.819138
```

## Interpretation

The simulation strengthens the low-vig strategy only as a conditional exploratory result. It depends on the 28-bet observed edge generalizing and does not prove real profitability.
