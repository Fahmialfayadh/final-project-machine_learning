# e7 - log-anchored representation (`e5_last` vs `log_tgt` vs `log_full`)

Frozen experiment-4 hyperparameters; fitted on train only; OOD = test block.

Targets are standardized per arm with train-only mean/std. Log arms use the
direct conditional-median inverse; the smearing table checks retransformation
bias.

## OOD test summary

                          MAE    RMSE      R2  bias  skill_persistence
arm      model                                                        
baseline persistence     9.49   29.26   0.856  0.01              0.000
e5_last  avg_nonlinear   8.50   28.61   0.862  1.05              0.105
         avg             8.50   28.11   0.867  1.55              0.104
         xgb             8.51   28.66   0.862  1.07              0.103
         rf              8.57   28.67   0.862  1.26              0.097
         xrfm            8.62   28.86   0.860  0.82              0.091
         ridge           9.50   34.82   0.796  3.05             -0.001
log_full rf              8.66   29.97   0.849  2.71              0.088
         avg_nonlinear   8.66   30.07   0.848  2.65              0.087
         xgb             8.69   29.99   0.849  2.44              0.085
         avg             8.71   30.75   0.841  2.89              0.082
         xrfm            8.84   30.83   0.840  2.69              0.069
         ridge           9.36   34.34   0.802  3.33              0.014
log_tgt  xrfm            8.94   29.06   0.858  1.69              0.058
         avg_nonlinear   9.07   31.36   0.835  2.93              0.044
         rf              9.39   34.10   0.805  3.31              0.011
         xgb             9.54   35.23   0.791  3.35             -0.006
         avg            12.49   62.01   0.354  7.09             -0.316
         ridge          23.34  285.56 -12.711 -0.33             -1.459

## Target stationarity (std across splits)

split  additive_std  log_std  additive_ratio  log_ratio
train        7.0419   0.2777          1.0000     1.0000
  val        6.5851   0.2765          0.9351     0.9956
 test       29.2654   0.2800          4.1559     1.0083

## Duan smearing diagnostic (OOD test)

     arm model split variant  smear_factor    MAE    RMSE   bias  MAE_extreme  max_pred
log_full    rf  test  direct         0.999  8.657  29.974  2.706       70.848   961.789
log_full    rf  test   smear         0.999  8.657  29.989  2.733       70.883   961.103
log_full ridge  test  direct         0.994  9.357  34.341  3.326       79.779  1010.296
log_full ridge  test   smear         0.994  9.356  34.499  3.568       80.152  1003.903
log_full   xgb  test  direct         0.997  8.688  29.988  2.443       71.896  1032.566
log_full   xgb  test   smear         0.997  8.690  30.032  2.565       72.001  1029.348
log_full  xrfm  test  direct         0.999  8.836  30.833  2.688       72.963  1015.354
log_full  xrfm  test   smear         0.999  8.836  30.845  2.714       72.993  1014.698
 log_tgt    rf  test  direct         1.005  9.387  34.097  3.309       80.936  1106.538
 log_tgt    rf  test   smear         1.005  9.381  34.032  3.112       80.694  1112.244
 log_tgt ridge  test  direct         1.011 23.341 285.563 -0.330      265.558 16282.151
 log_tgt ridge  test   smear         1.011 23.491 288.651 -0.806      266.866 16467.439
 log_tgt   xgb  test  direct         1.005  9.543  35.228  3.352       83.891  1201.976
 log_tgt   xgb  test   smear         1.005  9.537  35.189  3.169       83.726  1207.743
 log_tgt  xrfm  test  direct         1.010  8.939  29.058  1.692       68.646  1228.421
 log_tgt  xrfm  test   smear         1.010  8.945  29.174  1.308       68.637  1240.260

## Delta-MAE 95% CI (block bootstrap, 14-day blocks)

     arm         model   reference  delta_mae  ci_low  ci_high    n
 e5_last         ridge persistence      0.014  -0.472    0.563 4774
 e5_last            rf persistence     -0.918  -1.158   -0.658 4774
 e5_last           xgb persistence     -0.976  -1.252   -0.718 4774
 e5_last          xrfm persistence     -0.867  -1.023   -0.667 4774
 e5_last           avg persistence     -0.989  -1.236   -0.728 4774
 e5_last avg_nonlinear persistence     -0.994  -1.225   -0.739 4774
 log_tgt         ridge persistence     13.850   4.682   26.773 4774
 log_tgt         ridge     e5_last     13.836   4.751   26.466 4774
 log_tgt            rf persistence     -0.104  -0.622    0.686 4774
 log_tgt            rf     e5_last      0.814   0.229    1.703 4774
 log_tgt           xgb persistence      0.053  -0.564    0.985 4774
 log_tgt           xgb     e5_last      1.029   0.275    2.117 4774
 log_tgt          xrfm persistence     -0.551  -0.805   -0.274 4774
 log_tgt          xrfm     e5_last      0.316   0.073    0.616 4774
 log_tgt           avg persistence      3.000   0.659    6.113 4774
 log_tgt           avg     e5_last      3.990   1.496    7.181 4774
 log_tgt avg_nonlinear persistence     -0.419  -0.868    0.217 4774
 log_tgt avg_nonlinear     e5_last      0.574   0.128    1.268 4774
log_full         ridge persistence     -0.133  -0.665    0.496 4774
log_full         ridge     e5_last     -0.147  -0.545    0.212 4774
log_full            rf persistence     -0.834  -1.271   -0.332 4774
log_full            rf     e5_last      0.084  -0.289    0.605 4774
log_full           xgb persistence     -0.802  -1.297   -0.293 4774
log_full           xgb     e5_last      0.174  -0.244    0.682 4774
log_full          xrfm persistence     -0.655  -1.162   -0.068 4774
log_full          xrfm     e5_last      0.212  -0.323    0.879 4774
log_full           avg persistence     -0.781  -1.277   -0.241 4774
log_full           avg     e5_last      0.208  -0.172    0.677 4774
log_full avg_nonlinear persistence     -0.828  -1.340   -0.287 4774
log_full avg_nonlinear     e5_last      0.165  -0.293    0.738 4774