# e5 — Local-level anchor family

Frozen experiment-4 hyperparameters; fitted on train only; OOD = test block.

Targets are standardized per arm with train-only mean/std so the frozen
regularization is comparable across absolute and residual scales.

## OOD test baselines

                 MAE    RMSE   bias  skill_persistence
model                                                 
persistence    9.490  29.262  0.010              0.000
anchor_last    9.490  29.262  0.010              0.000
anchor_med7   11.512  33.665  1.255             -0.213
anchor_med14  12.517  40.061  2.153             -0.319
anchor_med30  15.536  52.290  3.367             -0.637

## OOD test MAE

model         avg     rf  ridge    xgb   xrfm
arm                                          
abs         11.54  12.13   9.26  12.11  13.90
last         8.49   8.57   9.50   8.51   8.58
med14        9.29   9.30   9.51   9.25  10.04
med14_feat    NaN  15.70  12.86  15.07    NaN
med14_tgt     NaN   9.94   9.52   9.87    NaN
med30       10.60  10.98   9.63  10.75  12.02
med7         8.92   9.01   9.49   8.86   9.47

## OOD test skill vs persistence

model         avg     rf  ridge    xgb   xrfm
arm                                          
abs        -0.216 -0.278  0.025 -0.276 -0.465
last        0.105  0.097 -0.001  0.103  0.096
med14       0.021  0.020 -0.002  0.025 -0.058
med14_feat    NaN -0.654 -0.355 -0.588    NaN
med14_tgt     NaN -0.047 -0.004 -0.040    NaN
med30      -0.117 -0.157 -0.015 -0.133 -0.267
med7        0.060  0.050 -0.000  0.067  0.003

## OOD test bias (positive = underprediction)

model        avg     rf  ridge    xgb  xrfm
arm                                        
abs         7.39   7.92   4.43   7.61  9.59
last        1.56   1.26   3.05   1.07  0.86
med14       1.97   1.46   3.06   1.50  1.88
med14_feat   NaN  13.20   8.18  12.32   NaN
med14_tgt    NaN   0.97   4.45   0.84   NaN
med30       2.11   1.51   3.01   1.38  2.56
med7        1.85   1.55   3.05   1.34  1.44

## Delta-MAE 95% CI (block bootstrap, 14-day blocks)

       arm model   reference  delta_mae  ci_low  ci_high    n
      last ridge persistence      0.014  -0.347    0.411 4774
      last ridge         abs      0.247  -0.008    0.526 4774
      last    rf persistence     -0.918  -1.125   -0.720 4774
      last    rf         abs     -3.557  -5.684   -0.950 4774
      last   xgb persistence     -0.976  -1.192   -0.750 4774
      last   xgb         abs     -3.600  -5.715   -0.902 4774
      last  xrfm persistence     -0.907  -1.068   -0.760 4774
      last  xrfm         abs     -5.319  -8.376   -1.599 4774
      last   avg persistence     -1.001  -1.214   -0.787 4774
      last   avg         abs     -3.054  -4.922   -0.803 4774
      med7 ridge persistence      0.002  -0.358    0.395 4774
      med7 ridge         abs      0.235  -0.007    0.512 4774
      med7    rf persistence     -0.478  -0.857   -0.117 4774
      med7    rf         abs     -3.117  -5.045   -0.776 4774
      med7   xgb persistence     -0.634  -1.027   -0.259 4774
      med7   xgb         abs     -3.257  -5.200   -0.870 4774
      med7  xrfm persistence     -0.024  -0.657    0.578 4774
      med7  xrfm         abs     -4.436  -7.194   -1.180 4774
      med7   avg persistence     -0.572  -0.915   -0.258 4774
      med7   avg         abs     -2.625  -4.316   -0.550 4774
     med14 ridge persistence      0.018  -0.347    0.417 4774
     med14 ridge         abs      0.251  -0.005    0.529 4774
     med14    rf persistence     -0.186  -0.873    0.379 4774
     med14    rf         abs     -2.826  -4.947   -0.399 4774
     med14   xgb persistence     -0.238  -0.930    0.325 4774
     med14   xgb         abs     -2.861  -4.922   -0.455 4774
     med14  xrfm persistence      0.551  -0.389    1.374 4774
     med14  xrfm         abs     -3.862  -6.821   -0.640 4774
     med14   avg persistence     -0.196  -0.771    0.291 4774
     med14   avg         abs     -2.250  -4.118   -0.161 4774
     med30 ridge persistence      0.138  -0.316    0.591 4774
     med30 ridge         abs      0.371   0.033    0.715 4774
     med30    rf persistence      1.491  -0.320    3.074 4774
     med30    rf         abs     -1.148  -4.173    1.924 4774
     med30   xgb persistence      1.259  -0.543    2.807 4774
     med30   xgb         abs     -1.364  -4.397    1.777 4774
     med30  xrfm persistence      2.530   0.498    4.299 4774
     med30  xrfm         abs     -1.883  -5.543    1.983 4774
     med30   avg persistence      1.113  -0.312    2.402 4774
     med30   avg         abs     -0.940  -3.413    1.581 4774
 med14_tgt ridge persistence      0.034  -0.428    0.449 4774
 med14_tgt ridge         abs      0.267   0.100    0.387 4774
 med14_tgt    rf persistence      0.449  -0.490    1.248 4774
 med14_tgt    rf         abs     -2.190  -4.418    0.101 4774
 med14_tgt   xgb persistence      0.375  -0.558    1.173 4774
 med14_tgt   xgb         abs     -2.248  -4.408    0.056 4774
med14_feat ridge persistence      3.367   1.567    4.868 4774
med14_feat ridge         abs      3.601   2.009    4.931 4774
med14_feat    rf persistence      6.205   2.203    9.573 4774
med14_feat    rf         abs      3.566   2.076    4.896 4774
med14_feat   xgb persistence      5.579   1.885    8.612 4774
med14_feat   xgb         abs      2.955   1.782    3.983 4774