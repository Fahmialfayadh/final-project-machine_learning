# e5 - next-day change representation (`abs` vs. `last`)

Frozen experiment-4 hyperparameters; fitted on train only; OOD = test block.

Targets are standardized per arm with train-only mean/std so the frozen
regularization is comparable across the absolute and change scales.

## OOD test summary

                        MAE   RMSE     R2  bias  skill_persistence
arm      model                                                    
abs      ridge         9.26  33.91  0.807  4.43              0.025
         avg          11.54  55.91  0.474  7.39             -0.216
         xgb          12.11  60.74  0.380  7.61             -0.276
         rf           12.13  60.67  0.381  7.92             -0.278
         xrfm         13.90  73.33  0.096  9.59             -0.465
baseline persistence   9.49  29.26  0.856  0.01              0.000
last     avg           8.49  28.10  0.867  1.56              0.105
         xgb           8.51  28.66  0.862  1.07              0.103
         rf            8.57  28.67  0.862  1.26              0.097
         xrfm          8.58  28.83  0.860  0.86              0.096
         ridge         9.50  34.82  0.796  3.05             -0.001

## Delta-MAE 95% CI (block bootstrap, 14-day blocks)

 arm model   reference  delta_mae  ci_low  ci_high    n
last ridge persistence      0.014  -0.472    0.563 4774
last ridge         abs      0.247  -0.187    0.561 4774
last    rf persistence     -0.918  -1.158   -0.658 4774
last    rf         abs     -3.557  -6.823   -0.859 4774
last   xgb persistence     -0.976  -1.252   -0.718 4774
last   xgb         abs     -3.600  -6.983   -0.845 4774
last  xrfm persistence     -0.907  -1.074   -0.702 4774
last  xrfm         abs     -5.319  -9.979   -1.433 4774
last   avg persistence     -1.001  -1.250   -0.739 4774
last   avg         abs     -3.054  -5.827   -0.666 4774
