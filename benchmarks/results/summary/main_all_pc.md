# Benchmark summary: main_all_pc

Tasks: 60 datasets, 180 dataset×seed runs per system

## Overall (rank 1 = best)

| system           |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:-----------------|------------:|-----------:|---------------:|------------:|
| autotab          |        1.6  |          0 |          58.94 |       60.23 |
| autogluon_medium |        2.06 |          0 |          52.24 |       66.47 |
| flaml            |        2.74 |          0 |          60.2  |       79.52 |
| lgbm_default     |        3.59 |          0 |           0.12 |        1.19 |

## autotab vs each system (per-dataset mean error over seeds)

| vs               |   wins |   ties |   losses |   error_ratio_geomean |   error_ratio_median |   wilcoxon_p |   wilcoxon_p_log_ratio |
|:-----------------|-------:|-------:|---------:|----------------------:|---------------------:|-------------:|-----------------------:|
| autogluon_medium |     39 |      0 |       21 |                0.868  |               0.9878 |       0.1053 |                 0.0353 |
| flaml            |     53 |      0 |        7 |                0.8349 |               0.9432 |       0      |                 0      |
| lgbm_default     |     58 |      0 |        2 |                0.7104 |               0.8614 |       0      |                 0      |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset               | problem    | metric   |     autotab |   autogluon_medium |       flaml |   lgbm_default | best             |
|:----------------------|:-----------|:---------|------------:|-------------------:|------------:|---------------:|:-----------------|
| adult                 | binary     | roc_auc  |      0.0739 |             0.0748 |      0.0746 |         0.0765 | autotab          |
| bank-marketing        | binary     | roc_auc  |      0.0684 |             0.0689 |      0.0732 |         0.0738 | autotab          |
| blood-transfusion     | binary     | roc_auc  |      0.2328 |             0.2290 |      0.2574 |         0.2797 | autogluon_medium |
| churn                 | binary     | roc_auc  |      0.0727 |             0.0689 |      0.0836 |         0.0783 | autogluon_medium |
| climate-crashes       | binary     | roc_auc  |      0.0156 |             0.0298 |      0.0295 |         0.0322 | autotab          |
| credit-approval       | binary     | roc_auc  |      0.0445 |             0.0454 |      0.0520 |         0.0530 | autotab          |
| credit-g              | binary     | roc_auc  |      0.1878 |             0.1870 |      0.2131 |         0.2258 | autogluon_medium |
| cylinder-bands        | binary     | roc_auc  |      0.1027 |             0.1254 |      0.0979 |         0.1206 | flaml            |
| diabetes              | binary     | roc_auc  |      0.1712 |             0.1688 |      0.1758 |         0.1988 | autogluon_medium |
| dresses-sales         | binary     | roc_auc  |      0.3615 |             0.3687 |      0.4120 |         0.4179 | autotab          |
| electricity           | binary     | roc_auc  |      0.0301 |             0.0337 |      0.0257 |         0.0503 | flaml            |
| ilpd                  | binary     | roc_auc  |      0.2435 |             0.2438 |      0.2732 |         0.2716 | autotab          |
| jm1                   | binary     | roc_auc  |      0.2347 |             0.2417 |      0.2583 |         0.2560 | autotab          |
| kc1                   | binary     | roc_auc  |      0.1560 |             0.1651 |      0.1533 |         0.2022 | flaml            |
| kc2                   | binary     | roc_auc  |      0.1718 |             0.1914 |      0.1743 |         0.2164 | autotab          |
| madelon               | binary     | roc_auc  |      0.0813 |             0.0872 |      0.0993 |         0.1133 | autotab          |
| nomao                 | binary     | roc_auc  |      0.0053 |             0.0056 |      0.0058 |         0.0064 | autotab          |
| pc1                   | binary     | roc_auc  |      0.1170 |             0.1163 |      0.1191 |         0.1322 | autogluon_medium |
| pc3                   | binary     | roc_auc  |      0.1403 |             0.1594 |      0.1884 |         0.1593 | autotab          |
| pc4                   | binary     | roc_auc  |      0.0567 |             0.0669 |      0.0680 |         0.0594 | autotab          |
| phoneme               | binary     | roc_auc  |      0.0327 |             0.0385 |      0.0359 |         0.0480 | autotab          |
| qsar-biodeg           | binary     | roc_auc  |      0.0636 |             0.0636 |      0.0679 |         0.0753 | autotab          |
| sick                  | binary     | roc_auc  |      0.0017 |             0.0037 |      0.0024 |         0.0025 | autotab          |
| wilt                  | binary     | roc_auc  |      0.0046 |             0.0056 |      0.0081 |         0.0072 | autotab          |
| analcatdata-dmft      | multiclass | log_loss |      1.7722 |             1.7761 |      1.7780 |         1.9972 | autotab          |
| balance-scale         | multiclass | log_loss |      0.2369 |             0.1370 |      0.1982 |         0.3585 | autogluon_medium |
| car                   | multiclass | log_loss |      0.0308 |             0.0257 |      0.0183 |         0.0532 | flaml            |
| cmc                   | multiclass | log_loss |      0.9195 |             0.9325 |      0.9242 |         1.0871 | autotab          |
| cnae-9                | multiclass | log_loss |      0.1782 |             0.1980 |      0.2028 |         0.6040 | autotab          |
| eucalyptus            | multiclass | log_loss |      0.6914 |             0.6728 |      0.7313 |         0.9604 | autogluon_medium |
| first-order-theorem   | multiclass | log_loss |      1.0746 |             1.0947 |      1.1143 |         1.1625 | autotab          |
| gesture-phase         | multiclass | log_loss |      0.8420 |             0.8269 |      0.8751 |         0.8917 | autogluon_medium |
| jungle-chess          | multiclass | log_loss |      0.2627 |             0.2339 |      0.2706 |         0.2962 | autogluon_medium |
| mfeat-zernike         | multiclass | log_loss |      0.3757 |             0.3400 |      0.4407 |         0.9276 | autogluon_medium |
| mice-protein          | multiclass | log_loss |      0.0475 |             0.0222 |      0.0536 |         0.0619 | autogluon_medium |
| satimage              | multiclass | log_loss |      0.2085 |             0.2067 |      0.2327 |         0.2717 | autogluon_medium |
| segment               | multiclass | log_loss |      0.0646 |             0.0730 |      0.0677 |         0.0779 | autotab          |
| semeion               | multiclass | log_loss |      0.1688 |             0.1489 |      0.1757 |         0.1941 | autogluon_medium |
| splice                | multiclass | log_loss |      0.0971 |             0.1138 |      0.1104 |         0.1113 | autotab          |
| steel-plates          | multiclass | log_loss |      0.5107 |             0.5296 |      0.5269 |         0.6636 | autotab          |
| vehicle               | multiclass | log_loss |      0.4280 |             0.3908 |      0.4549 |         0.6027 | autogluon_medium |
| wall-robot-navigation | multiclass | log_loss |      0.0064 |             0.0079 |      0.0078 |         0.0118 | autotab          |
| 2dplanes              | regression | rmse     |      1.0051 |             1.0074 |      1.0097 |         1.0108 | autotab          |
| abalone               | regression | rmse     |      2.1140 |             2.1136 |      2.1794 |         2.2178 | autogluon_medium |
| brazilian-houses      | regression | rmse     |      6.6454 |         10533.1240 |   4236.1829 |     15700.0741 | autotab          |
| colleges              | regression | rmse     |      0.1389 |             0.1412 |      0.1466 |         0.1417 | autotab          |
| cpu-small             | regression | rmse     |      2.5556 |             2.5724 |      2.6617 |         2.9458 | autotab          |
| cpu_act               | regression | rmse     |      2.1638 |             2.2081 |      2.4171 |         2.5748 | autotab          |
| diamonds              | regression | rmse     |    526.7888 |           524.1995 |    544.8622 |       553.6188 | autogluon_medium |
| elevators             | regression | rmse     |      0.0019 |             0.0018 |      0.0020 |         0.0023 | autogluon_medium |
| house-prices          | regression | rmse     |  32454.8782 |         33385.2425 |  31209.0066 |     31741.0684 | flaml            |
| house-sales           | regression | rmse     | 111503.5792 |        111101.2561 | 120479.3356 |    117452.1444 | autogluon_medium |
| houses                | regression | rmse     |  44156.1879 |         44478.6539 |  45661.4862 |     47617.8272 | autotab          |
| kin8nm                | regression | rmse     |      0.0923 |             0.0700 |      0.1062 |         0.1266 | autogluon_medium |
| mercedes              | regression | rmse     |      8.4371 |             8.4800 |      8.5282 |         8.8777 | autotab          |
| moneyball             | regression | rmse     |     20.6261 |            21.5165 |     22.2565 |        23.3554 | autotab          |
| online-news           | regression | rmse     |  10165.2885 |          9427.2615 |   9461.5682 |      9528.2173 | autogluon_medium |
| space-ga              | regression | rmse     |      0.1022 |             0.1051 |      0.1089 |         0.1108 | autotab          |
| us-crime              | regression | rmse     |      0.1309 |             0.1351 |      0.1356 |         0.1358 | autotab          |
| wine-quality          | regression | rmse     |      0.5997 |             0.6080 |      0.6008 |         0.6494 | autotab          |