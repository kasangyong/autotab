# Benchmark summary: main_dev_pc

Tasks: 20 datasets, 60 dataset×seed runs per system

## Overall (rank 1 = best)

| system           |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:-----------------|------------:|-----------:|---------------:|------------:|
| autotab          |        1.62 |          0 |          59.38 |       60.19 |
| autogluon_medium |        2    |          0 |          45.58 |       64.19 |
| flaml            |        2.62 |          0 |          60.2  |       64.36 |
| lgbm_default     |        3.77 |          0 |           0.11 |        0.53 |

## autotab vs each system (per-dataset mean error over seeds)

| vs               |   wins |   ties |   losses |   error_ratio_geomean |   error_ratio_median |   wilcoxon_p |   wilcoxon_p_log_ratio |
|:-----------------|-------:|-------:|---------:|----------------------:|---------------------:|-------------:|-----------------------:|
| autogluon_medium |     11 |      0 |        9 |                1.0052 |               0.9971 |       0.2455 |                 0.9563 |
| flaml            |     18 |      0 |        2 |                0.963  |               0.9385 |       0.0003 |                 0.0017 |
| lgbm_default     |     20 |      0 |        0 |                0.8198 |               0.8425 |       0      |                 0      |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset           | problem    | metric   |   autotab |   autogluon_medium |   flaml |   lgbm_default | best             |
|:------------------|:-----------|:---------|----------:|-------------------:|--------:|---------------:|:-----------------|
| adult             | binary     | roc_auc  |    0.0739 |             0.0748 |  0.0746 |         0.0765 | autotab          |
| blood-transfusion | binary     | roc_auc  |    0.2328 |             0.2290 |  0.2574 |         0.2797 | autogluon_medium |
| churn             | binary     | roc_auc  |    0.0727 |             0.0689 |  0.0836 |         0.0783 | autogluon_medium |
| credit-g          | binary     | roc_auc  |    0.1878 |             0.1870 |  0.2131 |         0.2258 | autogluon_medium |
| diabetes          | binary     | roc_auc  |    0.1712 |             0.1688 |  0.1758 |         0.1988 | autogluon_medium |
| kc1               | binary     | roc_auc  |    0.1560 |             0.1651 |  0.1533 |         0.2022 | flaml            |
| phoneme           | binary     | roc_auc  |    0.0327 |             0.0385 |  0.0359 |         0.0480 | autotab          |
| qsar-biodeg       | binary     | roc_auc  |    0.0636 |             0.0636 |  0.0679 |         0.0753 | autotab          |
| car               | multiclass | log_loss |    0.0308 |             0.0257 |  0.0183 |         0.0532 | flaml            |
| cmc               | multiclass | log_loss |    0.9195 |             0.9325 |  0.9242 |         1.0871 | autotab          |
| satimage          | multiclass | log_loss |    0.2085 |             0.2067 |  0.2327 |         0.2717 | autogluon_medium |
| segment           | multiclass | log_loss |    0.0646 |             0.0730 |  0.0677 |         0.0779 | autotab          |
| splice            | multiclass | log_loss |    0.0971 |             0.1138 |  0.1104 |         0.1113 | autotab          |
| vehicle           | multiclass | log_loss |    0.4280 |             0.3908 |  0.4549 |         0.6027 | autogluon_medium |
| cpu_act           | regression | rmse     |    2.1638 |             2.2081 |  2.4171 |         2.5748 | autotab          |
| elevators         | regression | rmse     |    0.0019 |             0.0018 |  0.0020 |         0.0023 | autogluon_medium |
| kin8nm            | regression | rmse     |    0.0923 |             0.0700 |  0.1062 |         0.1266 | autogluon_medium |
| mercedes          | regression | rmse     |    8.4371 |             8.4800 |  8.5282 |         8.8777 | autotab          |
| moneyball         | regression | rmse     |   20.6261 |            21.5165 | 22.2565 |        23.3554 | autotab          |
| wine-quality      | regression | rmse     |    0.5997 |             0.6080 |  0.6008 |         0.6494 | autotab          |