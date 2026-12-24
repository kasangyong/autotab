# Benchmark summary: v1_vs_autogluon

Tasks: 20 datasets, 60 dataset×seed runs per system

## Overall (rank 1 = best)

| system           |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:-----------------|------------:|-----------:|---------------:|------------:|
| autotab_v1       |        2.12 |          0 |          57.92 |       97.28 |
| autogluon_best   |        2.58 |          8 |          64.26 |      138.45 |
| autogluon_medium |        1.9  |          0 |          61.8  |       75.52 |
| lgbm_default     |        3.39 |          0 |           0.63 |      138.45 |

## autotab_v1 vs each system (per-dataset mean error over seeds)

| vs               |   wins |   ties |   losses |   error_ratio_geomean |   wilcoxon_p |
|:-----------------|-------:|-------:|---------:|----------------------:|-------------:|
| autogluon_best   |     14 |      0 |        6 |                1.0147 |       0.1327 |
| autogluon_medium |      8 |      0 |       12 |                1.1135 |       0.33   |
| lgbm_default     |     16 |      0 |        4 |                0.9425 |       0.0042 |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset           | problem    | metric   |   autotab_v1 |   autogluon_best |   autogluon_medium |   lgbm_default | best             |
|:------------------|:-----------|:---------|-------------:|-----------------:|-------------------:|---------------:|:-----------------|
| adult             | binary     | roc_auc  |       0.0829 |           0.0863 |             0.0779 |         0.0765 | lgbm_default     |
| blood-transfusion | binary     | roc_auc  |       0.2216 |           0.2340 |             0.2350 |         0.2797 | autotab_v1       |
| churn             | binary     | roc_auc  |       0.0781 |           0.0817 |             0.0706 |         0.0783 | autogluon_medium |
| credit-g          | binary     | roc_auc  |       0.1949 |           0.1993 |             0.1965 |         0.2258 | autotab_v1       |
| diabetes          | binary     | roc_auc  |       0.1690 |           0.1735 |             0.1702 |         0.1988 | autotab_v1       |
| kc1               | binary     | roc_auc  |       0.1541 |           0.1544 |             0.1653 |         0.2022 | autotab_v1       |
| phoneme           | binary     | roc_auc  |       0.0371 |           0.0411 |             0.0386 |         0.0480 | autotab_v1       |
| qsar-biodeg       | binary     | roc_auc  |       0.0712 |           0.0674 |             0.0748 |         0.0753 | autogluon_best   |
| car               | multiclass | log_loss |       0.1302 |           0.0420 |             0.0251 |         0.0532 | autogluon_medium |
| cmc               | multiclass | log_loss |       0.9265 |           1.0871 |             0.9180 |         1.0871 | autogluon_medium |
| satimage          | multiclass | log_loss |       0.2217 |           0.2168 |             0.2208 |         0.2717 | autogluon_best   |
| segment           | multiclass | log_loss |       0.0856 |           0.0770 |             0.0713 |         0.0779 | autogluon_medium |
| splice            | multiclass | log_loss |       0.1285 |           0.1069 |             0.1143 |         0.1113 | autogluon_best   |
| vehicle           | multiclass | log_loss |       0.4520 |           0.4452 |             0.3935 |         0.6027 | autogluon_medium |
| cpu_act           | regression | rmse     |       2.2508 |           2.3512 |             2.2746 |         2.5748 | autotab_v1       |
| elevators         | regression | rmse     |       0.0021 |           0.0029 |             0.0020 |         0.0023 | autogluon_medium |
| kin8nm            | regression | rmse     |       0.1028 |           0.1266 |             0.0916 |         0.1266 | autogluon_medium |
| mercedes          | regression | rmse     |       8.5477 |           8.8624 |             8.4401 |         8.8777 | autogluon_medium |
| moneyball         | regression | rmse     |      20.6977 |          21.9685 |            22.0893 |        23.3554 | autotab_v1       |
| wine-quality      | regression | rmse     |       0.6153 |           0.6741 |             0.6097 |         0.6494 | autogluon_medium |