# Benchmark summary: v2_vs_all

Tasks: 20 datasets, 60 dataset×seed runs per system

## Overall (rank 1 = best)

| system           |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:-----------------|------------:|-----------:|---------------:|------------:|
| autotab          |        2.12 |          0 |          59.12 |       61.55 |
| autogluon_best   |        3.55 |          0 |          64.26 |      138.45 |
| autogluon_medium |        2.93 |          0 |          61.8  |       75.52 |
| autotab_v1       |        3.36 |          0 |          57.92 |       97.28 |
| flaml            |        3.8  |          0 |          60.53 |       66.78 |
| lgbm_default     |        5.23 |          0 |           0.63 |      138.45 |

## autotab vs each system (per-dataset mean error over seeds)

| vs               |   wins |   ties |   losses |   error_ratio_geomean |   wilcoxon_p |
|:-----------------|-------:|-------:|---------:|----------------------:|-------------:|
| autogluon_best   |     17 |      0 |        3 |                0.9275 |       0.002  |
| autogluon_medium |     13 |      0 |        7 |                0.9848 |       0.1054 |
| autotab_v1       |     15 |      0 |        5 |                0.8844 |       0.0107 |
| flaml            |     18 |      0 |        2 |                0.9685 |       0.0006 |
| lgbm_default     |     20 |      0 |        0 |                0.8335 |       0      |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset           | problem    | metric   |   autotab |   autogluon_best |   autogluon_medium |   autotab_v1 |   flaml |   lgbm_default | best             |
|:------------------|:-----------|:---------|----------:|-----------------:|-------------------:|-------------:|--------:|---------------:|:-----------------|
| adult             | binary     | roc_auc  |    0.0746 |           0.0785 |             0.0779 |       0.0829 |  0.0762 |         0.0765 | autotab          |
| blood-transfusion | binary     | roc_auc  |    0.2337 |           0.2340 |             0.2350 |       0.2216 |  0.2742 |         0.2797 | autotab_v1       |
| churn             | binary     | roc_auc  |    0.0744 |           0.0817 |             0.0706 |       0.0781 |  0.0812 |         0.0783 | autogluon_medium |
| credit-g          | binary     | roc_auc  |    0.1889 |           0.1993 |             0.1965 |       0.1949 |  0.2195 |         0.2258 | autotab          |
| diabetes          | binary     | roc_auc  |    0.1692 |           0.1735 |             0.1702 |       0.1690 |  0.1787 |         0.1988 | autotab_v1       |
| kc1               | binary     | roc_auc  |    0.1553 |           0.1544 |             0.1653 |       0.1541 |  0.1507 |         0.2022 | flaml            |
| phoneme           | binary     | roc_auc  |    0.0322 |           0.0411 |             0.0386 |       0.0371 |  0.0433 |         0.0480 | autotab          |
| qsar-biodeg       | binary     | roc_auc  |    0.0643 |           0.0674 |             0.0748 |       0.0712 |  0.0754 |         0.0753 | autotab          |
| car               | multiclass | log_loss |    0.0323 |           0.0420 |             0.0251 |       0.1302 |  0.0128 |         0.0532 | flaml            |
| cmc               | multiclass | log_loss |    0.9177 |           0.9190 |             0.9180 |       0.9265 |  0.9276 |         1.0871 | autotab          |
| satimage          | multiclass | log_loss |    0.2217 |           0.2168 |             0.2208 |       0.2217 |  0.2321 |         0.2717 | autogluon_best   |
| segment           | multiclass | log_loss |    0.0647 |           0.0770 |             0.0713 |       0.0856 |  0.0648 |         0.0779 | autotab          |
| splice            | multiclass | log_loss |    0.1018 |           0.1069 |             0.1143 |       0.1285 |  0.1149 |         0.1113 | autotab          |
| vehicle           | multiclass | log_loss |    0.4352 |           0.4452 |             0.3935 |       0.4520 |  0.4759 |         0.6027 | autogluon_medium |
| cpu_act           | regression | rmse     |    2.1955 |           2.3512 |             2.2746 |       2.2508 |  2.4893 |         2.5748 | autotab          |
| elevators         | regression | rmse     |    0.0020 |           0.0029 |             0.0020 |       0.0021 |  0.0020 |         0.0023 | autogluon_medium |
| kin8nm            | regression | rmse     |    0.0995 |           0.0860 |             0.0916 |       0.1028 |  0.1144 |         0.1266 | autogluon_best   |
| mercedes          | regression | rmse     |    8.4451 |           8.7663 |             8.4401 |       8.5477 |  8.4607 |         8.8777 | autogluon_medium |
| moneyball         | regression | rmse     |   20.7737 |          21.9685 |            22.0893 |      20.6977 | 22.8258 |        23.3554 | autotab_v1       |
| wine-quality      | regression | rmse     |    0.6011 |           0.6741 |             0.6097 |       0.6153 |  0.6161 |         0.6494 | autotab          |