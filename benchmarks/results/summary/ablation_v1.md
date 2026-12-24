# Ablation: autotab components

Sanity check, max |replayed full - shipped| error: 0.00e+00

Tasks: 20 datasets, 60 dataset×seed runs per system

## Overall (rank 1 = best)

| system       |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:-------------|------------:|-----------:|---------------:|------------:|
| full         |        2.59 |          0 |              0 |           0 |
| avg_top5     |        4.97 |          0 |              0 |           0 |
| best_single  |        3.57 |          0 |              0 |           0 |
| gbdt_only    |        4.19 |          3 |              0 |           0 |
| lgbm_bagged  |        4.53 |          4 |              0 |           0 |
| lgbm_default |        5.56 |          0 |              0 |           0 |
| no_hpo       |        2.59 |          0 |              0 |           0 |

## full vs each system (per-dataset mean error over seeds)

| vs           |   wins |   ties |   losses |   error_ratio_geomean |   wilcoxon_p |
|:-------------|-------:|-------:|---------:|----------------------:|-------------:|
| avg_top5     |     16 |      1 |        3 |                0.8213 |       0.001  |
| best_single  |     13 |      2 |        5 |                0.9823 |       0.0222 |
| gbdt_only    |     15 |      4 |        1 |                0.9661 |       0.0009 |
| lgbm_bagged  |     17 |      3 |        0 |                0.9353 |       0.0003 |
| lgbm_default |     16 |      0 |        4 |                0.9425 |       0.0042 |
| no_hpo       |      0 |     20 |        0 |                1      |       1      |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset           | problem    | metric   |    full |   avg_top5 |   best_single |   gbdt_only |   lgbm_bagged |   lgbm_default |   no_hpo | best         |
|:------------------|:-----------|:---------|--------:|-----------:|--------------:|------------:|--------------:|---------------:|---------:|:-------------|
| adult             | binary     | roc_auc  |  0.0829 |     0.0873 |        0.0829 |      0.0830 |        0.0829 |         0.0765 |   0.0829 | lgbm_default |
| blood-transfusion | binary     | roc_auc  |  0.2216 |     0.2334 |        0.2387 |      0.2398 |        0.2512 |         0.2797 |   0.2216 | full         |
| churn             | binary     | roc_auc  |  0.0781 |     0.0763 |        0.0791 |      0.0777 |        0.0806 |         0.0783 |   0.0781 | avg_top5     |
| credit-g          | binary     | roc_auc  |  0.1949 |     0.1955 |        0.2101 |      0.2057 |        0.2133 |         0.2258 |   0.1949 | full         |
| diabetes          | binary     | roc_auc  |  0.1690 |     0.1676 |        0.1713 |      0.1692 |        0.1745 |         0.1988 |   0.1690 | avg_top5     |
| kc1               | binary     | roc_auc  |  0.1541 |     0.1540 |        0.1600 |      0.1630 |        0.1723 |         0.2022 |   0.1541 | avg_top5     |
| phoneme           | binary     | roc_auc  |  0.0371 |     0.0436 |        0.0374 |      0.0424 |        0.0459 |         0.0480 |   0.0371 | full         |
| qsar-biodeg       | binary     | roc_auc  |  0.0712 |     0.0713 |        0.0710 |      0.0735 |        0.0753 |         0.0753 |   0.0712 | best_single  |
| car               | multiclass | log_loss |  0.1302 |     0.3132 |        0.1276 |      0.1302 |        0.1793 |         0.0532 |   0.1302 | lgbm_default |
| cmc               | multiclass | log_loss |  0.9265 |     0.9410 |        0.9307 |      0.9279 |        0.9288 |         1.0871 |   0.9265 | full         |
| satimage          | multiclass | log_loss |  0.2217 |     0.2693 |        0.2258 |      0.2295 |        0.2258 |         0.2717 |   0.2217 | full         |
| segment           | multiclass | log_loss |  0.0856 |     0.2959 |        0.0856 |      0.0856 |        0.0856 |         0.0779 |   0.0856 | lgbm_default |
| splice            | multiclass | log_loss |  0.1285 |     0.1285 |        0.1285 |      0.1285 |        0.1285 |         0.1113 |   0.1285 | lgbm_default |
| vehicle           | multiclass | log_loss |  0.4520 |     0.5553 |        0.5085 |      0.4943 |        0.4908 |         0.6027 |   0.4520 | full         |
| cpu_act           | regression | rmse     |  2.2508 |     4.1065 |        2.2426 |      2.4152 |        2.3891 |         2.5748 |   2.2508 | best_single  |
| elevators         | regression | rmse     |  0.0021 |     0.0024 |        0.0021 |      0.0021 |        0.0022 |         0.0023 |   0.0021 | full         |
| kin8nm            | regression | rmse     |  0.1028 |     0.1239 |        0.1045 |      0.1028 |        0.1038 |         0.1266 |   0.1028 | full         |
| mercedes          | regression | rmse     |  8.5477 |     8.6981 |        8.5606 |      8.5572 |        8.5735 |         8.8777 |   8.5477 | full         |
| moneyball         | regression | rmse     | 20.6977 |    24.9994 |       20.7514 |     23.0416 |       23.0768 |        23.3554 |  20.6977 | full         |
| wine-quality      | regression | rmse     |  0.6153 |     0.6489 |        0.6133 |      0.6342 |        0.6296 |         0.6494 |   0.6153 | best_single  |

## Validation (OOF) vs test error, mean by metric

optimism = test error - validation error (> 0 means validation was too optimistic)

| metric   |   ensemble_val |   ensemble_test |   ensemble_optimism |   best_single_optimism |   ensemble_rel_optimism |
|:---------|---------------:|----------------:|--------------------:|-----------------------:|------------------------:|
| log_loss |         0.3283 |          0.3241 |             -0.0042 |                -0.0062 |                 -0.0638 |
| rmse     |         5.4772 |          5.3694 |             -0.1078 |                -0.1406 |                 -0.0270 |
| roc_auc  |         0.1315 |          0.1261 |             -0.0054 |                -0.0058 |                 -0.0522 |

Mean models per run: 5.7, of which HPO: 0.0
