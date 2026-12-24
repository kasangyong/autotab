# Ablation: autotab components

Sanity check, max |replayed shipped - pred.npy| error: 5.09e-03

Tasks: 20 datasets, 60 dataset×seed runs per system

## Overall (rank 1 = best)

| system       |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:-------------|------------:|-----------:|---------------:|------------:|
| full         |        2.86 |          0 |              0 |           0 |
| avg_top5     |        5.48 |          0 |              0 |           0 |
| best_single  |        4.55 |          0 |              0 |           0 |
| gbdt_only    |        4.34 |          0 |              0 |           0 |
| lgbm_bagged  |        5.77 |          0 |              0 |           0 |
| lgbm_default |        7.5  |          0 |              0 |           0 |
| no_hpo       |        2.68 |          0 |              0 |           0 |
| shipped      |        2.82 |          0 |              0 |           0 |

## full vs each system (per-dataset mean error over seeds)

| vs           |   wins |   ties |   losses |   error_ratio_geomean |   wilcoxon_p |
|:-------------|-------:|-------:|---------:|----------------------:|-------------:|
| avg_top5     |     19 |      0 |        1 |                0.9045 |       0      |
| best_single  |     16 |      0 |        4 |                0.9746 |       0.0012 |
| gbdt_only    |     12 |      5 |        3 |                0.9657 |       0.0022 |
| lgbm_bagged  |     18 |      0 |        2 |                0.9395 |       0.0001 |
| lgbm_default |     20 |      0 |        0 |                0.8312 |       0      |
| no_hpo       |      1 |     14 |        5 |                1.0012 |       0.0747 |
| shipped      |      5 |     12 |        3 |                0.9995 |       0.2626 |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset           | problem    | metric   |    full |   avg_top5 |   best_single |   gbdt_only |   lgbm_bagged |   lgbm_default |   no_hpo |   shipped | best        |
|:------------------|:-----------|:---------|--------:|-----------:|--------------:|------------:|--------------:|---------------:|---------:|----------:|:------------|
| adult             | binary     | roc_auc  |  0.0748 |     0.0775 |        0.0750 |      0.0748 |        0.0751 |         0.0765 |   0.0748 |    0.0746 | shipped     |
| blood-transfusion | binary     | roc_auc  |  0.2289 |     0.2499 |        0.2519 |      0.2484 |        0.2495 |         0.2797 |   0.2253 |    0.2281 | no_hpo      |
| churn             | binary     | roc_auc  |  0.0740 |     0.0767 |        0.0785 |      0.0770 |        0.0803 |         0.0783 |   0.0740 |    0.0744 | full        |
| credit-g          | binary     | roc_auc  |  0.1886 |     0.1914 |        0.1982 |      0.1906 |        0.2143 |         0.2258 |   0.1878 |    0.1896 | no_hpo      |
| diabetes          | binary     | roc_auc  |  0.1673 |     0.1687 |        0.1716 |      0.1733 |        0.1736 |         0.1988 |   0.1663 |    0.1680 | no_hpo      |
| kc1               | binary     | roc_auc  |  0.1539 |     0.1529 |        0.1600 |      0.1632 |        0.1723 |         0.2022 |   0.1539 |    0.1553 | avg_top5    |
| phoneme           | binary     | roc_auc  |  0.0326 |     0.0381 |        0.0322 |      0.0407 |        0.0459 |         0.0480 |   0.0326 |    0.0322 | shipped     |
| qsar-biodeg       | binary     | roc_auc  |  0.0641 |     0.0684 |        0.0697 |      0.0718 |        0.0758 |         0.0753 |   0.0644 |    0.0643 | full        |
| car               | multiclass | log_loss |  0.0323 |     0.0664 |        0.0344 |      0.0323 |        0.0281 |         0.0532 |   0.0323 |    0.0323 | lgbm_bagged |
| cmc               | multiclass | log_loss |  0.9178 |     0.9196 |        0.9187 |      0.9178 |        0.9289 |         1.0871 |   0.9174 |    0.9178 | no_hpo      |
| satimage          | multiclass | log_loss |  0.2217 |     0.2474 |        0.2260 |      0.2270 |        0.2258 |         0.2717 |   0.2217 |    0.2217 | full        |
| segment           | multiclass | log_loss |  0.0647 |     0.1013 |        0.0624 |      0.0639 |        0.0624 |         0.0779 |   0.0647 |    0.0647 | best_single |
| splice            | multiclass | log_loss |  0.1018 |     0.1070 |        0.1043 |      0.1018 |        0.1048 |         0.1113 |   0.1018 |    0.1018 | full        |
| vehicle           | multiclass | log_loss |  0.4314 |     0.4420 |        0.4455 |      0.4452 |        0.4904 |         0.6027 |   0.4314 |    0.4314 | full        |
| cpu_act           | regression | rmse     |  2.1965 |     2.2225 |        2.2937 |      2.2374 |        2.2937 |         2.5748 |   2.1965 |    2.1965 | full        |
| elevators         | regression | rmse     |  0.0020 |     0.0021 |        0.0020 |      0.0020 |        0.0021 |         0.0023 |   0.0020 |    0.0020 | gbdt_only   |
| kin8nm            | regression | rmse     |  0.0994 |     0.1143 |        0.0998 |      0.0994 |        0.1038 |         0.1266 |   0.0994 |    0.0994 | full        |
| mercedes          | regression | rmse     |  8.4454 |     8.5165 |        8.4434 |      8.4446 |        8.5735 |         8.8777 |   8.4454 |    8.4454 | best_single |
| moneyball         | regression | rmse     | 20.6344 |    21.5328 |       20.7514 |     21.9519 |       22.9886 |        23.3554 |  20.6344 |   20.6344 | full        |
| wine-quality      | regression | rmse     |  0.6012 |     0.6080 |        0.6009 |      0.6096 |        0.6267 |         0.6494 |   0.6012 |    0.6012 | best_single |

## Validation (OOF) vs test error, mean by metric

optimism = test error - validation error (> 0 means validation was too optimistic)

| metric   |   ensemble_val |   ensemble_test |   ensemble_optimism |   best_single_optimism |   ensemble_rel_optimism |
|:---------|---------------:|----------------:|--------------------:|-----------------------:|------------------------:|
| log_loss |         0.2965 |          0.2950 |             -0.0015 |                -0.0049 |                 -0.0720 |
| rmse     |         5.4105 |          5.3298 |             -0.0807 |                -0.1185 |                 -0.0180 |
| roc_auc  |         0.1241 |          0.1230 |             -0.0011 |                -0.0005 |                 -0.0298 |

Mean models per run: 14.9, of which HPO: 4.0
