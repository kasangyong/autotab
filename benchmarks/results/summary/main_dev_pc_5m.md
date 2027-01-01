# Benchmark summary: main_dev_pc_5m

Tasks: 20 datasets, 60 dataset×seed runs per system

## Overall (rank 1 = best)

| system              |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:--------------------|------------:|-----------:|---------------:|------------:|
| autotab_5m          |        1.47 |          0 |         291.4  |      301.69 |
| autogluon_medium_5m |        1.53 |          0 |          52.61 |      304.59 |

## autotab_5m vs each system (per-dataset mean error over seeds)

| vs                  |   wins |   ties |   losses |   error_ratio_geomean |   error_ratio_median |   wilcoxon_p |   wilcoxon_p_log_ratio |
|:--------------------|-------:|-------:|---------:|----------------------:|---------------------:|-------------:|-----------------------:|
| autogluon_medium_5m |     11 |      0 |        9 |                 0.981 |               0.9904 |       0.1769 |                 0.5459 |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset           | problem    | metric   |   autotab_5m |   autogluon_medium_5m | best                |
|:------------------|:-----------|:---------|-------------:|----------------------:|:--------------------|
| adult             | binary     | roc_auc  |       0.0732 |                0.0744 | autotab_5m          |
| blood-transfusion | binary     | roc_auc  |       0.2391 |                0.2290 | autogluon_medium_5m |
| churn             | binary     | roc_auc  |       0.0751 |                0.0685 | autogluon_medium_5m |
| credit-g          | binary     | roc_auc  |       0.1907 |                0.1870 | autogluon_medium_5m |
| diabetes          | binary     | roc_auc  |       0.1725 |                0.1688 | autogluon_medium_5m |
| kc1               | binary     | roc_auc  |       0.1572 |                0.1651 | autotab_5m          |
| phoneme           | binary     | roc_auc  |       0.0325 |                0.0379 | autotab_5m          |
| qsar-biodeg       | binary     | roc_auc  |       0.0686 |                0.0636 | autogluon_medium_5m |
| car               | multiclass | log_loss |       0.0291 |                0.0318 | autotab_5m          |
| cmc               | multiclass | log_loss |       0.9202 |                0.9325 | autotab_5m          |
| satimage          | multiclass | log_loss |       0.2074 |                0.2067 | autogluon_medium_5m |
| segment           | multiclass | log_loss |       0.0620 |                0.0730 | autotab_5m          |
| splice            | multiclass | log_loss |       0.0917 |                0.1094 | autotab_5m          |
| vehicle           | multiclass | log_loss |       0.4232 |                0.3908 | autogluon_medium_5m |
| cpu_act           | regression | rmse     |       2.1100 |                2.2081 | autotab_5m          |
| elevators         | regression | rmse     |       0.0019 |                0.0018 | autogluon_medium_5m |
| kin8nm            | regression | rmse     |       0.0708 |                0.0686 | autogluon_medium_5m |
| mercedes          | regression | rmse     |       8.4263 |                8.4800 | autotab_5m          |
| moneyball         | regression | rmse     |      20.6183 |               21.5165 | autotab_5m          |
| wine-quality      | regression | rmse     |       0.5984 |                0.6063 | autotab_5m          |