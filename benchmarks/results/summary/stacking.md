# Benchmark summary: stacking

Tasks: 20 datasets, 60 dataset×seed runs per system

## Overall (rank 1 = best)

| system        |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:--------------|------------:|-----------:|---------------:|------------:|
| autotab       |        1.53 |          0 |          58.93 |       60.66 |
| autotab_stack |        1.47 |          0 |          60    |       62    |

## autotab vs each system (per-dataset mean error over seeds)

| vs            |   wins |   ties |   losses |   error_ratio_geomean |   wilcoxon_p |
|:--------------|-------:|-------:|---------:|----------------------:|-------------:|
| autotab_stack |      9 |      1 |       10 |                1.0003 |       0.8092 |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset           | problem    | metric   |   autotab |   autotab_stack | best          |
|:------------------|:-----------|:---------|----------:|----------------:|:--------------|
| adult             | binary     | roc_auc  |    0.0746 |          0.0748 | autotab       |
| blood-transfusion | binary     | roc_auc  |    0.2298 |          0.2281 | autotab_stack |
| churn             | binary     | roc_auc  |    0.0744 |          0.0740 | autotab_stack |
| credit-g          | binary     | roc_auc  |    0.1896 |          0.1880 | autotab_stack |
| diabetes          | binary     | roc_auc  |    0.1680 |          0.1676 | autotab_stack |
| kc1               | binary     | roc_auc  |    0.1553 |          0.1600 | autotab       |
| phoneme           | binary     | roc_auc  |    0.0322 |          0.0326 | autotab       |
| qsar-biodeg       | binary     | roc_auc  |    0.0643 |          0.0630 | autotab_stack |
| car               | multiclass | log_loss |    0.0323 |          0.0323 | autotab       |
| cmc               | multiclass | log_loss |    0.9179 |          0.9183 | autotab       |
| satimage          | multiclass | log_loss |    0.2217 |          0.2232 | autotab       |
| segment           | multiclass | log_loss |    0.0647 |          0.0637 | autotab_stack |
| splice            | multiclass | log_loss |    0.1018 |          0.1022 | autotab       |
| vehicle           | multiclass | log_loss |    0.4314 |          0.4326 | autotab       |
| cpu_act           | regression | rmse     |    2.1965 |          2.1902 | autotab_stack |
| elevators         | regression | rmse     |    0.0020 |          0.0020 | autotab_stack |
| kin8nm            | regression | rmse     |    0.0994 |          0.0991 | autotab_stack |
| mercedes          | regression | rmse     |    8.4457 |          8.4387 | autotab_stack |
| moneyball         | regression | rmse     |   20.6344 |         20.7105 | autotab       |
| wine-quality      | regression | rmse     |    0.6012 |          0.6021 | autotab       |