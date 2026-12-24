# Benchmark summary: final_vs_v2a

Tasks: 20 datasets, 60 dataset×seed runs per system

## Overall (rank 1 = best)

| system      |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:------------|------------:|-----------:|---------------:|------------:|
| autotab     |        1.45 |          0 |          58.93 |       60.66 |
| autotab_v2a |        1.55 |          0 |          59.12 |       61.55 |

## autotab vs each system (per-dataset mean error over seeds)

| vs          |   wins |   ties |   losses |   error_ratio_geomean |   wilcoxon_p |
|:------------|-------:|-------:|---------:|----------------------:|-------------:|
| autotab_v2a |     10 |      4 |        6 |                0.9981 |       0.5014 |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset           | problem    | metric   |   autotab |   autotab_v2a | best        |
|:------------------|:-----------|:---------|----------:|--------------:|:------------|
| adult             | binary     | roc_auc  |    0.0746 |        0.0746 | autotab     |
| blood-transfusion | binary     | roc_auc  |    0.2298 |        0.2337 | autotab     |
| churn             | binary     | roc_auc  |    0.0744 |        0.0744 | autotab     |
| credit-g          | binary     | roc_auc  |    0.1896 |        0.1889 | autotab_v2a |
| diabetes          | binary     | roc_auc  |    0.1680 |        0.1692 | autotab     |
| kc1               | binary     | roc_auc  |    0.1553 |        0.1553 | autotab_v2a |
| phoneme           | binary     | roc_auc  |    0.0322 |        0.0322 | autotab     |
| qsar-biodeg       | binary     | roc_auc  |    0.0643 |        0.0643 | autotab     |
| car               | multiclass | log_loss |    0.0323 |        0.0323 | autotab     |
| cmc               | multiclass | log_loss |    0.9179 |        0.9177 | autotab_v2a |
| satimage          | multiclass | log_loss |    0.2217 |        0.2217 | autotab     |
| segment           | multiclass | log_loss |    0.0647 |        0.0647 | autotab     |
| splice            | multiclass | log_loss |    0.1018 |        0.1018 | autotab     |
| vehicle           | multiclass | log_loss |    0.4314 |        0.4352 | autotab     |
| cpu_act           | regression | rmse     |    2.1965 |        2.1955 | autotab_v2a |
| elevators         | regression | rmse     |    0.0020 |        0.0020 | autotab     |
| kin8nm            | regression | rmse     |    0.0994 |        0.0995 | autotab     |
| mercedes          | regression | rmse     |    8.4457 |        8.4451 | autotab_v2a |
| moneyball         | regression | rmse     |   20.6344 |       20.7737 | autotab     |
| wine-quality      | regression | rmse     |    0.6012 |        0.6011 | autotab_v2a |