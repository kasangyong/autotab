# Benchmark summary: meta_portfolio

Tasks: 20 datasets, 60 dataset×seed runs per system

## Overall (rank 1 = best)

| system       |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:-------------|------------:|-----------:|---------------:|------------:|
| autotab_meta |         1.6 |          0 |          58.82 |       60.39 |
| autotab      |         1.4 |          0 |          58.93 |       60.66 |

## autotab_meta vs each system (per-dataset mean error over seeds)

| vs      |   wins |   ties |   losses |   error_ratio_geomean |   wilcoxon_p |
|:--------|-------:|-------:|---------:|----------------------:|-------------:|
| autotab |      9 |      0 |       11 |                1.0315 |       0.2611 |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset           | problem    | metric   |   autotab_meta |   autotab | best         |
|:------------------|:-----------|:---------|---------------:|----------:|:-------------|
| adult             | binary     | roc_auc  |         0.0746 |    0.0746 | autotab_meta |
| blood-transfusion | binary     | roc_auc  |         0.2298 |    0.2298 | autotab_meta |
| churn             | binary     | roc_auc  |         0.0773 |    0.0744 | autotab      |
| credit-g          | binary     | roc_auc  |         0.1892 |    0.1896 | autotab_meta |
| diabetes          | binary     | roc_auc  |         0.1696 |    0.1680 | autotab      |
| kc1               | binary     | roc_auc  |         0.1552 |    0.1553 | autotab_meta |
| phoneme           | binary     | roc_auc  |         0.0393 |    0.0322 | autotab      |
| qsar-biodeg       | binary     | roc_auc  |         0.0662 |    0.0643 | autotab      |
| car               | multiclass | log_loss |         0.0482 |    0.0323 | autotab      |
| cmc               | multiclass | log_loss |         0.9197 |    0.9179 | autotab      |
| satimage          | multiclass | log_loss |         0.2101 |    0.2217 | autotab_meta |
| segment           | multiclass | log_loss |         0.0711 |    0.0647 | autotab      |
| splice            | multiclass | log_loss |         0.0999 |    0.1018 | autotab_meta |
| vehicle           | multiclass | log_loss |         0.4350 |    0.4314 | autotab      |
| cpu_act           | regression | rmse     |         2.1199 |    2.1965 | autotab_meta |
| elevators         | regression | rmse     |         0.0020 |    0.0020 | autotab_meta |
| kin8nm            | regression | rmse     |         0.0894 |    0.0994 | autotab_meta |
| mercedes          | regression | rmse     |         8.4894 |    8.4457 | autotab      |
| moneyball         | regression | rmse     |        21.8169 |   20.6344 | autotab      |
| wine-quality      | regression | rmse     |         0.6089 |    0.6012 | autotab      |