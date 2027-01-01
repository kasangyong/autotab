# Benchmark summary: main_all_pc_5m

Tasks: 60 datasets, 180 dataset×seed runs per system

## Overall (rank 1 = best)

| system              |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:--------------------|------------:|-----------:|---------------:|------------:|
| autotab_5m          |        1.37 |          0 |         289.21 |      301.69 |
| autogluon_medium_5m |        1.63 |          0 |          57.11 |      304.59 |

## autotab_5m vs each system (per-dataset mean error over seeds)

| vs                  |   wins |   ties |   losses |   error_ratio_geomean |   error_ratio_median |   wilcoxon_p |   wilcoxon_p_log_ratio |
|:--------------------|-------:|-------:|---------:|----------------------:|---------------------:|-------------:|-----------------------:|
| autogluon_medium_5m |     42 |      0 |       18 |                0.8351 |               0.9843 |       0.0027 |                 0.0148 |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset               | problem    | metric   |   autotab_5m |   autogluon_medium_5m | best                |
|:----------------------|:-----------|:---------|-------------:|----------------------:|:--------------------|
| adult                 | binary     | roc_auc  |       0.0732 |                0.0744 | autotab_5m          |
| bank-marketing        | binary     | roc_auc  |       0.0677 |                0.0688 | autotab_5m          |
| blood-transfusion     | binary     | roc_auc  |       0.2391 |                0.2290 | autogluon_medium_5m |
| churn                 | binary     | roc_auc  |       0.0751 |                0.0685 | autogluon_medium_5m |
| climate-crashes       | binary     | roc_auc  |       0.0224 |                0.0298 | autotab_5m          |
| credit-approval       | binary     | roc_auc  |       0.0469 |                0.0454 | autogluon_medium_5m |
| credit-g              | binary     | roc_auc  |       0.1907 |                0.1870 | autogluon_medium_5m |
| cylinder-bands        | binary     | roc_auc  |       0.0977 |                0.1254 | autotab_5m          |
| diabetes              | binary     | roc_auc  |       0.1725 |                0.1688 | autogluon_medium_5m |
| dresses-sales         | binary     | roc_auc  |       0.3572 |                0.3687 | autotab_5m          |
| electricity           | binary     | roc_auc  |       0.0297 |                0.0324 | autotab_5m          |
| ilpd                  | binary     | roc_auc  |       0.2515 |                0.2438 | autogluon_medium_5m |
| jm1                   | binary     | roc_auc  |       0.2343 |                0.2417 | autotab_5m          |
| kc1                   | binary     | roc_auc  |       0.1572 |                0.1651 | autotab_5m          |
| kc2                   | binary     | roc_auc  |       0.1717 |                0.1914 | autotab_5m          |
| madelon               | binary     | roc_auc  |       0.0766 |                0.0872 | autotab_5m          |
| nomao                 | binary     | roc_auc  |       0.0053 |                0.0054 | autotab_5m          |
| pc1                   | binary     | roc_auc  |       0.1128 |                0.1163 | autotab_5m          |
| pc3                   | binary     | roc_auc  |       0.1413 |                0.1594 | autotab_5m          |
| pc4                   | binary     | roc_auc  |       0.0565 |                0.0669 | autotab_5m          |
| phoneme               | binary     | roc_auc  |       0.0325 |                0.0379 | autotab_5m          |
| qsar-biodeg           | binary     | roc_auc  |       0.0686 |                0.0636 | autogluon_medium_5m |
| sick                  | binary     | roc_auc  |       0.0017 |                0.0037 | autotab_5m          |
| wilt                  | binary     | roc_auc  |       0.0059 |                0.0056 | autogluon_medium_5m |
| analcatdata-dmft      | multiclass | log_loss |       1.7709 |                1.7761 | autotab_5m          |
| balance-scale         | multiclass | log_loss |       0.1990 |                0.1370 | autogluon_medium_5m |
| car                   | multiclass | log_loss |       0.0291 |                0.0318 | autotab_5m          |
| cmc                   | multiclass | log_loss |       0.9202 |                0.9325 | autotab_5m          |
| cnae-9                | multiclass | log_loss |       0.1685 |                0.1809 | autotab_5m          |
| eucalyptus            | multiclass | log_loss |       0.6854 |                0.6728 | autogluon_medium_5m |
| first-order-theorem   | multiclass | log_loss |       1.0721 |                1.0935 | autotab_5m          |
| gesture-phase         | multiclass | log_loss |       0.8210 |                0.8226 | autotab_5m          |
| jungle-chess          | multiclass | log_loss |       0.2617 |                0.2124 | autogluon_medium_5m |
| mfeat-zernike         | multiclass | log_loss |       0.3691 |                0.3281 | autogluon_medium_5m |
| mice-protein          | multiclass | log_loss |       0.0170 |                0.0222 | autotab_5m          |
| satimage              | multiclass | log_loss |       0.2074 |                0.2067 | autogluon_medium_5m |
| segment               | multiclass | log_loss |       0.0620 |                0.0730 | autotab_5m          |
| semeion               | multiclass | log_loss |       0.1584 |                0.1445 | autogluon_medium_5m |
| splice                | multiclass | log_loss |       0.0917 |                0.1094 | autotab_5m          |
| steel-plates          | multiclass | log_loss |       0.5114 |                0.5296 | autotab_5m          |
| vehicle               | multiclass | log_loss |       0.4232 |                0.3908 | autogluon_medium_5m |
| wall-robot-navigation | multiclass | log_loss |       0.0050 |                0.0211 | autotab_5m          |
| 2dplanes              | regression | rmse     |       1.0051 |                1.0074 | autotab_5m          |
| abalone               | regression | rmse     |       2.1126 |                2.1136 | autotab_5m          |
| brazilian-houses      | regression | rmse     |       6.6454 |            10505.5221 | autotab_5m          |
| colleges              | regression | rmse     |       0.1379 |                0.1414 | autotab_5m          |
| cpu-small             | regression | rmse     |       2.5429 |                2.5724 | autotab_5m          |
| cpu_act               | regression | rmse     |       2.1100 |                2.2081 | autotab_5m          |
| diamonds              | regression | rmse     |     526.3331 |              528.4663 | autotab_5m          |
| elevators             | regression | rmse     |       0.0019 |                0.0018 | autogluon_medium_5m |
| house-prices          | regression | rmse     |   33097.8941 |            34057.9474 | autotab_5m          |
| house-sales           | regression | rmse     |  109148.5680 |           112280.5266 | autotab_5m          |
| houses                | regression | rmse     |   43970.9858 |            44196.1347 | autotab_5m          |
| kin8nm                | regression | rmse     |       0.0708 |                0.0686 | autogluon_medium_5m |
| mercedes              | regression | rmse     |       8.4263 |                8.4800 | autotab_5m          |
| moneyball             | regression | rmse     |      20.6183 |               21.5165 | autotab_5m          |
| online-news           | regression | rmse     |    9932.4347 |             9330.1710 | autogluon_medium_5m |
| space-ga              | regression | rmse     |       0.1012 |                0.1014 | autotab_5m          |
| us-crime              | regression | rmse     |       0.1309 |                0.1351 | autotab_5m          |
| wine-quality          | regression | rmse     |       0.5984 |                0.6063 | autotab_5m          |