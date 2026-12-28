# Benchmark summary: meta_portfolio_pc

Tasks: 60 datasets, 180 dataset×seed runs per system

## Overall (rank 1 = best)

| system       |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:-------------|------------:|-----------:|---------------:|------------:|
| autotab_meta |        1.56 |          0 |          58.4  |       60.3  |
| autotab      |        1.44 |          0 |          58.94 |       60.23 |

## autotab_meta vs each system (per-dataset mean error over seeds)

| vs      |   wins |   ties |   losses |   error_ratio_geomean |   error_ratio_median |   wilcoxon_p |   wilcoxon_p_log_ratio |
|:--------|-------:|-------:|---------:|----------------------:|---------------------:|-------------:|-----------------------:|
| autotab |     24 |      0 |       36 |                1.0963 |               1.0016 |       0.1294 |                 0.1118 |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset               | problem    | metric   |   autotab_meta |     autotab | best         |
|:----------------------|:-----------|:---------|---------------:|------------:|:-------------|
| adult                 | binary     | roc_auc  |         0.0738 |      0.0739 | autotab_meta |
| bank-marketing        | binary     | roc_auc  |         0.0688 |      0.0684 | autotab      |
| blood-transfusion     | binary     | roc_auc  |         0.2341 |      0.2328 | autotab      |
| churn                 | binary     | roc_auc  |         0.0773 |      0.0727 | autotab      |
| climate-crashes       | binary     | roc_auc  |         0.0183 |      0.0156 | autotab      |
| credit-approval       | binary     | roc_auc  |         0.0452 |      0.0445 | autotab      |
| credit-g              | binary     | roc_auc  |         0.1928 |      0.1878 | autotab      |
| cylinder-bands        | binary     | roc_auc  |         0.0972 |      0.1027 | autotab_meta |
| diabetes              | binary     | roc_auc  |         0.1713 |      0.1712 | autotab      |
| dresses-sales         | binary     | roc_auc  |         0.3626 |      0.3615 | autotab      |
| electricity           | binary     | roc_auc  |         0.0321 |      0.0301 | autotab      |
| ilpd                  | binary     | roc_auc  |         0.2474 |      0.2435 | autotab      |
| jm1                   | binary     | roc_auc  |         0.2458 |      0.2347 | autotab      |
| kc1                   | binary     | roc_auc  |         0.1546 |      0.1560 | autotab_meta |
| kc2                   | binary     | roc_auc  |         0.1716 |      0.1718 | autotab_meta |
| madelon               | binary     | roc_auc  |         0.0813 |      0.0813 | autotab      |
| nomao                 | binary     | roc_auc  |         0.0054 |      0.0053 | autotab      |
| pc1                   | binary     | roc_auc  |         0.1164 |      0.1170 | autotab_meta |
| pc3                   | binary     | roc_auc  |         0.1461 |      0.1403 | autotab      |
| pc4                   | binary     | roc_auc  |         0.0551 |      0.0567 | autotab_meta |
| phoneme               | binary     | roc_auc  |         0.0382 |      0.0327 | autotab      |
| qsar-biodeg           | binary     | roc_auc  |         0.0667 |      0.0636 | autotab      |
| sick                  | binary     | roc_auc  |         0.0016 |      0.0017 | autotab_meta |
| wilt                  | binary     | roc_auc  |         0.0049 |      0.0046 | autotab      |
| analcatdata-dmft      | multiclass | log_loss |         1.7720 |      1.7722 | autotab_meta |
| balance-scale         | multiclass | log_loss |         0.2365 |      0.2369 | autotab_meta |
| car                   | multiclass | log_loss |         0.0406 |      0.0308 | autotab      |
| cmc                   | multiclass | log_loss |         0.9202 |      0.9195 | autotab      |
| cnae-9                | multiclass | log_loss |         0.1985 |      0.1782 | autotab      |
| eucalyptus            | multiclass | log_loss |         0.6946 |      0.6914 | autotab      |
| first-order-theorem   | multiclass | log_loss |         1.0983 |      1.0746 | autotab      |
| gesture-phase         | multiclass | log_loss |         0.8370 |      0.8420 | autotab_meta |
| jungle-chess          | multiclass | log_loss |         0.2734 |      0.2627 | autotab      |
| mfeat-zernike         | multiclass | log_loss |         0.4299 |      0.3757 | autotab      |
| mice-protein          | multiclass | log_loss |         0.0462 |      0.0475 | autotab_meta |
| satimage              | multiclass | log_loss |         0.2075 |      0.2085 | autotab_meta |
| segment               | multiclass | log_loss |         0.0680 |      0.0646 | autotab      |
| semeion               | multiclass | log_loss |         0.1612 |      0.1688 | autotab_meta |
| splice                | multiclass | log_loss |         0.0971 |      0.0971 | autotab      |
| steel-plates          | multiclass | log_loss |         0.5139 |      0.5107 | autotab      |
| vehicle               | multiclass | log_loss |         0.4356 |      0.4280 | autotab      |
| wall-robot-navigation | multiclass | log_loss |         0.0055 |      0.0064 | autotab_meta |
| 2dplanes              | regression | rmse     |         1.0052 |      1.0051 | autotab      |
| abalone               | regression | rmse     |         2.1189 |      2.1140 | autotab      |
| brazilian-houses      | regression | rmse     |       921.8031 |      6.6454 | autotab      |
| colleges              | regression | rmse     |         0.1379 |      0.1389 | autotab_meta |
| cpu-small             | regression | rmse     |         2.5311 |      2.5556 | autotab_meta |
| cpu_act               | regression | rmse     |         2.1250 |      2.1638 | autotab_meta |
| diamonds              | regression | rmse     |       531.1658 |    526.7888 | autotab      |
| elevators             | regression | rmse     |         0.0018 |      0.0019 | autotab_meta |
| house-prices          | regression | rmse     |     32377.1022 |  32454.8782 | autotab_meta |
| house-sales           | regression | rmse     |    108478.0984 | 111503.5792 | autotab_meta |
| houses                | regression | rmse     |     44335.7254 |  44156.1879 | autotab      |
| kin8nm                | regression | rmse     |         0.0706 |      0.0923 | autotab_meta |
| mercedes              | regression | rmse     |         8.4273 |      8.4371 | autotab_meta |
| moneyball             | regression | rmse     |        20.8793 |     20.6261 | autotab      |
| online-news           | regression | rmse     |      9408.4993 |  10165.2885 | autotab_meta |
| space-ga              | regression | rmse     |         0.1018 |      0.1022 | autotab_meta |
| us-crime              | regression | rmse     |         0.1309 |      0.1309 | autotab      |
| wine-quality          | regression | rmse     |         0.6057 |      0.5997 | autotab      |