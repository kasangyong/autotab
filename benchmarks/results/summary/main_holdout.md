# Benchmark summary: main_holdout

Tasks: 40 datasets, 120 dataset×seed runs per system

## Overall (rank 1 = best)

| system           |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:-----------------|------------:|-----------:|---------------:|------------:|
| autotab          |        1.38 |          0 |          60    |      109.61 |
| autogluon_medium |        2.47 |          0 |          65.09 |      130.5  |
| flaml            |        3.03 |          0 |          61.58 |      303.42 |
| lgbm_default     |        3.12 |          0 |           0.66 |        6.81 |

## autotab vs each system (per-dataset mean error over seeds)

| vs               |   wins |   ties |   losses |   error_ratio_geomean |   wilcoxon_p |
|:-----------------|-------:|-------:|---------:|----------------------:|-------------:|
| autogluon_medium |     35 |      0 |        5 |                0.6378 |            0 |
| flaml            |     38 |      0 |        2 |                0.6685 |            0 |
| lgbm_default     |     37 |      0 |        3 |                0.6884 |            0 |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset               | problem    | metric   |     autotab |   autogluon_medium |       flaml |   lgbm_default | best             |
|:----------------------|:-----------|:---------|------------:|-------------------:|------------:|---------------:|:-----------------|
| bank-marketing        | binary     | roc_auc  |      0.0691 |             0.0694 |      0.0866 |         0.0738 | autotab          |
| climate-crashes       | binary     | roc_auc  |      0.0154 |             0.0239 |      0.0454 |         0.0322 | autotab          |
| credit-approval       | binary     | roc_auc  |      0.0451 |             0.0492 |      0.0574 |         0.0530 | autotab          |
| cylinder-bands        | binary     | roc_auc  |      0.1029 |             0.1251 |      0.1309 |         0.1206 | autotab          |
| dresses-sales         | binary     | roc_auc  |      0.3742 |             0.4285 |      0.4199 |         0.4179 | autotab          |
| electricity           | binary     | roc_auc  |      0.0324 |             0.0667 |      0.0388 |         0.0503 | autotab          |
| ilpd                  | binary     | roc_auc  |      0.2438 |             0.2420 |      0.2703 |         0.2716 | autogluon_medium |
| jm1                   | binary     | roc_auc  |      0.2354 |             0.2444 |      0.2662 |         0.2560 | autotab          |
| kc2                   | binary     | roc_auc  |      0.1691 |             0.1947 |      0.1714 |         0.2164 | autotab          |
| madelon               | binary     | roc_auc  |      0.0883 |             0.1060 |      0.1122 |         0.1133 | autotab          |
| nomao                 | binary     | roc_auc  |      0.0055 |             0.0129 |      0.0059 |         0.0064 | autotab          |
| pc1                   | binary     | roc_auc  |      0.1116 |             0.1276 |      0.1434 |         0.1322 | autotab          |
| pc3                   | binary     | roc_auc  |      0.1411 |             0.1607 |      0.1920 |         0.1593 | autotab          |
| pc4                   | binary     | roc_auc  |      0.0579 |             0.0796 |      0.0715 |         0.0594 | autotab          |
| sick                  | binary     | roc_auc  |      0.0021 |             0.0027 |      0.0039 |         0.0025 | autotab          |
| wilt                  | binary     | roc_auc  |      0.0049 |             0.0067 |      0.0052 |         0.0072 | autotab          |
| analcatdata-dmft      | multiclass | log_loss |      1.7724 |             1.7785 |      1.7816 |         1.9972 | autotab          |
| balance-scale         | multiclass | log_loss |      0.2492 |             0.1370 |      0.3072 |         0.3585 | autogluon_medium |
| cnae-9                | multiclass | log_loss |      0.1815 |             0.3060 |      0.3935 |         0.6040 | autotab          |
| eucalyptus            | multiclass | log_loss |      0.6985 |             0.7177 |      0.7766 |         0.9604 | autotab          |
| first-order-theorem   | multiclass | log_loss |      1.0783 |             1.1071 |      1.1384 |         1.1625 | autotab          |
| gesture-phase         | multiclass | log_loss |      0.8764 |             0.9419 |      0.9618 |         0.8917 | autotab          |
| jungle-chess          | multiclass | log_loss |      0.2640 |             0.2763 |      0.4684 |         0.2962 | autotab          |
| mfeat-zernike         | multiclass | log_loss |      0.3765 |             0.5188 |      0.4880 |         0.9276 | autotab          |
| mice-protein          | multiclass | log_loss |      0.0849 |             0.2627 |      0.0884 |         0.0619 | lgbm_default     |
| semeion               | multiclass | log_loss |      0.1698 |             0.4332 |      0.2563 |         0.1941 | autotab          |
| steel-plates          | multiclass | log_loss |      0.5305 |             0.6123 |      0.5760 |         0.6636 | autotab          |
| wall-robot-navigation | multiclass | log_loss |      0.0076 |             0.3643 |      0.0064 |         0.0118 | flaml            |
| 2dplanes              | regression | rmse     |      1.0066 |             1.0076 |      1.0087 |         1.0108 | autotab          |
| abalone               | regression | rmse     |      2.1260 |             2.1671 |      2.2038 |         2.2178 | autotab          |
| brazilian-houses      | regression | rmse     |      6.6454 |         11935.3301 |  16079.8997 |     15700.0741 | autotab          |
| colleges              | regression | rmse     |      0.1392 |             0.1399 |      0.1508 |         0.1417 | autotab          |
| cpu-small             | regression | rmse     |      2.5942 |             2.5897 |      5.1300 |         2.9458 | autogluon_medium |
| diamonds              | regression | rmse     |    531.7737 |           572.7446 |    583.0476 |       553.6188 | autotab          |
| house-prices          | regression | rmse     |  33756.9684 |         32934.4870 |  34460.6387 |     31741.0684 | lgbm_default     |
| house-sales           | regression | rmse     | 115670.9623 |        118131.2800 | 131966.0349 |    117452.1444 | autotab          |
| houses                | regression | rmse     |  44685.6675 |         44901.4072 |  92307.1619 |     47617.8272 | autotab          |
| online-news           | regression | rmse     |  10711.4802 |          9385.5694 |   9413.9129 |      9528.2173 | autogluon_medium |
| space-ga              | regression | rmse     |      0.1069 |             0.1107 |      0.1153 |         0.1108 | autotab          |
| us-crime              | regression | rmse     |      0.1323 |             0.1360 |      0.1396 |         0.1358 | autotab          |