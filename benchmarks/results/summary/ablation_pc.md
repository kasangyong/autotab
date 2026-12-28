# Ablation: autotab components

Sanity check, max |replayed shipped - pred.npy| error: 8.01e-03

Tasks: 60 datasets, 180 dataset×seed runs per system

## Overall (rank 1 = best)

| system       |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:-------------|------------:|-----------:|---------------:|------------:|
| full         |        2.85 |          0 |              0 |           0 |
| avg_top5     |        5.09 |          0 |              0 |           0 |
| best_single  |        4.47 |          0 |              0 |           0 |
| gbdt_only    |        3.94 |          0 |              0 |           0 |
| lgbm_bagged  |        6.19 |          0 |              0 |           0 |
| lgbm_default |        7.54 |          0 |              0 |           0 |
| no_hpo       |        2.91 |          0 |              0 |           0 |
| shipped      |        3    |          0 |              0 |           0 |

## full vs each system (per-dataset mean error over seeds)

| vs           |   wins |   ties |   losses |   error_ratio_geomean |   error_ratio_median |   wilcoxon_p |
|:-------------|-------:|-------:|---------:|----------------------:|---------------------:|-------------:|
| avg_top5     |     55 |      0 |        5 |                0.8321 |               0.9796 |       0      |
| best_single  |     49 |      1 |       10 |                0.9632 |               0.9875 |       0      |
| gbdt_only    |     37 |     12 |       11 |                0.8582 |               0.9921 |       0.0002 |
| lgbm_bagged  |     55 |      0 |        5 |                0.7832 |               0.9369 |       0      |
| lgbm_default |     58 |      0 |        2 |                0.7099 |               0.861  |       0      |
| no_hpo       |     17 |     31 |       12 |                0.9976 |               1      |       0.5666 |
| shipped      |     15 |     36 |        9 |                0.9973 |               1      |       0.2301 |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset               | problem    | metric   |        full |    avg_top5 |   best_single |   gbdt_only |   lgbm_bagged |   lgbm_default |      no_hpo |     shipped | best        |
|:----------------------|:-----------|:---------|------------:|------------:|--------------:|------------:|--------------:|---------------:|------------:|------------:|:------------|
| adult                 | binary     | roc_auc  |      0.0740 |      0.0743 |        0.0740 |      0.0740 |        0.0751 |         0.0765 |      0.0740 |      0.0739 | shipped     |
| bank-marketing        | binary     | roc_auc  |      0.0684 |      0.0693 |        0.0709 |      0.0700 |        0.0719 |         0.0738 |      0.0684 |      0.0686 | full        |
| blood-transfusion     | binary     | roc_auc  |      0.2331 |      0.2506 |        0.2529 |      0.2485 |        0.2495 |         0.2797 |      0.2253 |      0.2330 | no_hpo      |
| churn                 | binary     | roc_auc  |      0.0730 |      0.0766 |        0.0785 |      0.0776 |        0.0803 |         0.0783 |      0.0745 |      0.0765 | full        |
| climate-crashes       | binary     | roc_auc  |      0.0156 |      0.0204 |        0.0227 |      0.0192 |        0.0319 |         0.0322 |      0.0167 |      0.0167 | full        |
| credit-approval       | binary     | roc_auc  |      0.0445 |      0.0451 |        0.0449 |      0.0445 |        0.0515 |         0.0530 |      0.0449 |      0.0449 | full        |
| credit-g              | binary     | roc_auc  |      0.1878 |      0.1917 |        0.1982 |      0.1897 |        0.2143 |         0.2258 |      0.1878 |      0.1875 | shipped     |
| cylinder-bands        | binary     | roc_auc  |      0.1027 |      0.1031 |        0.1108 |      0.1044 |        0.1235 |         0.1206 |      0.1027 |      0.1018 | shipped     |
| diabetes              | binary     | roc_auc  |      0.1711 |      0.1710 |        0.1706 |      0.1711 |        0.1736 |         0.1988 |      0.1663 |      0.1713 | no_hpo      |
| dresses-sales         | binary     | roc_auc  |      0.3615 |      0.3708 |        0.3688 |      0.3649 |        0.3923 |         0.4179 |      0.3566 |      0.3628 | no_hpo      |
| electricity           | binary     | roc_auc  |      0.0301 |      0.0311 |        0.0310 |      0.0301 |        0.0324 |         0.0503 |      0.0301 |      0.0299 | shipped     |
| ilpd                  | binary     | roc_auc  |      0.2428 |      0.2492 |        0.2529 |      0.2547 |        0.2714 |         0.2716 |      0.2407 |      0.2421 | no_hpo      |
| jm1                   | binary     | roc_auc  |      0.2347 |      0.2372 |        0.2489 |      0.2439 |        0.2520 |         0.2560 |      0.2350 |      0.2350 | full        |
| kc1                   | binary     | roc_auc  |      0.1559 |      0.1581 |        0.1628 |      0.1587 |        0.1723 |         0.2022 |      0.1536 |      0.1562 | no_hpo      |
| kc2                   | binary     | roc_auc  |      0.1715 |      0.1702 |        0.1710 |      0.1715 |        0.1729 |         0.2164 |      0.1730 |      0.1721 | avg_top5    |
| madelon               | binary     | roc_auc  |      0.0813 |      0.0892 |        0.0852 |      0.0813 |        0.1033 |         0.1133 |      0.0813 |      0.0811 | shipped     |
| nomao                 | binary     | roc_auc  |      0.0053 |      0.0054 |        0.0056 |      0.0054 |        0.0058 |         0.0064 |      0.0053 |      0.0053 | full        |
| pc1                   | binary     | roc_auc  |      0.1166 |      0.1181 |        0.1205 |      0.1207 |        0.1042 |         0.1322 |      0.1124 |      0.1170 | lgbm_bagged |
| pc3                   | binary     | roc_auc  |      0.1404 |      0.1435 |        0.1431 |      0.1454 |        0.1519 |         0.1593 |      0.1407 |      0.1409 | full        |
| pc4                   | binary     | roc_auc  |      0.0567 |      0.0566 |        0.0572 |      0.0581 |        0.0709 |         0.0594 |      0.0574 |      0.0568 | avg_top5    |
| phoneme               | binary     | roc_auc  |      0.0327 |      0.0376 |        0.0322 |      0.0393 |        0.0459 |         0.0480 |      0.0324 |      0.0323 | best_single |
| qsar-biodeg           | binary     | roc_auc  |      0.0636 |      0.0702 |        0.0724 |      0.0702 |        0.0758 |         0.0753 |      0.0645 |      0.0634 | shipped     |
| sick                  | binary     | roc_auc  |      0.0017 |      0.0024 |        0.0027 |      0.0017 |        0.0031 |         0.0025 |      0.0020 |      0.0017 | full        |
| wilt                  | binary     | roc_auc  |      0.0045 |      0.0064 |        0.0063 |      0.0061 |        0.0064 |         0.0072 |      0.0043 |      0.0047 | no_hpo      |
| analcatdata-dmft      | multiclass | log_loss |      1.7718 |      1.7727 |        1.7735 |      1.7718 |        1.7794 |         1.9972 |      1.7716 |      1.7718 | no_hpo      |
| balance-scale         | multiclass | log_loss |      0.2368 |      0.2462 |        0.2358 |      0.2366 |        0.3432 |         0.3585 |      0.2381 |      0.2368 | best_single |
| car                   | multiclass | log_loss |      0.0308 |      0.0350 |        0.0329 |      0.0308 |        0.0281 |         0.0532 |      0.0308 |      0.0308 | lgbm_bagged |
| cmc                   | multiclass | log_loss |      0.9195 |      0.9207 |        0.9240 |      0.9195 |        0.9289 |         1.0871 |      0.9174 |      0.9195 | no_hpo      |
| cnae-9                | multiclass | log_loss |      0.1782 |      0.2294 |        0.1790 |      0.2449 |        0.5333 |         0.6040 |      0.1782 |      0.1782 | full        |
| eucalyptus            | multiclass | log_loss |      0.6914 |      0.7061 |        0.7012 |      0.6967 |        0.7362 |         0.9604 |      0.6914 |      0.6914 | full        |
| first-order-theorem   | multiclass | log_loss |      1.0746 |      1.0931 |        1.0963 |      1.0888 |        1.1005 |         1.1625 |      1.0746 |      1.0746 | full        |
| gesture-phase         | multiclass | log_loss |      0.8420 |      0.8626 |        0.8478 |      0.8484 |        0.8589 |         0.8917 |      0.8420 |      0.8420 | full        |
| jungle-chess          | multiclass | log_loss |      0.2627 |      0.2712 |        0.2628 |      0.2627 |        0.2628 |         0.2962 |      0.2627 |      0.2627 | full        |
| mfeat-zernike         | multiclass | log_loss |      0.3757 |      0.5347 |        0.3799 |      0.5388 |        0.5581 |         0.9276 |      0.3757 |      0.3757 | full        |
| mice-protein          | multiclass | log_loss |      0.0475 |      0.1641 |        0.0510 |      0.0514 |        0.0510 |         0.0619 |      0.0475 |      0.0475 | full        |
| satimage              | multiclass | log_loss |      0.2085 |      0.2115 |        0.2125 |      0.2086 |        0.2258 |         0.2717 |      0.2085 |      0.2085 | full        |
| segment               | multiclass | log_loss |      0.0646 |      0.0691 |        0.0624 |      0.0645 |        0.0624 |         0.0779 |      0.0646 |      0.0646 | best_single |
| semeion               | multiclass | log_loss |      0.1688 |      0.2175 |        0.1692 |      0.1735 |        0.1692 |         0.1941 |      0.1688 |      0.1688 | full        |
| splice                | multiclass | log_loss |      0.0971 |      0.1013 |        0.0970 |      0.0970 |        0.1048 |         0.1113 |      0.0972 |      0.0971 | gbdt_only   |
| steel-plates          | multiclass | log_loss |      0.5107 |      0.5229 |        0.5264 |      0.5114 |        0.5288 |         0.6636 |      0.5107 |      0.5107 | full        |
| vehicle               | multiclass | log_loss |      0.4280 |      0.4419 |        0.4455 |      0.4377 |        0.4904 |         0.6027 |      0.4307 |      0.4280 | full        |
| wall-robot-navigation | multiclass | log_loss |      0.0064 |      0.0079 |        0.0069 |      0.0064 |        0.0072 |         0.0118 |      0.0064 |      0.0064 | full        |
| 2dplanes              | regression | rmse     |      1.0051 |      1.0052 |        1.0051 |      1.0051 |        1.0066 |         1.0108 |      1.0051 |      1.0051 | full        |
| abalone               | regression | rmse     |      2.1140 |      2.1525 |        2.0997 |      2.1688 |        2.1837 |         2.2178 |      2.1148 |      2.1140 | best_single |
| brazilian-houses      | regression | rmse     |      6.6454 |   4636.8920 |        6.6454 |   8712.9723 |    17120.7593 |     15700.0741 |      6.6454 |      6.6454 | full        |
| colleges              | regression | rmse     |      0.1389 |      0.1399 |        0.1409 |      0.1389 |        0.1392 |         0.1417 |      0.1389 |      0.1389 | gbdt_only   |
| cpu-small             | regression | rmse     |      2.5556 |      2.5629 |        2.6556 |      2.5577 |        2.6981 |         2.9458 |      2.5607 |      2.5556 | full        |
| cpu_act               | regression | rmse     |      2.1638 |      2.1658 |        2.2757 |      2.1964 |        2.2937 |         2.5748 |      2.1638 |      2.1638 | full        |
| diamonds              | regression | rmse     |    526.7888 |    529.8422 |      531.7737 |    525.0661 |      550.7385 |       553.6188 |    526.7888 |    526.7888 | gbdt_only   |
| elevators             | regression | rmse     |      0.0019 |      0.0020 |        0.0019 |      0.0019 |        0.0021 |         0.0023 |      0.0019 |      0.0019 | gbdt_only   |
| house-prices          | regression | rmse     |  32454.8782 |  31139.3817 |    29217.5078 |  29712.5364 |    31392.1590 |     31741.0684 |  32454.8782 |  32454.8782 | best_single |
| house-sales           | regression | rmse     | 111503.5792 | 113207.5727 |   114779.0391 | 111390.2371 |   115670.9623 |    117452.1444 | 111503.5792 | 111503.5792 | gbdt_only   |
| houses                | regression | rmse     |  44156.1879 |  44737.8142 |    44649.0898 |  44156.1879 |    45205.9887 |     47617.8272 |  44156.1879 |  44156.1879 | full        |
| kin8nm                | regression | rmse     |      0.0923 |      0.0992 |        0.0926 |      0.0923 |        0.1038 |         0.1266 |      0.0923 |      0.0923 | full        |
| mercedes              | regression | rmse     |      8.4371 |      8.4881 |        8.4328 |      8.4356 |        8.5735 |         8.8777 |      8.4371 |      8.4371 | best_single |
| moneyball             | regression | rmse     |     20.6261 |     20.9697 |       20.7514 |     21.7132 |       22.9886 |        23.3554 |     20.6261 |     20.6261 | full        |
| online-news           | regression | rmse     |  10165.2885 |   9289.2686 |     9301.9374 |   9291.1369 |     9321.9380 |      9528.2173 |  10346.2809 |  10165.2885 | avg_top5    |
| space-ga              | regression | rmse     |      0.1022 |      0.1056 |        0.1031 |      0.1070 |        0.1082 |         0.1108 |      0.1024 |      0.1022 | full        |
| us-crime              | regression | rmse     |      0.1309 |      0.1321 |        0.1318 |      0.1316 |        0.1331 |         0.1358 |      0.1309 |      0.1309 | full        |
| wine-quality          | regression | rmse     |      0.5997 |      0.6031 |        0.6008 |      0.6062 |        0.6267 |         0.6494 |      0.5997 |      0.5997 | no_hpo      |

## Validation (OOF) vs test error, mean by metric

optimism = test error - validation error (> 0 means validation was too optimistic)

| metric   |   ensemble_val |   ensemble_test |   ensemble_optimism |   best_single_optimism |   ensemble_rel_optimism |
|:---------|---------------:|----------------:|--------------------:|-----------------------:|------------------------:|
| log_loss |         0.4448 |          0.4397 |             -0.0051 |                -0.0123 |                 -0.0658 |
| rmse     |     10867.3746 |      11047.2964 |            179.9218 |              -169.3315 |                 -0.0453 |
| roc_auc  |         0.1057 |          0.1112 |              0.0056 |                 0.0034 |                 -0.0537 |

Mean models per run: 29.9, of which HPO: 16.2
