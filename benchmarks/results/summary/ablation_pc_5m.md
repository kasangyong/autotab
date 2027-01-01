# Ablation: autotab components

Sanity check, max |replayed shipped - pred.npy| error: 1.29e-02

Tasks: 60 datasets, 180 dataset×seed runs per system

## Overall (rank 1 = best)

| system       |   mean_rank |   failures |   median_fit_s |   max_fit_s |
|:-------------|------------:|-----------:|---------------:|------------:|
| full         |        2.84 |          0 |              0 |           0 |
| avg_top5     |        4.72 |          0 |              0 |           0 |
| best_single  |        4.28 |          0 |              0 |           0 |
| gbdt_only    |        3.79 |          0 |              0 |           0 |
| lgbm_bagged  |        6.49 |          0 |              0 |           0 |
| lgbm_default |        7.58 |          0 |              0 |           0 |
| no_hpo       |        3.25 |          0 |              0 |           0 |
| shipped      |        3.04 |          0 |              0 |           0 |

## full vs each system (per-dataset mean error over seeds)

| vs           |   wins |   ties |   losses |   error_ratio_geomean |   error_ratio_median |   wilcoxon_p |   wilcoxon_p_log_ratio |
|:-------------|-------:|-------:|---------:|----------------------:|---------------------:|-------------:|-----------------------:|
| avg_top5     |     53 |      0 |        7 |                0.8536 |               0.9822 |       0      |                 0      |
| best_single  |     44 |      2 |       14 |                0.9747 |               0.9861 |       0      |                 0      |
| gbdt_only    |     33 |     13 |       14 |                0.8715 |               0.9977 |       0.0007 |                 0.0003 |
| lgbm_bagged  |     56 |      0 |        4 |                0.761  |               0.9304 |       0      |                 0      |
| lgbm_default |     58 |      0 |        2 |                0.6898 |               0.8547 |       0      |                 0      |
| no_hpo       |     36 |      4 |       20 |                0.9978 |               0.9994 |       0.0653 |                 0.1706 |
| shipped      |     14 |     37 |        9 |                0.9969 |               1      |       0.2238 |                 0.1283 |

error_ratio_geomean < 1 means the reference has lower error on average.

## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)

| dataset               | problem    | metric   |        full |    avg_top5 |   best_single |   gbdt_only |   lgbm_bagged |   lgbm_default |      no_hpo |     shipped | best        |
|:----------------------|:-----------|:---------|------------:|------------:|--------------:|------------:|--------------:|---------------:|------------:|------------:|:------------|
| adult                 | binary     | roc_auc  |      0.0732 |      0.0735 |        0.0732 |      0.0732 |        0.0751 |         0.0765 |      0.0737 |      0.0732 | best_single |
| bank-marketing        | binary     | roc_auc  |      0.0677 |      0.0693 |        0.0697 |      0.0686 |        0.0719 |         0.0738 |      0.0677 |      0.0678 | no_hpo      |
| blood-transfusion     | binary     | roc_auc  |      0.2393 |      0.2472 |        0.2456 |      0.2476 |        0.2495 |         0.2797 |      0.2253 |      0.2398 | no_hpo      |
| churn                 | binary     | roc_auc  |      0.0732 |      0.0769 |        0.0775 |      0.0760 |        0.0803 |         0.0783 |      0.0745 |      0.0753 | full        |
| climate-crashes       | binary     | roc_auc  |      0.0224 |      0.0259 |        0.0254 |      0.0200 |        0.0319 |         0.0322 |      0.0163 |      0.0190 | no_hpo      |
| credit-approval       | binary     | roc_auc  |      0.0469 |      0.0494 |        0.0487 |      0.0467 |        0.0515 |         0.0530 |      0.0449 |      0.0466 | no_hpo      |
| credit-g              | binary     | roc_auc  |      0.1904 |      0.1962 |        0.1965 |      0.1919 |        0.2143 |         0.2258 |      0.1878 |      0.1918 | no_hpo      |
| cylinder-bands        | binary     | roc_auc  |      0.0977 |      0.0999 |        0.1032 |      0.0975 |        0.1235 |         0.1206 |      0.0991 |      0.0968 | shipped     |
| diabetes              | binary     | roc_auc  |      0.1720 |      0.1720 |        0.1742 |      0.1720 |        0.1736 |         0.1988 |      0.1663 |      0.1720 | no_hpo      |
| dresses-sales         | binary     | roc_auc  |      0.3614 |      0.3709 |        0.3689 |      0.3600 |        0.3923 |         0.4179 |      0.3566 |      0.3584 | no_hpo      |
| electricity           | binary     | roc_auc  |      0.0297 |      0.0302 |        0.0312 |      0.0297 |        0.0324 |         0.0503 |      0.0297 |      0.0296 | shipped     |
| ilpd                  | binary     | roc_auc  |      0.2518 |      0.2514 |        0.2516 |      0.2575 |        0.2714 |         0.2716 |      0.2407 |      0.2511 | no_hpo      |
| jm1                   | binary     | roc_auc  |      0.2344 |      0.2444 |        0.2453 |      0.2429 |        0.2520 |         0.2560 |      0.2350 |      0.2347 | full        |
| kc1                   | binary     | roc_auc  |      0.1572 |      0.1579 |        0.1630 |      0.1596 |        0.1723 |         0.2022 |      0.1536 |      0.1581 | no_hpo      |
| kc2                   | binary     | roc_auc  |      0.1717 |      0.1737 |        0.1728 |      0.1717 |        0.1729 |         0.2164 |      0.1730 |      0.1721 | full        |
| madelon               | binary     | roc_auc  |      0.0766 |      0.0845 |        0.0819 |      0.0766 |        0.1033 |         0.1133 |      0.0767 |      0.0768 | full        |
| nomao                 | binary     | roc_auc  |      0.0053 |      0.0054 |        0.0054 |      0.0053 |        0.0058 |         0.0064 |      0.0053 |      0.0053 | full        |
| pc1                   | binary     | roc_auc  |      0.1128 |      0.1157 |        0.1175 |      0.1183 |        0.1042 |         0.1322 |      0.1124 |      0.1141 | lgbm_bagged |
| pc3                   | binary     | roc_auc  |      0.1413 |      0.1465 |        0.1465 |      0.1441 |        0.1519 |         0.1593 |      0.1407 |      0.1413 | no_hpo      |
| pc4                   | binary     | roc_auc  |      0.0566 |      0.0568 |        0.0575 |      0.0574 |        0.0709 |         0.0594 |      0.0574 |      0.0572 | full        |
| phoneme               | binary     | roc_auc  |      0.0325 |      0.0357 |        0.0322 |      0.0366 |        0.0459 |         0.0480 |      0.0324 |      0.0325 | best_single |
| qsar-biodeg           | binary     | roc_auc  |      0.0677 |      0.0717 |        0.0727 |      0.0716 |        0.0758 |         0.0753 |      0.0645 |      0.0687 | no_hpo      |
| sick                  | binary     | roc_auc  |      0.0017 |      0.0024 |        0.0023 |      0.0017 |        0.0031 |         0.0025 |      0.0020 |      0.0018 | full        |
| wilt                  | binary     | roc_auc  |      0.0049 |      0.0062 |        0.0063 |      0.0063 |        0.0064 |         0.0072 |      0.0043 |      0.0063 | no_hpo      |
| analcatdata-dmft      | multiclass | log_loss |      1.7707 |      1.7741 |        1.7736 |      1.7707 |        1.7794 |         1.9972 |      1.7716 |      1.7707 | full        |
| balance-scale         | multiclass | log_loss |      0.1990 |      0.2151 |        0.1977 |      0.1988 |        0.3432 |         0.3585 |      0.2381 |      0.1990 | best_single |
| car                   | multiclass | log_loss |      0.0291 |      0.0311 |        0.0284 |      0.0291 |        0.0281 |         0.0532 |      0.0329 |      0.0291 | lgbm_bagged |
| cmc                   | multiclass | log_loss |      0.9201 |      0.9242 |        0.9240 |      0.9201 |        0.9289 |         1.0871 |      0.9174 |      0.9201 | no_hpo      |
| cnae-9                | multiclass | log_loss |      0.1685 |      0.1960 |        0.1770 |      0.2011 |        0.5333 |         0.6040 |      0.1767 |      0.1685 | full        |
| eucalyptus            | multiclass | log_loss |      0.6854 |      0.6901 |        0.7019 |      0.6889 |        0.7362 |         0.9604 |      0.6842 |      0.6854 | no_hpo      |
| first-order-theorem   | multiclass | log_loss |      1.0721 |      1.0881 |        1.0816 |      1.0827 |        1.1005 |         1.1625 |      1.0722 |      1.0721 | full        |
| gesture-phase         | multiclass | log_loss |      0.8210 |      0.8271 |        0.8345 |      0.8240 |        0.8589 |         0.8917 |      0.8210 |      0.8210 | full        |
| jungle-chess          | multiclass | log_loss |      0.2617 |      0.2621 |        0.2616 |      0.2615 |        0.2628 |         0.2962 |      0.2631 |      0.2617 | gbdt_only   |
| mfeat-zernike         | multiclass | log_loss |      0.3691 |      0.4016 |        0.3799 |      0.4440 |        0.5581 |         0.9276 |      0.3691 |      0.3691 | full        |
| mice-protein          | multiclass | log_loss |      0.0170 |      0.0486 |        0.0170 |      0.0170 |        0.0510 |         0.0619 |      0.0170 |      0.0170 | full        |
| satimage              | multiclass | log_loss |      0.2074 |      0.2083 |        0.2119 |      0.2071 |        0.2258 |         0.2717 |      0.2078 |      0.2074 | gbdt_only   |
| segment               | multiclass | log_loss |      0.0620 |      0.0624 |        0.0650 |      0.0620 |        0.0624 |         0.0779 |      0.0623 |      0.0620 | full        |
| semeion               | multiclass | log_loss |      0.1584 |      0.1681 |        0.1631 |      0.1615 |        0.1692 |         0.1941 |      0.1599 |      0.1584 | full        |
| splice                | multiclass | log_loss |      0.0917 |      0.0921 |        0.0928 |      0.0917 |        0.1048 |         0.1113 |      0.0972 |      0.0917 | gbdt_only   |
| steel-plates          | multiclass | log_loss |      0.5114 |      0.5092 |        0.5264 |      0.5116 |        0.5288 |         0.6636 |      0.5110 |      0.5114 | avg_top5    |
| vehicle               | multiclass | log_loss |      0.4232 |      0.4291 |        0.4286 |      0.4312 |        0.4904 |         0.6027 |      0.4307 |      0.4232 | full        |
| wall-robot-navigation | multiclass | log_loss |      0.0050 |      0.0047 |        0.0049 |      0.0050 |        0.0072 |         0.0118 |      0.0057 |      0.0050 | avg_top5    |
| 2dplanes              | regression | rmse     |      1.0051 |      1.0051 |        1.0051 |      1.0051 |        1.0066 |         1.0108 |      1.0051 |      1.0051 | best_single |
| abalone               | regression | rmse     |      2.1126 |      2.1516 |        2.0997 |      2.1664 |        2.1837 |         2.2178 |      2.1148 |      2.1126 | best_single |
| brazilian-houses      | regression | rmse     |      6.6454 |   4405.6382 |        6.6454 |   7916.4229 |    17120.7593 |     15700.0741 |      6.6454 |      6.6454 | full        |
| colleges              | regression | rmse     |      0.1379 |      0.1383 |        0.1377 |      0.1377 |        0.1392 |         0.1417 |      0.1380 |      0.1379 | best_single |
| cpu-small             | regression | rmse     |      2.5429 |      2.5880 |        2.5918 |      2.5450 |        2.6981 |         2.9458 |      2.5612 |      2.5429 | full        |
| cpu_act               | regression | rmse     |      2.1100 |      2.1550 |        2.1424 |      2.1287 |        2.2937 |         2.5748 |      2.1380 |      2.1100 | full        |
| diamonds              | regression | rmse     |    526.3331 |    528.2915 |      530.8698 |    523.3744 |      550.7385 |       553.6188 |    528.4499 |    526.3331 | gbdt_only   |
| elevators             | regression | rmse     |      0.0019 |      0.0019 |        0.0019 |      0.0019 |        0.0021 |         0.0023 |      0.0019 |      0.0019 | full        |
| house-prices          | regression | rmse     |  33097.8941 |  30163.1125 |    30856.1793 |  29947.4525 |    31392.1590 |     31741.0684 |  32794.1043 |  33097.8941 | gbdt_only   |
| house-sales           | regression | rmse     | 109148.5680 | 108717.1631 |   109707.6173 | 109247.9780 |   115670.9623 |    117452.1444 | 109398.0721 | 109148.5680 | avg_top5    |
| houses                | regression | rmse     |  43970.9858 |  44264.0890 |    44352.3306 |  43970.9858 |    45205.9887 |     47617.8272 |  44093.7768 |  43970.9858 | full        |
| kin8nm                | regression | rmse     |      0.0708 |      0.0812 |        0.0705 |      0.0846 |        0.1038 |         0.1266 |      0.0708 |      0.0708 | best_single |
| mercedes              | regression | rmse     |      8.4263 |      8.4285 |        8.4202 |      8.4244 |        8.5735 |         8.8777 |      8.4314 |      8.4263 | best_single |
| moneyball             | regression | rmse     |     20.6183 |     21.1634 |       20.7514 |     21.6842 |       22.9886 |        23.3554 |     20.6361 |     20.6183 | full        |
| online-news           | regression | rmse     |   9932.4347 |   9289.3985 |     9297.4270 |   9288.9613 |     9321.9380 |      9528.2173 |  10244.1051 |   9932.4347 | gbdt_only   |
| space-ga              | regression | rmse     |      0.1012 |      0.1048 |        0.1019 |      0.1067 |        0.1082 |         0.1108 |      0.1015 |      0.1012 | full        |
| us-crime              | regression | rmse     |      0.1309 |      0.1316 |        0.1321 |      0.1314 |        0.1331 |         0.1358 |      0.1309 |      0.1309 | full        |
| wine-quality          | regression | rmse     |      0.5984 |      0.6018 |        0.6013 |      0.6023 |        0.6267 |         0.6494 |      0.5994 |      0.5984 | full        |

## Validation (OOF) vs test error, mean by metric

optimism = test error - validation error (> 0 means validation was too optimistic)

| metric   |   ensemble_val |   ensemble_test |   ensemble_optimism |   best_single_optimism |   ensemble_rel_optimism |
|:---------|---------------:|----------------:|--------------------:|-----------------------:|------------------------:|
| log_loss |         0.4353 |          0.4318 |             -0.0034 |                -0.0084 |                 -0.0725 |
| rmse     |     10628.0492 |      10928.9288 |            300.8795 |              -110.7467 |                 -0.0454 |
| roc_auc  |         0.1016 |          0.1120 |              0.0104 |                 0.0068 |                  0.0181 |

Mean models per run: 152.7, of which HPO: 136.7
