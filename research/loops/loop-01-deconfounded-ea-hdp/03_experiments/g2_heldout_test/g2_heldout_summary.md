# G2 Frozen Confirmatory Held-Out Test Report (Single-Shot, Zero Tuning)

- Frozen primary method: `SafeGate-FUGW(Frozen)` (+ decoupled `Pareto-EA`).
- Code freeze manifest: `FREEZE_MANIFEST.json`.

## 1. Track A Locked Held-Out Test Set Manifest (16 Independent Families)

| corpus   | unit_id            |   n_raw |   n_valid |   d |   pos |   pos_rate |   n_sources | fingerprint      |
|:---------|:-------------------|--------:|----------:|----:|------:|-----------:|------------:|:-----------------|
| AEEEM    | LC                 |     691 |       668 |  61 |    64 |     0.0958 |          27 | 03e0a2014eb10727 |
| JIRA     | activemq-5.0.0     |    1884 |      1884 |  65 |   293 |     0.1555 |          31 | c449dc1b19aa78f6 |
| JIRA     | derby-10.5.1.1     |    2705 |      2705 |  65 |   383 |     0.1416 |          31 | 322f2af0b868c1b7 |
| JIRA     | groovy-1_6_BETA_1  |     821 |       821 |  65 |    70 |     0.0853 |          31 | 880af5c7e53cf3c2 |
| JIRA     | hbase-0.94.0       |    1059 |      1057 |  65 |   217 |     0.2053 |          31 | f0e6b831af303ed5 |
| JIRA     | hive-0.9.0         |    1416 |      1416 |  65 |   283 |     0.1999 |          31 | a5989c99da4ec2c5 |
| JIRA     | jruby-1.1          |     731 |       731 |  65 |    87 |     0.119  |          31 | 28ef9b17d9845aca |
| JIRA     | wicket-1.3.0-beta2 |    1763 |      1763 |  65 |   130 |     0.0737 |          31 | 69125f27a29dbece |
| NASA     | MC1                |    8737 |      4625 |  38 |    68 |     0.0147 |          21 | 4627d011e986d0a4 |
| NASA     | PC2                |    1493 |      1493 |  36 |    16 |     0.0107 |          21 | e70a39c6d89eaf80 |
| PROMISE  | prop-5             |    8516 |      8506 |  20 |  1299 |     0.1527 |          20 | 0e39f19191cfb3d6 |
| PROMISE  | synapse-1.2        |     256 |       255 |  20 |    86 |     0.3373 |          20 | d11c3b79a2cb78e2 |
| PROMISE  | velocity-1.6       |     229 |       227 |  20 |    78 |     0.3436 |          20 | 72e757d0ff03827d |
| PROMISE  | xerces-1.3         |     453 |       441 |  20 |    69 |     0.1565 |          20 | 444a3b5e49edd030 |
| ReLink   | Safe               |      56 |        56 |  26 |    22 |     0.3929 |          29 | aaf81d56aadc6635 |
| SOFTLAB  | ar5                |      36 |        36 |  29 |     8 |     0.2222 |          27 | 33a19b600f94b5c4 |

## 2. Track A ALL-16 Locked Held-Out Test Leaderboard (7 Unseen JIRA + 8 Legacy + Industrial prop-5)

| method                |   coverage |   MCC_SNM |   Caliper_LOC_AUC |    AUC |   MCC_SSC |   Popt |   Recall20LOC |   eIFA |    Brier |      ECE |   SplineLRT_SigPos |   Worst_MCC_SNM |   Med_ROI_SSC |
|:----------------------|-----------:|----------:|------------------:|-------:|----------:|-------:|--------------:|-------:|---------:|---------:|-------------------:|----------------:|--------------:|
| ONE                   |     1      |    0.2753 |            0.5194 | 0.7141 |    0.1733 | 0.4687 |        0.1264 | 0.0064 | nan      | nan      |             0      |          0.0942 |      235.13   |
| ManualDown            |     1      |    0.3216 |            0.5191 | 0.7811 |    0.1486 | 0.3387 |        0.0743 | 0.012  | nan      | nan      |             0.0625 |          0.1418 |      285.634  |
| ManualUp              |     1      |   -0.1708 |            0.4808 | 0.2191 |   -0.3092 | 0.6606 |        0.3379 | 0.0745 | nan      | nan      |             0.0625 |         -0.3977 |       48.4176 |
| Z-Sum                 |     1      |    0.3031 |            0.5717 | 0.7761 |    0.1742 | 0.3965 |        0.0997 | 0.0089 | nan      | nan      |             0.5    |          0.0358 |      301.154  |
| Resid-Z-Sum           |     1      |    0.1507 |            0.5727 | 0.5799 |    0.1399 | 0.5202 |        0.1533 | 0.0084 | nan      | nan      |             0.5    |         -0.0108 |      225.936  |
| CLAMI                 |     1      |    0.3159 |            0.5344 | 0.7826 |    0.2121 | 0.4029 |        0.1488 | 0.0057 |   0.3074 |   0.3157 |             0.3125 |          0.0508 |      419.425  |
| EA-Z(ManualDown)      |     1      |   -0.1664 |            0.4906 | 0.2262 |   -0.2946 | 0.6607 |        0.3466 | 0.0638 | nan      | nan      |             0.125  |         -0.3977 |       48.4176 |
| EA-Z(Z-Sum)           |     1      |   -0.1605 |            0.56   | 0.241  |   -0.282  | 0.6703 |        0.3484 | 0.0665 | nan      | nan      |             0.3125 |         -0.3057 |       52.3676 |
| EA-Z(CLAMI)           |     1      |   -0.0999 |            0.5406 | 0.3831 |   -0.1309 | 0.6511 |        0.3294 | 0.0269 | nan      | nan      |             0.3125 |         -0.3977 |       65.0609 |
| HDP-KS                |     0.7328 |    0.2883 |            0.5942 | 0.7704 |    0.1821 | 0.4057 |        0.1104 | 0.0025 |   0.129  |   0.1231 |             0.5    |          0.0337 |      561.076  |
| CCA+(LOC-align)       |     1      |    0.2897 |            0.5276 | 0.7499 |    0.1594 | 0.3908 |        0.1156 | 0.0159 |   0.1332 |   0.1233 |             0.0625 |          0.0617 |      347.061  |
| KSETE                 |     1      |    0.2527 |            0.5775 | 0.7275 |    0.1519 | 0.399  |        0.0923 | 0.0094 |   0.2296 |   0.2978 |             0.375  |          0.0337 |      301.929  |
| EMKCA                 |     1      |    0.266  |            0.5779 | 0.7253 |    0.1677 | 0.4026 |        0.092  | 0.0092 |   0.1365 |   0.1271 |             0.3125 |          0.0321 |      391.114  |
| FedCPDP-Hash          |     1      |    0.1783 |            0.5066 | 0.6024 |    0.0614 | 0.4082 |        0.1211 | 0.0496 |   0.1418 |   0.1231 |             0.25   |         -0.2626 |      261.83   |
| SafeGate-FUGW(Frozen) |     1      |    0.3032 |            0.5811 | 0.7887 |    0.1925 | 0.3719 |        0.0961 | 0.0019 |   0.1239 |   0.118  |             0.5625 |          0.1105 |      490.767  |
| Ab1_CalibratedLOC     |     1      |    0.3216 |            0.5192 | 0.781  |    0.1486 | 0.3387 |        0.0743 | 0.0124 |   0.1255 |   0.1175 |             0      |          0.1418 |      285.634  |
| Ab2_PureGW            |     1      |    0.3129 |            0.5799 | 0.7911 |    0.192  | 0.3905 |        0.106  | 0.0024 |   0.1238 |   0.119  |             0.5    |          0.0876 |      450.067  |
| Ab3_NoSafeGate        |     1      |    0.315  |            0.5795 | 0.79   |    0.1935 | 0.3815 |        0.0981 | 0.0019 |   0.1236 |   0.1157 |             0.5625 |          0.1105 |      460.707  |
| Ab4_NoDiscShrink      |     1      |    0.312  |            0.5842 | 0.7886 |    0.1857 | 0.3702 |        0.0915 | 0.0064 |   0.1252 |   0.1184 |             0.4375 |          0.1105 |      485.768  |
| Ab5_NoJointLOC        |     1      |    0.3031 |            0.581  | 0.7889 |    0.1932 | 0.3761 |        0.0963 | 0.0019 |   0.1239 |   0.1183 |             0.5625 |          0.1105 |      502.708  |

## 3. Track A UNSEEN-SCHEMA JIRA Sub-Leaderboard (7 Modern 65-Feature Projects)

| method                |   coverage |   MCC_SNM |   Caliper_LOC_AUC |    AUC |   MCC_SSC |   Popt |   Recall20LOC |   eIFA |    Brier |      ECE |   SplineLRT_SigPos |   Worst_MCC_SNM |   Med_ROI_SSC |
|:----------------------|-----------:|----------:|------------------:|-------:|----------:|-------:|--------------:|-------:|---------:|---------:|-------------------:|----------------:|--------------:|
| ONE                   |     1      |    0.3142 |            0.5166 | 0.738  |    0.2113 | 0.4903 |        0.1318 | 0.0063 | nan      | nan      |             0      |          0.1638 |       689.348 |
| ManualDown            |     1      |    0.3585 |            0.5162 | 0.7958 |    0.15   | 0.3352 |        0.0621 | 0.0218 | nan      | nan      |             0      |          0.2074 |       940.267 |
| ManualUp              |     1      |   -0.1615 |            0.4798 | 0.204  |   -0.3466 | 0.6647 |        0.3287 | 0.0281 | nan      | nan      |             0      |         -0.2011 |       116.915 |
| Z-Sum                 |     1      |    0.3519 |            0.6352 | 0.804  |    0.1666 | 0.3756 |        0.0701 | 0.0153 | nan      | nan      |             0.8571 |          0.2402 |       854.788 |
| Resid-Z-Sum           |     1      |    0.1357 |            0.6364 | 0.5751 |    0.1251 | 0.5369 |        0.1245 | 0.0126 | nan      | nan      |             0.8571 |          0.1123 |       487.333 |
| CLAMI                 |     1      |    0.3491 |            0.5441 | 0.7889 |    0.2138 | 0.3709 |        0.1291 | 0.0024 |   0.317  |   0.3306 |             0.2857 |          0.2184 |       672.636 |
| EA-Z(ManualDown)      |     1      |   -0.1539 |            0.4795 | 0.2069 |   -0.3443 | 0.6645 |        0.3287 | 0.0349 | nan      | nan      |             0.1429 |         -0.2011 |       116.915 |
| EA-Z(Z-Sum)           |     1      |   -0.1571 |            0.615  | 0.2209 |   -0.326  | 0.6764 |        0.3446 | 0.0283 | nan      | nan      |             0.4286 |         -0.2011 |       117.76  |
| EA-Z(CLAMI)           |     1      |   -0.0725 |            0.521  | 0.3841 |   -0.1252 | 0.66   |        0.3143 | 0.0075 | nan      | nan      |             0.2857 |         -0.1519 |       167.778 |
| HDP-KS                |     0.8111 |    0.3334 |            0.5667 | 0.7852 |    0.1914 | 0.3817 |        0.0842 | 0.0023 |   0.1078 |   0.0933 |             0.5714 |          0.1965 |       881.5   |
| CCA+(LOC-align)       |     1      |    0.3434 |            0.535  | 0.7865 |    0.1693 | 0.3901 |        0.0834 | 0.0044 |   0.117  |   0.0951 |             0      |          0.2184 |       651.543 |
| KSETE                 |     1      |    0.2838 |            0.5961 | 0.7527 |    0.1254 | 0.3783 |        0.0632 | 0.0165 |   0.2279 |   0.3279 |             0.2857 |          0.1681 |       734.583 |
| EMKCA                 |     1      |    0.303  |            0.5952 | 0.7381 |    0.158  | 0.3781 |        0.0682 | 0.0153 |   0.118  |   0.106  |             0.4286 |          0.2149 |       909.936 |
| FedCPDP-Hash          |     1      |    0.2596 |            0.5404 | 0.7145 |    0.1713 | 0.4166 |        0.0908 | 0.0167 |   0.1175 |   0.0789 |             0.4286 |          0.1856 |       759.914 |
| SafeGate-FUGW(Frozen) |     1      |    0.3751 |            0.6412 | 0.8113 |    0.1939 | 0.3761 |        0.0797 | 0      |   0.1021 |   0.083  |             0.8571 |          0.2402 |       854.788 |
| Ab1_CalibratedLOC     |     1      |    0.3585 |            0.5182 | 0.7959 |    0.15   | 0.3352 |        0.0621 | 0.0218 |   0.1046 |   0.0875 |             0      |          0.2074 |       940.267 |
| Ab2_PureGW            |     1      |    0.376  |            0.6453 | 0.8127 |    0.1939 | 0.3796 |        0.0784 | 0      |   0.1023 |   0.0817 |             0.8571 |          0.2402 |       854.788 |
| Ab3_NoSafeGate        |     1      |    0.3759 |            0.6422 | 0.8128 |    0.2006 | 0.3838 |        0.0822 | 0      |   0.1013 |   0.0811 |             0.8571 |          0.2402 |       881.5   |
| Ab4_NoDiscShrink      |     1      |    0.3762 |            0.6413 | 0.8126 |    0.191  | 0.3742 |        0.0759 | 0.0119 |   0.1023 |   0.0818 |             0.8571 |          0.2402 |       854.788 |
| Ab5_NoJointLOC        |     1      |    0.3749 |            0.6405 | 0.8111 |    0.195  | 0.378  |        0.0785 | 0      |   0.102  |   0.0837 |             0.8571 |          0.2402 |       854.788 |

## 4. Track A Legacy + Industrial Proprietary Sub-Leaderboard (9 Projects)

| method                |   coverage |   MCC_SNM |   Caliper_LOC_AUC |    AUC |   MCC_SSC |   Popt |   Recall20LOC |   eIFA |    Brier |      ECE |   SplineLRT_SigPos |   Worst_MCC_SNM |   Med_ROI_SSC |
|:----------------------|-----------:|----------:|------------------:|-------:|----------:|-------:|--------------:|-------:|---------:|---------:|-------------------:|----------------:|--------------:|
| ONE                   |      1     |    0.245  |            0.5216 | 0.6955 |    0.1437 | 0.4519 |        0.1222 | 0.0064 | nan      | nan      |             0      |          0.0942 |      135      |
| ManualDown            |      1     |    0.293  |            0.5214 | 0.7696 |    0.1476 | 0.3415 |        0.0838 | 0.0044 | nan      | nan      |             0.1111 |          0.1418 |      220.5    |
| ManualUp              |      1     |   -0.178  |            0.4816 | 0.2309 |   -0.28   | 0.6574 |        0.3451 | 0.1106 | nan      | nan      |             0.1111 |         -0.3977 |       46.5063 |
| Z-Sum                 |      1     |    0.2651 |            0.5223 | 0.7544 |    0.1801 | 0.4127 |        0.1227 | 0.004  | nan      | nan      |             0.2222 |          0.0358 |      227      |
| Resid-Z-Sum           |      1     |    0.1623 |            0.5231 | 0.5837 |    0.1514 | 0.5073 |        0.1757 | 0.0052 | nan      | nan      |             0.2222 |         -0.0108 |      162.273  |
| CLAMI                 |      1     |    0.29   |            0.5268 | 0.7778 |    0.2108 | 0.4277 |        0.1642 | 0.0083 |   0.3    |   0.3041 |             0.3333 |          0.0508 |      227      |
| EA-Z(ManualDown)      |      1     |   -0.1761 |            0.4992 | 0.2413 |   -0.256  | 0.6577 |        0.3605 | 0.0863 | nan      | nan      |             0.1111 |         -0.3977 |       46.5063 |
| EA-Z(Z-Sum)           |      1     |   -0.1632 |            0.5172 | 0.2566 |   -0.2478 | 0.6656 |        0.3513 | 0.0962 | nan      | nan      |             0.2222 |         -0.3057 |       51.8824 |
| EA-Z(CLAMI)           |      1     |   -0.1213 |            0.5558 | 0.3823 |   -0.1352 | 0.6442 |        0.3412 | 0.042  | nan      | nan      |             0.3333 |         -0.3977 |       55.44   |
| HDP-KS                |      0.672 |    0.2533 |            0.6156 | 0.7588 |    0.1748 | 0.4243 |        0.1308 | 0.0026 |   0.1455 |   0.1462 |             0.4444 |          0.0337 |      189      |
| CCA+(LOC-align)       |      1     |    0.2478 |            0.5219 | 0.7214 |    0.1518 | 0.3914 |        0.1406 | 0.0248 |   0.1458 |   0.1453 |             0.1111 |          0.0617 |      170      |
| KSETE                 |      1     |    0.2285 |            0.5629 | 0.7078 |    0.1726 | 0.4151 |        0.1149 | 0.0039 |   0.2309 |   0.2744 |             0.4444 |          0.0337 |      227      |
| EMKCA                 |      1     |    0.2371 |            0.5644 | 0.7152 |    0.1752 | 0.4217 |        0.1105 | 0.0045 |   0.1509 |   0.1434 |             0.2222 |          0.0321 |      223.79   |
| FedCPDP-Hash          |      1     |    0.1149 |            0.4803 | 0.5153 |   -0.0242 | 0.4017 |        0.1447 | 0.0753 |   0.1607 |   0.1575 |             0.1111 |         -0.2626 |       56      |
| SafeGate-FUGW(Frozen) |      1     |    0.2473 |            0.5343 | 0.7711 |    0.1914 | 0.3686 |        0.1088 | 0.0034 |   0.141  |   0.1452 |             0.3333 |          0.1105 |      227      |
| Ab1_CalibratedLOC     |      1     |    0.293  |            0.5199 | 0.7693 |    0.1476 | 0.3415 |        0.0838 | 0.0051 |   0.1417 |   0.1409 |             0      |          0.1418 |      220.5    |
| Ab2_PureGW            |      1     |    0.2638 |            0.5291 | 0.7742 |    0.1905 | 0.3989 |        0.1274 | 0.0042 |   0.1405 |   0.148  |             0.2222 |          0.0876 |      227      |
| Ab3_NoSafeGate        |      1     |    0.2677 |            0.5307 | 0.7722 |    0.188  | 0.3797 |        0.1104 | 0.0034 |   0.1409 |   0.1425 |             0.3333 |          0.1105 |      227      |
| Ab4_NoDiscShrink      |      1     |    0.262  |            0.5399 | 0.7699 |    0.1816 | 0.3671 |        0.1036 | 0.0021 |   0.1431 |   0.1469 |             0.1111 |          0.1105 |      227      |
| Ab5_NoJointLOC        |      1     |    0.2473 |            0.5348 | 0.7716 |    0.1919 | 0.3747 |        0.1102 | 0.0034 |   0.141  |   0.1453 |             0.3333 |          0.1105 |      227      |

## 5. Decoupled `Pareto-EA` Overlay on Track A All-16 Held-Out

| method                                |   MCC_SNM |   MCC_SSC |   Popt |   Recall20LOC |   eIFA |   Caliper_LOC_AUC |
|:--------------------------------------|----------:|----------:|-------:|--------------:|-------:|------------------:|
| ParetoEA(g=0.5)_SafeGate-FUGW(Frozen) |   -0.0885 |   -0.127  | 0.6875 |        0.3731 | 0.0334 |            0.5875 |
| ParetoEA(g=1.0)_SafeGate-FUGW(Frozen) |   -0.1604 |   -0.2774 | 0.6699 |        0.3602 | 0.0631 |            0.5805 |

## 6. Track B Locked Held-Out JIT Test (2 Massive Projects: mozilla 89k, platform 56k)

| method                                |   coverage |   MCC_SNM |   Caliper_LOC_AUC |    AUC |   MCC_SSC |   Popt |   Recall20LOC |   eIFA |    Brier |
|:--------------------------------------|-----------:|----------:|------------------:|-------:|----------:|-------:|--------------:|-------:|---------:|
| ONE                                   |     1      |    0.0787 |            0.6558 | 0.6404 |   -0.0055 | 0.207  |        0      | 0.3414 | nan      |
| ManualDown                            |     1      |    0.0786 |            0.6558 | 0.6403 |   -0.0029 | 0.0127 |        0      | 0.4382 | nan      |
| ManualUp                              |     1      |   -0.1065 |            0.3442 | 0.3597 |    0.0203 | 0.9873 |        1      | 0.0009 | nan      |
| Z-Sum                                 |     1      |    0.0874 |            0.6081 | 0.6077 |    0.0259 | 0.2899 |        0.0031 | 0.0025 | nan      |
| Resid-Z-Sum                           |     1      |    0.0997 |            0.6299 | 0.6303 |    0.0863 | 0.5648 |        0.0628 | 0      | nan      |
| CLAMI                                 |     1      |    0.1046 |            0.655  | 0.6545 |    0.0635 | 0.8725 |        0.8886 | 0.0001 |   0.3506 |
| EA-Z(ManualDown)                      |     1      |    0.1034 |            0.6558 | 0.6556 |    0.0203 | 0.951  |        1      | 0.0006 | nan      |
| EA-Z(Z-Sum)                           |     1      |    0.0851 |            0.6073 | 0.6009 |    0.0205 | 0.9824 |        1      | 0      | nan      |
| EA-Z(CLAMI)                           |     1      |    0.1043 |            0.6537 | 0.6511 |    0.0209 | 0.9736 |        1      | 0.0001 | nan      |
| HDP-KS                                |     0.0968 |    0.1604 |            0.6655 | 0.6645 |    0.0506 | 0.9463 |        0.9704 | 0      |   0.128  |
| CCA+(LOC-align)                       |     1      |    0.0229 |            0.5507 | 0.5442 |   -0.0117 | 0.1184 |        0.0289 | 0.0313 |   0.1353 |
| SafeGate-FUGW(Frozen)                 |     1      |    0.1307 |            0.7005 | 0.6843 |    0.0022 | 0.0302 |        0.0025 | 0.0262 |   0.1037 |
| Ab1_CalibratedLOC                     |     1      |    0.0786 |            0.6558 | 0.6403 |   -0.0075 | 0.0127 |        0      | 0.4382 |   0.1088 |
| Ab2_PureGW                            |     1      |    0.1899 |            0.7116 | 0.7088 |    0.1908 | 0.5229 |        0.454  | 0.0001 |   0.1013 |
| ParetoEA(g=0.5)_SafeGate-FUGW(Frozen) |     1      |    0.1576 |            0.7006 | 0.7011 |    0.0204 | 0.942  |        1      | 0      | nan      |
| ParetoEA(g=1.0)_SafeGate-FUGW(Frozen) |     1      |    0.1578 |            0.7007 | 0.6998 |    0.0204 | 0.9567 |        1      | 0      | nan      |

## 7. Post-G2 Industrial Proprietary Stress Test (`prop-1..6`, 660 to 22,993 rows)

| method                                |   MCC_SNM |   Caliper_LOC_AUC |    AUC |   MCC_SSC |   Popt |   Recall20LOC |   eIFA |    Brier |
|:--------------------------------------|----------:|------------------:|-------:|----------:|-------:|--------------:|-------:|---------:|
| ONE                                   |    0.1385 |            0.5113 | 0.6043 |    0.1077 | 0.4469 |        0.1122 | 0.0009 | nan      |
| ManualDown                            |    0.1803 |            0.5086 | 0.6584 |    0.1227 | 0.3017 |        0.0686 | 0.004  | nan      |
| Z-Sum                                 |    0.1518 |            0.5179 | 0.6331 |    0.1169 | 0.3476 |        0.0809 | 0.0042 | nan      |
| CLAMI                                 |    0.1606 |            0.497  | 0.631  |    0.13   | 0.3264 |        0.1068 | 0.0049 |   0.3926 |
| SafeGate-FUGW(Frozen)                 |    0.1811 |            0.5275 | 0.6526 |    0.1534 | 0.3177 |        0.0898 | 0.0041 |   0.1102 |
| Ab1_CalibratedLOC                     |    0.1803 |            0.5094 | 0.6585 |    0.1227 | 0.3017 |        0.0686 | 0.0045 |   0.1088 |
| Ab2_PureGW                            |    0.1526 |            0.4826 | 0.6342 |    0.1477 | 0.3208 |        0.0956 | 0.0022 |   0.1139 |
| ParetoEA(g=1.0)_SafeGate-FUGW(Frozen) |   -0.0888 |            0.519  | 0.3446 |   -0.145  | 0.7007 |        0.4442 | 0.0051 | nan      |

## 8. Post-G2 Held-Out PROMISE Multi-Release Stability (13 Releases Aggregated Within 4 Families)

| method                                |   MCC_SNM |   Caliper_LOC_AUC |    AUC |   MCC_SSC |    Brier |
|:--------------------------------------|----------:|------------------:|-------:|----------:|---------:|
| ONE                                   |    0.1729 |            0.5269 | 0.6276 |    0.1039 | nan      |
| ManualDown                            |    0.2052 |            0.5321 | 0.6645 |    0.0881 | nan      |
| Z-Sum                                 |    0.1613 |            0.5349 | 0.6315 |    0.0912 | nan      |
| CLAMI                                 |    0.2297 |            0.5798 | 0.677  |    0.1322 |   0.3113 |
| SafeGate-FUGW(Frozen)                 |    0.2408 |            0.5984 | 0.6764 |    0.1211 |   0.2881 |
| Ab1_CalibratedLOC                     |    0.2052 |            0.5293 | 0.6643 |    0.0881 |   0.294  |
| Ab2_PureGW                            |    0.2456 |            0.5963 | 0.6774 |    0.1345 |   0.2863 |
| ParetoEA(g=1.0)_SafeGate-FUGW(Frozen) |   -0.1333 |            0.5869 | 0.3495 |   -0.1812 | nan      |

## 9. Paired Statistical Audit — ALL-16 Locked Held-Out (`audit_pairs.py`, `ledger_test.csv`)

```
  Frozen_vs_Ab1_CalibratedLOC                | AUC             | d=+0.0077 | W/T/L= 3/12/ 1 | CI=[-0.0069,+0.0227] | p=0.3390
  Frozen_vs_Ab1_CalibratedLOC                | Brier           | d=+0.0015 | W/T/L= 0/16/ 0 | CI=[-0.0017,+0.0045] | p=0.3632
  Frozen_vs_Ab1_CalibratedLOC                | Caliper_LOC_AUC | d=+0.0619 | W/T/L=11/ 1/ 4 | CI=[-0.0047,+0.1175] | p=0.0736
  Frozen_vs_Ab1_CalibratedLOC                | MCC_SNM         | d=-0.0184 | W/T/L= 7/ 4/ 5 | CI=[-0.0637,+0.0175] | p=0.4724
  Frozen_vs_Ab2_PureGW                       | AUC             | d=-0.0024 | W/T/L= 1/14/ 1 | CI=[-0.0130,+0.0073] | p=0.6323
  Frozen_vs_Ab2_PureGW                       | Brier           | d=-0.0002 | W/T/L= 0/16/ 0 | CI=[-0.0018,+0.0015] | p=0.8585
  Frozen_vs_Ab2_PureGW                       | Caliper_LOC_AUC | d=+0.0012 | W/T/L= 4/10/ 2 | CI=[-0.0177,+0.0205] | p=0.8990
  Frozen_vs_Ab2_PureGW                       | MCC_SNM         | d=-0.0097 | W/T/L= 2/10/ 4 | CI=[-0.0293,+0.0079] | p=0.3438
  Frozen_vs_Ab3_NoSafeGate                   | AUC             | d=-0.0013 | W/T/L= 0/15/ 1 | CI=[-0.0048,+0.0016] | p=0.5508
  Frozen_vs_Ab3_NoSafeGate                   | Brier           | d=-0.0004 | W/T/L= 0/16/ 0 | CI=[-0.0013,+0.0005] | p=0.4768
  Frozen_vs_Ab3_NoSafeGate                   | Caliper_LOC_AUC | d=+0.0016 | W/T/L= 2/13/ 1 | CI=[-0.0044,+0.0072] | p=0.6230
  Frozen_vs_Ab3_NoSafeGate                   | MCC_SNM         | d=-0.0118 | W/T/L= 0/14/ 2 | CI=[-0.0344,+0.0011] | p=0.3281
  Frozen_vs_Ab4_NoDiscShrink                 | AUC             | d=+0.0000 | W/T/L= 0/16/ 0 | CI=[-0.0025,+0.0024] | p=0.9724
* Frozen_vs_Ab4_NoDiscShrink                 | Brier           | d=+0.0013 | W/T/L= 0/16/ 0 | CI=[+0.0003,+0.0024] | p=0.0224
  Frozen_vs_Ab4_NoDiscShrink                 | Caliper_LOC_AUC | d=-0.0032 | W/T/L= 3/ 9/ 4 | CI=[-0.0168,+0.0099] | p=0.6644
  Frozen_vs_Ab4_NoDiscShrink                 | MCC_SNM         | d=-0.0088 | W/T/L= 1/14/ 1 | CI=[-0.0323,+0.0056] | p=0.7500
  Frozen_vs_Ab5_NoJointLOC                   | AUC             | d=-0.0002 | W/T/L= 0/16/ 0 | CI=[-0.0015,+0.0007] | p=0.9152
  Frozen_vs_Ab5_NoJointLOC                   | Brier           | d=+0.0000 | W/T/L= 0/16/ 0 | CI=[-0.0003,+0.0003] | p=0.9716
  Frozen_vs_Ab5_NoJointLOC                   | Caliper_LOC_AUC | d=+0.0001 | W/T/L= 0/16/ 0 | CI=[-0.0026,+0.0020] | p=0.9600
  Frozen_vs_Ab5_NoJointLOC                   | MCC_SNM         | d=+0.0001 | W/T/L= 1/14/ 1 | CI=[-0.0045,+0.0045] | p=1.0000
* Frozen_vs_CCA+(LOC-align)                  | AUC             | d=+0.0388 | W/T/L=10/ 6/ 0 | CI=[+0.0176,+0.0662] | p=0.0002
  Frozen_vs_CCA+(LOC-align)                  | Brier           | d=+0.0093 | W/T/L= 4/10/ 2 | CI=[-0.0012,+0.0192] | p=0.1104
* Frozen_vs_CCA+(LOC-align)                  | Caliper_LOC_AUC | d=+0.0535 | W/T/L=12/ 0/ 4 | CI=[+0.0101,+0.0936] | p=0.0323
  Frozen_vs_CCA+(LOC-align)                  | MCC_SNM         | d=+0.0135 | W/T/L= 8/ 7/ 1 | CI=[-0.0165,+0.0355] | p=0.3792
  Frozen_vs_CLAMI                            | AUC             | d=+0.0060 | W/T/L= 3/10/ 3 | CI=[-0.0122,+0.0246] | p=0.5404
* Frozen_vs_CLAMI                            | Brier           | d=+0.1835 | W/T/L=14/ 2/ 0 | CI=[+0.1343,+0.2299] | p=0.0001
* Frozen_vs_CLAMI                            | Caliper_LOC_AUC | d=+0.0467 | W/T/L=10/ 3/ 3 | CI=[+0.0117,+0.0834] | p=0.0277
  Frozen_vs_CLAMI                            | MCC_SNM         | d=-0.0127 | W/T/L= 6/ 6/ 4 | CI=[-0.0592,+0.0253] | p=0.6350
* Frozen_vs_EMKCA                            | AUC             | d=+0.0634 | W/T/L=12/ 1/ 3 | CI=[+0.0297,+0.0945] | p=0.0033
* Frozen_vs_EMKCA                            | Brier           | d=+0.0125 | W/T/L= 8/ 6/ 2 | CI=[+0.0023,+0.0221] | p=0.0334
  Frozen_vs_EMKCA                            | Caliper_LOC_AUC | d=+0.0032 | W/T/L= 7/ 6/ 3 | CI=[-0.0500,+0.0468] | p=0.9036
  Frozen_vs_EMKCA                            | MCC_SNM         | d=+0.0372 | W/T/L= 9/ 5/ 2 | CI=[-0.0122,+0.0886] | p=0.1777
* Frozen_vs_FedCPDP-Hash                     | AUC             | d=+0.1862 | W/T/L=13/ 2/ 1 | CI=[+0.0802,+0.3094] | p=0.0002
* Frozen_vs_FedCPDP-Hash                     | Brier           | d=+0.0178 | W/T/L= 5/11/ 0 | CI=[+0.0068,+0.0312] | p=0.0060
* Frozen_vs_FedCPDP-Hash                     | Caliper_LOC_AUC | d=+0.0745 | W/T/L=12/ 2/ 2 | CI=[+0.0132,+0.1254] | p=0.0300
* Frozen_vs_FedCPDP-Hash                     | MCC_SNM         | d=+0.1250 | W/T/L=14/ 0/ 2 | CI=[+0.0374,+0.2247] | p=0.0106
  Frozen_vs_HDP-KS                           | AUC             | d=+0.0183 | W/T/L= 6/ 8/ 2 | CI=[-0.0002,+0.0397] | p=0.0841
  Frozen_vs_HDP-KS                           | Brier           | d=+0.0051 | W/T/L= 0/15/ 1 | CI=[-0.0015,+0.0108] | p=0.1519
  Frozen_vs_HDP-KS                           | Caliper_LOC_AUC | d=-0.0131 | W/T/L= 8/ 3/ 5 | CI=[-0.0945,+0.0584] | p=0.7506
  Frozen_vs_HDP-KS                           | MCC_SNM         | d=+0.0149 | W/T/L= 9/ 5/ 2 | CI=[-0.0428,+0.0595] | p=0.6523
* Frozen_vs_KSETE                            | AUC             | d=+0.0612 | W/T/L=12/ 1/ 3 | CI=[+0.0285,+0.0917] | p=0.0027
* Frozen_vs_KSETE                            | Brier           | d=+0.1056 | W/T/L=14/ 2/ 0 | CI=[+0.0830,+0.1249] | p=0.0000
  Frozen_vs_KSETE                            | Caliper_LOC_AUC | d=+0.0036 | W/T/L= 7/ 5/ 4 | CI=[-0.0468,+0.0486] | p=0.8924
* Frozen_vs_KSETE                            | MCC_SNM         | d=+0.0505 | W/T/L=11/ 2/ 3 | CI=[+0.0068,+0.0923] | p=0.0433
  Frozen_vs_ManualDown                       | AUC             | d=+0.0076 | W/T/L= 3/12/ 1 | CI=[-0.0070,+0.0223] | p=0.3441
  Frozen_vs_ManualDown                       | Caliper_LOC_AUC | d=+0.0620 | W/T/L=11/ 1/ 4 | CI=[-0.0031,+0.1189] | p=0.0706
  Frozen_vs_ManualDown                       | MCC_SNM         | d=-0.0184 | W/T/L= 7/ 4/ 5 | CI=[-0.0648,+0.0172] | p=0.4724
* Frozen_vs_ONE                              | AUC             | d=+0.0745 | W/T/L=13/ 3/ 0 | CI=[+0.0506,+0.0993] | p=0.0001
  Frozen_vs_ONE                              | Caliper_LOC_AUC | d=+0.0617 | W/T/L=11/ 2/ 3 | CI=[+0.0006,+0.1191] | p=0.0708
  Frozen_vs_ONE                              | MCC_SNM         | d=+0.0279 | W/T/L=11/ 1/ 4 | CI=[-0.0115,+0.0627] | p=0.1720
* Frozen_vs_Resid-Z-Sum                      | AUC             | d=+0.2087 | W/T/L=15/ 0/ 1 | CI=[+0.1586,+0.2552] | p=0.0001
  Frozen_vs_Resid-Z-Sum                      | Caliper_LOC_AUC | d=+0.0084 | W/T/L= 6/ 6/ 4 | CI=[-0.0196,+0.0404] | p=0.6168
* Frozen_vs_Resid-Z-Sum                      | MCC_SNM         | d=+0.1525 | W/T/L=13/ 1/ 2 | CI=[+0.0808,+0.2180] | p=0.0016
  Frozen_vs_Z-Sum                            | AUC             | d=+0.0125 | W/T/L= 6/ 7/ 3 | CI=[-0.0050,+0.0329] | p=0.2390
  Frozen_vs_Z-Sum                            | Caliper_LOC_AUC | d=+0.0094 | W/T/L= 6/ 6/ 4 | CI=[-0.0212,+0.0417] | p=0.5827
  Frozen_vs_Z-Sum                            | MCC_SNM         | d=+0.0001 | W/T/L= 6/ 5/ 5 | CI=[-0.0421,+0.0436] | p=0.9952
  ParetoEA1_Frozen_vs_EA-Z(CLAMI)            | Caliper_LOC_AUC | d=+0.0400 | W/T/L=10/ 2/ 4 | CI=[-0.0027,+0.0836] | p=0.0956
  ParetoEA1_Frozen_vs_EA-Z(CLAMI)            | Popt            | d=+0.0188 | W/T/L= 6/ 7/ 3 | CI=[-0.0127,+0.0508] | p=0.2910
  ParetoEA1_Frozen_vs_EA-Z(CLAMI)            | Recall20LOC     | d=+0.0308 | W/T/L=10/ 2/ 4 | CI=[-0.0123,+0.0730] | p=0.1896
* ParetoEA1_Frozen_vs_EA-Z(CLAMI)            | eIFA            | d=-0.0362 | W/T/L= 0/11/ 5 | CI=[-0.0700,-0.0092] | p=0.0127
* ParetoEA1_Frozen_vs_EA-Z(ManualDown)       | Caliper_LOC_AUC | d=+0.0899 | W/T/L=13/ 1/ 2 | CI=[+0.0232,+0.1466] | p=0.0188
* ParetoEA1_Frozen_vs_EA-Z(ManualDown)       | Popt            | d=+0.0092 | W/T/L= 4/12/ 0 | CI=[+0.0028,+0.0163] | p=0.0222
* ParetoEA1_Frozen_vs_EA-Z(ManualDown)       | Recall20LOC     | d=+0.0136 | W/T/L= 4/12/ 0 | CI=[+0.0042,+0.0242] | p=0.0154
  ParetoEA1_Frozen_vs_EA-Z(ManualDown)       | eIFA            | d=+0.0007 | W/T/L= 3/10/ 3 | CI=[-0.0140,+0.0144] | p=0.9218
  ParetoEA1_Frozen_vs_EA-Z(Z-Sum)            | Caliper_LOC_AUC | d=+0.0205 | W/T/L= 8/ 5/ 3 | CI=[-0.0052,+0.0494] | p=0.1798
  ParetoEA1_Frozen_vs_EA-Z(Z-Sum)            | Popt            | d=-0.0004 | W/T/L= 1/13/ 2 | CI=[-0.0146,+0.0090] | p=0.9811
  ParetoEA1_Frozen_vs_EA-Z(Z-Sum)            | Recall20LOC     | d=+0.0119 | W/T/L= 4/10/ 2 | CI=[-0.0050,+0.0316] | p=0.2676
  ParetoEA1_Frozen_vs_EA-Z(Z-Sum)            | eIFA            | d=+0.0033 | W/T/L= 2/13/ 1 | CI=[-0.0141,+0.0208] | p=0.8071
* ParetoEA1_Frozen_vs_ManualUp               | Caliper_LOC_AUC | d=+0.0997 | W/T/L=13/ 1/ 2 | CI=[+0.0456,+0.1500] | p=0.0037
* ParetoEA1_Frozen_vs_ManualUp               | Popt            | d=+0.0093 | W/T/L= 5/11/ 0 | CI=[+0.0029,+0.0163] | p=0.0195
* ParetoEA1_Frozen_vs_ManualUp               | Recall20LOC     | d=+0.0223 | W/T/L= 6/10/ 0 | CI=[+0.0076,+0.0405] | p=0.0071
  ParetoEA1_Frozen_vs_ManualUp               | eIFA            | d=+0.0114 | W/T/L= 2/13/ 1 | CI=[-0.0073,+0.0338] | p=0.2557
```

## 10. Paired Statistical Audit — UNSEEN-7 JIRA (`audit_pairs.py`, `ledger_test_jira7.csv`)

```
* Frozen_vs_Ab1_CalibratedLOC                | AUC             | d=+0.0154 | W/T/L= 2/ 5/ 0 | CI=[+0.0053,+0.0263] | p=0.0312
  Frozen_vs_Ab1_CalibratedLOC                | Brier           | d=+0.0025 | W/T/L= 0/ 7/ 0 | CI=[-0.0001,+0.0050] | p=0.1406
* Frozen_vs_Ab1_CalibratedLOC                | Caliper_LOC_AUC | d=+0.1230 | W/T/L= 7/ 0/ 0 | CI=[+0.0827,+0.1673] | p=0.0156
  Frozen_vs_Ab1_CalibratedLOC                | MCC_SNM         | d=+0.0166 | W/T/L= 5/ 1/ 1 | CI=[-0.0014,+0.0328] | p=0.1562
  Frozen_vs_Ab2_PureGW                       | AUC             | d=-0.0014 | W/T/L= 0/ 7/ 0 | CI=[-0.0034,+0.0002] | p=0.2656
  Frozen_vs_Ab2_PureGW                       | Brier           | d=+0.0002 | W/T/L= 0/ 7/ 0 | CI=[-0.0005,+0.0011] | p=0.6250
  Frozen_vs_Ab2_PureGW                       | Caliper_LOC_AUC | d=-0.0040 | W/T/L= 0/ 7/ 0 | CI=[-0.0089,+0.0009] | p=0.1875
  Frozen_vs_Ab2_PureGW                       | MCC_SNM         | d=-0.0008 | W/T/L= 0/ 7/ 0 | CI=[-0.0038,+0.0020] | p=0.7500
  Frozen_vs_Ab3_NoSafeGate                   | AUC             | d=-0.0015 | W/T/L= 0/ 7/ 0 | CI=[-0.0033,-0.0000] | p=0.1406
* Frozen_vs_Ab3_NoSafeGate                   | Brier           | d=-0.0008 | W/T/L= 0/ 7/ 0 | CI=[-0.0013,-0.0003] | p=0.0312
  Frozen_vs_Ab3_NoSafeGate                   | Caliper_LOC_AUC | d=-0.0010 | W/T/L= 0/ 7/ 0 | CI=[-0.0032,+0.0010] | p=0.4844
  Frozen_vs_Ab3_NoSafeGate                   | MCC_SNM         | d=-0.0008 | W/T/L= 0/ 7/ 0 | CI=[-0.0039,+0.0022] | p=0.7500
  Frozen_vs_Ab4_NoDiscShrink                 | AUC             | d=-0.0014 | W/T/L= 0/ 7/ 0 | CI=[-0.0050,+0.0017] | p=0.5938
  Frozen_vs_Ab4_NoDiscShrink                 | Brier           | d=+0.0002 | W/T/L= 0/ 7/ 0 | CI=[-0.0003,+0.0008] | p=0.5156
  Frozen_vs_Ab4_NoDiscShrink                 | Caliper_LOC_AUC | d=-0.0001 | W/T/L= 2/ 4/ 1 | CI=[-0.0181,+0.0164] | p=1.0000
  Frozen_vs_Ab4_NoDiscShrink                 | MCC_SNM         | d=-0.0011 | W/T/L= 0/ 7/ 0 | CI=[-0.0073,+0.0036] | p=0.8750
  Frozen_vs_Ab5_NoJointLOC                   | AUC             | d=+0.0002 | W/T/L= 0/ 7/ 0 | CI=[-0.0001,+0.0004] | p=0.3281
  Frozen_vs_Ab5_NoJointLOC                   | Brier           | d=-0.0001 | W/T/L= 0/ 7/ 0 | CI=[-0.0003,+0.0001] | p=0.7656
  Frozen_vs_Ab5_NoJointLOC                   | Caliper_LOC_AUC | d=+0.0008 | W/T/L= 0/ 7/ 0 | CI=[-0.0006,+0.0022] | p=0.3750
  Frozen_vs_Ab5_NoJointLOC                   | MCC_SNM         | d=+0.0003 | W/T/L= 0/ 7/ 0 | CI=[-0.0011,+0.0019] | p=1.0000
* Frozen_vs_CCA+(LOC-align)                  | AUC             | d=+0.0248 | W/T/L= 5/ 2/ 0 | CI=[+0.0171,+0.0322] | p=0.0156
  Frozen_vs_CCA+(LOC-align)                  | Brier           | d=+0.0149 | W/T/L= 2/ 5/ 0 | CI=[+0.0057,+0.0240] | p=0.0625
* Frozen_vs_CCA+(LOC-align)                  | Caliper_LOC_AUC | d=+0.1062 | W/T/L= 7/ 0/ 0 | CI=[+0.0773,+0.1389] | p=0.0156
  Frozen_vs_CCA+(LOC-align)                  | MCC_SNM         | d=+0.0317 | W/T/L= 5/ 2/ 0 | CI=[+0.0100,+0.0519] | p=0.0625
* Frozen_vs_CLAMI                            | AUC             | d=+0.0224 | W/T/L= 2/ 5/ 0 | CI=[+0.0112,+0.0370] | p=0.0156
* Frozen_vs_CLAMI                            | Brier           | d=+0.2149 | W/T/L= 7/ 0/ 0 | CI=[+0.1876,+0.2408] | p=0.0156
* Frozen_vs_CLAMI                            | Caliper_LOC_AUC | d=+0.0971 | W/T/L= 6/ 1/ 0 | CI=[+0.0555,+0.1413] | p=0.0156
* Frozen_vs_CLAMI                            | MCC_SNM         | d=+0.0260 | W/T/L= 4/ 3/ 0 | CI=[+0.0093,+0.0446] | p=0.0312
* Frozen_vs_EMKCA                            | AUC             | d=+0.0731 | W/T/L= 6/ 1/ 0 | CI=[+0.0348,+0.1086] | p=0.0312
* Frozen_vs_EMKCA                            | Brier           | d=+0.0159 | W/T/L= 4/ 3/ 0 | CI=[+0.0065,+0.0245] | p=0.0469
  Frozen_vs_EMKCA                            | Caliper_LOC_AUC | d=+0.0461 | W/T/L= 5/ 2/ 0 | CI=[+0.0156,+0.0784] | p=0.0625
* Frozen_vs_EMKCA                            | MCC_SNM         | d=+0.0721 | W/T/L= 6/ 1/ 0 | CI=[+0.0339,+0.1169] | p=0.0156
* Frozen_vs_FedCPDP-Hash                     | AUC             | d=+0.0968 | W/T/L= 7/ 0/ 0 | CI=[+0.0753,+0.1275] | p=0.0156
* Frozen_vs_FedCPDP-Hash                     | Brier           | d=+0.0154 | W/T/L= 2/ 5/ 0 | CI=[+0.0090,+0.0205] | p=0.0312
* Frozen_vs_FedCPDP-Hash                     | Caliper_LOC_AUC | d=+0.1008 | W/T/L= 6/ 1/ 0 | CI=[+0.0513,+0.1531] | p=0.0312
* Frozen_vs_FedCPDP-Hash                     | MCC_SNM         | d=+0.1155 | W/T/L= 7/ 0/ 0 | CI=[+0.0715,+0.1666] | p=0.0156
* Frozen_vs_HDP-KS                           | AUC             | d=+0.0260 | W/T/L= 3/ 4/ 0 | CI=[+0.0149,+0.0388] | p=0.0156
  Frozen_vs_HDP-KS                           | Brier           | d=+0.0057 | W/T/L= 0/ 7/ 0 | CI=[+0.0007,+0.0100] | p=0.0781
* Frozen_vs_HDP-KS                           | Caliper_LOC_AUC | d=+0.0746 | W/T/L= 5/ 2/ 0 | CI=[+0.0276,+0.1290] | p=0.0156
  Frozen_vs_HDP-KS                           | MCC_SNM         | d=+0.0418 | W/T/L= 5/ 2/ 0 | CI=[+0.0120,+0.0763] | p=0.0625
* Frozen_vs_KSETE                            | AUC             | d=+0.0585 | W/T/L= 6/ 1/ 0 | CI=[+0.0259,+0.0875] | p=0.0312
* Frozen_vs_KSETE                            | Brier           | d=+0.1258 | W/T/L= 7/ 0/ 0 | CI=[+0.1133,+0.1377] | p=0.0156
  Frozen_vs_KSETE                            | Caliper_LOC_AUC | d=+0.0451 | W/T/L= 4/ 3/ 0 | CI=[+0.0100,+0.0827] | p=0.0781
* Frozen_vs_KSETE                            | MCC_SNM         | d=+0.0913 | W/T/L= 7/ 0/ 0 | CI=[+0.0444,+0.1444] | p=0.0156
* Frozen_vs_ManualDown                       | AUC             | d=+0.0154 | W/T/L= 2/ 5/ 0 | CI=[+0.0053,+0.0262] | p=0.0312
* Frozen_vs_ManualDown                       | Caliper_LOC_AUC | d=+0.1250 | W/T/L= 7/ 0/ 0 | CI=[+0.0833,+0.1716] | p=0.0156
  Frozen_vs_ManualDown                       | MCC_SNM         | d=+0.0166 | W/T/L= 5/ 1/ 1 | CI=[-0.0020,+0.0328] | p=0.1562
* Frozen_vs_ONE                              | AUC             | d=+0.0733 | W/T/L= 5/ 2/ 0 | CI=[+0.0337,+0.1131] | p=0.0312
* Frozen_vs_ONE                              | Caliper_LOC_AUC | d=+0.1246 | W/T/L= 7/ 0/ 0 | CI=[+0.0830,+0.1689] | p=0.0156
* Frozen_vs_ONE                              | MCC_SNM         | d=+0.0610 | W/T/L= 6/ 0/ 1 | CI=[+0.0267,+0.0955] | p=0.0312
* Frozen_vs_Resid-Z-Sum                      | AUC             | d=+0.2362 | W/T/L= 7/ 0/ 0 | CI=[+0.1702,+0.2985] | p=0.0156
  Frozen_vs_Resid-Z-Sum                      | Caliper_LOC_AUC | d=+0.0048 | W/T/L= 2/ 5/ 0 | CI=[-0.0047,+0.0156] | p=0.4531
* Frozen_vs_Resid-Z-Sum                      | MCC_SNM         | d=+0.2395 | W/T/L= 7/ 0/ 0 | CI=[+0.1673,+0.3055] | p=0.0156
  Frozen_vs_Z-Sum                            | AUC             | d=+0.0072 | W/T/L= 2/ 4/ 1 | CI=[-0.0063,+0.0217] | p=0.3438
  Frozen_vs_Z-Sum                            | Caliper_LOC_AUC | d=+0.0061 | W/T/L= 2/ 5/ 0 | CI=[-0.0040,+0.0183] | p=0.4531
  Frozen_vs_Z-Sum                            | MCC_SNM         | d=+0.0232 | W/T/L= 3/ 3/ 1 | CI=[-0.0030,+0.0610] | p=0.2500
* ParetoEA1_Frozen_vs_EA-Z(CLAMI)            | Caliper_LOC_AUC | d=+0.1093 | W/T/L= 6/ 1/ 0 | CI=[+0.0608,+0.1534] | p=0.0312
  ParetoEA1_Frozen_vs_EA-Z(CLAMI)            | Popt            | d=+0.0212 | W/T/L= 3/ 3/ 1 | CI=[+0.0013,+0.0409] | p=0.1406
  ParetoEA1_Frozen_vs_EA-Z(CLAMI)            | Recall20LOC     | d=+0.0306 | W/T/L= 5/ 0/ 2 | CI=[-0.0296,+0.0902] | p=0.3906
  ParetoEA1_Frozen_vs_EA-Z(CLAMI)            | eIFA            | d=-0.0189 | W/T/L= 0/ 5/ 2 | CI=[-0.0480,+0.0029] | p=0.5000
* ParetoEA1_Frozen_vs_EA-Z(ManualDown)       | Caliper_LOC_AUC | d=+0.1507 | W/T/L= 7/ 0/ 0 | CI=[+0.1026,+0.2024] | p=0.0156
* ParetoEA1_Frozen_vs_EA-Z(ManualDown)       | Popt            | d=+0.0167 | W/T/L= 3/ 4/ 0 | CI=[+0.0088,+0.0249] | p=0.0312
  ParetoEA1_Frozen_vs_EA-Z(ManualDown)       | Recall20LOC     | d=+0.0161 | W/T/L= 2/ 5/ 0 | CI=[+0.0023,+0.0310] | p=0.0938
  ParetoEA1_Frozen_vs_EA-Z(ManualDown)       | eIFA            | d=+0.0085 | W/T/L= 1/ 5/ 1 | CI=[-0.0076,+0.0300] | p=0.5625
* ParetoEA1_Frozen_vs_EA-Z(Z-Sum)            | Caliper_LOC_AUC | d=+0.0152 | W/T/L= 3/ 4/ 0 | CI=[+0.0047,+0.0260] | p=0.0469
  ParetoEA1_Frozen_vs_EA-Z(Z-Sum)            | Popt            | d=+0.0048 | W/T/L= 0/ 7/ 0 | CI=[+0.0010,+0.0083] | p=0.0625
  ParetoEA1_Frozen_vs_EA-Z(Z-Sum)            | Recall20LOC     | d=+0.0003 | W/T/L= 0/ 7/ 0 | CI=[-0.0088,+0.0094] | p=1.0000
  ParetoEA1_Frozen_vs_EA-Z(Z-Sum)            | eIFA            | d=+0.0019 | W/T/L= 0/ 7/ 0 | CI=[-0.0004,+0.0041] | p=0.1875
* ParetoEA1_Frozen_vs_ManualUp               | Caliper_LOC_AUC | d=+0.1505 | W/T/L= 7/ 0/ 0 | CI=[+0.1057,+0.2002] | p=0.0156
* ParetoEA1_Frozen_vs_ManualUp               | Popt            | d=+0.0165 | W/T/L= 3/ 4/ 0 | CI=[+0.0088,+0.0243] | p=0.0312
  ParetoEA1_Frozen_vs_ManualUp               | Recall20LOC     | d=+0.0161 | W/T/L= 2/ 5/ 0 | CI=[+0.0020,+0.0306] | p=0.0938
  ParetoEA1_Frozen_vs_ManualUp               | eIFA            | d=+0.0018 | W/T/L= 0/ 7/ 0 | CI=[-0.0014,+0.0060] | p=0.5781
```
