# S5 Ablation & Generic Controls Attribution Report (Plan B: 31 Static Units + 3 JIT Units)

- Elapsed: `120.9s` | Frozen primary method: `SafeGate-FUGW-RG` | Zero Held-Out data touched.

## 1. Track A Component Ablation & Calibrated-LOC Generic Control (31 Independent Units)

| method                        |   MCC_SNM |   Caliper_LOC_AUC |    AUC |   MCC_SSC |   Popt |   Recall20LOC |   eIFA |   Brier |    ECE |   SplineLRT_SigPos |   Worst_MCC_SNM |   Med_ROI_SSC |
|:------------------------------|----------:|------------------:|-------:|----------:|-------:|--------------:|-------:|--------:|-------:|-------------------:|----------------:|--------------:|
| Full_SafeGate-FUGW-RG         |    0.2695 |            0.5749 | 0.7369 |    0.17   | 0.3716 |        0.1011 | 0.0123 |  0.1471 | 0.1146 |             0.5161 |         -0.0554 |       264     |
| A1_NoFUGW(PriorBridge_RG)     |    0.2726 |            0.5698 | 0.739  |    0.1579 | 0.3502 |        0.093  | 0.0168 |  0.1469 | 0.1202 |             0.5484 |         -0.0158 |       199.5   |
| A2_NoRankGaussLOC(RawLogLOC)  |    0.2706 |            0.5782 | 0.7388 |    0.1731 | 0.3765 |        0.1041 | 0.0106 |  0.1475 | 0.1155 |             0.5161 |         -0.0554 |       260.37  |
| A3_NoSizeDeconfound           |    0.2697 |            0.5847 | 0.7455 |    0.1763 | 0.3622 |        0.1036 | 0.0087 |  0.1469 | 0.1193 |             0.4839 |         -0.0554 |       264     |
| A4_NoPolarityAnchor(PureGW)   |    0.2628 |            0.567  | 0.7298 |    0.164  | 0.3687 |        0.0971 | 0.0119 |  0.1482 | 0.1158 |             0.4839 |         -0.0554 |       175.75  |
| A5_NoSafeGate(UnweightedFUGW) |    0.2683 |            0.5767 | 0.7376 |    0.1655 | 0.38   |        0.1008 | 0.0125 |  0.1473 | 0.1167 |             0.5161 |         -0.0554 |       200.857 |
| A6_NoDiscShrink(AllCols)      |    0.2717 |            0.576  | 0.7366 |    0.1643 | 0.3703 |        0.0989 | 0.0143 |  0.1473 | 0.1149 |             0.5484 |         -0.0949 |       222.414 |
| A7_SwapSRMatch-RG             |    0.2703 |            0.5714 | 0.7389 |    0.1633 | 0.3538 |        0.0964 | 0.0156 |  0.1476 | 0.1228 |             0.4839 |         -0.0554 |       199.074 |
| G1_CalibratedLOC_LR           |    0.2632 |            0.5288 | 0.7354 |    0.1497 | 0.3363 |        0.0885 | 0.0167 |  0.1478 | 0.1142 |             0.0645 |         -0.0554 |       206.731 |

## 2. Track B Cross-Granularity JIT Ablation (3 Dev Units: bugzilla, columba, postgres)

| method                        |   MCC_SNM |   Caliper_LOC_AUC |    AUC |   MCC_SSC |   eIFA |   Brier |
|:------------------------------|----------:|------------------:|-------:|----------:|-------:|--------:|
| Full_SafeGate-FUGW-RG         |    0.2259 |            0.6852 | 0.6853 |    0.0274 | 0.1642 |  0.2071 |
| A1_NoFUGW(PriorBridge_RG)     |    0.2009 |            0.6736 | 0.6741 |    0.015  | 0.1688 |  0.2093 |
| A2_NoRankGaussLOC(RawLogLOC)  |    0.1227 |            0.6129 | 0.6176 |    0.0127 | 0.3236 |  0.2239 |
| A3_NoSizeDeconfound           |    0.2251 |            0.6867 | 0.687  |    0.0195 | 0.1596 |  0.205  |
| A4_NoPolarityAnchor(PureGW)   |    0.2598 |            0.7029 | 0.7027 |    0.0366 | 0.164  |  0.2022 |
| A5_NoSafeGate(UnweightedFUGW) |    0.2329 |            0.6891 | 0.6894 |    0.0446 | 0.0045 |  0.2064 |
| A6_NoDiscShrink(AllCols)      |    0.2318 |            0.6879 | 0.6879 |    0.0189 | 0.3129 |  0.206  |
| A7_SwapSRMatch-RG             |    0.2117 |            0.6792 | 0.6792 |    0.0229 | 0.1668 |  0.2077 |
| G1_CalibratedLOC_LR           |    0.1616 |            0.6474 | 0.6511 |    0.0063 | 0.1694 |  0.2135 |

## 3. Paired Statistical Attribution (`Full_SafeGate-FUGW-RG` minus Ablation/Control, N=31, `audit_pairs.py`)

```
  Full_vs_A1_NoFUGW(PriorBridge_RG)      | AUC             | d=-0.0021 | W/T/L= 3/24/ 4 | CI=[-0.0080,+0.0038] | p=0.4979
  Full_vs_A1_NoFUGW(PriorBridge_RG)      | Brier           | d=-0.0002 | W/T/L= 0/31/ 0 | CI=[-0.0012,+0.0007] | p=0.6807
  Full_vs_A1_NoFUGW(PriorBridge_RG)      | Caliper_LOC_AUC | d=+0.0051 | W/T/L= 6/24/ 1 | CI=[-0.0022,+0.0128] | p=0.1894
  Full_vs_A1_NoFUGW(PriorBridge_RG)      | MCC_SNM         | d=-0.0031 | W/T/L= 5/19/ 7 | CI=[-0.0121,+0.0058] | p=0.5107
  Full_vs_A2_NoRankGaussLOC(RawLogLOC)   | AUC             | d=-0.0019 | W/T/L= 0/31/ 0 | CI=[-0.0041,+0.0004] | p=0.1162
  Full_vs_A2_NoRankGaussLOC(RawLogLOC)   | Brier           | d=+0.0003 | W/T/L= 0/31/ 0 | CI=[-0.0005,+0.0011] | p=0.4545
  Full_vs_A2_NoRankGaussLOC(RawLogLOC)   | Caliper_LOC_AUC | d=-0.0033 | W/T/L= 1/27/ 3 | CI=[-0.0072,+0.0004] | p=0.0994
  Full_vs_A2_NoRankGaussLOC(RawLogLOC)   | MCC_SNM         | d=-0.0011 | W/T/L= 6/21/ 4 | CI=[-0.0084,+0.0064] | p=0.7928
  Full_vs_A3_NoSizeDeconfound            | AUC             | d=-0.0086 | W/T/L= 3/20/ 8 | CI=[-0.0172,-0.0005] | p=0.0606
  Full_vs_A3_NoSizeDeconfound            | Brier           | d=-0.0003 | W/T/L= 0/31/ 0 | CI=[-0.0024,+0.0017] | p=0.7972
  Full_vs_A3_NoSizeDeconfound            | Caliper_LOC_AUC | d=-0.0098 | W/T/L= 1/24/ 6 | CI=[-0.0252,+0.0010] | p=0.1560
  Full_vs_A3_NoSizeDeconfound            | MCC_SNM         | d=-0.0002 | W/T/L= 5/18/ 8 | CI=[-0.0125,+0.0131] | p=0.9800
  Full_vs_A4_NoPolarityAnchor(PureGW)    | AUC             | d=+0.0071 | W/T/L= 5/25/ 1 | CI=[+0.0002,+0.0150] | p=0.0688
  Full_vs_A4_NoPolarityAnchor(PureGW)    | Brier           | d=+0.0010 | W/T/L= 0/31/ 0 | CI=[-0.0003,+0.0024] | p=0.1474
  Full_vs_A4_NoPolarityAnchor(PureGW)    | Caliper_LOC_AUC | d=+0.0079 | W/T/L= 7/19/ 5 | CI=[-0.0062,+0.0236] | p=0.3481
  Full_vs_A4_NoPolarityAnchor(PureGW)    | MCC_SNM         | d=+0.0068 | W/T/L= 9/18/ 4 | CI=[-0.0036,+0.0177] | p=0.2486
  Full_vs_A5_NoSafeGate(UnweightedFUGW)  | AUC             | d=-0.0007 | W/T/L= 0/29/ 2 | CI=[-0.0038,+0.0023] | p=0.6685
  Full_vs_A5_NoSafeGate(UnweightedFUGW)  | Brier           | d=+0.0001 | W/T/L= 0/31/ 0 | CI=[-0.0004,+0.0007] | p=0.6243
  Full_vs_A5_NoSafeGate(UnweightedFUGW)  | Caliper_LOC_AUC | d=-0.0017 | W/T/L= 2/26/ 3 | CI=[-0.0093,+0.0045] | p=0.6823
  Full_vs_A5_NoSafeGate(UnweightedFUGW)  | MCC_SNM         | d=+0.0012 | W/T/L= 4/24/ 3 | CI=[-0.0049,+0.0073] | p=0.7083
  Full_vs_A6_NoDiscShrink(AllCols)       | AUC             | d=+0.0003 | W/T/L= 0/31/ 0 | CI=[-0.0026,+0.0033] | p=0.8258
  Full_vs_A6_NoDiscShrink(AllCols)       | Brier           | d=+0.0002 | W/T/L= 0/31/ 0 | CI=[-0.0003,+0.0007] | p=0.5673
  Full_vs_A6_NoDiscShrink(AllCols)       | Caliper_LOC_AUC | d=-0.0010 | W/T/L= 3/26/ 2 | CI=[-0.0070,+0.0051] | p=0.7582
  Full_vs_A6_NoDiscShrink(AllCols)       | MCC_SNM         | d=-0.0021 | W/T/L= 4/24/ 3 | CI=[-0.0096,+0.0049] | p=0.5889
  Full_vs_A7_SwapSRMatch-RG              | AUC             | d=-0.0020 | W/T/L= 2/25/ 4 | CI=[-0.0074,+0.0040] | p=0.5177
  Full_vs_A7_SwapSRMatch-RG              | Brier           | d=+0.0004 | W/T/L= 0/31/ 0 | CI=[-0.0005,+0.0013] | p=0.3523
  Full_vs_A7_SwapSRMatch-RG              | Caliper_LOC_AUC | d=+0.0035 | W/T/L= 7/20/ 4 | CI=[-0.0053,+0.0117] | p=0.4361
  Full_vs_A7_SwapSRMatch-RG              | MCC_SNM         | d=-0.0008 | W/T/L= 6/20/ 5 | CI=[-0.0118,+0.0102] | p=0.8918
  Full_vs_G1_CalibratedLOC_LR            | AUC             | d=+0.0015 | W/T/L= 9/14/ 8 | CI=[-0.0129,+0.0151] | p=0.8348
  Full_vs_G1_CalibratedLOC_LR            | Brier           | d=+0.0006 | W/T/L= 0/31/ 0 | CI=[-0.0014,+0.0025] | p=0.5563
* Full_vs_G1_CalibratedLOC_LR            | Caliper_LOC_AUC | d=+0.0461 | W/T/L=20/ 2/ 9 | CI=[+0.0041,+0.0856] | p=0.0350
  Full_vs_G1_CalibratedLOC_LR            | MCC_SNM         | d=+0.0063 | W/T/L= 8/15/ 8 | CI=[-0.0118,+0.0276] | p=0.5615
```
