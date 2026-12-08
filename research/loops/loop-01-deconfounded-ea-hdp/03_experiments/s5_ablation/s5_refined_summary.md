# S5 Ablation-Refined Final Audit Report (`SafeGate-FUGW [S5-Refined]`, Frozen for G2)

- Elapsed: `163.8s` | Refinement budget used: `1/1` (pure simplification: removed noisy pre-residualization).

## 1. Track A Self-Consistent Ablation Table (31 Independent Units)

| method                     |   MCC_SNM |   Caliper_LOC_AUC |    AUC |   MCC_SSC |   Popt |   Recall20LOC |   eIFA |   Brier |    ECE |   SplineLRT_SigPos |   Worst_MCC_SNM |   Med_ROI_SSC |
|:---------------------------|----------:|------------------:|-------:|----------:|-------:|--------------:|-------:|--------:|-------:|-------------------:|----------------:|--------------:|
| S5_Refined_SafeGate-FUGW   |    0.2719 |            0.5881 | 0.7459 |    0.1767 | 0.3627 |        0.1037 | 0.0088 |  0.1468 | 0.1191 |             0.5161 |         -0.0554 |       264     |
| Ab1_NoFUGW(CalibratedLOC)  |    0.2632 |            0.5288 | 0.7354 |    0.1497 | 0.3363 |        0.0885 | 0.0167 |  0.1478 | 0.1142 |             0.0645 |         -0.0554 |       206.731 |
| Ab2_NoAnchor(PureGW)       |    0.272  |            0.5878 | 0.7443 |    0.1793 | 0.3718 |        0.1079 | 0.0096 |  0.1475 | 0.1207 |             0.4839 |         -0.0554 |       264     |
| Ab3_NoSafeGate(Unweighted) |    0.2692 |            0.5824 | 0.7456 |    0.1781 | 0.3685 |        0.1062 | 0.0092 |  0.1465 | 0.1191 |             0.4839 |         -0.0554 |       264     |
| Ab4_NoDiscShrink(AllCols)  |    0.2742 |            0.5831 | 0.7439 |    0.183  | 0.3614 |        0.1062 | 0.0072 |  0.1479 | 0.1237 |             0.4516 |         -0.0949 |       264     |
| Ab5_NoJointLOC_Cond        |    0.2696 |            0.5854 | 0.7454 |    0.179  | 0.3647 |        0.1054 | 0.0087 |  0.1469 | 0.1205 |             0.5161 |         -0.0554 |       264     |

## 2. Decoupled `Pareto-EA` Head Overlay (31 Units)

| method                     |   MCC_SNM |   MCC_SSC |   Popt |   Recall20LOC |   eIFA |   Caliper_LOC_AUC |
|:---------------------------|----------:|----------:|-------:|--------------:|-------:|------------------:|
| ParetoEA(g=0.5)_S5_Refined |   -0.0262 |   -0.0381 | 0.6125 |        0.2968 |  0.027 |            0.5846 |
| ParetoEA(g=1.0)_S5_Refined |   -0.1458 |   -0.2473 | 0.6759 |        0.3483 |  0.04  |            0.5812 |

## 3. Track B Cross-Granularity JIT (3 Dev Units)

| method                     |   MCC_SNM |   Caliper_LOC_AUC |    AUC |   MCC_SSC |   Popt |   Recall20LOC |   eIFA |    Brier |
|:---------------------------|----------:|------------------:|-------:|----------:|-------:|--------------:|-------:|---------:|
| Ab1_NoFUGW(CalibratedLOC)  |    0.1616 |            0.6474 | 0.6511 |    0.0063 | 0.0556 |        0.0095 | 0.1694 |   0.2135 |
| Ab2_NoAnchor(PureGW)       |    0.2624 |            0.6857 | 0.6919 |    0.1063 | 0.186  |        0.0695 | 0.1565 |   0.2003 |
| Ab3_NoSafeGate(Unweighted) |    0.2462 |            0.6975 | 0.6985 |    0.053  | 0.0919 |        0.0226 | 0.1565 |   0.2033 |
| Ab4_NoDiscShrink(AllCols)  |    0.2311 |            0.6907 | 0.6912 |    0.0321 | 0.0843 |        0.0167 | 0.157  |   0.2052 |
| Ab5_NoJointLOC_Cond        |    0.2316 |            0.6918 | 0.6922 |    0.0493 | 0.0924 |        0.0268 | 0.1572 |   0.2041 |
| ParetoEA(g=0.5)_S5_Refined |    0.225  |            0.6884 | 0.6906 |    0.0801 | 0.7988 |        0.7464 | 0.0002 | nan      |
| ParetoEA(g=1.0)_S5_Refined |    0.2103 |            0.6885 | 0.6732 |    0.0674 | 0.8687 |        0.7607 | 0.0002 | nan      |
| S5_Refined_SafeGate-FUGW   |    0.2243 |            0.6883 | 0.6884 |    0.022  | 0.0761 |        0.014  | 0.1596 |   0.2047 |

## 4. PROMISE Multi-Release Stability (7 Families / 28 Releases)

|                 |   S5_Refined_SafeGate-FUGW |
|:----------------|---------------------------:|
| MCC_SNM         |                     0.2695 |
| Caliper_LOC_AUC |                     0.5873 |
| AUC             |                     0.7388 |
| MCC_SSC         |                     0.1474 |
| Brier           |                     0.2241 |

## 5. Paired Statistical Audit (`audit_pairs.py`, N=31, 5000 Bootstrap)

```
* ParetoEA1_S5_Refined_vs_EA-Z(CLAMI)              | Caliper_LOC_AUC | d=+0.0435 | W/T/L=19/ 8/ 4 | CI=[+0.0215,+0.0658] | p=0.0006
* ParetoEA1_S5_Refined_vs_EA-Z(CLAMI)              | Popt            | d=+0.0530 | W/T/L=18/ 9/ 4 | CI=[+0.0289,+0.0799] | p=0.0006
* ParetoEA1_S5_Refined_vs_EA-Z(CLAMI)              | Recall20LOC     | d=+0.0394 | W/T/L=17/ 6/ 8 | CI=[+0.0023,+0.0753] | p=0.0442
  ParetoEA1_S5_Refined_vs_EA-Z(CLAMI)              | eIFA            | d=-0.0028 | W/T/L= 4/20/ 7 | CI=[-0.0105,+0.0049] | p=0.4637
* ParetoEA1_S5_Refined_vs_EA-Z(ManualDown)         | Caliper_LOC_AUC | d=+0.1030 | W/T/L=23/ 1/ 7 | CI=[+0.0549,+0.1550] | p=0.0002
* ParetoEA1_S5_Refined_vs_EA-Z(ManualDown)         | Popt            | d=+0.0112 | W/T/L=10/19/ 2 | CI=[+0.0016,+0.0209] | p=0.0258
  ParetoEA1_S5_Refined_vs_EA-Z(ManualDown)         | Recall20LOC     | d=+0.0026 | W/T/L=11/11/ 9 | CI=[-0.0178,+0.0231] | p=0.8060
  ParetoEA1_S5_Refined_vs_EA-Z(ManualDown)         | eIFA            | d=-0.0094 | W/T/L= 2/22/ 7 | CI=[-0.0210,+0.0006] | p=0.1070
  ParetoEA1_S5_Refined_vs_EA-Z(Z-Sum)              | Caliper_LOC_AUC | d=+0.0222 | W/T/L=10/19/ 2 | CI=[-0.0066,+0.0542] | p=0.1760
  ParetoEA1_S5_Refined_vs_EA-Z(Z-Sum)              | Popt            | d=+0.0045 | W/T/L= 9/17/ 5 | CI=[-0.0066,+0.0151] | p=0.4469
  ParetoEA1_S5_Refined_vs_EA-Z(Z-Sum)              | Recall20LOC     | d=-0.0170 | W/T/L= 7/13/11 | CI=[-0.0370,+0.0006] | p=0.0860
* ParetoEA1_S5_Refined_vs_EA-Z(Z-Sum)              | eIFA            | d=+0.0085 | W/T/L= 3/27/ 1 | CI=[+0.0014,+0.0174] | p=0.0432
* ParetoEA1_S5_Refined_vs_ManualUp                 | Caliper_LOC_AUC | d=+0.1154 | W/T/L=23/ 5/ 3 | CI=[+0.0728,+0.1601] | p=0.0002
* ParetoEA1_S5_Refined_vs_ManualUp                 | Popt            | d=+0.0120 | W/T/L= 8/22/ 1 | CI=[+0.0044,+0.0200] | p=0.0032
  ParetoEA1_S5_Refined_vs_ManualUp                 | Recall20LOC     | d=-0.0027 | W/T/L=11/13/ 7 | CI=[-0.0209,+0.0144] | p=0.7726
* ParetoEA1_S5_Refined_vs_ManualUp                 | eIFA            | d=+0.0118 | W/T/L= 6/24/ 1 | CI=[+0.0033,+0.0221] | p=0.0160
* S5_Refined_vs_Ab1_NoFUGW(CalibratedLOC)          | AUC             | d=+0.0105 | W/T/L=10/19/ 2 | CI=[+0.0025,+0.0184] | p=0.0178
  S5_Refined_vs_Ab1_NoFUGW(CalibratedLOC)          | Brier           | d=+0.0010 | W/T/L= 0/31/ 0 | CI=[-0.0012,+0.0034] | p=0.4441
* S5_Refined_vs_Ab1_NoFUGW(CalibratedLOC)          | Caliper_LOC_AUC | d=+0.0593 | W/T/L=21/ 3/ 7 | CI=[+0.0272,+0.0937] | p=0.0020
  S5_Refined_vs_Ab1_NoFUGW(CalibratedLOC)          | MCC_SNM         | d=+0.0086 | W/T/L= 8/18/ 5 | CI=[-0.0086,+0.0268] | p=0.3647
  S5_Refined_vs_Ab2_NoAnchor(PureGW)               | AUC             | d=+0.0016 | W/T/L= 1/30/ 0 | CI=[-0.0011,+0.0043] | p=0.2673
  S5_Refined_vs_Ab2_NoAnchor(PureGW)               | Brier           | d=+0.0007 | W/T/L= 0/31/ 0 | CI=[-0.0002,+0.0014] | p=0.1164
  S5_Refined_vs_Ab2_NoAnchor(PureGW)               | Caliper_LOC_AUC | d=+0.0002 | W/T/L= 6/20/ 5 | CI=[-0.0095,+0.0102] | p=0.9666
  S5_Refined_vs_Ab2_NoAnchor(PureGW)               | MCC_SNM         | d=-0.0001 | W/T/L= 4/25/ 2 | CI=[-0.0079,+0.0060] | p=0.9798
  S5_Refined_vs_Ab3_NoSafeGate(Unweighted)         | AUC             | d=+0.0004 | W/T/L= 0/31/ 0 | CI=[-0.0015,+0.0021] | p=0.7061
  S5_Refined_vs_Ab3_NoSafeGate(Unweighted)         | Brier           | d=-0.0003 | W/T/L= 0/31/ 0 | CI=[-0.0008,+0.0003] | p=0.3415
* S5_Refined_vs_Ab3_NoSafeGate(Unweighted)         | Caliper_LOC_AUC | d=+0.0057 | W/T/L= 2/29/ 0 | CI=[+0.0017,+0.0111] | p=0.0046
  S5_Refined_vs_Ab3_NoSafeGate(Unweighted)         | MCC_SNM         | d=+0.0027 | W/T/L= 3/27/ 1 | CI=[-0.0023,+0.0073] | p=0.2867
  S5_Refined_vs_Ab4_NoDiscShrink(AllCols)          | AUC             | d=+0.0020 | W/T/L= 1/30/ 0 | CI=[-0.0010,+0.0052] | p=0.2204
* S5_Refined_vs_Ab4_NoDiscShrink(AllCols)          | Brier           | d=+0.0011 | W/T/L= 0/31/ 0 | CI=[+0.0005,+0.0017] | p=0.0022
  S5_Refined_vs_Ab4_NoDiscShrink(AllCols)          | Caliper_LOC_AUC | d=+0.0050 | W/T/L= 5/19/ 7 | CI=[-0.0092,+0.0222] | p=0.5859
  S5_Refined_vs_Ab4_NoDiscShrink(AllCols)          | MCC_SNM         | d=-0.0023 | W/T/L= 2/26/ 3 | CI=[-0.0080,+0.0033] | p=0.4275
  S5_Refined_vs_Ab5_NoJointLOC_Cond                | AUC             | d=+0.0005 | W/T/L= 0/31/ 0 | CI=[-0.0001,+0.0013] | p=0.1542
  S5_Refined_vs_Ab5_NoJointLOC_Cond                | Brier           | d=+0.0001 | W/T/L= 0/31/ 0 | CI=[-0.0001,+0.0002] | p=0.5649
* S5_Refined_vs_Ab5_NoJointLOC_Cond                | Caliper_LOC_AUC | d=+0.0027 | W/T/L= 1/30/ 0 | CI=[+0.0006,+0.0057] | p=0.0082
  S5_Refined_vs_Ab5_NoJointLOC_Cond                | MCC_SNM         | d=+0.0022 | W/T/L= 1/30/ 0 | CI=[-0.0004,+0.0052] | p=0.1386
* S5_Refined_vs_CCA+(LOC-align)                    | AUC             | d=+0.0677 | W/T/L=23/ 7/ 1 | CI=[+0.0408,+0.0977] | p=0.0002
* S5_Refined_vs_CCA+(LOC-align)                    | Brier           | d=+0.0074 | W/T/L= 4/27/ 0 | CI=[+0.0031,+0.0120] | p=0.0032
* S5_Refined_vs_CCA+(LOC-align)                    | Caliper_LOC_AUC | d=+0.0849 | W/T/L=21/ 6/ 4 | CI=[+0.0423,+0.1305] | p=0.0006
* S5_Refined_vs_CCA+(LOC-align)                    | MCC_SNM         | d=+0.0626 | W/T/L=23/ 6/ 2 | CI=[+0.0328,+0.0980] | p=0.0002
  S5_Refined_vs_CLAMI                              | AUC             | d=+0.0060 | W/T/L= 5/23/ 3 | CI=[-0.0032,+0.0154] | p=0.2240
* S5_Refined_vs_CLAMI                              | Brier           | d=+0.1637 | W/T/L=28/ 0/ 3 | CI=[+0.1268,+0.1962] | p=0.0002
* S5_Refined_vs_CLAMI                              | Caliper_LOC_AUC | d=+0.0327 | W/T/L=19/ 5/ 7 | CI=[+0.0064,+0.0590] | p=0.0248
  S5_Refined_vs_CLAMI                              | MCC_SNM         | d=+0.0010 | W/T/L=12/13/ 6 | CI=[-0.0186,+0.0186] | p=0.9196
* S5_Refined_vs_EMKCA                              | AUC             | d=+0.1033 | W/T/L=29/ 1/ 1 | CI=[+0.0692,+0.1423] | p=0.0002
* S5_Refined_vs_EMKCA                              | Brier           | d=+0.0106 | W/T/L= 9/22/ 0 | CI=[+0.0048,+0.0166] | p=0.0012
* S5_Refined_vs_EMKCA                              | Caliper_LOC_AUC | d=+0.0772 | W/T/L=25/ 4/ 2 | CI=[+0.0450,+0.1111] | p=0.0002
* S5_Refined_vs_EMKCA                              | MCC_SNM         | d=+0.0502 | W/T/L=18/11/ 2 | CI=[+0.0224,+0.0823] | p=0.0004
* S5_Refined_vs_HDP-KS                             | AUC             | d=+0.0204 | W/T/L=16/12/ 3 | CI=[+0.0037,+0.0365] | p=0.0202
  S5_Refined_vs_HDP-KS                             | Brier           | d=+0.0038 | W/T/L= 4/26/ 1 | CI=[-0.0009,+0.0085] | p=0.1334
  S5_Refined_vs_HDP-KS                             | Caliper_LOC_AUC | d=+0.0185 | W/T/L=15/ 9/ 7 | CI=[-0.0092,+0.0444] | p=0.1972
* S5_Refined_vs_HDP-KS                             | MCC_SNM         | d=+0.0347 | W/T/L=15/11/ 5 | CI=[+0.0067,+0.0614] | p=0.0230
* S5_Refined_vs_KSETE                              | AUC             | d=+0.0899 | W/T/L=27/ 3/ 1 | CI=[+0.0601,+0.1242] | p=0.0002
* S5_Refined_vs_KSETE                              | Brier           | d=+0.0848 | W/T/L=28/ 1/ 2 | CI=[+0.0633,+0.1037] | p=0.0002
* S5_Refined_vs_KSETE                              | Caliper_LOC_AUC | d=+0.0880 | W/T/L=20/ 8/ 3 | CI=[+0.0448,+0.1400] | p=0.0006
* S5_Refined_vs_KSETE                              | MCC_SNM         | d=+0.0565 | W/T/L=18/10/ 3 | CI=[+0.0264,+0.0906] | p=0.0004
* S5_Refined_vs_ManualDown                         | AUC             | d=+0.0106 | W/T/L=10/19/ 2 | CI=[+0.0025,+0.0186] | p=0.0154
* S5_Refined_vs_ManualDown                         | Caliper_LOC_AUC | d=+0.0647 | W/T/L=20/ 3/ 8 | CI=[+0.0262,+0.1074] | p=0.0034
  S5_Refined_vs_ManualDown                         | MCC_SNM         | d=+0.0086 | W/T/L= 8/18/ 5 | CI=[-0.0088,+0.0259] | p=0.3601
* S5_Refined_vs_ONE                                | AUC             | d=+0.0817 | W/T/L=26/ 4/ 1 | CI=[+0.0594,+0.1063] | p=0.0002
* S5_Refined_vs_ONE                                | Caliper_LOC_AUC | d=+0.0666 | W/T/L=20/ 3/ 8 | CI=[+0.0270,+0.1130] | p=0.0030
* S5_Refined_vs_ONE                                | MCC_SNM         | d=+0.0586 | W/T/L=23/ 7/ 1 | CI=[+0.0333,+0.0837] | p=0.0002
* S5_Refined_vs_Resid-Z-Sum                        | AUC             | d=+0.1746 | W/T/L=27/ 2/ 2 | CI=[+0.1256,+0.2205] | p=0.0002
  S5_Refined_vs_Resid-Z-Sum                        | Caliper_LOC_AUC | d=+0.0166 | W/T/L=11/14/ 6 | CI=[-0.0073,+0.0430] | p=0.2328
* S5_Refined_vs_Resid-Z-Sum                        | MCC_SNM         | d=+0.1364 | W/T/L=26/ 1/ 4 | CI=[+0.0785,+0.1899] | p=0.0004
* S5_Refined_vs_Z-Sum                              | AUC             | d=+0.0174 | W/T/L=16/13/ 2 | CI=[+0.0002,+0.0319] | p=0.0404
  S5_Refined_vs_Z-Sum                              | Caliper_LOC_AUC | d=+0.0143 | W/T/L=10/14/ 7 | CI=[-0.0091,+0.0385] | p=0.2811
  S5_Refined_vs_Z-Sum                              | MCC_SNM         | d=+0.0041 | W/T/L=13/12/ 6 | CI=[-0.0175,+0.0227] | p=0.7003
```
