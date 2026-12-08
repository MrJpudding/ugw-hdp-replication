# Loop 02 S3-Subset Screening Report (N=12 Stratified Fresh Dev, elapsed 43.0s)

## 1. Risk Classification & Calibration Models (N=12)

| method                        |   MCC_SNM |   MCC_SSC |   Caliper |    AUC |   Popt |   Rec20 |   eIFA |    Brier |   SplineLRT |   Worst_MCC |
|:------------------------------|----------:|----------:|----------:|-------:|-------:|--------:|-------:|---------:|------------:|------------:|
| ManualDown                    |    0.2089 |    0.0911 |    0.5116 | 0.6939 | 0.1762 |  0.0462 | 0.0063 | nan      |      0      |      0.0027 |
| Z-Sum                         |    0.1761 |    0.1117 |    0.5342 | 0.6646 | 0.2211 |  0.0564 | 0.0027 | nan      |      0.3333 |      0.0478 |
| CLAMI                         |    0.198  |    0.1218 |    0.5225 | 0.6842 | 0.2145 |  0.0648 | 0.0016 |   0.3464 |      0.3333 |      0.0478 |
| Loop01_SafeGate-FUGW          |    0.2157 |    0.1249 |    0.5462 | 0.6981 | 0.1991 |  0.0559 | 0.0007 |   0.2975 |      0.5833 |      0.0478 |
| Loop01_FUGW_Unweighted        |    0.2147 |    0.1371 |    0.5481 | 0.697  | 0.2054 |  0.0635 | 0.0007 |   0.2986 |      0.5833 |      0.0478 |
| Loop01_PureGW                 |    0.2117 |    0.1253 |    0.5421 | 0.6955 | 0.2069 |  0.0609 | 0.0012 |   0.2976 |      0.5833 |      0.0478 |
| Loop01_PureGW_Unweighted      |    0.211  |    0.13   |    0.5439 | 0.6952 | 0.2147 |  0.0643 | 0.0012 |   0.2994 |      0.5833 |      0.0478 |
| HDP-KS                        |    0.169  |    0.1113 |    0.5232 | 0.6607 | 0.2463 |  0.0855 | 0      |   0.2967 |      0.1667 |     -0.0206 |
| CCA+(LOC-align)               |    0.2079 |    0.1035 |    0.5385 | 0.6821 | 0.2061 |  0.0557 | 0.0074 |   0.3004 |      0.3333 |      0.0027 |
| L2I1_CA-UGW(NoJointLOC)       |    0.2126 |    0.1347 |    0.5413 | 0.6949 | 0.2151 |  0.0653 | 0.0007 |   0.2989 |      0.5833 |      0.0478 |
| L2I1_CA-UGW(CouplingLOC)      |    0.2127 |    0.1341 |    0.5406 | 0.6949 | 0.214  |  0.0649 | 0.0007 |   0.299  |      0.5833 |      0.0478 |
| L2I2_UGW-PolFuse(SignedZ)     |    0.211  |    0.1329 |    0.5405 | 0.6946 | 0.2145 |  0.0646 | 0.0007 |   0.2992 |      0.5833 |      0.0478 |
| L2I2_UGW-PolFuse(SignedCLAMI) |    0.212  |    0.1296 |    0.5383 | 0.6939 | 0.2121 |  0.0632 | 0.0012 |   0.2998 |      0.5833 |      0.0478 |
| L2I2_UGW-PolFuse(Hybrid)      |    0.2093 |    0.1333 |    0.5397 | 0.694  | 0.2129 |  0.0637 | 0.0012 |   0.2995 |      0.5833 |      0.0478 |
| L2I2_Ctrl_SignedCLAMI_Cal     |    0.1953 |    0.1106 |    0.5108 | 0.6856 | 0.2144 |  0.0585 | 0.0033 |   0.3024 |      0.4167 |      0.0027 |
| L2I3_Dual-UGW                 |    0.2084 |    0.1275 |    0.5383 | 0.6934 | 0.2209 |  0.0739 | 0.0011 |   0.2969 |      0.5    |      0.0478 |

## 2. Decoupled Effort-Aware Ranking Heads (N=12)

| method                           |   Popt |   Rec20 |   eIFA |   Caliper |   MCC_SNM |   MCC_SSC |
|:---------------------------------|-------:|--------:|-------:|----------:|----------:|----------:|
| ManualUp                         | 0.8236 |  0.5387 | 0.0186 |    0.4884 |   -0.2182 |   -0.2031 |
| EA-Z(ManualDown)                 | 0.8235 |  0.5383 | 0.02   |    0.4957 |   -0.2192 |   -0.2037 |
| EA-Z(Z-Sum)                      | 0.8112 |  0.5258 | 0.0208 |    0.5262 |   -0.2106 |   -0.1865 |
| EA-Z(CLAMI)                      | 0.7068 |  0.3859 | 0.0139 |    0.5053 |   -0.1401 |   -0.108  |
| EA-Z(Loop01_PureGW)              | 0.8165 |  0.5325 | 0.0181 |    0.5335 |   -0.2065 |   -0.1838 |
| L2I4_EBDensity(q25)_PolFuse      | 0.7265 |  0.4292 | 0.0062 |    0.529  |   -0.0517 |   -0.076  |
| L2I4_EBDensity(q50)_PolFuse      | 0.6022 |  0.3219 | 0.0069 |    0.5298 |    0.0424 |    0.0032 |
| L2I4_EBDensity(q25)_CA-UGW       | 0.719  |  0.4171 | 0.0054 |    0.5378 |   -0.0448 |   -0.0726 |
| L2I4_EBDensity(q25)_Loop01PureGW | 0.706  |  0.4101 | 0.0063 |    0.536  |   -0.0254 |   -0.0464 |
| L2I4_EBDensity(q50)_Loop01PureGW | 0.59   |  0.3179 | 0.01   |    0.5339 |    0.046  |    0.0365 |

## 3. Per-Suite Risk Means (`MCC_SNM` / `MCC_SSC` / `Caliper` / `AUC`)

### defectors_py (N=6)

| method                        |   MCC_SNM |   MCC_SSC |   Caliper |    AUC |   eIFA |    Brier |
|:------------------------------|----------:|----------:|----------:|-------:|-------:|---------:|
| ManualDown                    |    0.1358 |    0.0544 |    0.5094 | 0.6313 | 0.0114 | nan      |
| Z-Sum                         |    0.1284 |    0.0861 |    0.5318 | 0.6332 | 0.0025 | nan      |
| CLAMI                         |    0.1196 |    0.0908 |    0.5089 | 0.629  | 0.0015 |   0.3727 |
| Loop01_SafeGate-FUGW          |    0.132  |    0.0854 |    0.5399 | 0.6354 | 0.0014 |   0.4045 |
| Loop01_FUGW_Unweighted        |    0.1346 |    0.0967 |    0.5421 | 0.635  | 0.0014 |   0.4051 |
| Loop01_PureGW                 |    0.128  |    0.0862 |    0.5279 | 0.6328 | 0.0025 |   0.4055 |
| Loop01_PureGW_Unweighted      |    0.1264 |    0.0862 |    0.5293 | 0.6335 | 0.0025 |   0.4071 |
| HDP-KS                        |    0.1171 |    0.0715 |    0.5218 | 0.6218 | 0      |   0.4034 |
| CCA+(LOC-align)               |    0.1356 |    0.068  |    0.5162 | 0.6192 | 0.0124 |   0.411  |
| L2I1_CA-UGW(NoJointLOC)       |    0.1338 |    0.0915 |    0.5285 | 0.6342 | 0.0014 |   0.4052 |
| L2I1_CA-UGW(CouplingLOC)      |    0.1338 |    0.0915 |    0.5274 | 0.6339 | 0.0014 |   0.4054 |
| L2I2_UGW-PolFuse(SignedZ)     |    0.1286 |    0.0892 |    0.5274 | 0.6337 | 0.0014 |   0.4058 |
| L2I2_UGW-PolFuse(SignedCLAMI) |    0.1332 |    0.0836 |    0.5249 | 0.6329 | 0.0025 |   0.4064 |
| L2I2_UGW-PolFuse(Hybrid)      |    0.1294 |    0.0862 |    0.5256 | 0.6327 | 0.0025 |   0.4062 |
| L2I2_Ctrl_SignedCLAMI_Cal     |    0.111  |    0.0699 |    0.48   | 0.6292 | 0.0025 |   0.409  |
| L2I3_Dual-UGW                 |    0.1294 |    0.0747 |    0.5199 | 0.6329 | 0      |   0.3799 |

### github15 (N=3)

| method                        |   MCC_SNM |   MCC_SSC |   Caliper |    AUC |   eIFA |    Brier |
|:------------------------------|----------:|----------:|----------:|-------:|-------:|---------:|
| ManualDown                    |    0.2826 |    0.1822 |    0.5174 | 0.7607 | 0.0025 | nan      |
| Z-Sum                         |    0.224  |    0.1756 |    0.4529 | 0.7016 | 0.0057 | nan      |
| CLAMI                         |    0.2822 |    0.1813 |    0.5123 | 0.7478 | 0.0034 |   0.337  |
| Loop01_SafeGate-FUGW          |    0.304  |    0.2225 |    0.5229 | 0.7605 | 0      |   0.1181 |
| Loop01_FUGW_Unweighted        |    0.2908 |    0.2294 |    0.5165 | 0.757  | 0      |   0.1183 |
| Loop01_PureGW                 |    0.2839 |    0.2094 |    0.502  | 0.7498 | 0      |   0.1201 |
| Loop01_PureGW_Unweighted      |    0.2832 |    0.2146 |    0.4988 | 0.7479 | 0      |   0.1204 |
| HDP-KS                        |    0.2024 |    0.1623 |    0.4293 | 0.6916 | 0      |   0.1272 |
| CCA+(LOC-align)               |    0.2875 |    0.1842 |    0.5424 | 0.7572 | 0.0047 |   0.1286 |
| L2I1_CA-UGW(NoJointLOC)       |    0.2887 |    0.2272 |    0.513  | 0.7544 | 0      |   0.1189 |
| L2I1_CA-UGW(CouplingLOC)      |    0.2887 |    0.2252 |    0.5122 | 0.7544 | 0      |   0.1189 |
| L2I2_UGW-PolFuse(SignedZ)     |    0.291  |    0.2245 |    0.5116 | 0.7542 | 0      |   0.1189 |
| L2I2_UGW-PolFuse(SignedCLAMI) |    0.2913 |    0.226  |    0.5136 | 0.7562 | 0      |   0.1185 |
| L2I2_UGW-PolFuse(Hybrid)      |    0.2877 |    0.2323 |    0.5152 | 0.7555 | 0      |   0.1187 |
| L2I2_Ctrl_SignedCLAMI_Cal     |    0.292  |    0.1892 |    0.5194 | 0.756  | 0.0083 |   0.1193 |
| L2I3_Dual-UGW                 |    0.288  |    0.2334 |    0.5321 | 0.7584 | 0.0043 |   0.1746 |

### apachejit (N=3)

| method                        |   MCC_SNM |   MCC_SSC |   Caliper |    AUC |   eIFA |    Brier |
|:------------------------------|----------:|----------:|----------:|-------:|-------:|---------:|
| ManualDown                    |    0.2816 |    0.0732 |    0.5102 | 0.7523 | 0      | nan      |
| Z-Sum                         |    0.2233 |    0.099  |    0.6206 | 0.6906 | 0      | nan      |
| CLAMI                         |    0.2707 |    0.124  |    0.56   | 0.7309 | 0.0002 |   0.3033 |
| Loop01_SafeGate-FUGW          |    0.2948 |    0.1061 |    0.5821 | 0.761  | 0      |   0.2628 |
| Loop01_FUGW_Unweighted        |    0.2989 |    0.1256 |    0.5916 | 0.761  | 0      |   0.2659 |
| Loop01_PureGW                 |    0.3068 |    0.1193 |    0.6104 | 0.7667 | 0      |   0.2594 |
| Loop01_PureGW_Unweighted      |    0.3083 |    0.133  |    0.6183 | 0.766  | 0      |   0.2632 |
| HDP-KS                        |    0.2395 |    0.1398 |    0.6201 | 0.7077 | 0      |   0.2527 |
| CCA+(LOC-align)               |    0.2731 |    0.0938 |    0.579  | 0.7327 | 0      |   0.251  |
| L2I1_CA-UGW(NoJointLOC)       |    0.294  |    0.1286 |    0.5953 | 0.7568 | 0      |   0.2663 |
| L2I1_CA-UGW(CouplingLOC)      |    0.2943 |    0.128  |    0.5953 | 0.7573 | 0      |   0.2662 |
| L2I2_UGW-PolFuse(SignedZ)     |    0.2959 |    0.1288 |    0.5958 | 0.7569 | 0      |   0.2663 |
| L2I2_UGW-PolFuse(SignedCLAMI) |    0.2904 |    0.1253 |    0.5899 | 0.7536 | 0      |   0.2677 |
| L2I2_UGW-PolFuse(Hybrid)      |    0.2907 |    0.1283 |    0.5925 | 0.755  | 0      |   0.267  |
| L2I2_Ctrl_SignedCLAMI_Cal     |    0.2673 |    0.1135 |    0.5639 | 0.7279 | 0      |   0.2723 |
| L2I3_Dual-UGW                 |    0.2866 |    0.1272 |    0.5816 | 0.7493 | 0.0001 |   0.2534 |

### Paired Audit: `L2I1_CA-UGW(NoJointLOC)` (N=12)
| baseline             | metric          |   gain_mean |   wins |   ties |   losses |   p_raw |
|:---------------------|:----------------|------------:|-------:|-------:|---------:|--------:|
| ManualDown           | MCC_SNM         |      0.0036 |      6 |      2 |        4 |  0.6514 |
| CLAMI                | MCC_SNM         |      0.0146 |      6 |      4 |        2 |  0.0801 |
| Loop01_PureGW        | MCC_SNM         |      0.0009 |      3 |      6 |        3 |  0.7188 |
| Loop01_SafeGate-FUGW | MCC_SNM         |     -0.0031 |      3 |      7 |        2 |  0.5625 |
| ManualDown           | MCC_SSC         |      0.0437 |      8 |      1 |        3 |  0.041  |
| CLAMI                | MCC_SSC         |      0.013  |      8 |      1 |        3 |  0.1816 |
| Loop01_PureGW        | MCC_SSC         |      0.0094 |      6 |      6 |        0 |  0.0156 |
| Loop01_SafeGate-FUGW | MCC_SSC         |      0.0099 |      5 |      6 |        1 |  0.0547 |
| ManualDown           | Caliper_LOC_AUC |      0.0297 |      6 |      2 |        4 |  0.2573 |
| CLAMI                | Caliper_LOC_AUC |      0.0188 |      9 |      1 |        2 |  0.0537 |
| Loop01_PureGW        | Caliper_LOC_AUC |     -0.0008 |      4 |      4 |        4 |  0.9009 |
| Loop01_SafeGate-FUGW | Caliper_LOC_AUC |     -0.0049 |      3 |      3 |        6 |  0.3584 |
| ManualDown           | AUC             |      0.001  |      5 |      2 |        5 |  0.8716 |
| CLAMI                | AUC             |      0.0107 |      6 |      5 |        1 |  0.0171 |
| Loop01_PureGW        | AUC             |     -0.0006 |      1 |      8 |        3 |  0.751  |
| Loop01_SafeGate-FUGW | AUC             |     -0.0032 |      0 |      8 |        4 |  0.0254 |

### Paired Audit: `L2I1_CA-UGW(CouplingLOC)` (N=12)
| baseline             | metric          |   gain_mean |   wins |   ties |   losses |   p_raw |
|:---------------------|:----------------|------------:|-------:|-------:|---------:|--------:|
| ManualDown           | MCC_SNM         |      0.0037 |      6 |      2 |        4 |  0.6436 |
| CLAMI                | MCC_SNM         |      0.0146 |      6 |      4 |        2 |  0.0801 |
| Loop01_PureGW        | MCC_SNM         |      0.001  |      3 |      6 |        3 |  0.7031 |
| Loop01_SafeGate-FUGW | MCC_SNM         |     -0.003  |      4 |      6 |        2 |  0.5625 |
| ManualDown           | MCC_SSC         |      0.043  |      8 |      1 |        3 |  0.0415 |
| CLAMI                | MCC_SSC         |      0.0123 |      8 |      1 |        3 |  0.2002 |
| Loop01_PureGW        | MCC_SSC         |      0.0088 |      6 |      6 |        0 |  0.0312 |
| Loop01_SafeGate-FUGW | MCC_SSC         |      0.0092 |      5 |      6 |        1 |  0.0781 |
| ManualDown           | Caliper_LOC_AUC |      0.029  |      6 |      2 |        4 |  0.2534 |
| CLAMI                | Caliper_LOC_AUC |      0.0181 |      9 |      1 |        2 |  0.0557 |
| Loop01_PureGW        | Caliper_LOC_AUC |     -0.0015 |      4 |      3 |        5 |  0.8115 |
| Loop01_SafeGate-FUGW | Caliper_LOC_AUC |     -0.0056 |      3 |      2 |        7 |  0.2783 |
| ManualDown           | AUC             |      0.0009 |      5 |      3 |        4 |  0.8726 |
| CLAMI                | AUC             |      0.0107 |      7 |      4 |        1 |  0.0176 |
| Loop01_PureGW        | AUC             |     -0.0007 |      1 |      8 |        3 |  0.7334 |
| Loop01_SafeGate-FUGW | AUC             |     -0.0032 |      0 |      8 |        4 |  0.0093 |

### Paired Audit: `L2I2_UGW-PolFuse(SignedZ)` (N=12)
| baseline             | metric          |   gain_mean |   wins |   ties |   losses |   p_raw |
|:---------------------|:----------------|------------:|-------:|-------:|---------:|--------:|
| ManualDown           | MCC_SNM         |      0.0021 |      7 |      1 |        4 |  0.8115 |
| CLAMI                | MCC_SNM         |      0.013  |      7 |      3 |        2 |  0.0859 |
| Loop01_PureGW        | MCC_SNM         |     -0.0006 |      2 |      6 |        4 |  0.8281 |
| Loop01_SafeGate-FUGW | MCC_SNM         |     -0.0047 |      2 |      6 |        4 |  0.3047 |
| ManualDown           | MCC_SSC         |      0.0419 |      8 |      1 |        3 |  0.0439 |
| CLAMI                | MCC_SSC         |      0.0112 |      7 |      2 |        3 |  0.2451 |
| Loop01_PureGW        | MCC_SSC         |      0.0076 |      6 |      5 |        1 |  0.0312 |
| Loop01_SafeGate-FUGW | MCC_SSC         |      0.0081 |      5 |      4 |        3 |  0.1641 |
| ManualDown           | Caliper_LOC_AUC |      0.0289 |      6 |      2 |        4 |  0.2671 |
| CLAMI                | Caliper_LOC_AUC |      0.018  |      9 |      1 |        2 |  0.061  |
| Loop01_PureGW        | Caliper_LOC_AUC |     -0.0015 |      4 |      4 |        4 |  0.7979 |
| Loop01_SafeGate-FUGW | Caliper_LOC_AUC |     -0.0057 |      3 |      2 |        7 |  0.269  |
| ManualDown           | AUC             |      0.0007 |      5 |      3 |        4 |  0.9087 |
| CLAMI                | AUC             |      0.0105 |      6 |      5 |        1 |  0.0186 |
| Loop01_PureGW        | AUC             |     -0.0009 |      1 |      8 |        3 |  0.6455 |
| Loop01_SafeGate-FUGW | AUC             |     -0.0034 |      0 |      9 |        3 |  0.0054 |

### Paired Audit: `L2I2_UGW-PolFuse(SignedCLAMI)` (N=12)
| baseline             | metric          |   gain_mean |   wins |   ties |   losses |   p_raw |
|:---------------------|:----------------|------------:|-------:|-------:|---------:|--------:|
| ManualDown           | MCC_SNM         |      0.0031 |      6 |      1 |        5 |  0.6328 |
| CLAMI                | MCC_SNM         |      0.014  |      6 |      3 |        3 |  0.082  |
| Loop01_PureGW        | MCC_SNM         |      0.0003 |      4 |      5 |        3 |  0.9297 |
| Loop01_SafeGate-FUGW | MCC_SNM         |     -0.0037 |      2 |      5 |        5 |  0.1719 |
| ManualDown           | MCC_SSC         |      0.0386 |      8 |      1 |        3 |  0.0591 |
| CLAMI                | MCC_SSC         |      0.0079 |      5 |      4 |        3 |  0.5039 |
| Loop01_PureGW        | MCC_SSC         |      0.0043 |      2 |      7 |        3 |  0.6406 |
| Loop01_SafeGate-FUGW | MCC_SSC         |      0.0048 |      5 |      4 |        3 |  0.5234 |
| ManualDown           | Caliper_LOC_AUC |      0.0267 |      7 |      1 |        4 |  0.2686 |
| CLAMI                | Caliper_LOC_AUC |      0.0158 |      9 |      2 |        1 |  0.0107 |
| Loop01_PureGW        | Caliper_LOC_AUC |     -0.0038 |      3 |      4 |        5 |  0.604  |
| Loop01_SafeGate-FUGW | Caliper_LOC_AUC |     -0.0079 |      2 |      3 |        7 |  0.2998 |
| ManualDown           | AUC             |     -0      |      4 |      4 |        4 |  0.9937 |
| CLAMI                | AUC             |      0.0097 |      6 |      5 |        1 |  0.0142 |
| Loop01_PureGW        | AUC             |     -0.0016 |      1 |      8 |        3 |  0.563  |
| Loop01_SafeGate-FUGW | AUC             |     -0.0042 |      0 |      8 |        4 |  0.0059 |

### Paired Audit: `L2I2_UGW-PolFuse(Hybrid)` (N=12)
| baseline             | metric          |   gain_mean |   wins |   ties |   losses |   p_raw |
|:---------------------|:----------------|------------:|-------:|-------:|---------:|--------:|
| ManualDown           | MCC_SNM         |      0.0004 |      5 |      3 |        4 |  0.9727 |
| CLAMI                | MCC_SNM         |      0.0113 |      5 |      4 |        3 |  0.1484 |
| Loop01_PureGW        | MCC_SNM         |     -0.0024 |      2 |      7 |        3 |  0.3906 |
| Loop01_SafeGate-FUGW | MCC_SNM         |     -0.0064 |      1 |      5 |        6 |  0.0625 |
| ManualDown           | MCC_SSC         |      0.0422 |      8 |      1 |        3 |  0.0376 |
| CLAMI                | MCC_SSC         |      0.0115 |      6 |      3 |        3 |  0.3008 |
| Loop01_PureGW        | MCC_SSC         |      0.008  |      4 |      7 |        1 |  0.1875 |
| Loop01_SafeGate-FUGW | MCC_SSC         |      0.0084 |      6 |      3 |        3 |  0.2031 |
| ManualDown           | Caliper_LOC_AUC |      0.0281 |      6 |      3 |        3 |  0.2686 |
| CLAMI                | Caliper_LOC_AUC |      0.0172 |      9 |      2 |        1 |  0.0049 |
| Loop01_PureGW        | Caliper_LOC_AUC |     -0.0023 |      2 |      5 |        5 |  0.6338 |
| Loop01_SafeGate-FUGW | Caliper_LOC_AUC |     -0.0065 |      2 |      2 |        8 |  0.1152 |
| ManualDown           | AUC             |      0.0001 |      4 |      4 |        4 |  0.9878 |
| CLAMI                | AUC             |      0.0098 |      6 |      5 |        1 |  0.019  |
| Loop01_PureGW        | AUC             |     -0.0015 |      1 |      8 |        3 |  0.5693 |
| Loop01_SafeGate-FUGW | AUC             |     -0.0041 |      0 |      8 |        4 |  0.0029 |

### Paired Audit: `L2I3_Dual-UGW` (N=12)
| baseline             | metric          |   gain_mean |   wins |   ties |   losses |   p_raw |
|:---------------------|:----------------|------------:|-------:|-------:|---------:|--------:|
| ManualDown           | MCC_SNM         |     -0.0006 |      4 |      3 |        5 |  0.9434 |
| CLAMI                | MCC_SNM         |      0.0104 |      5 |      4 |        3 |  0.1875 |
| Loop01_PureGW        | MCC_SNM         |     -0.0033 |      3 |      4 |        5 |  0.3984 |
| Loop01_SafeGate-FUGW | MCC_SNM         |     -0.0073 |      1 |      5 |        6 |  0.0781 |
| ManualDown           | MCC_SSC         |      0.0364 |      8 |      1 |        3 |  0.1035 |
| CLAMI                | MCC_SSC         |      0.0057 |      6 |      1 |        5 |  0.7178 |
| Loop01_PureGW        | MCC_SSC         |      0.0022 |      5 |      3 |        4 |  0.832  |
| Loop01_SafeGate-FUGW | MCC_SSC         |      0.0026 |      6 |      2 |        4 |  0.7656 |
| ManualDown           | Caliper_LOC_AUC |      0.0267 |      7 |      0 |        5 |  0.3247 |
| CLAMI                | Caliper_LOC_AUC |      0.0158 |      9 |      2 |        1 |  0.1973 |
| Loop01_PureGW        | Caliper_LOC_AUC |     -0.0037 |      5 |      3 |        4 |  0.7339 |
| Loop01_SafeGate-FUGW | Caliper_LOC_AUC |     -0.0078 |      3 |      3 |        6 |  0.4429 |
| ManualDown           | AUC             |     -0.0005 |      3 |      4 |        5 |  0.9185 |
| CLAMI                | AUC             |      0.0092 |      8 |      3 |        1 |  0.0166 |
| Loop01_PureGW        | AUC             |     -0.0021 |      1 |      7 |        4 |  0.562  |
| Loop01_SafeGate-FUGW | AUC             |     -0.0047 |      0 |      8 |        4 |  0.0068 |

