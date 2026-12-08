# Loop 02 S6 Dev-24-Only Diagnostics (Zero Locked Data Touched)

## 1. Source Pool (47 Static Projects) Base-Rate Statistics

```json
{
  "n_sources": 47,
  "mean_pos_rate": 0.19072993164680307,
  "median_pos_rate": 0.15428571428571428,
  "q25_pos_rate": 0.11950752393980849,
  "q75_pos_rate": 0.22297094938604373,
  "min_pos_rate": 0.010716677829872739,
  "max_pos_rate": 0.63718820861678
}
```

## 2. Exact Dev-24 Coupling Diagnostics by Suite (`frac_weak` threshold `0.25`)

| suite        |   med_r2 |   frac_weak_025 |    c_T |   alpha_T |
|:-------------|---------:|----------------:|-------:|----------:|
| apachejit    |   0.1014 |          0.4615 | 0.0557 |     1     |
| defectors_py |   0.5943 |          0.0667 | 0.5667 |     0.491 |
| github15     |   0.1949 |          0.2556 | 0.1448 |     0.792 |

## 3. Dev-24 `EB-Density` `(gamma, q)` Pareto Sensitivity Sweep (N=24)

|   gamma |    q |   Popt |   Recall20LOC |   eIFA |   Caliper_LOC_AUC |   MCC_SNM |
|--------:|-----:|-------:|--------------:|-------:|------------------:|----------:|
|     0.5 | 0    | 0.4452 |        0.2457 | 0.0071 |            0.5508 |    0.1101 |
|     0.5 | 0.01 | 0.441  |        0.2447 | 0.0069 |            0.5509 |    0.1195 |
|     0.5 | 0.02 | 0.4395 |        0.2434 | 0.0066 |            0.5508 |    0.1223 |
|     0.5 | 0.05 | 0.4375 |        0.243  | 0.0065 |            0.5509 |    0.1229 |
|     0.5 | 0.1  | 0.432  |        0.2407 | 0.0064 |            0.5511 |    0.1306 |
|     0.5 | 0.15 | 0.4267 |        0.2376 | 0.0063 |            0.551  |    0.1351 |
|     0.5 | 0.25 | 0.4172 |        0.2318 | 0.0061 |            0.5513 |    0.147  |
|     1   | 0    | 0.7151 |        0.4359 | 0.0365 |            0.5479 |   -0.1317 |
|     1   | 0.01 | 0.7076 |        0.4303 | 0.031  |            0.5484 |   -0.1116 |
|     1   | 0.02 | 0.7017 |        0.428  | 0.0305 |            0.5484 |   -0.1007 |
|     1   | 0.05 | 0.692  |        0.4228 | 0.0276 |            0.5483 |   -0.0854 |
|     1   | 0.1  | 0.6752 |        0.4037 | 0.0252 |            0.5485 |   -0.0408 |
|     1   | 0.15 | 0.6406 |        0.3737 | 0.0239 |            0.5488 |    0.0071 |
|     1   | 0.25 | 0.6026 |        0.3438 | 0.0241 |            0.5507 |    0.0387 |

## 4. Matched 1-Core Uncontended Runtime Benchmark on Dev-24

| target           |    n |   d |   n_sources |   ca_ugw_precached_s |   ca_ugw_cold_start_s |   emkca_1seed_s |   emkca_5seed_s |   ksete_1seed_s |   ksete_5seed_s |   speedup_vs_emkca_1seed_cold |   speedup_vs_ksete_1seed_cold |   speedup_vs_ksete_5seed_precached |
|:-----------------|-----:|----:|------------:|---------------------:|----------------------:|----------------:|----------------:|----------------:|----------------:|------------------------------:|------------------------------:|-----------------------------------:|
| DefectorsPy/core | 5100 |  30 |          47 |                0.416 |                 4.14  |           8.622 |          43.016 |          66.767 |         334.129 |                           2.1 |                          16.1 |                              803.5 |
| GitHub15/neo4j   | 6705 |  60 |          47 |                0.635 |                 4.357 |          12.293 |          61.397 |          94.165 |         469.879 |                           2.8 |                          21.6 |                              740.3 |

## 5. Complete 30 Python AST Feature Names (`python_ast_metrics.py`)

`SLOC`, `LLOC`, `total_lines`, `blank_lines`, `comment_lines`, `comment_ratio`, `cc_total`, `cc_max_func`, `cc_mean_func`, `max_nesting_depth`, `n_branches`, `n_loops`, `n_try_except`, `n_classes`, `n_functions`, `n_methods`, `n_imports`, `n_calls`, `n_attrs`, `n_decorators`, `max_func_args`, `mean_func_sloc`, `n_ast_nodes`, `n_unique_names`, `n_total_names`, `n_operators`, `n_literals`, `halstead_vol`, `n_returns`, `n_lambdas_globals`