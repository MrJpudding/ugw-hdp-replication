# Replication Package: Feature-Graph Optimal Transport for Zero-Label Heterogeneous Defect Prediction

This repository provides the anonymized open-source replication package for our study on **Zero-Label Heterogeneous Defect Prediction (HDP)** via **Exact Quadratic-KL Fused Unbalanced Gromov-Wasserstein (FUGW/UGW)** feature-correlation-graph optimal transport and decoupled **Empirical-Bayes Effort-Floored Density (`EB-Density`)** ranking.

## Contents

- `experiments/hdp_bench/` — Study I classical Java/C++ and normalized-churn JIT evaluation engine, baselines (`HDP-KS`, repaired `CCA+`, `KSETE`, `EMKCA`, `FedCPDP-Hash`, `ManualDown`, `ManualUp`, `ONE`, `Z-Sum`, `CLAMI`), FWL variance-inflation diagnostic, and `SafeGate-FUGW` implementations.
- `experiments/hdp_bench_v2/` — Study II exact symmetric-biconvex Quadratic-KL FUGW/UGW solver (`ugw_solver.py`), coupling-adaptive & pure-GW methods (`candidates_v2.py`), decoupled `EB-Density` head, deterministic `sha256(unit_id)` row-shuffling data loader (`data_loader_v2.py`), tie-preserving metrics (`metrics_v2.py`), and 30-feature Python static AST extractor (`python_ast_metrics.py`).
- `research/loops/loop-01-deconfounded-ea-hdp/` — Study I SHA-256 freeze manifest (`FREEZE_MANIFEST.json`), raw per-project evaluation CSVs, ablation ledgers, and statistical audit JSONs.
- `research/loops/loop-02-adaptive-gw-hybrid-hdp/` — Study II SHA-256 pre-unlock freeze manifest (`FREEZE_MANIFEST.json`), 28-project blind-lock manifest (`LOCKED_MANIFEST.json`), raw single-shot Held-Out evaluation CSVs (`g2_heldout_28_all.csv`, `g2_heavy_kernels_static21.csv`), summary tables, and `I1/I2` recomputation script (`08_audit/recompute_i1_loop02.py`).
- `data/ext_loop02/` — Cryptographic file manifests (`DEFECTORS_PY_MANIFEST.json`, `GITHUB15_MANIFEST.json`, `APACHEJIT_MANIFEST.json`) documenting exact file hashes, sample counts, and split assignments.
- `papers/tse_ugw_hdp/` — Deterministic vector figure generation script (`scripts/generate_tse_figures.py`) and compiled vector PDF figures (`figures/fig1`–`fig6`).
- `verify_replication.py` — One-command cross-platform verifier checking all 14 SHA-256 frozen source/manifest hashes across Studies I and II and recomputing primary tables directly from raw CSV ledgers (`max_abs_diff <= 1.11e-16`).

## Quick Verification (< 5 seconds)

```bash
pip install -r requirements.txt
python verify_replication.py
```

## Regenerating All Paper Figures from Raw CSV Ledgers

```bash
python papers/tse_ugw_hdp/scripts/generate_tse_figures.py
```

## Dataset Provenance & Full Re-Execution

See [`DATA.md`](DATA.md) for public Zenodo DOIs, MD5 checksums, and step-by-step dataset staging commands to re-run all baselines and single-shot confirmatory evaluations from raw corpora.
