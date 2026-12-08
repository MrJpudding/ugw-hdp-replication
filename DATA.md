# Dataset Provenance and Staging Guide

All 9 metric schemas (104 project-schema evaluation units; 99 unique project families) derive from publicly archived software defect prediction benchmarks. Large raw third-party archives are referenced via their permanent DOIs and cryptographic manifests in `data/ext_loop02/`.

## Study I Corpora (47 Classical Static Java/C++ Families + 5 Kamei JIT Projects)

1. **AEEEM (61 metrics, 5 Java families)**, **ReLink (26 metrics, 3 Java families)**, **SOFTLAB (29 metrics, 5 C families)**, **NASA Shepperd Cleaned D' (21–39 metrics, 12 C/Java families)**, and **PROMISE CK/OO (20 metrics, 15 base families + 41 multi-release versions + industrial `prop-1..6`)**:
   - Standard public HDP/CPDP benchmark releases (Nam et al., *IEEE TSE* 2018; Shepperd et al., *IEEE TSE* 2013; Jureczko & Madeyski, *PROMISE* 2010).
   - Staging script: `python experiments/hdp_bench/stage_plan_b_data.py`
2. **JIRA Repository Dataset (65 metrics, 7 unseen Java families)**:
   - Yatish et al., *ICSE* 2019 ("Mining Software Defects: Should We Consider Affected Releases?").
3. **Kamei Just-In-Time Commit Corpus (14 pre-normalized process metrics, 172,566 commits across 5 projects)**:
   - Kamei et al., *IEEE TSE* 2013; replication data via Jahanshahi et al., *CASCON* 2020.

## Study II Brand-New External Corpora (Zero-Overlap Blind-Locked Targets)

1. **`DefectorsPy` (24 Python projects, 30 deterministic Python AST metrics)**:
   - Upstream archive: Mahbub et al., *MSR* 2023 (`Defectors`), Zenodo DOI: `10.5281/zenodo.7708984`.
   - Staging & AST extraction (restricted strictly to `train`-origin files to eliminate short-horizon right-censoring):
     ```bash
     python experiments/hdp_bench_v2/download_fast_curl.py
     python experiments/hdp_bench_v2/stage_defectors_py.py
     ```
   - Exact per-project manifest: `data/ext_loop02/DEFECTORS_PY_MANIFEST.json`.

2. **`GitHub-15` (15 modern Java projects, 60 OpenStaticAnalyzer class-level metrics)**:
   - Upstream archive: Ferenc et al., *SQJ* 2020 (*Unified Bug Dataset for Java v1.2*), Zenodo DOI: `10.5281/zenodo.3693686`.
   - Staging command: `python experiments/hdp_bench_v2/stage_github15.py`
   - Exact per-project manifest: `data/ext_loop02/GITHUB15_MANIFEST.json`.

3. **`ApacheJIT` (13 independent Apache Java families, 13 commit-level process metrics with raw integer churn `la + ld >= 1`)**:
   - Upstream archive: Keshavarz & Nagappan, *MSR* 2022, Zenodo DOI: `10.5281/zenodo.5907847`.
   - Staging command: `python experiments/hdp_bench_v2/stage_apachejit.py`
   - Exact per-project manifest: `data/ext_loop02/APACHEJIT_MANIFEST.json`.
   - *Upstream anomaly note*: Upon post-freeze blind unlock, upstream `ApacheJIT/hadoop` (`n = 11,964`) was found to contain `n_pos = 0` (`buggy = 0` for all commits) and constant `fix = 0`. All 28 locked rows are preserved verbatim in `g2_heldout_28_all.csv`; binary discrimination metrics evaluate the `N = 27` two-class locked projects.
