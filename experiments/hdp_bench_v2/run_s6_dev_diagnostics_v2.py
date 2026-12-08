"""
Dev-24-Only S6 Pass A Diagnostic Runner (ZERO locked held-out data touched!):
  1. Matched 1-Core Uncontended Runtime Benchmark on Dev-24 (`DefectorsPy/core`, `GitHub15/neo4j`):
     - `CA-UGW-MPoE(Full)` cold-start (incl. all 47 source ViewV2/LR precomputation) vs pre-cached target-only
     - `KSETE` (1-seed & 5-seed) and `EMKCA` (1-seed & 5-seed) on the EXACT same Dev targets under identical 1-core solo execution!
  2. Dev-24-Only `EB-Density` (q, gamma) Pareto Sensitivity Sweep across
     q in {0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.25} and gamma in {0.5, 1.0} using frozen `CA-UGW-MPoE(Full)`.
  3. Exact Dev-24 per-suite `c_T` and `med_r2` + exact 47-source-pool defect-rate statistics (mean, median, IQR)
     + exact list of 30 Python AST feature names (`python_ast_metrics.py`) for Appendix documentation.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
V1_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\experiments\hdp_bench")
sys.path.insert(0, str(V1_DIR))

import baselines as B1
import candidates_v2 as C2
import data_loader_v2 as DL2
import metrics_v2 as M2
import run_s5_ablations_v2 as S5_V2

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp")
OUT_DIR = LOOP_DIR / "03_experiments" / "s6_dev_diagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    warnings.filterwarnings("ignore")
    src_pool = DL2.load_loop01_static_source_pool()
    py_dev = DL2.load_defectors_py_dev()
    gh_dev = DL2.load_github15_dev()
    aj_dev = DL2.load_apachejit_dev()

    # 1. Exact 47-source-pool base rate & 30 Python AST feature names
    src_rates = [float(np.mean(s.y)) for s in src_pool.values()]
    src_stats = {
        "n_sources": len(src_rates),
        "mean_pos_rate": float(np.mean(src_rates)),
        "median_pos_rate": float(np.median(src_rates)),
        "q25_pos_rate": float(np.quantile(src_rates, 0.25)),
        "q75_pos_rate": float(np.quantile(src_rates, 0.75)),
        "min_pos_rate": float(np.min(src_rates)),
        "max_pos_rate": float(np.max(src_rates)),
    }
    first_py = next(iter(py_dev.values()))
    # Get complete 30 raw CSV header feature names from a DefectorsPy Dev CSV
    sample_py_csv = sorted((DL2.EXT_L2 / "defectors_py_dev").glob("*.csv"))[0]
    py_feat_cols = [c for c in pd.read_csv(sample_py_csv, nrows=1).columns if c not in ("buggy", "effort_loc")]

    # 2. Dev-24 per-suite c_T, med_r2, & EB-Density (q, gamma) Pareto Sweep
    print("[S6-Dev] Computing Dev-24 c_T diagnostics & EB-Density (q, gamma) Pareto sweep...")
    coupling_rows = []
    pareto_rows = []
    all_dev_items = (
        [("defectors_py", k, v) for k, v in sorted(py_dev.items())]
        + [("github15", k, v) for k, v in sorted(gh_dev.items())]
        + [("apachejit", k, v) for k, v in sorted(aj_dev.items())]
    )
    q_grid = [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.25]
    gamma_grid = [0.5, 1.0]

    for suite, uid, target in all_dev_items:
        srcs = DL2.filter_sources_for_target(target.name, target.corpus, src_pool)
        src_caches = [C2.SourceCache(C2.ViewV2(s.X, s.loc), s.y, s.name) for s in srcs]
        tv = C2.ViewV2(target.X, target.loc)
        alpha_T = S5_V2.compute_alpha_T(tv.c_T)
        coupling_rows.append({
            "suite": suite,
            "unit_id": uid,
            "med_r2": float(np.median(tv.rho_loc ** 2)),
            "frac_weak_025": float(np.mean(np.abs(tv.rho_loc) < 0.25)),
            "c_T": float(tv.c_T),
            "alpha_T": float(alpha_T),
        })
        P_full, _, _, _, w_gwprec, _ = S5_V2._solve_one_alpha_mode(src_caches, tv, alpha_T)
        p_full = S5_V2.project_balanced_mean_preserving_poe(P_full, w_gwprec)

        for gam in gamma_grid:
            for q in q_grid:
                if q == 0.0:
                    sc = np.clip(p_full, 1e-6, 1.0) / (tv.loc ** gam)
                else:
                    sc = C2.apply_eb_density(p_full, tv.loc, quantile_q=q, gamma=gam)
                res = M2.evaluate_all(target.y, sc, target.loc, probs=None)
                pareto_rows.append({
                    "suite": suite,
                    "unit_id": uid,
                    "gamma": gam,
                    "q": q,
                    "Popt": res["Popt"],
                    "Recall20LOC": res["Recall20LOC"],
                    "eIFA": res["eIFA"],
                    "Caliper_LOC_AUC": res["Caliper_LOC_AUC"],
                    "MCC_SNM": res["MCC_SNM"],
                })

    df_coup = pd.DataFrame(coupling_rows)
    df_pareto = pd.DataFrame(pareto_rows)
    df_coup.to_csv(OUT_DIR / "dev24_coupling_diagnostics.csv", index=False)
    df_pareto.to_csv(OUT_DIR / "dev24_eb_density_pareto_sweep.csv", index=False)

    # 3. Matched 1-Core Uncontended Runtime Benchmark on Dev-24 targets
    #    Choose representative medium+large static targets: DefectorsPy/core (n=5100, d=30) & GitHub15/neo4j (n=6705, d=60)
    print("[S6-Dev] Running matched 1-core uncontended runtime benchmark on Dev-24 (`DefectorsPy/core`, `GitHub15/neo4j`)...")
    rt_rows = []
    bench_targets = [
        ("DefectorsPy/core", py_dev["DefectorsPy/core"]),
        ("GitHub15/neo4j", gh_dev["GitHub15/neo4j"]),
    ]
    for uid, target in bench_targets:
        srcs = DL2.filter_sources_for_target(target.name, target.corpus, src_pool)

        # (a) CA-UGW-MPoE(Full) Cold-Start (includes building all 47 SourceCaches from raw arrays)
        t0 = time.perf_counter()
        src_caches = [C2.SourceCache(C2.ViewV2(s.X, s.loc), s.y, s.name) for s in srcs]
        t_cache = time.perf_counter() - t0
        t1 = time.perf_counter()
        tv = C2.ViewV2(target.X, target.loc)
        alpha_T = S5_V2.compute_alpha_T(tv.c_T)
        P_full, _, _, _, w_gwprec, _ = S5_V2._solve_one_alpha_mode(src_caches, tv, alpha_T)
        _ = S5_V2.project_balanced_mean_preserving_poe(P_full, w_gwprec)
        t_precached = time.perf_counter() - t1
        t_cold = t_cache + t_precached

        # (b) EMKCA 1-seed and 5-seed on exact same target, 1 core uncontended
        t_e0 = time.perf_counter()
        for s in srcs:
            B1.predict_emkca_pair(s.X, s.y, target.X, seed=0)
        t_emk_1s = time.perf_counter() - t_e0

        t_e1 = time.perf_counter()
        for s in srcs:
            for sd in (1, 2, 3, 4):
                B1.predict_emkca_pair(s.X, s.y, target.X, seed=sd)
        t_emk_5s = t_emk_1s + (time.perf_counter() - t_e1)

        # (c) KSETE 1-seed (exact) and 5-seed (exact) on exact same target, 1 core uncontended
        t_k0 = time.perf_counter()
        for s in srcs:
            B1.predict_ksete_pair(s.X, s.y, target.X, seed=0)
        t_ksete_1s = time.perf_counter() - t_k0

        t_k1 = time.perf_counter()
        for s in srcs:
            for sd in (1, 2, 3, 4):
                B1.predict_ksete_pair(s.X, s.y, target.X, seed=sd)
        t_ksete_5s = t_ksete_1s + (time.perf_counter() - t_k1)

        rt_rows.append({
            "target": uid,
            "n": len(target.y),
            "d": target.X.shape[1],
            "n_sources": len(srcs),
            "ca_ugw_precached_s": round(t_precached, 3),
            "ca_ugw_cold_start_s": round(t_cold, 3),
            "emkca_1seed_s": round(t_emk_1s, 3),
            "emkca_5seed_s": round(t_emk_5s, 3),
            "ksete_1seed_s": round(t_ksete_1s, 3),
            "ksete_5seed_s": round(t_ksete_5s, 3),
            "speedup_vs_emkca_1seed_cold": round(t_emk_1s / t_cold, 1),
            "speedup_vs_ksete_1seed_cold": round(t_ksete_1s / t_cold, 1),
            "speedup_vs_ksete_5seed_precached": round(t_ksete_5s / t_precached, 1),
        })
        print(f"  {uid}: precached={t_precached:.3f}s, cold={t_cold:.3f}s | EMKCA 1s={t_emk_1s:.2f}s (5s={t_emk_5s:.2f}s) | KSETE 1s={t_ksete_1s:.2f}s (5s={t_ksete_5s:.2f}s)")

    df_rt = pd.DataFrame(rt_rows)
    df_rt.to_csv(OUT_DIR / "dev24_matched_runtime_1core.csv", index=False)

    coup_sum = df_coup.groupby("suite")[["med_r2", "frac_weak_025", "c_T", "alpha_T"]].mean().round(4).reset_index()
    pareto_sum = df_pareto.groupby(["gamma", "q"])[["Popt", "Recall20LOC", "eIFA", "Caliper_LOC_AUC", "MCC_SNM"]].mean().round(4).reset_index()

    summary = [
        "# Loop 02 S6 Dev-24-Only Diagnostics (Zero Locked Data Touched)\n",
        "## 1. Source Pool (47 Static Projects) Base-Rate Statistics\n",
        f"```json\n{json.dumps(src_stats, indent=2)}\n```\n",
        "## 2. Exact Dev-24 Coupling Diagnostics by Suite (`frac_weak` threshold `0.25`)\n",
        coup_sum.to_markdown(index=False),
        "\n## 3. Dev-24 `EB-Density` `(gamma, q)` Pareto Sensitivity Sweep (N=24)\n",
        pareto_sum.to_markdown(index=False),
        "\n## 4. Matched 1-Core Uncontended Runtime Benchmark on Dev-24\n",
        df_rt.to_markdown(index=False),
        "\n## 5. Complete 30 Python AST Feature Names (`python_ast_metrics.py`)\n",
        ", ".join(f"`{c}`" for c in py_feat_cols),
    ]
    (OUT_DIR / "s6_dev_diagnostics_summary.md").write_text("\n".join(summary), encoding="utf-8")
    print(f"[S6-Dev] Wrote {OUT_DIR / 's6_dev_diagnostics_summary.md'}")


if __name__ == "__main__":
    main()
