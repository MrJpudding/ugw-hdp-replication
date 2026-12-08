"""
Companion G2 Held-Out Runner for Heavy Published Kernel HDP Baselines (`KSETE`, `EMKCA`, 5 seeds)
on ALL 21 Locked Static Projects (12 DefectorsPy Python + 9 GitHub-15 Modern Java; all n <= 7347 <= 16000).

Reads frozen `g2_heldout_28_all.csv` and produces:
  - `g2_heavy_kernels_static21.csv`
  - `g2_audit_full_vs_heavy_static21.csv` (Holm-Bonferroni & Cliff's delta vs KSETE & EMKCA on N=21 static)
  - `g2_heavy_kernels_summary.md`
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
V1_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\experiments\hdp_bench")
sys.path.insert(0, str(V1_DIR))

import audit_pairs_v2 as AP2
import baselines as B1
import data_loader_v2 as DL2
import metrics_v2 as M2

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp")
OUT_DIR = LOOP_DIR / "03_experiments" / "g2_heldout_test"


def _worker_heavy(item: Tuple[str, str]):
    suite, uid = item
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()

    src_pool = DL2.load_loop01_static_source_pool()
    if suite == "defectors_py":
        target = DL2.load_defectors_py_locked(allow_locked_g2=True)[uid]
    else:
        target = DL2.load_github15_locked(allow_locked_g2=True)[uid]

    srcs = DL2.filter_sources_for_target(target.name, target.corpus, src_pool)
    seeds = [0, 1, 2, 3, 4]
    n_src = len(srcs)

    t_k0 = time.perf_counter()
    ksete_ps = []
    for s in srcs:
        sp = []
        for sd in seeds:
            p = B1.predict_ksete_pair(s.X, s.y, target.X, seed=sd)
            if p is not None:
                sp.append(p)
        if sp:
            ksete_ps.append(np.mean(sp, axis=0))
    cov_ksete = len(ksete_ps) / max(n_src, 1)
    p_ksete = np.mean(ksete_ps, axis=0) if ksete_ps else np.full(len(target.y), 0.5, dtype=float)
    t_ksete = time.perf_counter() - t_k0

    t_e0 = time.perf_counter()
    emk_ps = []
    for s in srcs:
        sp = []
        for sd in seeds:
            p = B1.predict_emkca_pair(s.X, s.y, target.X, seed=sd)
            if p is not None:
                sp.append(p)
        if sp:
            emk_ps.append(np.mean(sp, axis=0))
    cov_emk = len(emk_ps) / max(n_src, 1)
    p_emk = np.mean(emk_ps, axis=0) if emk_ps else np.full(len(target.y), 0.5, dtype=float)
    t_emk = time.perf_counter() - t_e0

    rows = []
    for m, pr, cov, rt in [
        ("KSETE", p_ksete, cov_ksete, t_ksete),
        ("EMKCA", p_emk, cov_emk, t_emk),
    ]:
        res = M2.evaluate_all(target.y, pr, target.loc, probs=pr)
        rows.append({
            "suite": suite,
            "method": m,
            "corpus": target.corpus,
            "unit_id": uid,
            "n": int(len(target.y)),
            "d": int(target.X.shape[1]),
            "pos_rate": float(np.mean(target.y)),
            "coverage": float(cov),
            "runtime_s": float(rt),
            **res,
        })
    return rows, uid, time.perf_counter() - t0


def main():
    t0 = time.perf_counter()
    py_locked = DL2.load_defectors_py_locked(allow_locked_g2=True)
    gh_locked = DL2.load_github15_locked(allow_locked_g2=True)
    items = [("defectors_py", k) for k in sorted(py_locked)] + [("github15", k) for k in sorted(gh_locked)]
    assert len(items) == 21

    print(f"[G2-Heavy] Running 5-seed KSETE & EMKCA across {len(items)} static locked projects...")
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_worker_heavy, it) for it in items]
        for fut in as_completed(futs):
            r, uid, dt = fut.result()
            rows.extend(r)
            print(f"  done {uid} ({dt:.1f}s)")

    df_heavy = pd.DataFrame(rows)
    df_heavy.to_csv(OUT_DIR / "g2_heavy_kernels_static21.csv", index=False)

    df_main = pd.read_csv(OUT_DIR / "g2_heldout_28_all.csv")
    df_static21 = df_main[df_main["suite"].isin(["defectors_py", "github15"])].copy()
    df_comb = pd.concat([df_static21, df_heavy.drop(columns=["runtime_s"])], ignore_index=True)

    aud = AP2.compare_methods(
        df_comb,
        "CA-UGW-MPoE(Full)",
        ["KSETE", "EMKCA"],
        metrics=["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"],
    )
    aud.to_csv(OUT_DIR / "g2_audit_full_vs_heavy_static21.csv", index=False)

    cols = ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "eIFA", "Brier", "coverage"]
    m_order = ["CA-UGW-MPoE(Full)", "Loop01_PureGW", "Loop01_SafeGate-FUGW", "HDP-KS", "CCA+(LOC-align)", "KSETE", "EMKCA", "CLAMI", "ManualDown"]
    tbl_all = df_comb[df_comb["method"].isin(m_order)].groupby("method")[cols].mean().reindex(m_order).round(4).reset_index()
    tbl_py = df_comb[(df_comb["suite"] == "defectors_py") & (df_comb["method"].isin(m_order))].groupby("method")[cols].mean().reindex(m_order).round(4).reset_index()
    tbl_gh = df_comb[(df_comb["suite"] == "github15") & (df_comb["method"].isin(m_order))].groupby("method")[cols].mean().reindex(m_order).round(4).reset_index()

    rt_tbl = df_heavy.groupby(["suite", "method"])["runtime_s"].agg(["mean", "max", "sum"]).round(2).reset_index()
    elapsed = time.perf_counter() - t0
    md = [
        f"# Loop 02 G2 Locked Static-21 Heavy Kernel Anchors (KSETE & EMKCA, 5 seeds, elapsed {elapsed:.1f}s)\n",
        "## 1. Combined Static-21 (12 Python DefectorsPy + 9 GitHub-15 Java)\n",
        tbl_all.to_markdown(index=False),
        "\n## 2. DefectorsPy Locked (N=12)\n",
        tbl_py.to_markdown(index=False),
        "\n## 3. GitHub-15 Locked (N=9)\n",
        tbl_gh.to_markdown(index=False),
        "\n## 4. Paired Audit: `CA-UGW-MPoE(Full)` vs KSETE & EMKCA (N=21 Static Locked)\n",
        aud[["baseline", "metric", "cand_mean", "base_mean", "gain_mean", "wins", "ties", "losses", "cliffs_delta", "p_raw", "p_holm"]].round(4).to_markdown(index=False),
        "\n## 5. Wall-Clock Runtime per Target (seconds, single-threaded per worker)\n",
        rt_tbl.to_markdown(index=False),
    ]
    out_md = OUT_DIR / "g2_heavy_kernels_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"[G2-Heavy] DONE in {elapsed:.1f}s -> {out_md}")


if __name__ == "__main__":
    main()
