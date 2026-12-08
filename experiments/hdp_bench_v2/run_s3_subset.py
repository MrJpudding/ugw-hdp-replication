"""
S3-Subset Screening on 12 stratified Fresh Dev projects:
  - 6 DefectorsPy Dev: pipenv, jax, celery, transformers, django, ray
  - 3 GitHub15 Dev:    mcMMO, netty, hazelcast
  - 3 ApacheJIT Dev:   zeppelin, activemq, hive

Compares all 4 approved G1 candidate families (L2-I1 CA-UGW, L2-I2 UGW-PolFuse,
L2-I3 Dual-UGW, L2-I4 EB-Density) head-to-head against verified Fresh Dev baselines
and Loop 01 frozen anchors (`fresh_dev_24_baselines.csv`).
Zero locked held-out units touched!
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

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
import baselines_v2 as B2
import candidates_v2 as C2
import data_loader_v2 as DL2
import metrics_v2 as M2
import run_s5_refined_audit as S5_1

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp")
BASE_DIR = LOOP_DIR / "03_experiments" / "baseline"
OUT_DIR = LOOP_DIR / "03_experiments" / "s3_subset"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SUBSET_UNITS = [
    ("defectors_py", "DefectorsPy/pipenv"),
    ("defectors_py", "DefectorsPy/jax"),
    ("defectors_py", "DefectorsPy/celery"),
    ("defectors_py", "DefectorsPy/transformers"),
    ("defectors_py", "DefectorsPy/django"),
    ("defectors_py", "DefectorsPy/ray"),
    ("github15", "GitHub15/mcMMO"),
    ("github15", "GitHub15/netty"),
    ("github15", "GitHub15/hazelcast"),
    ("apachejit", "ApacheJIT/zeppelin"),
    ("apachejit", "ApacheJIT/activemq"),
    ("apachejit", "ApacheJIT/hive"),
]


def _load_target(suite: str, uid: str):
    if suite == "defectors_py":
        return DL2.load_defectors_py_dev()[uid]
    if suite == "github15":
        return DL2.load_github15_dev()[uid]
    if suite == "apachejit":
        return DL2.load_apachejit_dev()[uid]
    raise ValueError(suite)


def _worker(item):
    suite, uid = item
    warnings.filterwarnings("ignore")
    t0 = time.time()
    src_pool = DL2.load_loop01_static_source_pool()
    target = _load_target(suite, uid)
    srcs = DL2.filter_sources_for_target(target.name, target.corpus, src_pool)

    src_caches = [C2.SourceCache(C2.ViewV2(s.X, s.loc), s.y, s.name) for s in srcs]
    tv = C2.ViewV2(target.X, target.loc)
    preds = C2.predict_loop02_candidates(src_caches, tv)

    # Also evaluate L2-I4 EB-Density directly on Loop01_PureGW for apples-to-apples attribution
    src_views_v1 = [(S5_1.RankGaussView(s.X, s.loc), s.y, s.name) for s in srcs]
    tv_v1 = S5_1.RankGaussView(target.X, target.loc)
    l1 = B2.predict_loop01_frozen_anchors(src_views_v1, tv_v1, target.loc)
    p_l1_gw = l1["Loop01_PureGW"][0]
    preds["L2I4_EBDensity(q25)_Loop01PureGW"] = (C2.apply_eb_density(p_l1_gw, target.loc, quantile_q=0.25, gamma=1.0), None)
    preds["L2I4_EBDensity(q50)_Loop01PureGW"] = (C2.apply_eb_density(p_l1_gw, target.loc, quantile_q=0.50, gamma=1.0), None)

    dt_s = time.time() - t0
    rows = []
    for m, (sc, pr) in preds.items():
        res = M2.evaluate_all(target.y, sc, target.loc, probs=pr)
        rows.append(
            {
                "suite": suite,
                "method": m,
                "corpus": target.corpus,
                "unit_id": uid,
                "n": len(target.y),
                "d": target.X.shape[1],
                "n_sources": len(srcs),
                "coverage": 1.0,
                "alpha_T": tv.alpha_T,
                "c_T": tv.c_T,
                "runtime_s": dt_s,
                **res,
            }
        )
    print(f"[S3-Sub] {uid:26s} c_T={tv.c_T:.3f} alpha_T={tv.alpha_T:.2f} done in {dt_s:.1f}s", flush=True)
    return rows


def main():
    t0 = time.time()
    all_rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(_worker, it) for it in SUBSET_UNITS]):
            all_rows.extend(fut.result())

    df_cand = pd.DataFrame(all_rows)
    df_cand.to_csv(OUT_DIR / "s3_subset_candidates.csv", index=False)

    df_base = pd.read_csv(BASE_DIR / "fresh_dev_24_baselines.csv")
    sub_uids = {u for _, u in SUBSET_UNITS}
    df_base_sub = df_base[df_base["unit_id"].isin(sub_uids)].copy()
    df_comb = pd.concat([df_base_sub, df_cand], ignore_index=True)

    def _agg(d: pd.DataFrame):
        return (
            d.groupby("method", sort=False)
            .agg(
                MCC_SNM=("MCC_SNM", "mean"),
                MCC_SSC=("MCC_SSC", "mean"),
                Caliper=("Caliper_LOC_AUC", "mean"),
                AUC=("AUC", "mean"),
                Popt=("Popt", "mean"),
                Rec20=("Recall20LOC", "mean"),
                eIFA=("eIFA", "mean"),
                Brier=("Brier", "mean"),
                SplineLRT=("SizeCtrl_Pval", lambda s: float(np.mean((s < 0.05) & (d.loc[s.index, "SizeCtrl_Coef"] > 0)))),
                Worst_MCC=("MCC_SNM", "min"),
            )
            .reset_index()
        )

    keep_risk = [
        "ManualDown",
        "Z-Sum",
        "CLAMI",
        "HDP-KS",
        "CCA+(LOC-align)",
        "Loop01_SafeGate-FUGW",
        "Loop01_FUGW_Unweighted",
        "Loop01_PureGW",
        "Loop01_PureGW_Unweighted",
        "L2I1_CA-UGW(NoJointLOC)",
        "L2I1_CA-UGW(CouplingLOC)",
        "L2I2_UGW-PolFuse(SignedZ)",
        "L2I2_UGW-PolFuse(SignedCLAMI)",
        "L2I2_UGW-PolFuse(Hybrid)",
        "L2I2_Ctrl_SignedCLAMI_Cal",
        "L2I3_Dual-UGW",
    ]
    keep_ea = [
        "ManualUp",
        "EA-Z(ManualDown)",
        "EA-Z(Z-Sum)",
        "EA-Z(CLAMI)",
        "EA-Z(Loop01_PureGW)",
        "L2I4_EBDensity(q25)_Loop01PureGW",
        "L2I4_EBDensity(q50)_Loop01PureGW",
        "L2I4_EBDensity(q25)_PolFuse",
        "L2I4_EBDensity(q50)_PolFuse",
        "L2I4_EBDensity(q25)_CA-UGW",
    ]

    agg_risk = _agg(df_comb[df_comb["method"].isin(keep_risk)])
    agg_ea = _agg(df_comb[df_comb["method"].isin(keep_ea)])

    lines = [
        f"# Loop 02 S3-Subset Screening Report (N=12 Stratified Fresh Dev, elapsed {time.time()-t0:.1f}s)",
        "",
        "## 1. Risk Classification & Calibration Models (N=12)",
        "",
        agg_risk.round(4).to_markdown(index=False),
        "",
        "## 2. Decoupled Effort-Aware Ranking Heads (N=12)",
        "",
        agg_ea[["method", "Popt", "Rec20", "eIFA", "Caliper", "MCC_SNM", "MCC_SSC"]].round(4).to_markdown(index=False),
        "",
        "## 3. Per-Suite Risk Means (`MCC_SNM` / `MCC_SSC` / `Caliper` / `AUC`)",
        "",
    ]
    for suite_tag in ("defectors_py", "github15", "apachejit"):
        sub_s = df_comb[(df_comb["suite"] == suite_tag) & (df_comb["method"].isin(keep_risk))]
        lines.append(f"### {suite_tag} (N={sub_s['unit_id'].nunique()})")
        lines.append("")
        lines.append(_agg(sub_s)[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "eIFA", "Brier"]].round(4).to_markdown(index=False))
        lines.append("")

    # Quick paired check of top candidates vs Loop01_PureGW & ManualDown
    for cand in ["L2I1_CA-UGW(NoJointLOC)", "L2I1_CA-UGW(CouplingLOC)", "L2I2_UGW-PolFuse(SignedZ)", "L2I2_UGW-PolFuse(SignedCLAMI)", "L2I2_UGW-PolFuse(Hybrid)", "L2I3_Dual-UGW"]:
        aud = AP2.compare_methods(df_comb, cand, ["ManualDown", "CLAMI", "Loop01_PureGW", "Loop01_SafeGate-FUGW"], ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC"])
        lines.append(f"### Paired Audit: `{cand}` (N=12)")
        lines.append(aud[["baseline", "metric", "gain_mean", "wins", "ties", "losses", "p_raw"]].round(4).to_markdown(index=False))
        lines.append("")

    out_md = OUT_DIR / "s3_subset_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n=== S3-SUBSET RISK LEADERBOARD (N=12) ===")
    print(agg_risk.round(4).to_string(index=False))
    print("\n=== S3-SUBSET EFFORT-AWARE HEADS (N=12) ===")
    print(agg_ea[["method", "Popt", "Rec20", "eIFA", "Caliper"]].round(4).to_string(index=False))
    print("\nWrote:", out_md)


if __name__ == "__main__":
    main()
