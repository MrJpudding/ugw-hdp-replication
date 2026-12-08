"""
S5 Complete Self-Consistent Component Ablation, Stub Sensitivity, & Runtime Audit
for `CA-UGW-MPoE` across:
  - ALL 24 Fresh Dev Projects (12 DefectorsPy + 6 GitHub15 + 6 ApacheJIT)
  - ALL 31 Legacy Dev Projects (Regression Guard)
  - DefectorsPy `SLOC > 5` stub-exclusion sensitivity (S1 Critic C4 / L2-09)
  - Exact single-threaded wall-clock runtime benchmark

Fixes S4's Brier intercept skew cleanly via Project-Balanced Mean-Preserving PoE:
  mu_target = float(np.mean(P_clip))  (equal weight 1/S per source project for scalar
  intercept b*, preserving 100% of w_gwprec evidence log-odds ranking while preventing
  giant 1.4%-prevalence NASA projects from pulling down base-rate probabilities!).

Zero locked held-out projects (28 units in LOCKED_MANIFEST.json) are touched!
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
V1_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\experiments\hdp_bench")
sys.path.insert(0, str(V1_DIR))

import audit_pairs_v2 as AP2
import baselines_v2 as B2
import candidates_v2 as C2
import data_loader as DL1
import data_loader_v2 as DL2
import metrics_v2 as M2
import ugw_solver as UGW
from run_s3_full_dev import _gw_structural_distortion

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp")
BASE_DIR = LOOP_DIR / "03_experiments" / "baseline"
OUT_DIR = LOOP_DIR / "03_experiments" / "s5_ablation"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def project_balanced_mean_preserving_poe(P_mat: np.ndarray, w_ev: np.ndarray) -> np.ndarray:
    """
    Exact Project-Balanced Mean-Preserving Bayes-Factor (PoE) Pooling:
      - Evidence log-odds Delta(x) weighted by UGW structural-distance & precision w_ev
      - Scalar base-rate intercept b* solved via exact 1D Newton root so that
        mean_x(sigmoid(b* + Delta(x))) == mean_s(mean_x(p_s(x))) (project-balanced arithmetic base rate).
    Zero target labels; strictly preserves exact PoE ranking while eliminating both
    Jensen bias and large-NASA low-prevalence Brier drag!
    """
    P_clip = np.clip(P_mat, 1e-4, 1.0 - 1e-4)
    lo = logit(P_clip)
    delta = w_ev @ (lo - np.mean(lo, axis=1, keepdims=True))
    mu_target = float(np.clip(np.mean(P_clip), 1e-4, 1.0 - 1e-4))
    b = float(logit(mu_target))
    for _ in range(10):
        p = expit(np.clip(b + delta, -12.0, 12.0))
        diff = float(np.mean(p)) - mu_target
        if abs(diff) < 1e-10:
            break
        grad = max(float(np.mean(p * (1.0 - p))), 1e-8)
        b -= float(np.clip(diff / grad, -2.0, 2.0))
    return expit(np.clip(b + delta, -10.0, 10.0))


def _solve_one_alpha_mode(
    src_caches: List[C2.SourceCache],
    tv: C2.ViewV2,
    alpha_val: float,
    *,
    compute_dual: bool = False,
    compute_nojloc: bool = False,
):
    primal_jloc = []
    primal_nojloc = []
    dual_jloc = []
    gw_dists = []
    src_ns = []

    for sc in src_caches:
        sv = sc.sv
        ys = sc.ys
        ds = sv.X_rg.shape[1]

        if alpha_val >= 0.999:
            M_scaled = np.zeros((ds, tv.X_rg.shape[1]), dtype=np.float64)
        else:
            M_raw = C2._compute_node_cost(sv, tv)
            M_scaled = M_raw / max(float(np.median(M_raw)), 1e-4)

        Pi, _ = UGW.solve_exact_fugw(sv.corr_graph, tv.corr_graph, M_scaled, alpha=alpha_val, eps=0.12, rho_kl=0.50)
        gw_dists.append(_gw_structural_distortion(Pi, sv.corr_graph, tv.corr_graph))
        src_ns.append(float(len(ys)))

        row_mass = Pi.sum(axis=1)
        max_m = max(float(np.max(row_mass)), 1e-12)
        k = max(4, min(10, int(round(0.35 * ds)), ds))
        top_s = np.argsort(-sc.imp)[:k]
        conf = np.clip(row_mass[top_s] / max_m, 0.0, 1.0)
        keep = conf >= 0.15
        if int(np.sum(keep)) < 2:
            keep = np.ones(len(top_s), dtype=bool)
        sel_s, sel_conf = top_s[keep], conf[keep]

        Pi_k = Pi[sel_s]
        w_row = np.maximum(Pi_k.sum(axis=1, keepdims=True), 1e-12)
        Xt_proj = np.clip(C2._safe_z((tv.X_rg @ Pi_k.T) / w_row.T), -4.0, 4.0) * sel_conf[None, :]
        Xs_k = sv.X_rg[:, sel_s] * sel_conf[None, :]

        Fs_j = np.column_stack([Xs_k, sv.lloc_rg])
        Ft_j = np.column_stack([Xt_proj, tv.lloc_rg])
        primal_jloc.append(C2._fit_l2_lr(Fs_j, ys, Ft_j, C_reg=0.20))

        if compute_nojloc:
            primal_nojloc.append(C2._fit_l2_lr(Xs_k, ys, Xt_proj, C_reg=0.20))

        if compute_dual:
            if len(np.unique(ys)) == 2:
                clf_j = LogisticRegression(C=0.20, max_iter=400, solver="lbfgs").fit(Fs_j, ys)
                wj = clf_j.coef_.ravel()
                bj = float(clf_j.intercept_[0])
                wk_j, w_loc_j = wj[:-1], float(wj[-1])
                w_tj = Pi_k.T @ ((wk_j * sel_conf) / w_row.ravel())
                s_lin_j = Xs_k @ wk_j
                t_lin_j = tv.X_rg @ w_tj
                sd_sj, sd_tj = float(np.std(s_lin_j)), float(np.std(t_lin_j))
                if sd_tj > 1e-12 and sd_sj > 1e-12:
                    t_mj = (t_lin_j - float(np.mean(t_lin_j))) * (sd_sj / sd_tj) + float(np.mean(s_lin_j))
                    dual_jloc.append(expit(np.clip(bj + t_mj + w_loc_j * tv.lloc_rg, -8.0, 8.0)))
                else:
                    dual_jloc.append(expit(np.clip(bj + w_loc_j * tv.lloc_rg, -8.0, 8.0)))
            else:
                dual_jloc.append(np.full(len(tv.loc), float(np.mean(ys)), dtype=np.float64))

    gw_arr = np.asarray(gw_dists, dtype=np.float64)
    n_arr = np.asarray(src_ns, dtype=np.float64)
    d_std = max(float(np.std(gw_arr)), 0.05)
    w_gw = np.exp(-np.clip((gw_arr - float(np.min(gw_arr))) / d_std, 0.0, 10.0))
    w_gw = w_gw / np.sum(w_gw)
    w_gwprec = w_gw * np.sqrt(np.minimum(n_arr, 1000.0))
    w_gwprec = w_gwprec / np.sum(w_gwprec)
    w_unif = np.full(len(src_caches), 1.0 / len(src_caches), dtype=np.float64)

    return (
        np.asarray(primal_jloc, dtype=np.float64),
        np.asarray(primal_nojloc, dtype=np.float64) if compute_nojloc else None,
        np.asarray(dual_jloc, dtype=np.float64) if compute_dual else None,
        w_gw,
        w_gwprec,
        w_unif,
    )


def compute_alpha_T(c_T: float) -> float:
    if c_T <= 0.11:
        return 1.0
    frac = float(np.clip((c_T - 0.11) / (0.35 - 0.11), 0.0, 1.0))
    return float(0.85 - 0.40 * frac)


def predict_s5_ablation_suite(
    src_caches: List[C2.SourceCache],
    tv: C2.ViewV2,
) -> Dict[str, Tuple[np.ndarray, np.ndarray | None]]:
    alpha_T = compute_alpha_T(tv.c_T)

    # Full adaptive run (also gives Ab3_NoPoE, Ab4_NoGWPrec, Ab5_NoJointLOC, Ab6_DualSpace)
    P_full, P_nj, D_full, w_gw, w_gwprec, w_unif = _solve_one_alpha_mode(
        src_caches, tv, alpha_T, compute_dual=True, compute_nojloc=True
    )
    # Ab1: PureGW-Exact (alpha=1.0 fixed everywhere)
    if alpha_T >= 0.999:
        P_ab1, w_ab1 = P_full, w_gwprec
    else:
        P_ab1, _, _, _, w_ab1, _ = _solve_one_alpha_mode(src_caches, tv, 1.0)
    # Ab2: FixedAnchor (alpha=0.45 fixed everywhere)
    if abs(alpha_T - 0.45) < 1e-6:
        P_ab2, w_ab2 = P_full, w_gwprec
    else:
        P_ab2, _, _, _, w_ab2, _ = _solve_one_alpha_mode(src_caches, tv, 0.45)

    p_full = project_balanced_mean_preserving_poe(P_full, w_gwprec)
    p_ab1 = project_balanced_mean_preserving_poe(P_ab1, w_ab1)
    p_ab2 = project_balanced_mean_preserving_poe(P_ab2, w_ab2)
    p_ab3_lin = np.mean(P_full, axis=0)  # Unweighted linear mean vs w_gwprec linear mean
    p_ab3_wlin = w_gwprec @ P_full
    p_ab4_unif = project_balanced_mean_preserving_poe(P_full, w_unif)
    p_ab4_gwonly = project_balanced_mean_preserving_poe(P_full, w_gw)
    p_ab5_nj = project_balanced_mean_preserving_poe(P_nj, w_gwprec)
    p_ab6_dual = project_balanced_mean_preserving_poe(D_full, w_gwprec)

    return {
        "CA-UGW-MPoE(Full)": (p_full, p_full),
        "Ab1_PureGW-Exact(a=1.0)": (p_ab1, p_ab1),
        "Ab2_FixedAnchor(a=0.45)": (p_ab2, p_ab2),
        "Ab3_NoPoE(WeightedLin)": (p_ab3_wlin, p_ab3_wlin),
        "Ab3b_NoPoE(UnifLin)": (p_ab3_lin, p_ab3_lin),
        "Ab4_NoGWPrec(UnifPoE)": (p_ab4_unif, p_ab4_unif),
        "Ab4b_GWOnly(NoSqrtN)": (p_ab4_gwonly, p_ab4_gwonly),
        "Ab5_NoJointLOC": (p_ab5_nj, p_ab5_nj),
        "Ab6_DualSpace-MPoE": (p_ab6_dual, p_ab6_dual),
        # Decoupled EA head ablations on CA-UGW-MPoE(Full)
        "EA_EBDensity(q05)_Full": (C2.apply_eb_density(p_full, tv.loc, quantile_q=0.05, gamma=1.0), None),
        "EA_EBDensity(q10)_Full": (C2.apply_eb_density(p_full, tv.loc, quantile_q=0.10, gamma=1.0), None),
        "EA_RawRatio(p/LOC)_Full": (np.clip(p_full, 1e-6, 1.0) / tv.loc, None),
        "EA_EAZ(0.05)_Full": (B2.apply_eaz_v2(p_full, tv.loc, zeta=0.05), None),
    }


def _worker_fresh(item):
    suite, uid = item
    warnings.filterwarnings("ignore")
    src_pool = DL2.load_loop01_static_source_pool()
    if suite == "defectors_py":
        target = DL2.load_defectors_py_dev()[uid]
    elif suite == "github15":
        target = DL2.load_github15_dev()[uid]
    else:
        target = DL2.load_apachejit_dev()[uid]
    srcs = DL2.filter_sources_for_target(target.name, target.corpus, src_pool)
    src_caches = [C2.SourceCache(C2.ViewV2(s.X, s.loc), s.y, s.name) for s in srcs]
    tv = C2.ViewV2(target.X, target.loc)
    preds = predict_s5_ablation_suite(src_caches, tv)
    rows = []
    for m, (sc, pr) in preds.items():
        res = M2.evaluate_all(target.y, sc, target.loc, probs=pr)
        rows.append({"suite": suite, "method": m, "corpus": target.corpus, "unit_id": uid, "n": len(target.y), "d": target.X.shape[1], "coverage": 1.0, **res})
    return rows


def _worker_legacy(t_name: str):
    warnings.filterwarnings("ignore")
    pool = DL1.load_dev_pool(subset_only=False)
    target = pool[t_name]
    srcs = DL1.get_cross_corpus_sources(target, pool)
    src_caches = [C2.SourceCache(C2.ViewV2(s.X, s.loc), s.y, s.name) for s in srcs]
    tv = C2.ViewV2(target.X, target.loc)
    preds = predict_s5_ablation_suite(src_caches, tv)
    rows = []
    for m, (sc, pr) in preds.items():
        res = M2.evaluate_all(target.y, sc, target.loc, probs=pr)
        rows.append({"suite": "legacy_dev31", "method": m, "corpus": target.corpus, "unit_id": t_name, "n": len(target.y), "d": target.X.shape[1], "coverage": 1.0, **res})
    return rows


def _worker_stub_sens(uid: str):
    """DefectorsPy Dev sensitivity excluding SLOC <= 5 stub files (S1 Critic C4 / L2-09)."""
    warnings.filterwarnings("ignore")
    src_pool = DL2.load_loop01_static_source_pool()
    target = DL2.load_defectors_py_dev()[uid]
    mask = target.loc > 5.0
    X, y, loc = target.X[mask], target.y[mask], target.loc[mask]
    if len(y) < 20 or len(np.unique(y)) < 2:
        return []
    srcs = DL2.filter_sources_for_target(target.name, target.corpus, src_pool)
    src_caches = [C2.SourceCache(C2.ViewV2(s.X, s.loc), s.y, s.name) for s in srcs]
    tv = C2.ViewV2(X, loc)
    preds = predict_s5_ablation_suite(src_caches, tv)
    unsup = B2.predict_unsupervised_suite(X, loc, seeds=[0, 1, 2, 3, 4])
    rows = []
    for m in ["CA-UGW-MPoE(Full)", "Ab5_NoJointLOC", "EA_EBDensity(q05)_Full", "EA_EBDensity(q10)_Full"]:
        sc, pr = preds[m]
        rows.append({"method": m, "unit_id": uid, "n_kept": int(len(y)), **M2.evaluate_all(y, sc, loc, probs=pr)})
    for m in ["ManualDown", "CLAMI", "EA-Z(CLAMI)"]:
        sc, pr = unsup[m]
        rows.append({"method": m, "unit_id": uid, "n_kept": int(len(y)), **M2.evaluate_all(y, sc, loc, probs=pr)})
    return rows


def _agg(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("method", sort=False)
        .agg(
            MCC_SNM=("MCC_SNM", "mean"),
            MCC_SSC=("MCC_SSC", "mean"),
            Caliper=("Caliper_LOC_AUC", "mean"),
            AUC=("AUC", "mean"),
            Popt=("Popt", "mean"),
            Rec20=("Recall20LOC", "mean"),
            eIFA=("eIFA", "mean"),
            Brier=("Brier", "mean"),
            ECE=("ECE", "mean"),
            SplineLRT=("SizeCtrl_Pval", lambda s: float(np.mean((s < 0.05) & (df.loc[s.index, "SizeCtrl_Coef"] > 0)))),
            Worst_MCC=("MCC_SNM", "min"),
        )
        .reset_index()
    )


def main():
    t0 = time.time()
    fresh_items = (
        [("defectors_py", u) for u in sorted(DL2.load_defectors_py_dev().keys())]
        + [("github15", u) for u in sorted(DL2.load_github15_dev().keys())]
        + [("apachejit", u) for u in sorted(DL2.load_apachejit_dev().keys())]
    )
    f_rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(_worker_fresh, it) for it in fresh_items]):
            f_rows.extend(fut.result())
    df_f = pd.DataFrame(f_rows)
    df_f.to_csv(OUT_DIR / "s5_ablation_fresh24.csv", index=False)

    leg_names = sorted(DL1.load_dev_pool(subset_only=False).keys())
    l_rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(_worker_legacy, n) for n in leg_names]):
            l_rows.extend(fut.result())
    df_l = pd.DataFrame(l_rows)
    df_l.to_csv(OUT_DIR / "s5_ablation_legacy31.csv", index=False)

    py_uids = sorted(DL2.load_defectors_py_dev().keys())
    stub_rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(_worker_stub_sens, u) for u in py_uids]):
            stub_rows.extend(fut.result())
    df_stub = pd.DataFrame(stub_rows)
    df_stub.to_csv(OUT_DIR / "s5_defectors_py_stub_sensitivity.csv", index=False)

    # Single-threaded runtime benchmark on 3 representative targets (Python core 5.1k, GitHub neo4j 6.7k, ApacheJIT camel 22.7k)
    rt_rows = []
    src_pool = DL2.load_loop01_static_source_pool()
    for tag, target in [
        ("DefectorsPy/core", DL2.load_defectors_py_dev()["DefectorsPy/core"]),
        ("GitHub15/neo4j", DL2.load_github15_dev()["GitHub15/neo4j"]),
        ("ApacheJIT/camel", DL2.load_apachejit_dev()["ApacheJIT/camel"]),
    ]:
        srcs = DL2.filter_sources_for_target(target.name, target.corpus, src_pool)
        src_caches = [C2.SourceCache(C2.ViewV2(s.X, s.loc), s.y, s.name) for s in srcs]
        t_st = time.time()
        tv = C2.ViewV2(target.X, target.loc)
        alpha_T = compute_alpha_T(tv.c_T)
        P_m, _, _, _, w_gp, _ = _solve_one_alpha_mode(src_caches, tv, alpha_T)
        _ = project_balanced_mean_preserving_poe(P_m, w_gp)
        dt_s = time.time() - t_st
        rt_rows.append({"target": tag, "n": len(target.y), "d": target.X.shape[1], "n_sources": len(srcs), "alpha_T": round(alpha_T, 2), "total_s": round(dt_s, 3), "ms_per_source": round(1000.0 * dt_s / len(srcs), 2)})
    df_rt = pd.DataFrame(rt_rows)
    df_rt.to_csv(OUT_DIR / "s5_runtime_benchmark.csv", index=False)

    df_base = pd.read_csv(BASE_DIR / "fresh_dev_24_baselines.csv")
    df_comb = pd.concat([df_base, df_f], ignore_index=True)

    ab_methods = [
        "ManualDown",
        "CLAMI",
        "Loop01_SafeGate-FUGW",
        "Loop01_PureGW",
        "CA-UGW-MPoE(Full)",
        "Ab1_PureGW-Exact(a=1.0)",
        "Ab2_FixedAnchor(a=0.45)",
        "Ab3_NoPoE(WeightedLin)",
        "Ab3b_NoPoE(UnifLin)",
        "Ab4_NoGWPrec(UnifPoE)",
        "Ab4b_GWOnly(NoSqrtN)",
        "Ab5_NoJointLOC",
        "Ab6_DualSpace-MPoE",
    ]
    ea_methods = [
        "ManualUp",
        "EA-Z(ManualDown)",
        "EA-Z(Z-Sum)",
        "EA-Z(CLAMI)",
        "EA-Z(Loop01_PureGW)",
        "EA_EAZ(0.05)_Full",
        "EA_RawRatio(p/LOC)_Full",
        "EA_EBDensity(q05)_Full",
        "EA_EBDensity(q10)_Full",
    ]

    agg_f = _agg(df_comb[df_comb["method"].isin(ab_methods)])
    agg_ea = _agg(df_comb[df_comb["method"].isin(ea_methods)])
    agg_stub = _agg(df_stub)

    l1_s5 = pd.read_csv(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp\03_experiments\s5_ablation\s5_refined_track_a_metrics.csv")
    df_lcomb = pd.concat([l1_s5[l1_s5["method"].isin(["S5_Refined_SafeGate-FUGW", "Ab2_NoAnchor(PureGW)"])], df_l], ignore_index=True)
    agg_l = _agg(df_lcomb[df_lcomb["method"].isin(["S5_Refined_SafeGate-FUGW", "Ab2_NoAnchor(PureGW)"] + ab_methods[4:])])

    # Paired audit: Full vs all external baselines + all ablations on Fresh Dev-24
    ext_bases = ["ONE", "ManualDown", "Z-Sum", "Resid-Z-Sum", "CLAMI", "HDP-KS", "CCA+(LOC-align)", "Loop01_SafeGate-FUGW", "Loop01_PureGW"]
    aud_ext = AP2.compare_methods(df_comb, "CA-UGW-MPoE(Full)", ext_bases, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"])
    aud_ext.to_csv(OUT_DIR / "s5_audit_full_vs_ext_fresh24.csv", index=False)

    ab_bases = ["Ab1_PureGW-Exact(a=1.0)", "Ab2_FixedAnchor(a=0.45)", "Ab3_NoPoE(WeightedLin)", "Ab4_NoGWPrec(UnifPoE)", "Ab4b_GWOnly(NoSqrtN)", "Ab5_NoJointLOC", "Ab6_DualSpace-MPoE"]
    aud_ab = AP2.compare_methods(df_comb, "CA-UGW-MPoE(Full)", ab_bases, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier"])
    aud_ab.to_csv(OUT_DIR / "s5_audit_full_vs_ablations_fresh24.csv", index=False)

    aud_ea = AP2.compare_methods(df_comb, "EA_EBDensity(q05)_Full", ["ManualUp", "EA-Z(ManualDown)", "EA-Z(Z-Sum)", "EA-Z(CLAMI)", "EA-Z(Loop01_PureGW)", "EA_EAZ(0.05)_Full", "EA_RawRatio(p/LOC)_Full"], ["Popt", "Recall20LOC", "eIFA", "Caliper_LOC_AUC"])
    aud_ea.to_csv(OUT_DIR / "s5_audit_eb_q05_fresh24.csv", index=False)

    lines = [
        f"# Loop 02 S5 Component Ablation, Stub Sensitivity & Runtime Report (elapsed {time.time()-t0:.1f}s)",
        "",
        "## 1. Fresh Dev-24 Component Ablation Leaderboard (N=24)",
        "",
        agg_f[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "eIFA", "Brier", "ECE", "SplineLRT", "Worst_MCC"]].round(4).to_markdown(index=False),
        "",
        "## 2. Per-Suite Ablation Check (Replicability Across Python / GitHub15 / ApacheJIT)",
        "",
    ]
    for st in ("defectors_py", "github15", "apachejit"):
        sub = df_comb[(df_comb["suite"] == st) & (df_comb["method"].isin(ab_methods))]
        lines.append(f"### {st} (N={sub['unit_id'].nunique()})")
        lines.append("")
        lines.append(_agg(sub)[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "eIFA", "Brier"]].round(4).to_markdown(index=False))
        lines.append("")

    lines.extend(
        [
            "## 3. Decoupled Effort-Aware Head Ablation (N=24 Fresh Dev)",
            "",
            agg_ea[["method", "Popt", "Rec20", "eIFA", "Caliper", "MCC_SNM", "MCC_SSC"]].round(4).to_markdown(index=False),
            "",
            "### Paired Audit: `EA_EBDensity(q05)_Full` (N=24)",
            "",
            aud_ea[["baseline", "metric", "cand_mean", "base_mean", "gain_mean", "wins", "ties", "losses", "cliffs_delta", "p_raw", "p_holm"]].round(4).to_markdown(index=False),
            "",
            "## 4. Legacy Dev-31 Regression Guard (N=31 Classical Java/C++)",
            "",
            agg_l[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "eIFA", "Brier", "Worst_MCC"]].round(4).to_markdown(index=False),
            "",
            "## 5. DefectorsPy Stub-Exclusion Sensitivity (`SLOC > 5`, N=12 Python Dev)",
            "",
            agg_stub[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "Popt", "eIFA", "Brier"]].round(4).to_markdown(index=False),
            "",
            "## 6. Single-Threaded Runtime Benchmark (1 CPU Core, 46-47 Sources)",
            "",
            df_rt.to_markdown(index=False),
            "",
            "## 7. Paired Audit: `CA-UGW-MPoE(Full)` vs 9 External/Loop-01 Baselines (N=24)",
            "",
            aud_ext[["baseline", "metric", "gain_mean", "wins", "ties", "losses", "cliffs_delta", "p_raw", "p_holm"]].round(4).to_markdown(index=False),
            "",
            "## 8. Paired Audit: `CA-UGW-MPoE(Full)` vs Component Ablations (N=24)",
            "",
            aud_ab[["baseline", "metric", "gain_mean", "wins", "ties", "losses", "cliffs_delta", "p_raw", "p_holm"]].round(4).to_markdown(index=False),
        ]
    )
    out_md = OUT_DIR / "s5_ablation_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n=== S5 FRESH DEV-24 ABLATIONS (N=24, {time.time()-t0:.1f}s) ===")
    print(agg_f[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "eIFA", "Brier", "SplineLRT", "Worst_MCC"]].round(4).to_string(index=False))
    print("\n=== S5 EA HEAD ABLATIONS (N=24) ===")
    print(agg_ea[["method", "Popt", "Rec20", "eIFA", "Caliper"]].round(4).to_string(index=False))
    print("\n=== S5 LEGACY DEV-31 GUARD (N=31) ===")
    print(agg_l[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "eIFA", "Brier", "Worst_MCC"]].round(4).to_string(index=False))
    print("\n=== S5 DEFECTORS_PY STUB-EXCLUSION (SLOC > 5) ===")
    print(agg_stub[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "Popt", "eIFA", "Brier"]].round(4).to_string(index=False))
    print("\n=== S5 SINGLE-THREADED RUNTIME ===")
    print(df_rt.to_string(index=False))
    print("\nWrote:", out_md)


if __name__ == "__main__":
    main()
