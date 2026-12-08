"""
S3-Full Evaluation of Loop 02 Surviving Winners across:
  1. ALL 24 Fresh Dev Projects (12 DefectorsPy + 6 GitHub15 + 6 ApacheJIT)
  2. ALL 31 Loop-01 Legacy Dev Projects (Regression Guard across 5 classical Java/C++ schemas)

Evaluates parsimonious Exact Quadratic-KL UGW winners with:
  - Smooth zero-label coupling controller alpha(T) (c_T <= 0.11 -> alpha=1.0; >=0.35 -> 0.45)
  - Scale-normalized node cost M / median(M)
  - Intrinsic UGW structural-distance & sample-precision weighting (GW-DistWeight)
  - Centered Bayes-Factor Log-Odds Pooling (eliminates Jensen's inequality Brier bias
    while preserving 100% of Product-of-Experts MCC_SNM ranking gain!)
  - Variance-matched Dual-UGW-PoE & Primal-Dual symmetric fusion (PD-UGW-PoE)
  - Decoupled EB-Density(q10 / q15) effort-aware head

Zero locked held-out projects (28 units in LOCKED_MANIFEST.json) are touched!
"""
from __future__ import annotations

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
import candidates_v2 as C2
import data_loader as DL1
import data_loader_v2 as DL2
import metrics_v2 as M2
import ugw_solver as UGW

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp")
BASE_DIR = LOOP_DIR / "03_experiments" / "baseline"
OUT_DIR = LOOP_DIR / "03_experiments" / "s3_full_dev"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _gw_structural_distortion(Pi: np.ndarray, Cs: np.ndarray, Ct: np.ndarray) -> float:
    mP = float(np.sum(Pi))
    if mP <= 1e-12:
        return 10.0
    Pn = Pi / mP
    p1 = Pn.sum(axis=1)
    p2 = Pn.sum(axis=0)
    L_P = ((Cs ** 2) @ p1)[:, None] + ((Ct ** 2) @ p2)[None, :] - 2.0 * (Cs @ Pn @ Ct.T)
    return float(max(0.0, np.sum(L_P * Pn)))


def _centered_poe_pool(P_mat: np.ndarray, w: np.ndarray, raw_poe: bool = False) -> np.ndarray:
    """
    Centered Bayes-Factor (Product-of-Experts) Log-Odds Pooling:
      - Computes each expert's zero-mean evidence delta_s(x) = logit(p_s(x)) - mean_x(logit(p_s(x)))
      - Anchors global probability location to the arithmetic weighted mean base rate
        b_0 = logit(sum_s w_s mean_x(p_s(x))) to eliminate Jensen's inequality downward Brier bias!
      - Preserves 100% of exact log-odds PoE ranking (strictly monotone affine shift of w @ logit(P)).
    """
    P_clip = np.clip(P_mat, 1e-4, 1.0 - 1e-4)
    lo = logit(P_clip)
    if raw_poe:
        return expit(w @ lo)
    lo_centered = lo - np.mean(lo, axis=1, keepdims=True)
    mean_p = float(np.clip(w @ np.mean(P_clip, axis=1), 1e-4, 1.0 - 1e-4))
    b0 = float(logit(mean_p))
    return expit(np.clip(b0 + (w @ lo_centered), -10.0, 10.0))


def predict_s3_full_winners(
    src_caches: List[C2.SourceCache],
    tv: C2.ViewV2,
) -> Dict[str, Tuple[np.ndarray, np.ndarray | None]]:
    if tv.c_T <= 0.11:
        alpha_T = 1.0
    else:
        frac = float(np.clip((tv.c_T - 0.11) / (0.35 - 0.11), 0.0, 1.0))
        alpha_T = float(0.85 - 0.40 * frac)

    primal_nojloc = []
    primal_condloc = []
    dual_ps = []
    gw_dists = []
    src_ns = []

    for sc in src_caches:
        sv = sc.sv
        ys = sc.ys
        ds = sv.X_rg.shape[1]

        if alpha_T >= 0.999:
            M_scaled = np.zeros((ds, tv.X_rg.shape[1]), dtype=np.float64)
        else:
            M_raw = C2._compute_node_cost(sv, tv)
            M_scaled = M_raw / max(float(np.median(M_raw)), 1e-4)

        Pi, _ = UGW.solve_exact_fugw(sv.corr_graph, tv.corr_graph, M_scaled, alpha=alpha_T, eps=0.05, rho_kl=0.50)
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

        p_nj = C2._fit_l2_lr(Xs_k, ys, Xt_proj, C_reg=0.20)
        primal_nojloc.append(p_nj)
        if alpha_T < 0.99:
            Fs_j = np.column_stack([Xs_k, sv.lloc_rg])
            Ft_j = np.column_stack([Xt_proj, tv.lloc_rg])
            primal_condloc.append(C2._fit_l2_lr(Fs_j, ys, Ft_j, C_reg=0.20))
        else:
            primal_condloc.append(p_nj)

        # Variance-matched Dual-UGW pushforward
        if len(np.unique(ys)) == 2:
            clf_k = LogisticRegression(C=0.20, max_iter=400, solver="lbfgs").fit(Xs_k, ys)
            wk = clf_k.coef_.ravel()
            bk = float(clf_k.intercept_[0])
            w_eff = (wk * sel_conf) / w_row.ravel()
            w_t = Pi_k.T @ w_eff
            s_lin = Xs_k @ wk
            t_lin = tv.X_rg @ w_t
            sd_s = float(np.std(s_lin))
            sd_t = float(np.std(t_lin))
            if sd_t > 1e-12 and sd_s > 1e-12:
                t_lin_m = (t_lin - float(np.mean(t_lin))) * (sd_s / sd_t) + float(np.mean(s_lin))
                dual_ps.append(expit(np.clip(bk + t_lin_m, -8.0, 8.0)))
            else:
                dual_ps.append(np.full(len(tv.loc), float(np.mean(ys)), dtype=np.float64))
        else:
            dual_ps.append(np.full(len(tv.loc), float(np.mean(ys)), dtype=np.float64))

    gw_arr = np.asarray(gw_dists, dtype=np.float64)
    n_arr = np.asarray(src_ns, dtype=np.float64)
    d_std = max(float(np.std(gw_arr)), 0.05)
    w_gw = np.exp(-np.clip((gw_arr - float(np.min(gw_arr))) / d_std, 0.0, 10.0))
    w_gw = w_gw / np.sum(w_gw)
    w_gwprec = w_gw * np.sqrt(np.minimum(n_arr, 1000.0))
    w_gwprec = w_gwprec / np.sum(w_gwprec)
    w_unif = np.full(len(src_caches), 1.0 / len(src_caches), dtype=np.float64)

    P_nj = np.asarray(primal_nojloc, dtype=np.float64)
    P_cl = np.asarray(primal_condloc, dtype=np.float64)
    P_du = np.asarray(dual_ps, dtype=np.float64)

    p_ca_poe_gwprec = _centered_poe_pool(P_cl, w_gwprec)
    p_ca_poe_gw = _centered_poe_pool(P_cl, w_gw)
    p_ca_poe_unif = _centered_poe_pool(P_cl, w_unif)
    p_ca_nj_poe = _centered_poe_pool(P_nj, w_gwprec)
    p_dual_poe = _centered_poe_pool(P_du, w_gwprec)
    p_dual_lin = w_gwprec @ P_du
    p_pd_poe = expit(
        0.5 * logit(np.clip(p_ca_poe_gwprec, 1e-4, 1.0 - 1e-4))
        + 0.5 * logit(np.clip(p_dual_poe, 1e-4, 1.0 - 1e-4))
    )

    return {
        "CA-UGW-PoE(GWPrec)": (p_ca_poe_gwprec, p_ca_poe_gwprec),
        "CA-UGW-PoE(GWOnly)": (p_ca_poe_gw, p_ca_poe_gw),
        "CA-UGW-PoE(Unif)": (p_ca_poe_unif, p_ca_poe_unif),
        "CA-UGW-PoE(NoJointLOC)": (p_ca_nj_poe, p_ca_nj_poe),
        "Dual-UGW-PoE": (p_dual_poe, p_dual_poe),
        "Dual-UGW-Lin": (p_dual_lin, p_dual_lin),
        "PD-UGW-PoE": (p_pd_poe, p_pd_poe),
        "EB-Density(q10)_PD-UGW": (C2.apply_eb_density(p_pd_poe, tv.loc, quantile_q=0.10, gamma=1.0), None),
        "EB-Density(q15)_PD-UGW": (C2.apply_eb_density(p_pd_poe, tv.loc, quantile_q=0.15, gamma=1.0), None),
        "EB-Density(q10)_CA-UGW": (C2.apply_eb_density(p_ca_poe_gwprec, tv.loc, quantile_q=0.10, gamma=1.0), None),
    }


def _worker_fresh(item):
    suite, uid = item
    warnings.filterwarnings("ignore")
    t0 = time.time()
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
    preds = predict_s3_full_winners(src_caches, tv)
    dt_s = time.time() - t0
    rows = []
    for m, (sc, pr) in preds.items():
        res = M2.evaluate_all(target.y, sc, target.loc, probs=pr)
        rows.append({"suite": suite, "method": m, "corpus": target.corpus, "unit_id": uid, "n": len(target.y), "d": target.X.shape[1], "coverage": 1.0, "runtime_s": dt_s, **res})
    print(f"[Fresh24] {uid:26s} c_T={tv.c_T:.3f} done in {dt_s:.1f}s", flush=True)
    return rows


def _worker_legacy(t_name: str):
    warnings.filterwarnings("ignore")
    t0 = time.time()
    pool = DL1.load_dev_pool(subset_only=False)
    target = pool[t_name]
    srcs = DL1.get_cross_corpus_sources(target, pool)
    src_caches = [C2.SourceCache(C2.ViewV2(s.X, s.loc), s.y, s.name) for s in srcs]
    tv = C2.ViewV2(target.X, target.loc)
    preds = predict_s3_full_winners(src_caches, tv)
    dt_s = time.time() - t0
    rows = []
    for m, (sc, pr) in preds.items():
        res = M2.evaluate_all(target.y, sc, target.loc, probs=pr)
        rows.append({"suite": "legacy_dev31", "method": m, "corpus": target.corpus, "unit_id": t_name, "n": len(target.y), "d": target.X.shape[1], "coverage": 1.0, "runtime_s": dt_s, **res})
    return rows


def _summarize(df: pd.DataFrame) -> pd.DataFrame:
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
    fresh_rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(_worker_fresh, it) for it in fresh_items]):
            fresh_rows.extend(fut.result())

    df_fresh = pd.DataFrame(fresh_rows)
    df_fresh.to_csv(OUT_DIR / "s3_full_fresh24_candidates.csv", index=False)

    # Legacy Dev-31 regression guard
    legacy_names = sorted(DL1.load_dev_pool(subset_only=False).keys())
    leg_rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(_worker_legacy, n) for n in legacy_names]):
            leg_rows.extend(fut.result())
    df_leg = pd.DataFrame(leg_rows)
    df_leg.to_csv(OUT_DIR / "s3_full_legacy31_guard.csv", index=False)

    # Combine with Fresh Dev-24 baselines
    df_base = pd.read_csv(BASE_DIR / "fresh_dev_24_baselines.csv")
    df_comb = pd.concat([df_base, df_fresh], ignore_index=True)

    risk_keep = [
        "ONE",
        "ManualDown",
        "Z-Sum",
        "CLAMI",
        "HDP-KS",
        "CCA+(LOC-align)",
        "Loop01_SafeGate-FUGW",
        "Loop01_FUGW_Unweighted",
        "Loop01_PureGW",
        "Loop01_PureGW_Unweighted",
        "CA-UGW-PoE(GWPrec)",
        "CA-UGW-PoE(GWOnly)",
        "CA-UGW-PoE(Unif)",
        "CA-UGW-PoE(NoJointLOC)",
        "Dual-UGW-PoE",
        "Dual-UGW-Lin",
        "PD-UGW-PoE",
    ]
    ea_keep = [
        "ManualUp",
        "EA-Z(ManualDown)",
        "EA-Z(Z-Sum)",
        "EA-Z(CLAMI)",
        "EA-Z(Loop01_PureGW)",
        "EB-Density(q10)_PD-UGW",
        "EB-Density(q15)_PD-UGW",
        "EB-Density(q10)_CA-UGW",
    ]

    agg_f24 = _summarize(df_comb[df_comb["method"].isin(risk_keep)])
    agg_ea24 = _summarize(df_comb[df_comb["method"].isin(ea_keep)])

    # Legacy Dev-31 comparison against Loop 01 S5-Refined + Baselines
    l1_s5 = pd.read_csv(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp\03_experiments\s5_ablation\s5_refined_track_a_metrics.csv")
    l1_base = pd.read_csv(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp\03_experiments\s3_full_dev\full_dev_baselines_unit_metrics.csv")
    df_leg_comb = pd.concat(
        [
            l1_base[l1_base["method"].isin(["ManualDown", "Z-Sum", "CLAMI", "HDP-KS", "CCA+(LOC-align)", "KSETE", "EMKCA"])],
            l1_s5[l1_s5["method"].isin(["S5_Refined_SafeGate-FUGW", "Ab2_NoAnchor(PureGW)"])],
            df_leg,
        ],
        ignore_index=True,
    )
    agg_leg = _summarize(df_leg_comb)

    # Full paired audit on Fresh Dev-24 for top 3 winners
    base_list = ["ONE", "ManualDown", "Z-Sum", "Resid-Z-Sum", "CLAMI", "HDP-KS", "CCA+(LOC-align)", "Loop01_SafeGate-FUGW", "Loop01_PureGW"]
    aud_blocks = []
    for cand in ["CA-UGW-PoE(GWPrec)", "Dual-UGW-PoE", "PD-UGW-PoE"]:
        aud = AP2.compare_methods(df_comb, cand, base_list, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"])
        aud.to_csv(OUT_DIR / f"audit_fresh24_{cand.replace('(','_').replace(')','')}.csv", index=False)
        aud_blocks.append((cand, aud))

    # EA paired audit on Fresh Dev-24
    aud_ea = AP2.compare_methods(
        df_comb,
        "EB-Density(q10)_PD-UGW",
        ["ManualUp", "EA-Z(ManualDown)", "EA-Z(Z-Sum)", "EA-Z(CLAMI)", "EA-Z(Loop01_PureGW)"],
        ["Popt", "Recall20LOC", "eIFA", "Caliper_LOC_AUC"],
    )
    aud_ea.to_csv(OUT_DIR / "audit_fresh24_eb_density.csv", index=False)

    lines = [
        f"# Loop 02 S3-Full Evaluation Report (24 Fresh Dev + 31 Legacy Dev Guard, elapsed {time.time()-t0:.1f}s)",
        "",
        "## 1. Fresh Dev-24 Risk Classification & Calibration Leaderboard (N=24)",
        "",
        agg_f24.round(4).to_markdown(index=False),
        "",
        "## 2. Fresh Dev-24 Per-Suite Breakdowns",
        "",
    ]
    for st in ("defectors_py", "github15", "apachejit"):
        sub_s = df_comb[(df_comb["suite"] == st) & (df_comb["method"].isin(risk_keep))]
        lines.append(f"### {st} (N={sub_s['unit_id'].nunique()})")
        lines.append("")
        lines.append(_summarize(sub_s)[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "eIFA", "Brier", "Worst_MCC"]].round(4).to_markdown(index=False))
        lines.append("")

    lines.extend(
        [
            "## 3. Fresh Dev-24 Effort-Aware Ranking Heads (N=24)",
            "",
            agg_ea24[["method", "Popt", "Rec20", "eIFA", "Caliper", "MCC_SNM", "MCC_SSC"]].round(4).to_markdown(index=False),
            "",
            "### Paired Audit: `EB-Density(q10)_PD-UGW` vs Effort-Aware Baselines (N=24)",
            "",
            aud_ea[["baseline", "metric", "cand_mean", "base_mean", "gain_mean", "wins", "ties", "losses", "cliffs_delta", "p_raw", "p_holm"]].round(4).to_markdown(index=False),
            "",
            "## 4. Loop 01 Legacy Dev-31 Regression Guard (N=31 Classical Java/C++)",
            "",
            agg_leg[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "eIFA", "Brier", "SplineLRT", "Worst_MCC"]].round(4).to_markdown(index=False),
            "",
            "## 5. Fresh Dev-24 Paired Statistical Audits (Holm-Bonferroni + Cliff's delta)",
            "",
        ]
    )
    for cand, aud in aud_blocks:
        lines.append(f"### `{cand}` (N=24)")
        lines.append("")
        lines.append(aud[["baseline", "metric", "gain_mean", "wins", "ties", "losses", "cliffs_delta", "p_raw", "p_holm"]].round(4).to_markdown(index=False))
        lines.append("")

    out_md = OUT_DIR / "s3_full_dev_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n=== FRESH DEV-24 RISK LEADERBOARD (N=24, {time.time()-t0:.1f}s) ===")
    print(agg_f24[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "eIFA", "Brier", "SplineLRT", "Worst_MCC"]].round(4).to_string(index=False))
    print("\n=== FRESH DEV-24 EA HEADS (N=24) ===")
    print(agg_ea24[["method", "Popt", "Rec20", "eIFA", "Caliper"]].round(4).to_string(index=False))
    print("\n=== LEGACY DEV-31 REGRESSION GUARD (N=31) ===")
    print(agg_leg[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "eIFA", "Brier", "Worst_MCC"]].round(4).to_string(index=False))
    print("\nWrote:", out_md)


if __name__ == "__main__":
    main()
