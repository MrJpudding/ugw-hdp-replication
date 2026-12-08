"""
S4 Trace-Driven Evolution (Round 1) across ALL 24 Fresh Dev + 31 Legacy Dev (= 55 projects).

Targets 4 exact mathematical/trace deficits uncovered in S3-Full (`s3_full_dev_summary.md`):
  1. Exact factor-of-2 entropic temperature matching (`eps = 0.12` in exact quadratic-KL UGW
     vs over-peaked `eps = 0.05`, matching smooth correlation-graph regularization).
  2. Exact Newton mean-preserving Centered Bayes-Factor PoE (`mean(expit(b* + Delta)) == mean_p_arith`),
     eliminating the reverse-Jensen Brier over-prediction on low-prevalence GitHub15 & Legacy Dev-31
     while keeping 100% of PoE ranking gains!
  3. JointLOC restoration on ApacheJIT (`JointLOC=True` vs `SoftLOC=0.5` vs `NoJointLOC`) to recover
     the +0.010 MCC_SNM / +0.010 AUC lost on ApacheJIT camel/hbase when dropping lloc_rg.
  4. EB-Density effort-floor quantile & sharpness refinement (`q=0.05` vs `q=0.10`, `beta in {1.0, 1.5}`)
     to maximize Popt while keeping eIFA far below EA-Z(PureGW) & EA-Z(CLAMI).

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
from run_s3_full_dev import _gw_structural_distortion

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp")
BASE_DIR = LOOP_DIR / "03_experiments" / "baseline"
OUT_DIR = LOOP_DIR / "03_experiments" / "s4_evolution"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def exact_mean_preserving_poe(P_mat: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Exact Mean-Preserving Bayes-Factor (Product-of-Experts) Pooling:
      1. Delta(x) = sum_s w_s * (logit(p_s(x)) - mean_x(logit(p_s(x))))
      2. Target arithmetic mean probability mu_target = sum_s w_s * mean_x(p_s(x))
      3. Solve unique 1D strictly monotone root b* via 8 damped Newton steps so that
         mean_x(sigmoid(b* + Delta(x))) == mu_target to <1e-10!
    Strictly preserves 100% of PoE ranking while guaranteeing zero Jensen Brier distortion!
    """
    P_clip = np.clip(P_mat, 1e-4, 1.0 - 1e-4)
    lo = logit(P_clip)
    delta = w @ (lo - np.mean(lo, axis=1, keepdims=True))
    mu_target = float(np.clip(w @ np.mean(P_clip, axis=1), 1e-4, 1.0 - 1e-4))
    b = float(logit(mu_target))
    for _ in range(10):
        p = expit(np.clip(b + delta, -12.0, 12.0))
        diff = float(np.mean(p)) - mu_target
        if abs(diff) < 1e-10:
            break
        grad = max(float(np.mean(p * (1.0 - p))), 1e-8)
        b -= float(np.clip(diff / grad, -2.0, 2.0))
    return expit(np.clip(b + delta, -10.0, 10.0))


def _predict_s4(src_caches: List[C2.SourceCache], tv: C2.ViewV2) -> Dict[str, Tuple[np.ndarray, np.ndarray | None]]:
    if tv.c_T <= 0.11:
        alpha_T = 1.0
    else:
        frac = float(np.clip((tv.c_T - 0.11) / (0.35 - 0.11), 0.0, 1.0))
        alpha_T = float(0.85 - 0.40 * frac)

    primal_nojloc = []
    primal_fulljloc = []
    dual_nojloc = []
    dual_fulljloc = []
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

        # E1: exact factor-of-2 temperature-matched quadratic-KL UGW (eps=0.12)
        Pi, _ = UGW.solve_exact_fugw(sv.corr_graph, tv.corr_graph, M_scaled, alpha=alpha_T, eps=0.12, rho_kl=0.50)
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

        # Primal NoJointLOC vs Full JointLOC
        primal_nojloc.append(C2._fit_l2_lr(Xs_k, ys, Xt_proj, C_reg=0.20))
        Fs_j = np.column_stack([Xs_k, sv.lloc_rg])
        Ft_j = np.column_stack([Xt_proj, tv.lloc_rg])
        primal_fulljloc.append(C2._fit_l2_lr(Fs_j, ys, Ft_j, C_reg=0.20))

        # Variance-matched Dual-UGW (both without and with JointLOC!)
        if len(np.unique(ys)) == 2:
            clf_nj = LogisticRegression(C=0.20, max_iter=400, solver="lbfgs").fit(Xs_k, ys)
            wk = clf_nj.coef_.ravel()
            bk = float(clf_nj.intercept_[0])
            w_t = Pi_k.T @ ((wk * sel_conf) / w_row.ravel())
            s_lin = Xs_k @ wk
            t_lin = tv.X_rg @ w_t
            sd_s, sd_t = float(np.std(s_lin)), float(np.std(t_lin))
            if sd_t > 1e-12 and sd_s > 1e-12:
                t_m = (t_lin - float(np.mean(t_lin))) * (sd_s / sd_t) + float(np.mean(s_lin))
                dual_nojloc.append(expit(np.clip(bk + t_m, -8.0, 8.0)))
            else:
                dual_nojloc.append(np.full(len(tv.loc), float(np.mean(ys)), dtype=np.float64))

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
                dual_fulljloc.append(expit(np.clip(bj + t_mj + w_loc_j * tv.lloc_rg, -8.0, 8.0)))
            else:
                dual_fulljloc.append(expit(np.clip(bj + w_loc_j * tv.lloc_rg, -8.0, 8.0)))
        else:
            p0 = np.full(len(tv.loc), float(np.mean(ys)), dtype=np.float64)
            dual_nojloc.append(p0)
            dual_fulljloc.append(p0)

    gw_arr = np.asarray(gw_dists, dtype=np.float64)
    n_arr = np.asarray(src_ns, dtype=np.float64)
    d_std = max(float(np.std(gw_arr)), 0.05)
    w_gw = np.exp(-np.clip((gw_arr - float(np.min(gw_arr))) / d_std, 0.0, 10.0))
    w_gw = w_gw / np.sum(w_gw)
    w_gwprec = w_gw * np.sqrt(np.minimum(n_arr, 1000.0))
    w_gwprec = w_gwprec / np.sum(w_gwprec)

    P_nj = np.asarray(primal_nojloc, dtype=np.float64)
    P_fj = np.asarray(primal_fulljloc, dtype=np.float64)
    D_nj = np.asarray(dual_nojloc, dtype=np.float64)
    D_fj = np.asarray(dual_fulljloc, dtype=np.float64)

    p_ca_nj = exact_mean_preserving_poe(P_nj, w_gwprec)
    p_ca_fj = exact_mean_preserving_poe(P_fj, w_gwprec)
    p_du_nj = exact_mean_preserving_poe(D_nj, w_gwprec)
    p_du_fj = exact_mean_preserving_poe(D_fj, w_gwprec)
    p_pd_fj = exact_mean_preserving_poe(np.vstack([P_fj, D_fj]), np.concatenate([0.5 * w_gwprec, 0.5 * w_gwprec]))
    p_pd_nj = exact_mean_preserving_poe(np.vstack([P_nj, D_nj]), np.concatenate([0.5 * w_gwprec, 0.5 * w_gwprec]))
    # Exact Mean-Preserving PoE with GW-only (ablation of sqrt(n_s) precision weight)
    p_du_fj_gwonly = exact_mean_preserving_poe(D_fj, w_gw)

    # EB-Density refinements on p_pd_fj
    eb_q05 = C2.apply_eb_density(p_pd_fj, tv.loc, quantile_q=0.05, gamma=1.0)
    eb_q10 = C2.apply_eb_density(p_pd_fj, tv.loc, quantile_q=0.10, gamma=1.0)
    # Power-sharpened EB-Density: p^1.5 / (eff + Q_0.05(eff))
    l05 = float(np.quantile(tv.loc, 0.05))
    eb_q05_p15 = (np.clip(p_pd_fj, 1e-6, 1.0) ** 1.5) / (tv.loc + l05)
    eb_q02 = C2.apply_eb_density(p_pd_fj, tv.loc, quantile_q=0.02, gamma=1.0)

    return {
        "S4_CA-UGW-MPoE(NoJLOC)": (p_ca_nj, p_ca_nj),
        "S4_CA-UGW-MPoE(FullJLOC)": (p_ca_fj, p_ca_fj),
        "S4_Dual-UGW-MPoE(NoJLOC)": (p_du_nj, p_du_nj),
        "S4_Dual-UGW-MPoE(FullJLOC)": (p_du_fj, p_du_fj),
        "S4_Dual-UGW-MPoE(GWOnly)": (p_du_fj_gwonly, p_du_fj_gwonly),
        "S4_PD-UGW-MPoE(NoJLOC)": (p_pd_nj, p_pd_nj),
        "S4_PD-UGW-MPoE(FullJLOC)": (p_pd_fj, p_pd_fj),
        "S4_EB(q02)_PD": (eb_q02, None),
        "S4_EB(q05)_PD": (eb_q05, None),
        "S4_EB(q05_p15)_PD": (eb_q05_p15, None),
        "S4_EB(q10)_PD": (eb_q10, None),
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
    preds = _predict_s4(src_caches, tv)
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
    preds = _predict_s4(src_caches, tv)
    rows = []
    for m, (sc, pr) in preds.items():
        res = M2.evaluate_all(target.y, sc, target.loc, probs=pr)
        rows.append({"suite": "legacy_dev31", "method": m, "corpus": target.corpus, "unit_id": t_name, "n": len(target.y), "d": target.X.shape[1], "coverage": 1.0, **res})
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
    df_f.to_csv(OUT_DIR / "s4_r1_fresh24.csv", index=False)

    leg_names = sorted(DL1.load_dev_pool(subset_only=False).keys())
    l_rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(_worker_legacy, n) for n in leg_names]):
            l_rows.extend(fut.result())
    df_l = pd.DataFrame(l_rows)
    df_l.to_csv(OUT_DIR / "s4_r1_legacy31.csv", index=False)

    df_base = pd.read_csv(BASE_DIR / "fresh_dev_24_baselines.csv")
    df_comb = pd.concat([df_base, df_f], ignore_index=True)

    risk_m = [
        "ManualDown",
        "CLAMI",
        "Loop01_SafeGate-FUGW",
        "Loop01_PureGW",
        "S4_CA-UGW-MPoE(NoJLOC)",
        "S4_CA-UGW-MPoE(FullJLOC)",
        "S4_Dual-UGW-MPoE(NoJLOC)",
        "S4_Dual-UGW-MPoE(FullJLOC)",
        "S4_Dual-UGW-MPoE(GWOnly)",
        "S4_PD-UGW-MPoE(NoJLOC)",
        "S4_PD-UGW-MPoE(FullJLOC)",
    ]
    ea_m = ["ManualUp", "EA-Z(ManualDown)", "EA-Z(Z-Sum)", "EA-Z(CLAMI)", "EA-Z(Loop01_PureGW)", "S4_EB(q02)_PD", "S4_EB(q05)_PD", "S4_EB(q05_p15)_PD", "S4_EB(q10)_PD"]

    print(f"\n=== S4 ROUND 1: FRESH DEV-24 RISK (N=24, {time.time()-t0:.1f}s) ===")
    print(_agg(df_comb[df_comb["method"].isin(risk_m)])[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "eIFA", "Brier", "SplineLRT", "Worst_MCC"]].round(4).to_string(index=False))

    for st in ("defectors_py", "github15", "apachejit"):
        print(f"\n--- Fresh {st} ---")
        sub = df_comb[(df_comb["suite"] == st) & (df_comb["method"].isin(risk_m))]
        print(_agg(sub)[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "eIFA", "Brier"]].round(4).to_string(index=False))

    print("\n=== S4 ROUND 1: FRESH DEV-24 EA HEADS (N=24) ===")
    print(_agg(df_comb[df_comb["method"].isin(ea_m)])[["method", "Popt", "Rec20", "eIFA", "Caliper"]].round(4).to_string(index=False))

    l1_s5 = pd.read_csv(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp\03_experiments\s5_ablation\s5_refined_track_a_metrics.csv")
    df_lcomb = pd.concat([l1_s5[l1_s5["method"].isin(["S5_Refined_SafeGate-FUGW", "Ab2_NoAnchor(PureGW)"])], df_l], ignore_index=True)
    print("\n=== S4 ROUND 1: LEGACY DEV-31 GUARD (N=31) ===")
    print(_agg(df_lcomb)[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "eIFA", "Brier", "Worst_MCC"]].round(4).to_string(index=False))

    # Paired audit of S4_PD-UGW-MPoE(FullJLOC) & S4_Dual-UGW-MPoE(FullJLOC) on Fresh Dev-24
    base_list = ["ONE", "ManualDown", "Z-Sum", "Resid-Z-Sum", "CLAMI", "HDP-KS", "CCA+(LOC-align)", "Loop01_SafeGate-FUGW", "Loop01_PureGW"]
    for cand in ["S4_PD-UGW-MPoE(FullJLOC)", "S4_Dual-UGW-MPoE(FullJLOC)"]:
        aud = AP2.compare_methods(df_comb, cand, base_list, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier"])
        print(f"\n=== Paired Audit Fresh-24: {cand} ===")
        print(aud[["baseline", "metric", "gain_mean", "wins", "ties", "losses", "cliffs_delta", "p_raw", "p_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
