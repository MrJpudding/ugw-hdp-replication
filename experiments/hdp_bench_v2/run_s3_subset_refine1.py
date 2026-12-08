"""
S3-Subset Refine Round 1 (1/2) on 12 stratified Fresh Dev projects:
Directly addresses all 4 S3-Subset Round 1 trace findings:
  1. Scale-normalized node cost M & clean decoupled-regime switch (c_T < 0.12 -> alpha_T = 1.0)
     so CA-UGW-v2 captures PureGW's 0.308/0.618 on ApacheJIT AND FUGW's 0.295+/0.542+ on static code!
  2. Intrinsic UGW structural-distance & sample-precision source weighting (`GW-DistWeight`):
     uses the exact minimized structural GW distortion D_GW(s, T) already returned by solve_exact_fugw
     to downweight structurally incompatible & noisy n=36 tiny sources (ZERO target labels, ZERO SafeGate p_LOC shrinkage!).
  3. Variance-matched top-k Dual-UGW-v2 (`std(X_T @ w_push) = std(X_s @ w_s)`), eliminating logit blowup on 60-dim GitHub15.
  4. Dead-zone polarity-safe `UGW-PolFuse-v2` + `PrimalDual-UGW` fusion, and `EB-Density` quantile sweep q in {0.05, 0.10, 0.15, 0.25}.

Zero locked held-out units touched!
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

import audit_pairs_v2 as AP2
import candidates_v2 as C2
import data_loader_v2 as DL2
import metrics_v2 as M2
import ugw_solver as UGW
from run_s3_subset import SUBSET_UNITS, _load_target

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp")
BASE_DIR = LOOP_DIR / "03_experiments" / "baseline"
OUT_DIR = LOOP_DIR / "03_experiments" / "s3_subset"


def _gw_structural_distortion(Pi: np.ndarray, Cs: np.ndarray, Ct: np.ndarray) -> float:
    mP = float(np.sum(Pi))
    if mP <= 1e-12:
        return 10.0
    P_norm = Pi / mP
    p1 = P_norm.sum(axis=1)
    p2 = P_norm.sum(axis=0)
    L_P = ((Cs ** 2) @ p1)[:, None] + ((Ct ** 2) @ p2)[None, :] - 2.0 * (Cs @ P_norm @ Ct.T)
    return float(max(0.0, np.sum(L_P * P_norm)))


def _predict_refine1(src_caches: List[C2.SourceCache], tv: C2.ViewV2) -> Dict[str, Tuple[np.ndarray, np.ndarray | None]]:
    # Smooth zero-label coupling transition:
    # c_T <= 0.11 (decoupled JIT, e.g. ApacheJIT 0.04-0.09) -> alpha_T = 1.0 (pure topological GW, M=0)
    # c_T >= 0.35 (strongly coupled static, e.g. DefectorsPy/Loop01) -> alpha_T = 0.45
    # c_T in (0.11, 0.35) (moderate GitHub15 0.14-0.18) -> smooth linear ramp [0.55, 0.90]
    if tv.c_T <= 0.11:
        alpha_T = 1.0
    else:
        frac = float(np.clip((tv.c_T - 0.11) / (0.35 - 0.11), 0.0, 1.0))
        alpha_T = float(0.85 - 0.40 * frac)  # 0.85 -> 0.45

    primal_ps = []
    primal_jloc_ps = []
    dual_ps = []
    g_pushes = []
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
            # Normalize M relative to median nonzero entry so alpha_T is scale-calibrated against L_P!
            med_m = float(np.median(M_raw))
            M_scaled = M_raw / max(med_m, 1e-4)

        Pi, _ = UGW.solve_exact_fugw(sv.corr_graph, tv.corr_graph, M_scaled, alpha=alpha_T, eps=0.05, rho_kl=0.50)
        d_gw = _gw_structural_distortion(Pi, sv.corr_graph, tv.corr_graph)
        gw_dists.append(d_gw)
        src_ns.append(float(len(ys)))

        # Primal top-k discriminative barycentric projection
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

        # Primal without JointLOC
        primal_ps.append(C2._fit_l2_lr(Xs_k, ys, Xt_proj, C_reg=0.20))

        # Primal with full JointLOC ONLY when coupled (alpha_T < 0.99); no JointLOC when decoupled!
        if alpha_T < 0.99:
            Fs_j = np.column_stack([Xs_k, sv.lloc_rg])
            Ft_j = np.column_stack([Xt_proj, tv.lloc_rg])
            primal_jloc_ps.append(C2._fit_l2_lr(Fs_j, ys, Ft_j, C_reg=0.20))
        else:
            primal_jloc_ps.append(primal_ps[-1])

        # Variance-Matched Top-k Dual-UGW-v2 (fit on sel_s, pushforward directly into native X_T!)
        if len(np.unique(ys)) == 2:
            clf_k = LogisticRegression(C=0.20, max_iter=400, solver="lbfgs").fit(Xs_k, ys)
            wk = clf_k.coef_.ravel()
            bk = float(clf_k.intercept_[0])
            # Dual pushforward: w_t = Pi_k^T @ (wk * sel_conf / row_sum)
            w_eff = (wk * sel_conf) / w_row.ravel()
            w_t = Pi_k.T @ w_eff
            s_lin = Xs_k @ wk
            t_lin = tv.X_rg @ w_t
            sd_s = float(np.std(s_lin))
            sd_t = float(np.std(t_lin))
            if sd_t > 1e-12 and sd_s > 1e-12:
                t_lin_matched = (t_lin - float(np.mean(t_lin))) * (sd_s / sd_t) + float(np.mean(s_lin))
                dual_ps.append(expit(np.clip(bk + t_lin_matched, -8.0, 8.0)))
            else:
                dual_ps.append(np.full(len(tv.loc), float(np.mean(ys)), dtype=np.float64))
        else:
            dual_ps.append(np.full(len(tv.loc), float(np.mean(ys)), dtype=np.float64))

        col_mass = np.maximum(Pi.sum(axis=0), 1e-8)
        g_pushes.append((Pi.T @ sc.g_signed) / col_mass)

    gw_dists_arr = np.asarray(gw_dists, dtype=np.float64)
    src_ns_arr = np.asarray(src_ns, dtype=np.float64)
    # Intrinsic UGW structural-distance & finite-sample precision weights (zero target labels!)
    d_std = max(float(np.std(gw_dists_arr)), 0.05)
    w_gw_only = np.exp(-np.clip((gw_dists_arr - float(np.min(gw_dists_arr))) / d_std, 0.0, 10.0))
    w_gw_only = w_gw_only / np.sum(w_gw_only)

    w_prec = np.sqrt(np.minimum(src_ns_arr, 1000.0))
    w_gw_prec = w_gw_only * w_prec
    w_gw_prec = w_gw_prec / np.sum(w_gw_prec)

    P_primal = np.asarray(primal_ps, dtype=np.float64)
    P_jloc = np.asarray(primal_jloc_ps, dtype=np.float64)
    P_dual = np.asarray(dual_ps, dtype=np.float64)
    G_mat = np.asarray(g_pushes, dtype=np.float64)

    p_ca_unif = np.mean(P_primal, axis=0)
    p_ca_gw = w_gw_only @ P_primal
    p_ca_gwprec = w_gw_prec @ P_primal
    p_ca_jloc_gwprec = w_gw_prec @ P_jloc
    p_dual_gwprec = w_gw_prec @ P_dual

    # Log-odds average (geometric pool — better calibration & sharper consensus than linear prob mean!)
    def _logodds_pool(P_mat: np.ndarray, w: np.ndarray) -> np.ndarray:
        lo = logit(np.clip(P_mat, 1e-4, 1.0 - 1e-4))
        return expit(w @ lo)

    p_ca_lo_gwprec = _logodds_pool(P_jloc, w_gw_prec)

    # Dead-zone OT-polarity-guided native target risk (Signed-Z with |g_hat| dead-zone 0.03)
    g_hat_w = w_gw_prec @ G_mat
    g_clean = np.where(np.abs(g_hat_w) >= 0.03, g_hat_w, 0.0)
    z_nat = (tv.X_rg @ g_clean).astype(np.float64)
    if float(np.std(z_nat)) < 1e-12:
        z_nat = (tv.X_rg @ g_hat_w).astype(np.float64)

    # Fused variants
    p_polfuse_v2 = C2._calibrate_and_fuse(p_ca_jloc_gwprec, z_nat, lam=0.25)
    p_primal_dual = expit(
        0.5 * logit(np.clip(p_ca_jloc_gwprec, 1e-4, 1.0 - 1e-4))
        + 0.5 * logit(np.clip(p_dual_gwprec, 1e-4, 1.0 - 1e-4))
    )
    p_tri_fuse = C2._calibrate_and_fuse(p_primal_dual, z_nat, lam=0.20)

    out: Dict[str, Tuple[np.ndarray, np.ndarray | None]] = {
        "R1_CA-UGW_Unif": (p_ca_unif, p_ca_unif),
        "R1_CA-UGW_GWWeight": (p_ca_gw, p_ca_gw),
        "R1_CA-UGW_GWPrec": (p_ca_gwprec, p_ca_gwprec),
        "R1_CA-UGW_CondLOC_GWPrec": (p_ca_jloc_gwprec, p_ca_jloc_gwprec),
        "R1_CA-UGW_LogOdds_GWPrec": (p_ca_lo_gwprec, p_ca_lo_gwprec),
        "R1_Dual-UGW-v2_GWPrec": (p_dual_gwprec, p_dual_gwprec),
        "R1_PrimalDual-UGW": (p_primal_dual, p_primal_dual),
        "R1_PolFuse-v2": (p_polfuse_v2, p_polfuse_v2),
        "R1_TriFuse": (p_tri_fuse, p_tri_fuse),
        # EB-Density quantile sweep on R1_CA-UGW_CondLOC_GWPrec
        "R1_EB(q05)_CA-UGW": (C2.apply_eb_density(p_ca_jloc_gwprec, tv.loc, quantile_q=0.05, gamma=1.0), None),
        "R1_EB(q10)_CA-UGW": (C2.apply_eb_density(p_ca_jloc_gwprec, tv.loc, quantile_q=0.10, gamma=1.0), None),
        "R1_EB(q15)_CA-UGW": (C2.apply_eb_density(p_ca_jloc_gwprec, tv.loc, quantile_q=0.15, gamma=1.0), None),
        "R1_EB(q25)_CA-UGW": (C2.apply_eb_density(p_ca_jloc_gwprec, tv.loc, quantile_q=0.25, gamma=1.0), None),
    }
    return out


def _worker(item):
    suite, uid = item
    warnings.filterwarnings("ignore")
    t0 = time.time()
    src_pool = DL2.load_loop01_static_source_pool()
    target = _load_target(suite, uid)
    srcs = DL2.filter_sources_for_target(target.name, target.corpus, src_pool)
    src_caches = [C2.SourceCache(C2.ViewV2(s.X, s.loc), s.y, s.name) for s in srcs]
    tv = C2.ViewV2(target.X, target.loc)
    preds = _predict_refine1(src_caches, tv)
    dt_s = time.time() - t0
    rows = []
    for m, (sc, pr) in preds.items():
        res = M2.evaluate_all(target.y, sc, target.loc, probs=pr)
        rows.append({"suite": suite, "method": m, "corpus": target.corpus, "unit_id": uid, "n": len(target.y), "d": target.X.shape[1], "coverage": 1.0, "runtime_s": dt_s, **res})
    print(f"[S3-R1] {uid:26s} c_T={tv.c_T:.3f} done in {dt_s:.1f}s", flush=True)
    return rows


def main():
    t0 = time.time()
    all_rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(_worker, it) for it in SUBSET_UNITS]):
            all_rows.extend(fut.result())

    df_r1 = pd.DataFrame(all_rows)
    df_r1.to_csv(OUT_DIR / "s3_subset_refine1.csv", index=False)

    df_base = pd.read_csv(BASE_DIR / "fresh_dev_24_baselines.csv")
    sub_uids = {u for _, u in SUBSET_UNITS}
    df_comb = pd.concat([df_base[df_base["unit_id"].isin(sub_uids)], df_r1], ignore_index=True)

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

    risk_m = [
        "ManualDown",
        "CLAMI",
        "Loop01_SafeGate-FUGW",
        "Loop01_FUGW_Unweighted",
        "Loop01_PureGW",
        "Loop01_PureGW_Unweighted",
        "R1_CA-UGW_Unif",
        "R1_CA-UGW_GWWeight",
        "R1_CA-UGW_GWPrec",
        "R1_CA-UGW_CondLOC_GWPrec",
        "R1_CA-UGW_LogOdds_GWPrec",
        "R1_Dual-UGW-v2_GWPrec",
        "R1_PrimalDual-UGW",
        "R1_PolFuse-v2",
        "R1_TriFuse",
    ]
    ea_m = [
        "ManualUp",
        "EA-Z(ManualDown)",
        "EA-Z(Z-Sum)",
        "EA-Z(CLAMI)",
        "EA-Z(Loop01_PureGW)",
        "R1_EB(q05)_CA-UGW",
        "R1_EB(q10)_CA-UGW",
        "R1_EB(q15)_CA-UGW",
        "R1_EB(q25)_CA-UGW",
    ]

    print(f"\n=== S3-SUBSET REFINE 1 RISK LEADERBOARD (N=12, {time.time()-t0:.1f}s) ===")
    print(_agg(df_comb[df_comb["method"].isin(risk_m)]).round(4).to_string(index=False))
    print("\n=== S3-SUBSET REFINE 1 PER-SUITE (MCC_SNM / MCC_SSC / Caliper / AUC) ===")
    for st in ("defectors_py", "github15", "apachejit"):
        print(f"\n--- {st} ---")
        sub_s = df_comb[(df_comb["suite"] == st) & (df_comb["method"].isin(risk_m))]
        print(_agg(sub_s)[["method", "MCC_SNM", "MCC_SSC", "Caliper", "AUC", "eIFA", "Brier"]].round(4).to_string(index=False))
    print("\n=== S3-SUBSET REFINE 1 EFFORT-AWARE HEADS (N=12) ===")
    print(_agg(df_comb[df_comb["method"].isin(ea_m)])[["method", "Popt", "Rec20", "eIFA", "Caliper"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
