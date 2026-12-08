"""
S5 Ablation-Attributed Refinement & Generic Controls Audit (Plan B: 31 Track A Dev Units + 3 Track B JIT Dev Units).

Tests the frozen S4 primary framework `SafeGate-FUGW-RG` (+ decoupled `Pareto-EA` head) against:
  Component Ablations (one-by-one removal/substitution):
    - Full: SafeGate-FUGW-RG
    - A1_NoFUGW_PriorBridgeRG: removes FUGW OT & SafeGate (reduces to 3-param PriorBridge_RG)
    - A2_NoRankGaussLOC: replaces U1 bounded rank-Gaussian `lloc_rg` with raw `lloc_z` (S3 SafeGate(FUGW_v2))
    - A3_NoSizeDeconfound: runs FUGW directly on raw rank-Gaussianized X (no cubic-spline size residualization)
    - A4_NoPolarityAnchor: sets FUGW node cost M=0, alpha=1.0 (pure unanchored Gromov-Wasserstein)
    - A5_NoSafeGate: removes epistemic cross-source consensus pruning/gating (unweighted mean of all FUGW experts)
    - A6_NoDiscShrink: projects all source residual features equally without source discriminative filtering or confidence shrinkage
    - A7_SwapSRMatch: replaces FUGW feature-graph OT with SR-Match marginal Wasserstein Hungarian matching under identical RG+SafeGate

  Generic Controls (S5 mandatory check):
    - G1_CalibratedLOC_LR: cross-corpus calibrated L2-LR on `[lloc_rg]` ONLY (proves non-LOC residual gain over calibrated size probability!)
    - Plus precomputed S3 baselines: ManualDown, Z-Sum, Resid-Z-Sum, CLAMI, ONE, EA-Z(ManualDown/Z-Sum/CLAMI), ManualUp.

Audits every ablation & generic control via `audit_pairs.py` on the 31 independent Track A Dev units.
Zero Held-Out Test data touched.
"""
from __future__ import annotations

import json
import os
import subprocess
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
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata, wasserstein_distance

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import candidates as C
import data_loader as DL
import metrics as M
import run_s4_evolution as S4
import run_s4_select_winner as S4W

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp")
S3_DIR = LOOP_DIR / "03_experiments" / "s3_full_dev"
S4_DIR = LOOP_DIR / "03_experiments" / "s4_evolution"
S5_DIR = LOOP_DIR / "03_experiments" / "s5_ablation"
S5_DIR.mkdir(parents=True, exist_ok=True)


def _calibrated_loc_only(src_views: List[Tuple[S4.RobustDeconfView, np.ndarray, str]], tv: S4.RobustDeconfView) -> np.ndarray:
    """Generic control G1: corpus-balanced calibrated L2-LR on [lloc_rg] ONLY (zero non-LOC features)."""
    Xs = np.vstack([sv.lloc_rg.reshape(-1, 1) for sv, _, _ in src_views])
    ys = np.concatenate([y for _, y, _ in src_views])
    ws = np.concatenate([np.full(len(y), 1.0 / max(len(y), 1), dtype=float) for _, y, _ in src_views])
    ws = ws * (len(ws) / np.sum(ws))
    return S4._l2_lr(Xs, ys, tv.lloc_rg.reshape(-1, 1), C_reg=0.50, sample_weight=ws)


def _fugw_expert_variant(
    sv: S4.RobustDeconfView,
    ys: np.ndarray,
    tv: S4.RobustDeconfView,
    *,
    use_anchor: bool = True,
    use_disc_shrink: bool = True,
    raw_X_s: np.ndarray | None = None,
    raw_X_t: np.ndarray | None = None,
) -> np.ndarray:
    """Parameterized FUGW expert for clean single-component ablations A3, A4, A6."""
    if raw_X_s is not None and raw_X_t is not None:
        # A3: w/o spline size deconfounding -> operate directly on rank-Gaussianized X
        Xs_mat = C._rank_gauss_matrix(raw_X_s)
        Xt_mat = C._rank_gauss_matrix(raw_X_t)
        Rs = C._safe_z(np.column_stack([rankdata(Xs_mat[:, j]) for j in range(Xs_mat.shape[1])]))
        Rt = C._safe_z(np.column_stack([rankdata(Xt_mat[:, j]) for j in range(Xt_mat.shape[1])]))
        Cs = np.clip((Rs.T @ Rs) / max(len(Xs_mat), 1), -1.0, 1.0)
        Ct = np.clip((Rt.T @ Rt) / max(len(Xt_mat), 1), -1.0, 1.0)
        np.fill_diagonal(Cs, 1.0)
        np.fill_diagonal(Ct, 1.0)
    else:
        Xs_mat = sv.X_resid
        Xt_mat = tv.X_resid
        Cs, Ct = sv.corr_graph, tv.corr_graph

    ds, dt = Xs_mat.shape[1], Xt_mat.shape[1]
    if use_anchor:
        w_desc = np.array([3.0, 1.0, 0.5, 0.5])
        diff = sv.node_desc[:, None, :] - tv.node_desc[None, :, :]
        M_cost = np.sum((diff ** 2) * w_desc[None, None, :], axis=2)
        opp_sign = (sv.rho_loc[:, None] * tv.rho_loc[None, :]) < -0.02
        M_cost = M_cost + opp_sign.astype(float) * 4.0
        alpha = 0.45
    else:
        # A4: pure unanchored GW (M=0, alpha=1.0)
        M_cost = np.zeros((ds, dt), dtype=np.float64)
        alpha = 1.0

    Pi, _ = C._solve_fugw(Cs, Ct, M_cost, alpha=alpha, eps=0.06, rho_kl=0.5)
    row_mass = Pi.sum(axis=1)
    max_m = max(float(np.max(row_mass)), 1e-12)

    if use_disc_shrink:
        imp = C._residual_feature_importance(Xs_mat, ys)
        k = max(4, min(10, int(round(0.35 * ds)), ds))
        top_s = np.argsort(-imp)[:k]
        conf = np.clip(row_mass[top_s] / max_m, 0.0, 1.0)
        keep = conf >= 0.15
        if np.sum(keep) < 2:
            keep = np.ones(len(top_s), dtype=bool)
        sel_s, sel_conf = top_s[keep], conf[keep]
    else:
        # A6: project all source features without discriminative filtering or confidence shrinkage
        sel_s = np.arange(ds)
        sel_conf = np.ones(ds, dtype=float)

    Pi_k = Pi[sel_s]
    w_row = np.maximum(Pi_k.sum(axis=1, keepdims=True), 1e-12)
    Xt_proj = np.clip(C._safe_z((Xt_mat @ Pi_k.T) / w_row.T), -4.0, 4.0) * sel_conf[None, :]
    Xs_k = Xs_mat[:, sel_s] * sel_conf[None, :]

    if raw_X_s is not None:
        # Without deconfounding: raw projected features + lloc_rg (no deconfounded ori_resid_mean)
        Fs = np.column_stack([Xs_k, sv.lloc_rg])
        Ft = np.column_stack([Xt_proj, tv.lloc_rg])
    else:
        Fs = np.column_stack([Xs_k, sv.lloc_rg, sv.ori_resid_mean, sv.ori_resid_mean * sv.lloc_rg])
        Ft = np.column_stack([Xt_proj, tv.lloc_rg, tv.ori_resid_mean, tv.ori_resid_mean * tv.lloc_rg])
    return S4._l2_lr(Fs, ys, Ft, C_reg=0.20)


def _srmatch_rg_prob(sv: S4.RobustDeconfView, ys: np.ndarray, tv: S4.RobustDeconfView) -> np.ndarray:
    """A7: SR-Match marginal Wasserstein matching under identical RG+SafeGate wrapper."""
    src_idx = S4._disc_cols(sv, ys)
    dt = tv.X_resid.shape[1]
    cost = np.zeros((len(src_idx), dt), dtype=float)
    for i, si in enumerate(src_idx):
        s_col = sv.X_resid[:, si]
        rs, r2s = sv.rho_loc[si], sv.r2_loc[si]
        for j in range(dt):
            w1 = float(wasserstein_distance(s_col, tv.X_resid[:, j]))
            rt, r2t = tv.rho_loc[j], tv.r2_loc[j]
            cost[i, j] = w1 + 2.0 * abs(rs - rt) + 0.8 * abs(r2s - r2t) + (3.5 if (rs * rt < -0.02) else 0.0)
    r_ind, c_ind = linear_sum_assignment(cost)
    pair_costs = cost[r_ind, c_ind]
    n_keep = max(3, min(len(pair_costs), int(np.ceil(0.60 * len(pair_costs)))))
    best = np.argsort(pair_costs)[:n_keep]
    ms, mt = src_idx[r_ind[best]], c_ind[best]
    fconf = np.exp(-0.5 * pair_costs[best])
    Xs_m = sv.X_resid[:, ms] * fconf[None, :]
    Xt_m = tv.X_resid[:, mt] * fconf[None, :]
    Fs = np.column_stack([Xs_m, sv.lloc_rg, sv.ori_resid_mean, sv.ori_resid_mean * sv.lloc_rg])
    Ft = np.column_stack([Xt_m, tv.lloc_rg, tv.ori_resid_mean, tv.ori_resid_mean * tv.lloc_rg])
    return S4._l2_lr(Fs, ys, Ft, C_reg=0.20)


def _eval_ablations_for_target(
    target: DL.ProjectDataset,
    tv: S4.RobustDeconfView,
    sources: List[DL.ProjectDataset],
    src_views_map: Dict[str, S4.RobustDeconfView],
) -> List[Dict]:
    src_views = [(src_views_map[s.name], s.y, s.name) for s in sources]

    # Base calibrated controls
    p_loc_only = _calibrated_loc_only(src_views, tv)
    p_pb_rg = S4._priorbridge_rg(src_views, tv, use_pc1=False)

    # Full experts (also used for A5_NoSafeGate!)
    per_full = [S4W._fugw_rg_prob(sv, ys, tv) for sv, ys, _ in src_views]
    p_full, _ = C.apply_idea03_safegate(per_full, p_pb_rg, tau0=0.20)
    p_a5_nogate = np.mean(per_full, axis=0)

    # A3: w/o spline size deconfounding (base prior also uses calibrated LOC-only since deconfounding is off)
    per_a3 = [_fugw_expert_variant(src_views_map[s.name], s.y, tv, use_anchor=True, use_disc_shrink=True, raw_X_s=s.X, raw_X_t=target.X) for s in sources]
    p_a3, _ = C.apply_idea03_safegate(per_a3, p_loc_only, tau0=0.20)

    # A4: w/o LOC-polarity anchor (pure GW, M=0, alpha=1.0)
    per_a4 = [_fugw_expert_variant(sv, ys, tv, use_anchor=False, use_disc_shrink=True) for sv, ys, _ in src_views]
    p_a4, _ = C.apply_idea03_safegate(per_a4, p_pb_rg, tau0=0.20)

    # A6: w/o discriminative filter & confidence shrinkage
    per_a6 = [_fugw_expert_variant(sv, ys, tv, use_anchor=True, use_disc_shrink=False) for sv, ys, _ in src_views]
    p_a6, _ = C.apply_idea03_safegate(per_a6, p_pb_rg, tau0=0.20)

    # A7: Swap FUGW -> SR-Match under identical RG + SafeGate
    per_a7 = [_srmatch_rg_prob(sv, ys, tv) for sv, ys, _ in src_views]
    p_a7, _ = C.apply_idea03_safegate(per_a7, p_pb_rg, tau0=0.20)

    pmap = {
        "Full_SafeGate-FUGW-RG": p_full,
        "A1_NoFUGW(PriorBridge_RG)": p_pb_rg,
        "A3_NoSizeDeconfound": p_a3,
        "A4_NoPolarityAnchor(PureGW)": p_a4,
        "A5_NoSafeGate(UnweightedFUGW)": p_a5_nogate,
        "A6_NoDiscShrink(AllCols)": p_a6,
        "A7_SwapSRMatch-RG": p_a7,
        "G1_CalibratedLOC_LR": p_loc_only,
    }
    rows = []
    for m_name, pr in pmap.items():
        res = M.evaluate_all(target.y, pr, target.loc, probs=pr)
        rows.append(
            {
                "method": m_name,
                "corpus": target.corpus,
                "unit_id": target.name,
                "n": len(target.y),
                "d": target.X.shape[1],
                "fingerprint": target.fingerprint,
                "coverage": 1.0,
                **res,
            }
        )
    return rows


def _worker_a(t_name: str):
    warnings.filterwarnings("ignore")
    t0 = time.time()
    pool = DL.load_dev_pool(subset_only=False)
    views = {k: S4.build_robust_view(ds.X, ds.loc) for k, ds in pool.items()}
    target = pool[t_name]
    sources = DL.get_cross_corpus_sources(target, pool)
    rows = _eval_ablations_for_target(target, views[t_name], sources, views)
    return t_name, time.time() - t0, rows


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    pool = DL.load_dev_pool(subset_only=False)
    ordered = sorted(pool.keys(), key=lambda k: -len(pool[k].y))
    print(f"Running S5 Ablation & Generic Controls on {len(ordered)} Track A Dev units (6 workers)...", flush=True)

    rows_a = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_worker_a, n): n for n in ordered}
        done = 0
        for fut in as_completed(futs):
            tn, dt, r = fut.result()
            rows_a.extend(r)
            done += 1
            print(f"  [{done:2d}/{len(ordered)}] {tn:12s} done in {dt:4.1f}s", flush=True)

    # Pull A2_NoRankGaussLOC (= S3 SafeGate(FUGW_v2)) cleanly from verified S3 CSV
    df_s3c = pd.read_csv(S3_DIR / "full_dev_candidates_unit_metrics.csv")
    df_a2 = df_s3c[df_s3c["method"] == "idea-03_SafeGate(FUGW_v2)"].copy()
    df_a2["method"] = "A2_NoRankGaussLOC(RawLogLOC)"

    df_s5 = pd.concat([pd.DataFrame(rows_a), df_a2[pd.DataFrame(rows_a).columns]], ignore_index=True)
    df_s5.to_csv(S5_DIR / "s5_ablation_track_a_metrics.csv", index=False)

    # Track B JIT Ablation (3 units)
    print("\nRunning S5 Ablation on Track B JIT Dev (3 units)...", flush=True)
    views = {k: S4.build_robust_view(ds.X, ds.loc) for k, ds in pool.items()}
    all_srcs = list(pool.values())
    jit_rows = []
    for jn, jds in DL.load_track_b_jit_dev().items():
        jtv = S4.build_robust_view(jds.X, jds.loc)
        jit_rows.extend(_eval_ablations_for_target(jds, jtv, all_srcs, views))
    df_jit_s3 = pd.read_csv(S3_DIR / "track_b_jit_dev_metrics.csv")
    df_jit_a2 = df_jit_s3[df_jit_s3["method"] == "idea-03_SafeGate(FUGW_v2)"].copy()
    df_jit_a2["method"] = "A2_NoRankGaussLOC(RawLogLOC)"
    common_j = list(pd.DataFrame(jit_rows).columns.intersection(df_jit_a2.columns))
    df_jit_s5 = pd.concat([pd.DataFrame(jit_rows)[common_j], df_jit_a2[common_j]], ignore_index=True)
    df_jit_s5.to_csv(S5_DIR / "s5_ablation_track_b_jit_metrics.csv", index=False)

    # Paired audit via audit_pairs.py: Full vs every ablation & generic control on Track A (31 units)
    df_base = pd.read_csv(S3_DIR / "full_dev_baselines_unit_metrics.csv")
    df_full = df_s5[df_s5["method"] == "Full_SafeGate-FUGW-RG"].set_index("unit_id")

    paired = []
    def _pair_against(other_df: pd.DataFrame, m_label: str) -> None:
        so = other_df.set_index("unit_id")
        for uid in df_full.index:
            for met, dirc in (("MCC_SNM", "higher"), ("Caliper_LOC_AUC", "higher"), ("AUC", "higher"), ("MCC_SSC", "higher"), ("Brier", "lower")):
                bv, cv = float(so.loc[uid, met]), float(df_full.loc[uid, met])
                if np.isnan(bv) or np.isnan(cv):
                    continue
                for role, val in (("baseline", bv), ("candidate", cv)):
                    paired.append({
                        "comparison_id": f"Full_vs_{m_label}", "split_id": "full_dev_31u_planB",
                        "unit_id": uid, "seed": "mean_5seeds", "role": role, "metric": met, "direction": dirc,
                        "value": round(val, 6), "protocol_id": "cross_corpus_0label_v2_planB",
                        "evaluation_fingerprint": str(df_full.loc[uid, "fingerprint"]),
                        "evidence": "03_experiments/s5_ablation/s5_ablation_track_a_metrics.csv",
                    })

    for m_ab in [
        "A1_NoFUGW(PriorBridge_RG)", "A2_NoRankGaussLOC(RawLogLOC)", "A3_NoSizeDeconfound",
        "A4_NoPolarityAnchor(PureGW)", "A5_NoSafeGate(UnweightedFUGW)", "A6_NoDiscShrink(AllCols)",
        "A7_SwapSRMatch-RG", "G1_CalibratedLOC_LR",
    ]:
        _pair_against(df_s5[df_s5["method"] == m_ab], m_ab)
    for m_ctrl in ("ManualDown", "Z-Sum", "Resid-Z-Sum", "CLAMI", "ONE", "HDP-KS", "KSETE", "EMKCA", "CCA+(LOC-align)"):
        _pair_against(df_base[df_base["method"] == m_ctrl], m_ctrl)

    pd.DataFrame(paired).to_csv(S5_DIR / "ledger_s5_ablation.csv", index=False)
    audit_script = Path(r"e:\Antigravity_Project\PhD_Thesis\.agents\skills\scientisttwo-research-loop\scripts\audit_pairs.py")
    proc = subprocess.run([sys.executable, str(audit_script), str(S5_DIR / "ledger_s5_ablation.csv"), "--negative-tolerance", "0.02", "--bootstrap", "5000", "--random-seed", "0"], capture_output=True, text=True, check=True)
    audit = json.loads(proc.stdout)
    (S5_DIR / "audit_pairs_s5.json").write_text(proc.stdout, encoding="utf-8")

    # Summary Tables
    order_m = [
        "Full_SafeGate-FUGW-RG",
        "A1_NoFUGW(PriorBridge_RG)",
        "A2_NoRankGaussLOC(RawLogLOC)",
        "A3_NoSizeDeconfound",
        "A4_NoPolarityAnchor(PureGW)",
        "A5_NoSafeGate(UnweightedFUGW)",
        "A6_NoDiscShrink(AllCols)",
        "A7_SwapSRMatch-RG",
        "G1_CalibratedLOC_LR",
    ]
    cols = ["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier", "ECE"]
    summ_a = df_s5.groupby("method")[cols].mean().reindex(order_m)
    summ_a["SplineLRT_SigPos"] = df_s5.assign(sig=(df_s5["SizeCtrl_Coef"] > 0) & (df_s5["SizeCtrl_Pval"] < 0.05)).groupby("method")["sig"].mean().reindex(order_m)
    summ_a["Worst_MCC_SNM"] = df_s5.groupby("method")["MCC_SNM"].min().reindex(order_m)
    summ_a["Med_ROI_SSC"] = df_s5.groupby("method")["ROI_SSC"].median().reindex(order_m)

    summ_j = df_jit_s5.groupby("method")[["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "eIFA", "Brier"]].mean().reindex(order_m)

    # Compact delta lines from audit
    ab_lines = []
    for c in audit["comparisons"]:
        if c["metric"] in ("MCC_SNM", "Caliper_LOC_AUC", "AUC", "Brier") and any(c["comparison_id"].startswith(f"Full_vs_{k}") for k in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "G1")):
            ci = c["bootstrap_ci95_mean_unit_delta"]
            sig = "*" if c["sign_flip_p_two_sided"] < 0.05 else " "
            ab_lines.append(f"{sig} {c['comparison_id']:38s} | {c['metric']:15s} | d={c['mean_of_unit_deltas']:+.4f} | W/T/L={c['wins']:2d}/{c['ties']:2d}/{c['losses']:2d} | CI=[{ci[0]:+.4f},{ci[1]:+.4f}] | p={c['sign_flip_p_two_sided']:.4f}")

    md = [
        "# S5 Ablation & Generic Controls Attribution Report (Plan B: 31 Static Units + 3 JIT Units)",
        "",
        f"- Elapsed: `{time.time()-t0:.1f}s` | Frozen primary method: `SafeGate-FUGW-RG` | Zero Held-Out data touched.",
        "",
        "## 1. Track A Component Ablation & Calibrated-LOC Generic Control (31 Independent Units)",
        "",
        summ_a.round(4).to_markdown(),
        "",
        "## 2. Track B Cross-Granularity JIT Ablation (3 Dev Units: bugzilla, columba, postgres)",
        "",
        summ_j.round(4).to_markdown(),
        "",
        "## 3. Paired Statistical Attribution (`Full_SafeGate-FUGW-RG` minus Ablation/Control, N=31, `audit_pairs.py`)",
        "",
        "```",
        *ab_lines,
        "```",
        "",
    ]
    (S5_DIR / "s5_ablation_summary.md").write_text("\n".join(md), encoding="utf-8")

    print(f"\n=== S5 TRACK A ABLATION TABLE (31 Units, {time.time()-t0:.1f}s) ===")
    print(summ_a.round(4).to_string())
    print("\n=== S5 TRACK B JIT ABLATION TABLE (3 Units) ===")
    print(summ_j.round(4).to_string())
    print("\n=== S5 PAIRED ATTRIBUTION (N=31) ===")
    print("\n".join(ab_lines))


if __name__ == "__main__":
    main()
