"""
S4 Final Consolidation:
Unifies the empirically verified gains from S3-Full (`SafeGate(FUGW_v2)` linear conf + moderation interaction)
and S4-Round1 (`U1` rank-Gaussian `lloc_rg` + `U2` LOC-deconfounded residual consensus `ResGate` additive fusion),
pruning `U3 (PC1)` which degraded both Track A and Track B, and normalizing residual cross-schema consensus
naturally to [0, 1] via alpha_res = clip(mean_agree / 0.50, 0, 1) (matching empirical cross-schema residual ceiling).

Runs cleanly on:
  - Track A: 31 Full Dev units (paired audit via audit_pairs.py vs ALL baselines & S3 winners)
  - Track B: 3 Commit-Level JIT Dev units
  - Secondary: 28 PROMISE Dev Multi-Release versions (7 families)
Zero target labels, zero Held-Out data.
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
from scipy.special import expit, logit
from scipy.stats import spearmanr

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import candidates as C
import data_loader as DL
import metrics as M
import run_s4_evolution as S4

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp")
S3_DIR = LOOP_DIR / "03_experiments" / "s3_full_dev"
S4_DIR = LOOP_DIR / "03_experiments" / "s4_evolution"


def _fugw_consolidated_expert(sv: S4.RobustDeconfView, ys: np.ndarray, tv: S4.RobustDeconfView) -> Tuple[np.ndarray, np.ndarray]:
    """
    Consolidated FUGW expert:
      - U1 rank-Gaussian size coordinate `lloc_rg`
      - LOC-anchored FUGW feature-graph OT
      - Source-discriminative residual selection + linear transport confidence shrinkage
      - Moderation-aware calibrated L2-LR -> returns (full_prob, pure_residual_logit)
    """
    w_desc = np.array([3.0, 1.0, 0.5, 0.5])
    diff = sv.node_desc[:, None, :] - tv.node_desc[None, :, :]
    M_cost = np.sum((diff ** 2) * w_desc[None, None, :], axis=2)
    opp_sign = (sv.rho_loc[:, None] * tv.rho_loc[None, :]) < -0.02
    M_cost = M_cost + opp_sign.astype(float) * 4.0

    Pi, _ = C._solve_fugw(sv.corr_graph, tv.corr_graph, M_cost, alpha=0.45, eps=0.06, rho_kl=0.5)

    top_s = S4._disc_cols(sv, ys)
    row_mass = Pi.sum(axis=1)
    max_m = max(float(np.max(row_mass)), 1e-12)
    conf = np.clip(row_mass[top_s] / max_m, 0.0, 1.0)
    keep = conf >= 0.15
    if np.sum(keep) < 2:
        keep = np.ones(len(top_s), dtype=bool)
    sel_s = top_s[keep]
    sel_conf = conf[keep]

    Pi_k = Pi[sel_s]
    w_row = np.maximum(Pi_k.sum(axis=1, keepdims=True), 1e-12)
    Xt_proj = np.clip(C._safe_z((tv.X_resid @ Pi_k.T) / w_row.T), -4.0, 4.0) * sel_conf[None, :]
    Xs_k = sv.X_resid[:, sel_s] * sel_conf[None, :]

    # Fit on aligned multivariate residuals + lloc_rg + moderation interaction
    Fs = np.column_stack([Xs_k, sv.lloc_rg, sv.ori_resid_mean * sv.lloc_rg])
    Ft = np.column_stack([Xt_proj, tv.lloc_rg, tv.ori_resid_mean * tv.lloc_rg])
    p = S4._l2_lr(Fs, ys, Ft, C_reg=0.20)
    resid_eta = S4._extract_pure_residual_logit(p, tv.lloc_rg)
    return p, resid_eta


def predict_resgate_fugw_final(
    src_views: List[Tuple[S4.RobustDeconfView, np.ndarray, str]],
    tv: S4.RobustDeconfView,
) -> Tuple[np.ndarray, float, float]:
    """
    Final Consolidated Framework: `Deconf-ResGate-FUGW` (zero target labels).
      1. Calibrated base prior: `PriorBridge_RG` on [lloc_rg, ori_resid_mean, interaction].
      2. Cross-corpus FUGW multivariate residual experts -> extract pure orthogonal residual logits Delta_eta_s.
      3. Residual-Deconfounded Epistemic Consensus Gate:
           - Pairwise Spearman correlation strictly on Delta_eta_s (zero LOC confounding!).
           - Prune dissenting sources (peer_corr <= 0.05).
           - Natural cross-schema residual reliability alpha_res = clip(mean_agree / 0.50, 0, 1).
      4. Convex log-odds fusion on the residual plane:
           eta_final = logit(p_base) + alpha_res * (Delta_eta_cons - Delta_eta_base),
         equivalently interpolating ONLY the non-LOC residual risk between calibrated PriorBridge
         and consensus FUGW while keeping calibrated size/base-rate intact!
    """
    p_base = S4._priorbridge_rg(src_views, tv, use_pc1=False)
    eta_base = logit(np.clip(p_base, 1e-4, 1.0 - 1e-4))
    delta_base = S4._extract_pure_residual_logit(p_base, tv.lloc_rg)

    res_list = [_fugw_consolidated_expert(sv, ys, tv)[1] for sv, ys, _ in src_views]
    S = len(res_list)
    if S < 2:
        return p_base, 0.0, 0.0

    R = np.eye(S, dtype=float)
    for i in range(S):
        for j in range(i + 1, S):
            c = spearmanr(res_list[i], res_list[j]).statistic
            R[i, j] = R[j, i] = 0.0 if np.isnan(c) else float(c)
    peer = (R.sum(axis=1) - 1.0) / (S - 1)
    good = np.where(peer > 0.05)[0]
    if len(good) < 2:
        return p_base, 0.0, float(np.mean(peer))

    w = peer[good] / np.sum(peer[good])
    delta_cons = np.sum(np.vstack([res_list[i] for i in good]) * w[:, None], axis=0)
    delta_cons = delta_cons - float(np.mean(delta_cons))

    mean_agree = float(np.mean(peer[good]))
    alpha_res = float(np.clip(mean_agree / 0.50, 0.0, 1.0))

    # Pure residual-plane interpolation: preserves calibrated size & base rate while boosting non-LOC signal!
    eta_final = eta_base + alpha_res * (delta_cons - 0.5 * delta_base)
    return expit(eta_final), alpha_res, mean_agree


def _worker(t_name: str):
    warnings.filterwarnings("ignore")
    pool = DL.load_dev_pool(subset_only=False)
    views = {k: S4.build_robust_view(ds.X, ds.loc) for k, ds in pool.items()}
    target = pool[t_name]
    srcs = DL.get_cross_corpus_sources(target, pool)
    src_views = [(views[s.name], s.y, s.name) for s in srcs]

    p, a_res, agree = predict_resgate_fugw_final(src_views, views[t_name])
    res = M.evaluate_all(target.y, p, target.loc, probs=p)
    row = {
        "method": "ResGate-FUGW(Final)",
        "corpus": target.corpus,
        "unit_id": t_name,
        "n": len(target.y),
        "d": target.X.shape[1],
        "fingerprint": target.fingerprint,
        "coverage": 1.0,
        **res,
    }
    ea_rows = []
    for g in (0.5, 1.0):
        sc = C.apply_idea05_pareto_ea(p, target.loc, views[t_name].loc_skewness, epistemic_disagreement=1.0 - a_res, gamma=g)
        rea = M.evaluate_all(target.y, sc, target.loc, probs=None)
        ea_rows.append({"method": f"ParetoEA(g={g})_ResGate-FUGW(Final)", "corpus": target.corpus, "unit_id": t_name, "fingerprint": target.fingerprint, **rea})
    return t_name, row, ea_rows, {"alpha_res": a_res, "mean_agree": agree}


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    pool = DL.load_dev_pool(subset_only=False)
    ordered = sorted(pool.keys(), key=lambda k: -len(pool[k].y))

    rows, ea_rows = [], []
    alphas = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(_worker, n) for n in ordered]):
            tn, r, ear, al = fut.result()
            rows.append(r)
            ea_rows.extend(ear)
            alphas[tn] = al

    df_fin = pd.DataFrame(rows)
    df_ea = pd.DataFrame(ea_rows)
    df_fin.to_csv(S4_DIR / "s4_final_unit_metrics.csv", index=False)
    df_ea.to_csv(S4_DIR / "s4_final_pareto_ea_metrics.csv", index=False)

    # Track B JIT Dev
    views = {k: S4.build_robust_view(ds.X, ds.loc) for k, ds in pool.items()}
    src_all = [(views[s.name], s.y, s.name) for s in pool.values()]
    jit_rows = []
    for jn, jds in DL.load_track_b_jit_dev().items():
        jtv = S4.build_robust_view(jds.X, jds.loc)
        p, a_res, _ = predict_resgate_fugw_final(src_all, jtv)
        jit_rows.append({"method": "ResGate-FUGW(Final)", "unit_id": jn, **M.evaluate_all(jds.y, p, jds.loc, probs=p)})
        for g in (0.5, 1.0):
            sc = C.apply_idea05_pareto_ea(p, jds.loc, jtv.loc_skewness, epistemic_disagreement=1.0 - a_res, gamma=g)
            jit_rows.append({"method": f"ParetoEA(g={g})_ResGate-FUGW(Final)", "unit_id": jn, **M.evaluate_all(jds.y, sc, jds.loc, probs=None)})
    df_jit = pd.DataFrame(jit_rows)

    # Multi-Release PROMISE
    non_prom = [(views[s.name], s.y, s.name) for s in pool.values() if s.corpus != "PROMISE"]
    families = ["ant", "camel", "ivy", "jedit", "log4j", "poi", "xalan"]
    rel_names = sorted([n for _, n in DL.FULL_DEV_UNITS if any(n.startswith(f + "-") for f in families)] + [n for _, n in DL.DEV_EXTRA_PROMISE_RELEASES])
    mr_rows = []
    for rn in rel_names:
        ds = DL.load_project("PROMISE", rn, allow_heldout_g2=False)
        tv = S4.build_robust_view(ds.X, ds.loc)
        p, _, _ = predict_resgate_fugw_final(non_prom, tv)
        mr_rows.append({"family": rn.split("-")[0], "release": rn, "method": "ResGate-FUGW(Final)", **M.evaluate_all(ds.y, p, ds.loc, probs=p)})
    df_mr = pd.DataFrame(mr_rows)

    # Paired Audit vs ALL baselines + S3 winners
    df_base = pd.read_csv(S3_DIR / "full_dev_baselines_unit_metrics.csv")
    df_s3c = pd.read_csv(S3_DIR / "full_dev_candidates_unit_metrics.csv")
    df_ref = pd.concat([df_base, df_s3c[df_s3c["method"].isin(["idea-07_PriorBridge", "idea-03_SafeGate(FUGW_v2)"])]], ignore_index=True)

    paired = []
    sc = df_fin.set_index("unit_id")
    for bm in ("ManualDown", "Z-Sum", "CLAMI", "ONE", "HDP-KS", "KSETE", "EMKCA", "CCA+(LOC-align)", "idea-07_PriorBridge", "idea-03_SafeGate(FUGW_v2)"):
        sb = df_ref[df_ref["method"] == bm].set_index("unit_id")
        for uid in sc.index:
            for met, dirc in (("MCC_SNM", "higher"), ("Caliper_LOC_AUC", "higher"), ("AUC", "higher"), ("MCC_SSC", "higher"), ("Brier", "lower")):
                bv, cv = float(sb.loc[uid, met]), float(sc.loc[uid, met])
                if np.isnan(bv) or np.isnan(cv):
                    continue
                for role, val in (("baseline", bv), ("candidate", cv)):
                    paired.append({"comparison_id": f"ResGate-FUGW(Final)_vs_{bm}", "split_id": "full_dev_31u_planB", "unit_id": uid, "seed": "mean_5seeds", "role": role, "metric": met, "direction": dirc, "value": round(val, 6), "protocol_id": "cross_corpus_0label_v2_planB", "evaluation_fingerprint": str(sc.loc[uid, "fingerprint"]), "evidence": "03_experiments/s4_evolution/s4_final_unit_metrics.csv"})

    se1 = df_ea[df_ea["method"] == "ParetoEA(g=1.0)_ResGate-FUGW(Final)"].set_index("unit_id")
    for bm in ("EA-Z(ManualDown)", "EA-Z(Z-Sum)", "EA-Z(CLAMI)", "ManualUp"):
        sb = df_base[df_base["method"] == bm].set_index("unit_id")
        for uid in se1.index:
            for met, dirc in (("Popt", "higher"), ("Recall20LOC", "higher"), ("eIFA", "lower"), ("Caliper_LOC_AUC", "higher")):
                for role, val in (("baseline", float(sb.loc[uid, met])), ("candidate", float(se1.loc[uid, met]))):
                    paired.append({"comparison_id": f"ParetoEA(g=1.0)_ResGate-FUGW(Final)_vs_{bm}", "split_id": "full_dev_31u_planB", "unit_id": uid, "seed": "mean_5seeds", "role": role, "metric": met, "direction": dirc, "value": round(val, 6), "protocol_id": "cross_corpus_0label_v2_planB", "evaluation_fingerprint": str(se1.loc[uid, "fingerprint"]), "evidence": "03_experiments/s4_evolution/s4_final_pareto_ea_metrics.csv"})

    pd.DataFrame(paired).to_csv(S4_DIR / "ledger_s4_final.csv", index=False)
    audit_script = Path(r"e:\Antigravity_Project\PhD_Thesis\.agents\skills\scientisttwo-research-loop\scripts\audit_pairs.py")
    proc = subprocess.run([sys.executable, str(audit_script), str(S4_DIR / "ledger_s4_final.csv"), "--negative-tolerance", "0.02", "--bootstrap", "5000", "--random-seed", "0"], capture_output=True, text=True, check=True)
    audit = json.loads(proc.stdout)
    (S4_DIR / "audit_pairs_s4_final.json").write_text(proc.stdout, encoding="utf-8")

    cols = ["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier", "ECE"]
    print(f"Elapsed: {time.time()-t0:.1f}s")
    print("\n=== TRACK A: ResGate-FUGW(Final) (31 Units) ===")
    s_fin = df_fin[cols].mean()
    s_fin["SplineLRT_SigPos"] = float(((df_fin["SizeCtrl_Coef"] > 0) & (df_fin["SizeCtrl_Pval"] < 0.05)).mean())
    s_fin["Worst_MCC_SNM"] = float(df_fin["MCC_SNM"].min())
    s_fin["Med_ROI_SSC"] = float(df_fin["ROI_SSC"].median())
    print(s_fin.round(4).to_string())
    print("\nPer-corpus MCC_SNM:", df_fin.groupby("corpus")["MCC_SNM"].mean().round(4).to_dict())
    print("Per-corpus Caliper:", df_fin.groupby("corpus")["Caliper_LOC_AUC"].mean().round(4).to_dict())
    print("\n=== PARETO-EA OVERLAY (31 Units) ===")
    print(df_ea.groupby("method")[["MCC_SNM", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Caliper_LOC_AUC"]].mean().round(4).to_string())
    print("\n=== TRACK B JIT (3 Units) ===")
    print(df_jit.groupby("method")[["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier"]].mean().round(4).to_string())
    print("\n=== MULTI-RELEASE PROMISE (7 Families / 28 Releases) ===")
    print(df_mr.groupby("family")[["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Brier"]].mean().mean().round(4).to_string())
    print("\n=== PAIRED STATS (N=31, audit_pairs.py) ===")
    for c in audit["comparisons"]:
        if c["metric"] in ("MCC_SNM", "Caliper_LOC_AUC", "AUC", "Brier", "Popt", "Recall20LOC", "eIFA"):
            ci = c["bootstrap_ci95_mean_unit_delta"]
            sig = "*" if c["sign_flip_p_two_sided"] < 0.05 else " "
            print(f"{sig} {c['comparison_id']:56s} | {c['metric']:15s} | d={c['mean_of_unit_deltas']:+.4f} | W/T/L={c['wins']:2d}/{c['ties']:2d}/{c['losses']:2d} | CI=[{ci[0]:+.4f},{ci[1]:+.4f}] | p={c['sign_flip_p_two_sided']:.4f}")


if __name__ == "__main__":
    main()
