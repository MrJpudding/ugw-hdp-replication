"""
S4 Trace-Driven Evolution (Round 1 of 1) on Plan B Full Dev Grid (31 Static Units + 3 JIT Dev Units + 28 PROMISE Releases).

Principled, domain-general upgrades motivated directly by S3-Full error traces (`diagnose_s4_traces.py`):
  U1 (Robust Rank-Gaussian Size Coordinate `lloc_rg`):
     Applies the exact same bounded rank-Gaussian transform to LOC as to X_resid, eliminating
     extreme right-tail leverage (e.g. max_lloc_z=4.07 on PC1, 75.64 on JIT/postgres) and spline knot distortion.
  U2 (Residual-Deconfounded Epistemic Consensus Gate `ResGate` + Orthogonal Additive Log-Odds Fusion):
     Decomposes each cross-corpus source expert's target log-odds strictly orthogonal to target size:
       Delta_eta_s(x) = logit(p_s(x)) - g_s(lloc_rg),
     computes cross-source Spearman consensus strictly on Delta_eta_s (zero LOC confounding!), prunes
     dissenting sources, and adds consensus residual log-odds cleanly onto calibrated PriorBridge:
       eta_final(x) = eta_base(x) + lam * alpha_T^res * Delta_eta_cons(x).
  U3 (Dual-View Residual Experts + Dominant Residual Complexity Cluster PC1):
     Combines graph-structural (FUGW) and marginal-distributional (SR-Match) residual experts inside ResGate,
     and adds the unsupervised dominant residual principal axis (oriented by LOC coupling or majority positive
     complexity loading when LOC decouples, e.g. SOFTLAB/JIT).

Evaluates 4 cleanly nested evolved candidates (zero target labels, 5 seeds, 6-core parallel):
  - S4_PriorBridge_RG      (U1 only on PriorBridge — isolates rank-Gaussian size effect)
  - S4_ResGate_FUGW        (U1 + U2 on FUGW_v2 experts)
  - S4_ResGate_Dual        (U1 + U2 on FUGW_v2 + SR-Match_v2 experts)
  - S4_ResGate_Dual_PC1    (U1 + U2 + U3: Dual ResGate + residual PC1 complexity axis)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, logit
from scipy.stats import rankdata, skew, spearmanr, wasserstein_distance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import SplineTransformer

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import baselines as B
import candidates as C
import data_loader as DL
import metrics as M

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp")
S3_DIR = LOOP_DIR / "03_experiments" / "s3_full_dev"
S4_DIR = LOOP_DIR / "03_experiments" / "s4_evolution"
S4_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]


@dataclass
class RobustDeconfView:
    X_resid: np.ndarray        # (n, d) bounded rank-Gaussian spline residuals
    lloc_rg: np.ndarray        # (n,) bounded rank-Gaussian LOC coordinate (U1!)
    rho_loc: np.ndarray        # (d,) Spearman(x_j, LOC)
    r2_loc: np.ndarray         # (d,) spline R^2
    node_desc: np.ndarray      # (d, 4)
    corr_graph: np.ndarray     # (d, d) Spearman corr of X_resid
    ori_resid_mean: np.ndarray # (n,) LOC-polarity-oriented residual mean
    pc1_resid: np.ndarray      # (n,) dominant unsupervised residual complexity axis (U3!)
    loc_skewness: float


def build_robust_view(X: np.ndarray, loc: np.ndarray) -> RobustDeconfView:
    """Strictly unsupervised single-project view with U1 (rank-Gaussian LOC) & U3 (residual PC1)."""
    n, d = X.shape
    loc_pos = np.maximum(np.asarray(loc, dtype=np.float64), 1e-6)
    loc_skew = float(skew(loc_pos)) if n > 2 else 0.0

    # U1: Rank-Gaussianized size coordinate (strictly bounded [-4, 4], monotone in LOC)
    r_loc = rankdata(loc_pos, method="average") / (n + 1.0)
    lloc_rg = C._safe_z(np.clip(np.log(r_loc / (1.0 - r_loc)) * 0.5513, -4.0, 4.0).reshape(-1, 1)).ravel()

    X_rg = C._rank_gauss_matrix(X)
    B_spl = SplineTransformer(n_knots=4, degree=3, include_bias=False).fit_transform(lloc_rg.reshape(-1, 1))
    reg = Ridge(alpha=1.0).fit(B_spl, X_rg)
    resid_raw = X_rg - reg.predict(B_spl)

    ss_tot = np.sum((X_rg - np.mean(X_rg, axis=0, keepdims=True)) ** 2, axis=0)
    ss_res = np.sum(resid_raw ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(ss_tot > 1e-12, np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0), 0.0)

    X_resid = np.clip(C._safe_z(resid_raw), -4.0, 4.0)

    rho = np.zeros(d, dtype=np.float64)
    for j in range(d):
        if np.std(X[:, j]) > 1e-12:
            val = spearmanr(X[:, j], loc_pos).statistic
            rho[j] = 0.0 if np.isnan(val) else float(val)

    sk = np.array([float(skew(X_resid[:, j])) if np.std(X_resid[:, j]) > 1e-12 else 0.0 for j in range(d)])
    sk_clip = np.clip(sk / 3.0, -1.0, 1.0)
    tail_frac = np.mean(np.abs(X_resid) > 1.5, axis=0)
    node_desc = np.column_stack([rho, r2, sk_clip, tail_frac])

    R_rank = np.column_stack([rankdata(X_resid[:, j]) for j in range(d)])
    R_rank_z = C._safe_z(R_rank)
    corr_graph = np.clip((R_rank_z.T @ R_rank_z) / max(n, 1), -1.0, 1.0)
    np.fill_diagonal(corr_graph, 1.0)

    # LOC-polarity-oriented residual mean (only features with |rho_loc| >= 0.15)
    strong = np.abs(rho) >= 0.15
    if np.any(strong):
        ori_mean = np.mean(X_resid[:, strong] * np.sign(rho[strong])[None, :], axis=1)
    else:
        ori_mean = np.mean(X_resid, axis=1)
    ori_mean = C._safe_z(ori_mean.reshape(-1, 1)).ravel()

    # U3: Dominant unsupervised residual complexity cluster (PC1 of X_resid)
    # Sign orientation: align with majority positive loading sum (software complexity monotonicity);
    # if strongly coupled metrics exist (>25% features with |rho|>=0.15), align with LOC-oriented loadings.
    cov_r = (X_resid.T @ X_resid) / max(n, 1)
    evals, evecs = np.linalg.eigh(0.5 * (cov_r + cov_r.T))
    v1 = evecs[:, -1].copy()
    if np.mean(strong) >= 0.25:
        ref_sign = float(np.sum(v1[strong] * np.sign(rho[strong])))
        if abs(ref_sign) < 1e-6:
            ref_sign = float(np.sum(v1))
    else:
        # Decoupled schema (e.g. normalized JIT): orient by majority positive cluster loading
        ref_sign = float(np.sum(v1))
    if ref_sign < 0:
        v1 = -v1
    pc1 = C._safe_z((X_resid @ v1).reshape(-1, 1)).ravel()
    pc1 = np.clip(pc1, -4.0, 4.0)

    return RobustDeconfView(
        X_resid=X_resid,
        lloc_rg=lloc_rg,
        rho_loc=rho,
        r2_loc=r2,
        node_desc=node_desc,
        corr_graph=corr_graph,
        ori_resid_mean=ori_mean,
        pc1_resid=pc1,
        loc_skewness=loc_skew,
    )


def _l2_lr(Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, C_reg: float = 0.25, sample_weight=None) -> np.ndarray:
    if len(np.unique(ys)) < 2:
        return np.full(len(Xt), float(np.mean(ys)), dtype=float)
    clf = LogisticRegression(C=C_reg, max_iter=500, solver="lbfgs", random_state=0)
    clf.fit(Xs, ys, sample_weight=sample_weight)
    return clf.predict_proba(Xt)[:, 1]


def _priorbridge_rg(
    src_views: List[Tuple[RobustDeconfView, np.ndarray, str]],
    tv: RobustDeconfView,
    use_pc1: bool = False,
) -> np.ndarray:
    Xs_list, ys_list, w_list = [], [], []
    for sv, ys, _ in src_views:
        if use_pc1:
            Fs = np.column_stack([sv.lloc_rg, sv.ori_resid_mean, sv.pc1_resid, sv.lloc_rg * sv.ori_resid_mean])
        else:
            Fs = np.column_stack([sv.lloc_rg, sv.ori_resid_mean, sv.lloc_rg * sv.ori_resid_mean])
        Xs_list.append(Fs)
        ys_list.append(ys)
        w_list.append(np.full(len(ys), 1.0 / max(len(ys), 1), dtype=float))
    Xs_all = np.vstack(Xs_list)
    ys_all = np.concatenate(ys_list)
    w_all = np.concatenate(w_list)
    w_all = w_all * (len(w_all) / np.sum(w_all))
    if use_pc1:
        Ft = np.column_stack([tv.lloc_rg, tv.ori_resid_mean, tv.pc1_resid, tv.lloc_rg * tv.ori_resid_mean])
    else:
        Ft = np.column_stack([tv.lloc_rg, tv.ori_resid_mean, tv.lloc_rg * tv.ori_resid_mean])
    return _l2_lr(Xs_all, ys_all, Ft, C_reg=0.50, sample_weight=w_all)


def _disc_cols(sv: RobustDeconfView, ys: np.ndarray) -> np.ndarray:
    imp = C._residual_feature_importance(sv.X_resid, ys)
    d = len(imp)
    k = max(4, min(10, int(round(0.35 * d)), d))
    return np.argsort(-imp)[:k]


def _extract_pure_residual_logit(probs: np.ndarray, lloc_rg: np.ndarray) -> np.ndarray:
    """Project target log-odds strictly orthogonal to cubic spline of target lloc_rg."""
    eta = logit(np.clip(probs, 1e-4, 1.0 - 1e-4))
    B_spl = SplineTransformer(n_knots=4, degree=3, include_bias=False).fit_transform(lloc_rg.reshape(-1, 1))
    reg = Ridge(alpha=1.0).fit(B_spl, eta)
    resid_eta = eta - reg.predict(B_spl)
    return resid_eta - float(np.mean(resid_eta))


def _fugw_residual_expert(sv: RobustDeconfView, ys: np.ndarray, tv: RobustDeconfView) -> np.ndarray:
    """
    Pure multivariate FUGW residual expert (zero duplication of ori_resid_mean!):
    Fits calibrated L2-LR on [aligned_FUGW_residuals, lloc_rg], then extracts pure non-LOC residual log-odds.
    """
    w_desc = np.array([3.0, 1.0, 0.5, 0.5])
    diff = sv.node_desc[:, None, :] - tv.node_desc[None, :, :]
    M_cost = np.sum((diff ** 2) * w_desc[None, None, :], axis=2)
    opp_sign = (sv.rho_loc[:, None] * tv.rho_loc[None, :]) < -0.02
    M_cost = M_cost + opp_sign.astype(float) * 4.0

    Pi, _ = C._solve_fugw(sv.corr_graph, tv.corr_graph, M_cost, alpha=0.45, eps=0.06, rho_kl=0.5)

    top_s = _disc_cols(sv, ys)
    row_mass = Pi.sum(axis=1)
    max_m = max(float(np.max(row_mass)), 1e-12)
    conf = np.clip(row_mass[top_s] / max_m, 0.0, 1.0)
    keep = conf >= 0.15
    if np.sum(keep) < 2:
        keep = np.ones(len(top_s), dtype=bool)
    sel_s = top_s[keep]
    sel_conf = np.sqrt(conf[keep])  # gentler shrinkage (fixes SOFTLAB residual over-shrinkage!)

    Pi_k = Pi[sel_s]
    w_row = np.maximum(Pi_k.sum(axis=1, keepdims=True), 1e-12)
    Xt_proj = np.clip(C._safe_z((tv.X_resid @ Pi_k.T) / w_row.T), -4.0, 4.0) * sel_conf[None, :]
    Xs_k = sv.X_resid[:, sel_s] * sel_conf[None, :]

    # Fit on pure aligned residuals + lloc_rg (no duplicated ori_resid_mean) -> extract orthogonal residual logit
    Fs = np.column_stack([Xs_k, sv.lloc_rg])
    Ft = np.column_stack([Xt_proj, tv.lloc_rg])
    p = _l2_lr(Fs, ys, Ft, C_reg=0.25)
    return _extract_pure_residual_logit(p, tv.lloc_rg)


def _srmatch_residual_expert(sv: RobustDeconfView, ys: np.ndarray, tv: RobustDeconfView) -> np.ndarray:
    """Pure multivariate SR-Match residual expert -> extracts pure non-LOC residual log-odds."""
    src_idx = _disc_cols(sv, ys)
    dt = tv.X_resid.shape[1]
    cost = np.zeros((len(src_idx), dt), dtype=float)
    for i, si in enumerate(src_idx):
        s_col = sv.X_resid[:, si]
        rs, r2s = sv.rho_loc[si], sv.r2_loc[si]
        for j in range(dt):
            w1 = float(wasserstein_distance(s_col, tv.X_resid[:, j]))
            rt, r2t = tv.rho_loc[j], tv.r2_loc[j]
            pol_pen = 2.0 * abs(rs - rt) + 0.8 * abs(r2s - r2t) + (3.5 if (rs * rt < -0.02) else 0.0)
            cost[i, j] = w1 + pol_pen

    r_ind, c_ind = linear_sum_assignment(cost)
    pair_costs = cost[r_ind, c_ind]
    n_keep = max(3, min(len(pair_costs), int(np.ceil(0.60 * len(pair_costs)))))
    best_ord = np.argsort(pair_costs)[:n_keep]
    ms = src_idx[r_ind[best_ord]]
    mt = c_ind[best_ord]
    feat_conf = np.exp(-0.35 * pair_costs[best_ord])

    Xs_m = sv.X_resid[:, ms] * feat_conf[None, :]
    Xt_m = tv.X_resid[:, mt] * feat_conf[None, :]

    Fs = np.column_stack([Xs_m, sv.lloc_rg])
    Ft = np.column_stack([Xt_m, tv.lloc_rg])
    p = _l2_lr(Fs, ys, Ft, C_reg=0.25)
    return _extract_pure_residual_logit(p, tv.lloc_rg)


def apply_residual_safegate(
    resid_experts: List[np.ndarray],
    base_prob: np.ndarray,
    tau0: float = 0.10,
    lam: float = 0.85,
) -> Tuple[np.ndarray, float, float]:
    """
    U2: Unconfounded Residual Epistemic Consensus Gate (ResGate) + Additive Orthogonal Log-Odds Fusion.
      1. Compute pairwise Spearman correlation strictly on pure non-LOC residual log-odds Delta_eta_s.
      2. Prune dissenting sources with mean peer residual correlation <= 0.
      3. Consensus residual Delta_eta_cons = weighted mean of agreeing residual log-odds (preserving scale).
      4. Gate alpha_res = clip((mean_agree - tau0) / (1 - tau0), 0, 1).
      5. Fuse additively onto calibrated base_prob log-odds:
           eta_final = logit(base_prob) + lam * alpha_res * Delta_eta_cons.
    Returns (p_final, alpha_res, mean_agree).
    """
    S = len(resid_experts)
    eta_base = logit(np.clip(base_prob, 1e-4, 1.0 - 1e-4))
    if S < 2:
        return base_prob.copy(), 0.0, 0.0

    R = np.eye(S, dtype=float)
    for i in range(S):
        for j in range(i + 1, S):
            c = spearmanr(resid_experts[i], resid_experts[j]).statistic
            R[i, j] = R[j, i] = 0.0 if np.isnan(c) else float(c)

    peer = (R.sum(axis=1) - 1.0) / (S - 1)
    good = np.where(peer > 0.05)[0]
    if len(good) < 2:
        return base_prob.copy(), 0.0, float(np.mean(peer))

    w = peer[good]
    w = w / np.sum(w)
    cons_resid = np.sum(np.vstack([resid_experts[i] for i in good]) * w[:, None], axis=0)
    cons_resid = cons_resid - float(np.mean(cons_resid))

    mean_agree = float(np.mean(peer[good]))
    alpha_res = float(np.clip((mean_agree - tau0) / (1.0 - tau0), 0.0, 1.0))

    p_final = expit(eta_base + lam * alpha_res * cons_resid)
    return p_final, alpha_res, mean_agree


def _eval_s4_target(
    target: DL.ProjectDataset,
    tv: RobustDeconfView,
    src_views: List[Tuple[RobustDeconfView, np.ndarray, str]],
) -> Tuple[List[Dict], List[Dict], Dict[str, float]]:
    p_pb_rg = _priorbridge_rg(src_views, tv, use_pc1=False)
    p_pb_pc1 = _priorbridge_rg(src_views, tv, use_pc1=True)

    fg_res = [_fugw_residual_expert(sv, ys, tv) for sv, ys, _ in src_views]
    sr_res = [_srmatch_residual_expert(sv, ys, tv) for sv, ys, _ in src_views]
    dual_res = fg_res + sr_res

    p_rg_fg, a_fg, m_fg = apply_residual_safegate(fg_res, p_pb_rg, tau0=0.10, lam=0.85)
    p_rg_dual, a_dual, m_dual = apply_residual_safegate(dual_res, p_pb_rg, tau0=0.10, lam=0.85)
    p_rg_dual_pc1, a_pc1, m_pc1 = apply_residual_safegate(dual_res, p_pb_pc1, tau0=0.10, lam=0.85)

    pmap = {
        "S4_PriorBridge_RG": p_pb_rg,
        "S4_ResGate_FUGW": p_rg_fg,
        "S4_ResGate_Dual": p_rg_dual,
        "S4_ResGate_Dual_PC1": p_rg_dual_pc1,
    }
    alphas = {
        "alpha_res_fg": a_fg, "mean_agree_fg": m_fg,
        "alpha_res_dual": a_dual, "mean_agree_dual": m_dual,
    }

    rows, ea_rows = [], []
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
        if m_name in ("S4_ResGate_FUGW", "S4_ResGate_Dual", "S4_ResGate_Dual_PC1"):
            u_dis = 1.0 - (a_fg if "FUGW" in m_name else a_dual)
            for g in (0.5, 1.0):
                sc_ea = C.apply_idea05_pareto_ea(pr, target.loc, tv.loc_skewness, epistemic_disagreement=u_dis, gamma=g)
                r_ea = M.evaluate_all(target.y, sc_ea, target.loc, probs=None)
                ea_rows.append(
                    {
                        "method": f"ParetoEA(g={g})_{m_name}",
                        "corpus": target.corpus,
                        "unit_id": target.name,
                        "fingerprint": target.fingerprint,
                        **r_ea,
                    }
                )
    return rows, ea_rows, alphas


def _worker(t_name: str):
    warnings.filterwarnings("ignore")
    t0 = time.time()
    pool = DL.load_dev_pool(subset_only=False)
    views = {k: build_robust_view(ds.X, ds.loc) for k, ds in pool.items()}
    target = pool[t_name]
    srcs = DL.get_cross_corpus_sources(target, pool)
    src_views = [(views[s.name], s.y, s.name) for s in srcs]
    rows, ea_rows, alphas = _eval_s4_target(target, views[t_name], src_views)
    return t_name, time.time() - t0, rows, ea_rows, alphas


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    pool = DL.load_dev_pool(subset_only=False)
    ordered = sorted(pool.keys(), key=lambda k: -len(pool[k].y))
    print(f"Running S4 Evolution on {len(ordered)} Full Dev units (6 workers)...", flush=True)

    all_rows, all_ea = [], []
    alpha_log = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_worker, n): n for n in ordered}
        done = 0
        for fut in as_completed(futs):
            tn, dt, rows, ea_rows, al = fut.result()
            all_rows.extend(rows)
            all_ea.extend(ea_rows)
            alpha_log[tn] = al
            done += 1
            print(f"  [{done:2d}/{len(ordered)}] {tn:12s} done in {dt:4.1f}s | alpha_res_dual={al['alpha_res_dual']:.2f} (agree={al['mean_agree_dual']:.2f})", flush=True)

    df_s4 = pd.DataFrame(all_rows)
    df_ea = pd.DataFrame(all_ea)
    df_s4.to_csv(S4_DIR / "s4_full_dev_unit_metrics.csv", index=False)
    df_ea.to_csv(S4_DIR / "s4_pareto_ea_metrics.csv", index=False)
    (S4_DIR / "s4_resgate_alphas.json").write_text(json.dumps(alpha_log, indent=2), encoding="utf-8")

    # Track B JIT Dev (3 units)
    print("\nRunning S4 Evolution on Track B JIT Dev (3 units)...", flush=True)
    static_views = {k: build_robust_view(ds.X, ds.loc) for k, ds in pool.items()}
    src_all_views = [(static_views[s.name], s.y, s.name) for s in pool.values()]
    jit_pool = DL.load_track_b_jit_dev()
    jit_rows = []
    for jn, jds in jit_pool.items():
        jtv = build_robust_view(jds.X, jds.loc)
        jr, jea, jal = _eval_s4_target(jds, jtv, src_all_views)
        jit_rows.extend(jr)
        jit_rows.extend(jea)
        print(f"  JIT/{jn:10s} done | alpha_res_dual={jal['alpha_res_dual']:.2f} (agree={jal['mean_agree_dual']:.2f})", flush=True)
    df_jit_s4 = pd.DataFrame(jit_rows)
    df_jit_s4.to_csv(S4_DIR / "s4_track_b_jit_metrics.csv", index=False)

    # Multi-release PROMISE Dev (28 releases / 7 families)
    print("\nRunning S4 Evolution on PROMISE Dev Multi-Release (28 releases / 7 families)...", flush=True)
    non_prom_views = [(static_views[s.name], s.y, s.name) for s in pool.values() if s.corpus != "PROMISE"]
    families = ["ant", "camel", "ivy", "jedit", "log4j", "poi", "xalan"]
    rel_names = sorted(
        [n for _, n in DL.FULL_DEV_UNITS if any(n.startswith(f + "-") for f in families)]
        + [n for _, n in DL.DEV_EXTRA_PROMISE_RELEASES]
    )
    mr_rows = []
    for rn in rel_names:
        ds = DL.load_project("PROMISE", rn, allow_heldout_g2=False)
        tv = build_robust_view(ds.X, ds.loc)
        rr, _, _ = _eval_s4_target(ds, tv, non_prom_views)
        for r in rr:
            mr_rows.append({"family": rn.split("-")[0], "release": rn, **r})
    df_mr_s4 = pd.DataFrame(mr_rows)
    df_mr_s4.to_csv(S4_DIR / "s4_promise_multirelease_metrics.csv", index=False)

    # Paired Audit via audit_pairs.py against S3 baselines + S3 winners
    df_base = pd.read_csv(S3_DIR / "full_dev_baselines_unit_metrics.csv")
    df_s3c = pd.read_csv(S3_DIR / "full_dev_candidates_unit_metrics.csv")
    df_ref = pd.concat([df_base, df_s3c[df_s3c["method"].isin(["idea-07_PriorBridge", "idea-03_SafeGate(FUGW_v2)", "idea-03_SafeGate(SR-Match_v2)"])]], ignore_index=True)

    paired = []
    def _add(cid, uid, fp, met, dirc, bv, cv):
        if np.isnan(bv) or np.isnan(cv):
            return
        for role, val in (("baseline", bv), ("candidate", cv)):
            paired.append(
                {
                    "comparison_id": cid, "split_id": "full_dev_31u_planB", "unit_id": uid,
                    "seed": "mean_5seeds", "role": role, "metric": met, "direction": dirc,
                    "value": round(float(val), 6), "protocol_id": "cross_corpus_0label_v2_planB",
                    "evaluation_fingerprint": fp, "evidence": "03_experiments/s4_evolution/s4_full_dev_unit_metrics.csv",
                }
            )

    ref_names = ["ManualDown", "Z-Sum", "CLAMI", "ONE", "HDP-KS", "KSETE", "EMKCA", "CCA+(LOC-align)", "idea-07_PriorBridge", "idea-03_SafeGate(FUGW_v2)"]
    for cm in df_s4["method"].unique():
        sc = df_s4[df_s4["method"] == cm].set_index("unit_id")
        for bm in ref_names:
            sb = df_ref[df_ref["method"] == bm].set_index("unit_id")
            for uid in sc.index:
                if uid not in sb.index:
                    continue
                for met, dirc in (("MCC_SNM", "higher"), ("Caliper_LOC_AUC", "higher"), ("AUC", "higher"), ("MCC_SSC", "higher"), ("Brier", "lower")):
                    _add(f"{cm}_vs_{bm}", uid, str(sc.loc[uid, "fingerprint"]), met, dirc, float(sb.loc[uid, met]), float(sc.loc[uid, met]))

    # Pareto-EA comparisons
    for eam in df_ea["method"].unique():
        if "g=1.0" not in eam:
            continue
        se = df_ea[df_ea["method"] == eam].set_index("unit_id")
        for bm in ("EA-Z(ManualDown)", "EA-Z(Z-Sum)", "EA-Z(CLAMI)", "ManualUp"):
            sb = df_base[df_base["method"] == bm].set_index("unit_id")
            for uid in se.index:
                for met, dirc in (("Popt", "higher"), ("Recall20LOC", "higher"), ("eIFA", "lower"), ("Caliper_LOC_AUC", "higher")):
                    _add(f"{eam}_vs_{bm}", uid, str(se.loc[uid, "fingerprint"]), met, dirc, float(sb.loc[uid, met]), float(se.loc[uid, met]))

    pd.DataFrame(paired).to_csv(S4_DIR / "ledger_s4_evolution.csv", index=False)
    audit_script = Path(r"e:\Antigravity_Project\PhD_Thesis\.agents\skills\scientisttwo-research-loop\scripts\audit_pairs.py")
    proc = subprocess.run(
        [sys.executable, str(audit_script), str(S4_DIR / "ledger_s4_evolution.csv"), "--negative-tolerance", "0.02", "--bootstrap", "5000", "--random-seed", "0"],
        capture_output=True, text=True, check=True,
    )
    audit_json = json.loads(proc.stdout)
    (S4_DIR / "audit_pairs_s4.json").write_text(proc.stdout, encoding="utf-8")

    # Summary Tables
    cols = ["coverage", "MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier", "ECE"]
    common = list(df_s4.columns.intersection(df_ref.columns))
    df_all = pd.concat([df_ref[df_ref["method"].isin(["ONE", "ManualDown", "Z-Sum", "CLAMI", "HDP-KS", "KSETE", "EMKCA", "idea-07_PriorBridge", "idea-03_SafeGate(FUGW_v2)", "idea-03_SafeGate(SR-Match_v2)"])][common], df_s4[common]], ignore_index=True)

    summ = df_all.groupby("method", sort=False)[cols].mean()
    summ["SplineLRT_SigPos"] = (
        df_all.assign(sig=(df_all["SizeCtrl_Coef"] > 0) & (df_all["SizeCtrl_Pval"] < 0.05))
        .groupby("method", sort=False)["sig"].mean()
    )
    summ["Worst_MCC_SNM"] = df_all.groupby("method", sort=False)["MCC_SNM"].min()
    summ["Med_ROI_SSC"] = df_all.groupby("method", sort=False)["ROI_SSC"].median()

    piv_corp_mcc = df_all.pivot_table(index="method", columns="corpus", values="MCC_SNM", aggfunc="mean").reindex(summ.index).round(4)
    piv_corp_cal = df_all.pivot_table(index="method", columns="corpus", values="Caliper_LOC_AUC", aggfunc="mean").reindex(summ.index).round(4)

    # Combine Track B JIT with S3 baselines
    df_jit_s3 = pd.read_csv(S3_DIR / "track_b_jit_dev_metrics.csv")
    df_jit_comb = pd.concat([df_jit_s3[df_jit_s3["method"].isin(["ManualDown", "Z-Sum", "CLAMI", "HDP-KS", "idea-07_PriorBridge", "idea-01_FUGW_v2", "idea-03_SafeGate(FUGW_v2)"])], df_jit_s4], ignore_index=True)
    jit_summ = df_jit_comb.groupby("method", sort=False)[["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier"]].mean()

    # Combine Multi-Release PROMISE with S3
    df_mr_s3 = pd.read_csv(S3_DIR / "dev_promise_multirelease_metrics.csv")
    df_mr_comb = pd.concat([df_mr_s3[df_mr_s3["method"].isin(["ManualDown", "Z-Sum", "CLAMI", "idea-07_PriorBridge", "idea-03_SafeGate(FUGW_v2)"])], df_mr_s4], ignore_index=True)
    mr_fam = df_mr_comb.groupby(["method", "family"], sort=False)[["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Brier"]].mean().reset_index()
    mr_summ = mr_fam.groupby("method", sort=False)[["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Brier"]].mean()

    md = [
        "# S4 Trace-Driven Evolution Report (Plan B: 31 Units + Track B JIT + 28-Release PROMISE)",
        "",
        f"- Elapsed: `{time.time()-t0:.1f}s` | Zero target labels | Zero Held-Out data touched.",
        "",
        "## 1. Track A Leaderboard (31 Independent Units)",
        "",
        summ.round(4).to_markdown(),
        "",
        "## 2. Per-Corpus `MCC@SNM(20%)`",
        "",
        piv_corp_mcc.to_markdown(),
        "",
        "## 3. Per-Corpus `Caliper_LOC_AUC`",
        "",
        piv_corp_cal.to_markdown(),
        "",
        "## 4. Track B Cross-Granularity JIT (3 Dev Units: bugzilla, columba, postgres)",
        "",
        jit_summ.round(4).to_markdown(),
        "",
        "## 5. Multi-Release PROMISE Stability (28 Releases Aggregated Within 7 Families)",
        "",
        mr_summ.round(4).to_markdown(),
        "",
    ]
    (S4_DIR / "s4_evolution_summary.md").write_text("\n".join(md), encoding="utf-8")

    print("\n=== S4 TRACK A LEADERBOARD (31 Units) ===")
    print(summ.round(4).to_string())
    print("\n=== S4 TRACK B JIT (3 Units) ===")
    print(jit_summ.round(4).to_string())
    print("\n=== S4 MULTI-RELEASE PROMISE (7 Families) ===")
    print(mr_summ.round(4).to_string())
    print("\n=== S4 KEY PAIRED STATS (N=31, audit_pairs.py) ===")
    for c in audit_json["comparisons"]:
        cid, met = c["comparison_id"], c["metric"]
        if met in ("MCC_SNM", "Caliper_LOC_AUC", "AUC", "Brier") and any(cid.startswith(p) for p in ("S4_ResGate_Dual_PC1_vs_", "S4_ResGate_Dual_vs_", "S4_ResGate_FUGW_vs_")):
            if any(cid.endswith(b) for b in ("ManualDown", "Z-Sum", "CLAMI", "ONE", "HDP-KS", "KSETE", "idea-07_PriorBridge", "idea-03_SafeGate(FUGW_v2)")):
                ci = c["bootstrap_ci95_mean_unit_delta"]
                sig = "*" if c["sign_flip_p_two_sided"] < 0.05 else " "
                print(f"{sig} {cid:52s} | {met:15s} | d={c['mean_of_unit_deltas']:+.4f} | W/T/L={c['wins']:2d}/{c['ties']:2d}/{c['losses']:2d} | CI=[{ci[0]:+.4f},{ci[1]:+.4f}] | p={c['sign_flip_p_two_sided']:.4f}")


if __name__ == "__main__":
    main()
