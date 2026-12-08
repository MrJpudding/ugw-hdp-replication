"""
Loop 02 Candidate Methods (`loop-02-adaptive-gw-hybrid-hdp`, approved under G1):
  - L2-I1 (`CA-UGW`): Coupling-Adaptive Exact Quadratic-KL UGW (`ugw_solver.py`),
      zero SafeGate wrapper, testing NoJointLOC vs CouplingLOC (`sqrt(c_T) * lloc_rg`).
  - L2-I2 (`UGW-PolFuse`): OT-Polarity-Guided Native Target Unsupervised Risk Fusion
      (`Signed-Z` and `Signed-CLAMI` calibrated to OT log-odds prior + convex fusion).
  - L2-I3 (`Dual-UGW`): Target-Native Dual-Space OT Classifier Weight Pushforward.
  - L2-I4 (`EB-Density`): Empirical-Bayes Effort-Floored Calibrated Risk Density Head
      `p / (effort + Q_q(effort))^gamma` (zero target labels, stub-safe).

Zero target labels are EVER passed to any function below.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata, skew, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import ugw_solver as UGW


def _safe_z(X: np.ndarray) -> np.ndarray:
    mu = np.mean(X, axis=0, keepdims=True)
    sd = np.std(X, axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd


def _rank_gauss_col(col: np.ndarray) -> np.ndarray:
    n = len(col)
    if np.std(col) < 1e-12 or n < 3:
        return np.zeros(n, dtype=np.float64)
    r = rankdata(col, method="average") / (n + 1.0)
    z = np.clip(np.log(r / (1.0 - r)) * 0.5513, -4.0, 4.0)
    sd = float(np.std(z))
    return (z - float(np.mean(z))) / (sd if sd > 1e-12 else 1.0)


def _rank_gauss_matrix(X: np.ndarray) -> np.ndarray:
    return np.column_stack([_rank_gauss_col(X[:, j]) for j in range(X.shape[1])])


class ViewV2:
    """Zero-label rank-Gaussian feature-graph & unlabeled coupling-strength view."""

    def __init__(self, X: np.ndarray, loc: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        self.loc = np.maximum(np.asarray(loc, dtype=np.float64), 1e-6)
        self.lloc_rg = _rank_gauss_col(self.loc)
        self.X_rg = _rank_gauss_matrix(X)

        # Exact Spearman correlation graph on rank-Gaussian features
        R = _safe_z(np.column_stack([rankdata(self.X_rg[:, j], method="average") for j in range(d)]))
        G = np.clip((R.T @ R) / max(n, 1), -1.0, 1.0)
        np.fill_diagonal(G, 1.0)
        self.corr_graph = G

        # Unlabeled feature-effort coupling statistics
        rho = np.zeros(d, dtype=np.float64)
        for j in range(d):
            if np.std(X[:, j]) > 1e-12:
                val = spearmanr(X[:, j], self.loc).statistic
                rho[j] = 0.0 if not np.isfinite(val) else float(val)
        self.rho_loc = rho
        r2 = rho ** 2
        self.med_r2 = float(np.median(r2))
        self.frac_weak = float(np.mean(np.abs(rho) < 0.25))
        self.c_T = float(self.med_r2 * (1.0 - self.frac_weak))
        self.alpha_T = float(np.clip(1.0 - 0.70 * np.sqrt(max(self.c_T, 0.0)), 0.50, 0.98))

        sk = np.array([float(skew(self.X_rg[:, j])) if np.std(self.X_rg[:, j]) > 1e-12 else 0.0 for j in range(d)])
        sk_clip = np.clip(sk / 3.0, -1.0, 1.0)
        tail_frac = np.mean(np.abs(self.X_rg) > 1.5, axis=0)
        self.node_desc = np.column_stack([rho, r2, sk_clip, tail_frac])


class SourceCache:
    """Precomputed source-side statistics (target-independent, zero target labels)."""

    def __init__(self, sv: ViewV2, ys: np.ndarray, name: str):
        self.sv = sv
        self.ys = np.asarray(ys, dtype=int)
        self.name = name
        ds = sv.X_rg.shape[1]

        # Signed Spearman association g_s in [-1, 1]
        g = np.zeros(ds, dtype=np.float64)
        for j in range(ds):
            if np.std(sv.X_rg[:, j]) > 1e-12 and len(np.unique(self.ys)) == 2:
                v = spearmanr(sv.X_rg[:, j], self.ys).statistic
                g[j] = 0.0 if not np.isfinite(v) else float(v)
        self.g_signed = g
        self.imp = np.abs(g)

        # Dual-space source L2-LR weight vector (fit ONCE per source!)
        if len(np.unique(self.ys)) == 2:
            clf = LogisticRegression(C=0.20, max_iter=400, solver="lbfgs")
            clf.fit(sv.X_rg, self.ys)
            self.w_dual = clf.coef_.ravel().astype(np.float64)
            self.b_dual = float(clf.intercept_[0])
        else:
            self.w_dual = np.zeros(ds, dtype=np.float64)
            self.b_dual = float(logit(np.clip(np.mean(self.ys), 1e-4, 1.0 - 1e-4)))


def _fit_l2_lr(Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, C_reg: float = 0.20) -> np.ndarray:
    if len(np.unique(ys)) < 2:
        return np.full(len(Xt), float(np.mean(ys)), dtype=np.float64)
    clf = LogisticRegression(C=C_reg, max_iter=400, solver="lbfgs")
    clf.fit(Xs, ys)
    return clf.predict_proba(Xt)[:, 1]


def _compute_node_cost(sv: ViewV2, tv: ViewV2) -> np.ndarray:
    w_desc = np.array([3.0, 1.0, 0.5, 0.5], dtype=np.float64)
    diff = sv.node_desc[:, None, :] - tv.node_desc[None, :, :]
    M = np.sum((diff ** 2) * w_desc[None, None, :], axis=2)
    opp_sign = (sv.rho_loc[:, None] * tv.rho_loc[None, :]) < -0.02
    return M + opp_sign.astype(np.float64) * 4.0


def _signed_clami_logit(X_rg: np.ndarray, g_hat: np.ndarray) -> np.ndarray:
    """
    Deterministic OT-polarity-guided Signed-CLAMI in target native rank-Gaussian space:
      1. Orient target features by sign(g_hat) so higher = higher defect risk.
      2. Keep top-50% features by |g_hat| (at least min(4, d)).
      3. Run violation-cleaned CLAMI pseudo-labeling & fit regularized L2-LR.
      4. Return raw decision_function log-odds (to be calibrated to OT prior).
    """
    n, d = X_rg.shape
    abs_g = np.abs(g_hat)
    if float(np.max(abs_g)) < 1e-10:
        return np.mean(X_rg, axis=1)
    sgn = np.where(g_hat >= 0.0, 1.0, -1.0)
    X_pos = X_rg * sgn[None, :]

    k_top = max(min(4, d), int(round(0.50 * d)))
    top_cols = np.argsort(-abs_g)[:k_top]
    X_sub = X_pos[:, top_cols]

    med = np.median(X_sub, axis=0)
    above = (X_sub > med).astype(int)
    K = np.sum(above, axis=1)
    k_med = np.median(K)
    pseudo_y = (K > k_med).astype(int)
    if len(np.unique(pseudo_y)) < 2:
        pseudo_y = (K >= k_med).astype(int)
    if len(np.unique(pseudo_y)) < 2:
        return (X_rg @ g_hat).astype(np.float64)

    viol = ((above == 1) & (pseudo_y[:, None] == 0)) | ((above == 0) & (pseudo_y[:, None] == 1))
    mv = np.mean(viol, axis=0)
    min_mv = float(np.min(mv))
    thresh = float(np.quantile(mv, 0.35))
    sel = np.where(mv <= max(thresh, min_mv + 1e-12))[0]
    if len(sel) < 2:
        sel = np.argsort(mv)[: min(2, X_sub.shape[1])]

    inst_viol = np.sum(viol[:, sel], axis=1)
    keep = inst_viol == 0
    if len(np.unique(pseudo_y[keep])) < 2 or int(np.sum(keep)) < 10:
        keep = inst_viol <= np.quantile(inst_viol, 0.50)
    if len(np.unique(pseudo_y[keep])) < 2 or int(np.sum(keep)) < 6:
        keep = np.ones(n, dtype=bool)

    sc = StandardScaler()
    Xs = sc.fit_transform(X_sub[:, sel])
    clf = LogisticRegression(C=0.50, max_iter=400, solver="lbfgs")
    clf.fit(Xs[keep], pseudo_y[keep])
    return clf.decision_function(Xs).astype(np.float64)


def _calibrate_and_fuse(p_ot: np.ndarray, z_udp: np.ndarray, lam: float) -> np.ndarray:
    """Calibrate target-native risk z_udp to OT log-odds location/scale and fuse."""
    lo_ot = logit(np.clip(p_ot, 1e-4, 1.0 - 1e-4))
    mu = float(np.mean(lo_ot))
    sd = float(np.std(lo_ot))
    z_sd = float(np.std(z_udp))
    if z_sd < 1e-12 or sd < 1e-12:
        return p_ot.copy()
    lo_udp = mu + sd * ((z_udp - float(np.mean(z_udp))) / z_sd)
    return expit((1.0 - lam) * lo_ot + lam * lo_udp)


def apply_eb_density(probs: np.ndarray, loc: np.ndarray, quantile_q: float = 0.25, gamma: float = 1.0) -> np.ndarray:
    """
    L2-I4 (`EB-Density`): Empirical-Bayes effort-floored expected defect density
      r_EB(x) = p(x) / (effort(x) + l_0)^gamma,  l_0 = Q_q(effort_T).
    Zero target labels; prevents 1-5 line stub files from hijacking Rank #1 (`eIFA`).
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0)
    eff = np.maximum(np.asarray(loc, dtype=np.float64), 1e-6)
    l0 = float(np.quantile(eff, quantile_q))
    return p / ((eff + l0) ** gamma)


def predict_loop02_candidates(
    src_caches: List[SourceCache],
    tv: ViewV2,
    *,
    eps: float = 0.05,
    rho_kl: float = 0.50,
    kappa: float = 0.70,
) -> Dict[str, Tuple[np.ndarray, np.ndarray | None]]:
    """
    Solve Exact Quadratic-KL UGW ONCE per source-target pair and produce all
    approved Loop 02 G1 candidates (L2-I1, L2-I2, L2-I3, L2-I4) in a single pass.
    """
    alpha_T = float(np.clip(1.0 - kappa * np.sqrt(max(tv.c_T, 0.0)), 0.50, 0.98))
    w_loc_scale = float(np.sqrt(max(tv.c_T, 0.0)))
    dt = tv.X_rg.shape[1]

    probs_ca_nojloc = []
    probs_ca_cploc = []
    probs_dual = []
    g_pushes = []

    for sc in src_caches:
        sv = sc.sv
        ys = sc.ys
        ds = sv.X_rg.shape[1]
        M = _compute_node_cost(sv, tv)
        Pi, _ = UGW.solve_exact_fugw(sv.corr_graph, tv.corr_graph, M, alpha=alpha_T, eps=eps, rho_kl=rho_kl)

        # --- Primal CA-UGW (top-k source-discriminative features + confidence shrinkage) ---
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
        Xt_proj = np.clip(_safe_z((tv.X_rg @ Pi_k.T) / w_row.T), -4.0, 4.0) * sel_conf[None, :]
        Xs_k = sv.X_rg[:, sel_s] * sel_conf[None, :]

        probs_ca_nojloc.append(_fit_l2_lr(Xs_k, ys, Xt_proj, C_reg=0.20))

        # Coupling-scaled JointLOC (smoothly scales from strong on static code to weak on decoupled JIT)
        Fs_cp = np.column_stack([Xs_k, w_loc_scale * sv.lloc_rg])
        Ft_cp = np.column_stack([Xt_proj, w_loc_scale * tv.lloc_rg])
        probs_ca_cploc.append(_fit_l2_lr(Fs_cp, ys, Ft_cp, C_reg=0.20))

        # --- L2-I3 Dual-UGW (direct weight pushforward, zero target barycentric blurring) ---
        w_push = Pi.T @ sc.w_dual
        norm_s = float(np.linalg.norm(sc.w_dual))
        norm_t = float(np.linalg.norm(w_push))
        if norm_t > 1e-12 and norm_s > 1e-12:
            w_push_scaled = w_push * (norm_s / norm_t)
            lo_dual = np.clip(sc.b_dual + tv.X_rg @ w_push_scaled, -10.0, 10.0)
            probs_dual.append(expit(lo_dual))
        else:
            probs_dual.append(np.full(len(tv.loc), float(np.mean(ys)), dtype=np.float64))

        # --- L2-I2 Signed Association Pushforward into Native Target Space ---
        col_mass = np.maximum(Pi.sum(axis=0), 1e-8)
        g_push = (Pi.T @ sc.g_signed) / col_mass
        g_pushes.append(g_push)

    p_ca_nojloc = np.mean(probs_ca_nojloc, axis=0)
    p_ca_cploc = np.mean(probs_ca_cploc, axis=0)
    p_dual = np.mean(probs_dual, axis=0)

    # Aggregated OT-transferred signed target importance vector g_hat_T in R^{d_t}
    g_hat_T = np.mean(g_pushes, axis=0)

    # Native target Signed-Z & Signed-CLAMI risks
    z_signed_z = (tv.X_rg @ g_hat_T).astype(np.float64)
    z_signed_clami = _signed_clami_logit(tv.X_rg, g_hat_T)

    # Calibrated log-odds fusion (L2-I2) on top of CA-UGW(CouplingLOC)
    p_polfuse_z = _calibrate_and_fuse(p_ca_cploc, z_signed_z, lam=0.30)
    p_polfuse_clami = _calibrate_and_fuse(p_ca_cploc, z_signed_clami, lam=0.30)
    p_polfuse_both = _calibrate_and_fuse(p_ca_cploc, 0.5 * _safe_z(z_signed_z.reshape(-1, 1)).ravel() + 0.5 * _safe_z(z_signed_clami.reshape(-1, 1)).ravel(), lam=0.35)

    # Pure calibrated Signed-CLAMI (standalone ablation control)
    p_signed_clami_cal = _calibrate_and_fuse(p_ca_cploc, z_signed_clami, lam=1.0)

    out: Dict[str, Tuple[np.ndarray, np.ndarray | None]] = {
        "L2I1_CA-UGW(NoJointLOC)": (p_ca_nojloc, p_ca_nojloc),
        "L2I1_CA-UGW(CouplingLOC)": (p_ca_cploc, p_ca_cploc),
        "L2I2_UGW-PolFuse(SignedZ)": (p_polfuse_z, p_polfuse_z),
        "L2I2_UGW-PolFuse(SignedCLAMI)": (p_polfuse_clami, p_polfuse_clami),
        "L2I2_UGW-PolFuse(Hybrid)": (p_polfuse_both, p_polfuse_both),
        "L2I2_Ctrl_SignedCLAMI_Cal": (p_signed_clami_cal, p_signed_clami_cal),
        "L2I3_Dual-UGW": (p_dual, p_dual),
        # L2-I4 Decoupled Empirical-Bayes Effort-Floored Density heads
        "L2I4_EBDensity(q25)_PolFuse": (apply_eb_density(p_polfuse_clami, tv.loc, quantile_q=0.25, gamma=1.0), None),
        "L2I4_EBDensity(q50)_PolFuse": (apply_eb_density(p_polfuse_clami, tv.loc, quantile_q=0.50, gamma=1.0), None),
        "L2I4_EBDensity(q25)_CA-UGW": (apply_eb_density(p_ca_cploc, tv.loc, quantile_q=0.25, gamma=1.0), None),
    }
    return out
