"""
Candidate HDP methods for S3 Dev Subset screening (loop-01-deconfounded-ea-hdp).

STRICT RULES:
  - ZERO target labels ever accessed in any function.
  - Strict O(n*d^2 + d^3) feature-space complexity (zero O(n^3) sample-kernel blowup).
  - No synthetic SMOTE prior distortion; calibrated probabilities preserved.

Implemented candidates:
  - idea-01: FUGW-HDP (LOC-Anchored Feature-Graph Unbalanced Optimal Transport)
  - idea-02: SR-Match-HDP (Size-Residualized Scale-Invariant Feature Matching + Polarity Lock + Source Gate)
  - idea-04: OrthoFP-HDP (Scale-Orthogonal Polarity-Oriented Residual Distributional Fingerprinting)
  - idea-07: PriorBridge-HDP (Minimalist 3-Feature Polarity-Oriented Residual + Source Calibration Probe)
  - idea-03: SafeGate-HDP (Epistemic Cross-Source Rank Consensus Gate + Calibrated Base Fallback)
  - idea-05: Pareto-EA-HDP (Decoupled Unlabeled Target-Skewness-Adaptive EA-Z Frontier Head)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, logit
from scipy.stats import rankdata, skew, spearmanr, wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import SplineTransformer


# ---------------------------------------------------------------------------
# Shared Unsupervised Size-Deconfounding Representation
# ---------------------------------------------------------------------------
@dataclass
class DeconfoundedView:
    X_resid: np.ndarray        # (n, d) standardized spline residuals (clipped [-4, 4])
    lloc_z: np.ndarray         # (n,) standardized log1p(LOC)
    lloc_rank: np.ndarray      # (n,) percentile rank of LOC in [0, 1]
    rho_loc: np.ndarray        # (d,) signed Spearman corr(x_j, log1p(LOC))
    r2_loc: np.ndarray         # (d,) R^2 explained by cubic spline of log1p(LOC)
    node_desc: np.ndarray      # (d, 4) LOC-anchored feature-node descriptors
    corr_graph: np.ndarray     # (d, d) signed Spearman correlation matrix of residuals
    ori_resid_mean: np.ndarray # (n,) polarity-oriented mean residual (|rho| >= 0.15)
    loc_skewness: float        # unlabeled target LOC skewness


def _safe_z(X: np.ndarray) -> np.ndarray:
    mu = np.mean(X, axis=0, keepdims=True)
    sd = np.std(X, axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd


def _rank_gauss_matrix(X: np.ndarray) -> np.ndarray:
    """Robust column-wise rank-based standardization to suppress extreme outlier skew."""
    n, d = X.shape
    out = np.empty((n, d), dtype=np.float64)
    for j in range(d):
        col = X[:, j]
        if np.std(col) < 1e-12:
            out[:, j] = 0.0
        else:
            r = rankdata(col, method="average") / (n + 1.0)
            # Map uniform (0,1) -> standard logistic/approx normal without infs
            out[:, j] = np.clip(np.log(r / (1.0 - r)) * 0.5513, -4.0, 4.0)
    return _safe_z(out)


def build_deconfounded_view(X: np.ndarray, loc: np.ndarray) -> DeconfoundedView:
    """Strictly unsupervised, single-project spline size-deconfounding."""
    n, d = X.shape
    loc_pos = np.maximum(np.asarray(loc, dtype=np.float64), 1.0)
    lloc = np.log1p(loc_pos)
    lloc_z = _safe_z(lloc.reshape(-1, 1)).ravel()
    lloc_rank = rankdata(loc_pos, method="average") / float(n)
    loc_skew = float(skew(loc_pos)) if n > 2 else 0.0

    # Rank-robust transform of raw features before spline regression (prevents heavy-tail leverage)
    X_rg = _rank_gauss_matrix(X)

    spl = SplineTransformer(n_knots=4, degree=3, include_bias=False)
    B = spl.fit_transform(lloc.reshape(-1, 1))
    reg = Ridge(alpha=1.0).fit(B, X_rg)
    X_hat = reg.predict(B)
    resid_raw = X_rg - X_hat

    # R^2 of size model per feature
    ss_tot = np.sum((X_rg - np.mean(X_rg, axis=0, keepdims=True)) ** 2, axis=0)
    ss_res = np.sum(resid_raw ** 2, axis=0)
    r2 = np.where(ss_tot > 1e-12, np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0), 0.0)

    X_resid = np.clip(_safe_z(resid_raw), -4.0, 4.0)

    # Signed Spearman correlation of each raw feature with log1p(LOC)
    rho = np.zeros(d, dtype=np.float64)
    for j in range(d):
        if np.std(X[:, j]) > 1e-12:
            val = spearmanr(X[:, j], lloc).statistic
            rho[j] = 0.0 if np.isnan(val) else float(val)

    # Feature-node descriptors: [rho_loc, r2_loc, clipped skew(resid), tail_frac(|resid|>1.5)]
    sk = np.array([float(skew(X_resid[:, j])) if np.std(X_resid[:, j]) > 1e-12 else 0.0 for j in range(d)])
    sk_clip = np.clip(sk / 3.0, -1.0, 1.0)
    tail_frac = np.mean(np.abs(X_resid) > 1.5, axis=0)
    node_desc = np.column_stack([rho, r2, sk_clip, tail_frac])

    # Residual feature correlation graph (d x d)
    # Using Pearson on rank-transformed residuals = exact Spearman correlation, O(n*d^2)
    R_rank = np.column_stack([rankdata(X_resid[:, j]) for j in range(d)])
    R_rank_z = _safe_z(R_rank)
    corr_graph = (R_rank_z.T @ R_rank_z) / max(n, 1)
    corr_graph = np.clip(corr_graph, -1.0, 1.0)
    np.fill_diagonal(corr_graph, 1.0)

    # Polarity-oriented residual mean (only metrics meaningfully coupled to LOC: |rho| >= 0.15)
    strong = np.abs(rho) >= 0.15
    if np.any(strong):
        signs = np.sign(rho[strong])
        ori_mat = X_resid[:, strong] * signs[None, :]
        ori_mean = np.mean(ori_mat, axis=1)
    else:
        ori_mean = np.mean(X_resid, axis=1)
    ori_mean = _safe_z(ori_mean.reshape(-1, 1)).ravel()

    return DeconfoundedView(
        X_resid=X_resid,
        lloc_z=lloc_z,
        lloc_rank=lloc_rank,
        rho_loc=rho,
        r2_loc=r2,
        node_desc=node_desc,
        corr_graph=corr_graph,
        ori_resid_mean=ori_mean,
        loc_skewness=loc_skew,
    )


def _calibrated_ensemble_predict(
    Xs: np.ndarray,
    ys: np.ndarray,
    Xt: np.ndarray,
    seed: int = 0,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """
    EXT09-guided calibrated learner (no SMOTE prior distortion!):
    Blends L2-regularized LogisticRegression (smooth calibrated log-odds) with
    class-prior-preserving RandomForest (nonlinear interactions, min_samples_leaf=5).
    """
    if len(np.unique(ys)) < 2:
        return np.full(len(Xt), float(np.mean(ys)), dtype=float)
    lr = LogisticRegression(C=0.5, max_iter=500, solver="lbfgs", random_state=seed)
    lr.fit(Xs, ys, sample_weight=sample_weight)
    p_lr = lr.predict_proba(Xt)[:, 1]

    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        min_samples_leaf=5,
        random_state=seed,
        n_jobs=1,
    )
    rf.fit(Xs, ys, sample_weight=sample_weight)
    p_rf = rf.predict_proba(Xt)[:, 1]
    return 0.6 * p_lr + 0.4 * p_rf


# ---------------------------------------------------------------------------
# idea-01: FUGW-HDP (LOC-Anchored Feature-Graph Unbalanced Optimal Transport)
# ---------------------------------------------------------------------------
def _solve_fugw(
    Cs: np.ndarray,
    Ct: np.ndarray,
    M: np.ndarray,
    alpha: float = 0.5,
    eps: float = 0.08,
    rho_kl: float = 0.5,
    outer_iters: int = 12,
    sinkhorn_iters: int = 25,
) -> Tuple[np.ndarray, float]:
    """
    Fast O(d^3) Fused Unbalanced Gromov-Wasserstein in feature-graph space (d_s x d_t).
    Minimizes:
      (1-alpha) <M, Pi> + alpha * sum_{i,j,k,l} (Cs_ik - Ct_jl)^2 Pi_ij Pi_kl
      + rho_kl * (KL(Pi 1 || a) + KL(Pi^T 1 || b)) + eps * KL(Pi || a b^T)
    """
    ds, dt = M.shape
    a = np.full(ds, 1.0 / ds, dtype=np.float64)
    b = np.full(dt, 1.0 / dt, dtype=np.float64)
    Pi = np.outer(a, b)
    Cs2 = Cs ** 2
    Ct2 = Ct ** 2
    tau = rho_kl / (rho_kl + eps)

    for _ in range(outer_iters):
        p = np.maximum(Pi.sum(axis=1), 1e-12)
        q = np.maximum(Pi.sum(axis=0), 1e-12)
        # Linearized GW gradient: (Cs^2 p) 1^T + 1 (Ct^2 q)^T - 2 Cs Pi Ct^T
        gw_cost = (Cs2 @ p)[:, None] + (Ct2 @ q)[None, :] - 2.0 * (Cs @ Pi @ Ct.T)
        # Normalize gw_cost scale relative to M
        G = (1.0 - alpha) * M + alpha * gw_cost
        G = G - np.min(G)
        K = np.exp(-G / eps) * np.outer(a, b)
        K = np.maximum(K, 1e-30)

        u = np.ones(ds, dtype=np.float64)
        v = np.ones(dt, dtype=np.float64)
        for _ in range(sinkhorn_iters):
            Kv = np.maximum(K @ v, 1e-30)
            u = (a / Kv) ** tau
            Ktu = np.maximum(K.T @ u, 1e-30)
            v = (b / Ktu) ** tau
        Pi = (u[:, None] * K) * v[None, :]
        # Guard against total mass collapse
        tot = float(Pi.sum())
        if tot < 1e-8 or not np.isfinite(tot):
            Pi = np.outer(a, b)
            break

    # Compute normalized alignment discrepancy per unit transported mass
    tot = max(float(Pi.sum()), 1e-12)
    p = Pi.sum(axis=1)
    q = Pi.sum(axis=0)
    gw_val = float(
        np.sum(((Cs2 @ p)[:, None] + (Ct2 @ q)[None, :] - 2.0 * (Cs @ Pi @ Ct.T)) * Pi)
    )
    feat_val = float(np.sum(M * Pi))
    loss = ((1.0 - alpha) * feat_val + alpha * max(gw_val, 0.0)) / (tot ** 2 + 1e-12)
    return Pi, float(loss)


def predict_idea01_fugw_per_source(
    src_view: DeconfoundedView,
    ys: np.ndarray,
    tgt_view: DeconfoundedView,
    seed: int = 0,
    alpha: float = 0.5,
    rho_kl: float = 0.5,
    use_anchor: bool = True,
) -> Tuple[np.ndarray, float]:
    """Single cross-corpus source -> target prediction via FUGW-HDP. Returns (probs, fugw_loss)."""
    ds, dt = src_view.X_resid.shape[1], tgt_view.X_resid.shape[1]
    # Node cost M from LOC-anchored descriptors (extra weight on signed rho_loc for polarity lock)
    if use_anchor:
        w_desc = np.array([2.5, 1.0, 0.6, 0.6])
        diff = src_view.node_desc[:, None, :] - tgt_view.node_desc[None, :, :]
        M = np.sum((diff ** 2) * w_desc[None, None, :], axis=2)
        # Explicit polarity penalty when strong source & target metrics have opposite LOC sign
        opp_sign = (src_view.rho_loc[:, None] * tgt_view.rho_loc[None, :]) < -0.04
        M = M + opp_sign.astype(float) * 3.0
    else:
        M = np.zeros((ds, dt), dtype=np.float64)

    Pi, fugw_loss = _solve_fugw(
        src_view.corr_graph, tgt_view.corr_graph, M, alpha=alpha, eps=0.08, rho_kl=rho_kl
    )

    # Barycentric projection of target residuals into source residual coordinates
    row_mass = Pi.sum(axis=1)
    rel_mass = row_mass / max(float(np.max(row_mass)), 1e-12)
    # Keep reliably matched source features (mass >= 15% of peak) so orphan source metrics aren't zero-noise
    keep = rel_mass >= 0.15
    if np.sum(keep) < 2:
        keep = np.argsort(-row_mass)[: max(2, min(5, ds))]

    Pi_k = Pi[keep]
    w_row = Pi_k.sum(axis=1, keepdims=True)
    Xt_proj = (tgt_view.X_resid @ Pi_k.T) / np.maximum(w_row.T, 1e-12)
    Xt_proj = np.clip(_safe_z(Xt_proj), -4.0, 4.0)
    Xs_k = src_view.X_resid[:, keep]

    # Moderation-aware risk head: [aligned_residuals, z(log1p(LOC)), mean_aligned * z(log1p(LOC))]
    s_inter = np.mean(Xs_k, axis=1) * src_view.lloc_z
    t_inter = np.mean(Xt_proj, axis=1) * tgt_view.lloc_z
    Fs = np.column_stack([Xs_k, src_view.lloc_z, s_inter])
    Ft = np.column_stack([Xt_proj, tgt_view.lloc_z, t_inter])

    probs = _calibrated_ensemble_predict(Fs, ys, Ft, seed=seed)
    return probs, fugw_loss


def predict_idea01_fugw_multi(
    src_views: List[Tuple[DeconfoundedView, np.ndarray, str]],
    tgt_view: DeconfoundedView,
    seed: int = 0,
    gate_sources: bool = True,
) -> Tuple[np.ndarray, List[np.ndarray], List[float]]:
    """Multi-source FUGW-HDP with compatibility gating. Returns (ens_prob, per_src_probs, losses)."""
    per_probs, losses = [], []
    for sv, ys, _ in src_views:
        p, loss = predict_idea01_fugw_per_source(sv, ys, tgt_view, seed=seed)
        per_probs.append(p)
        losses.append(loss)
    loss_arr = np.asarray(losses, dtype=float)
    if gate_sources and len(loss_arr) > 2:
        # Softmax weights by negative standardized FUGW alignment loss (suppress high-discrepancy sources)
        sd = max(float(np.std(loss_arr)), 1e-6)
        z_l = (loss_arr - np.min(loss_arr)) / sd
        w = np.exp(-1.0 * z_l)
        w /= np.sum(w)
    else:
        w = np.full(len(per_probs), 1.0 / len(per_probs))
    ens = np.sum(np.vstack(per_probs) * w[:, None], axis=0)
    return ens, per_probs, losses


# ---------------------------------------------------------------------------
# idea-02: SR-Match-HDP (Size-Residualized Scale-Invariant Matching + Polarity Lock)
# ---------------------------------------------------------------------------
def _residual_feature_importance(X_resid: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Univariate absolute correlation + logistic signal of source residuals with label."""
    d = X_resid.shape[1]
    imp = np.zeros(d, dtype=float)
    yf = y.astype(float)
    for j in range(d):
        if np.std(X_resid[:, j]) > 1e-12:
            c = spearmanr(X_resid[:, j], yf).statistic
            imp[j] = 0.0 if np.isnan(c) else abs(float(c))
    return imp


def predict_idea02_srmatch_per_source(
    src_view: DeconfoundedView,
    ys: np.ndarray,
    tgt_view: DeconfoundedView,
    seed: int = 0,
    polarity_lock: bool = True,
) -> Tuple[np.ndarray, float]:
    """Single source -> target prediction via SR-Match-HDP. Returns (probs, mean_match_cost)."""
    imp = _residual_feature_importance(src_view.X_resid, ys)
    ds, dt = src_view.X_resid.shape[1], tgt_view.X_resid.shape[1]
    k_sel = max(4, min(12, int(round(0.30 * ds)), dt))
    src_idx = np.argsort(-imp)[:k_sel]

    cost = np.zeros((len(src_idx), dt), dtype=float)
    for i, si in enumerate(src_idx):
        s_col = src_view.X_resid[:, si]
        rs = src_view.rho_loc[si]
        for j in range(dt):
            w1 = float(wasserstein_distance(s_col, tgt_view.X_resid[:, j]))
            rt = tgt_view.rho_loc[j]
            pol_pen = 0.0
            if polarity_lock:
                pol_pen = 1.5 * abs(rs - rt) + (2.5 if (rs * rt < -0.04) else 0.0)
            cost[i, j] = w1 + pol_pen

    r_ind, c_ind = linear_sum_assignment(cost)
    pair_costs = cost[r_ind, c_ind]
    # Keep top-half best-matched pairs (at least 3) to drop noisy residual mismatches
    n_keep = max(3, min(len(pair_costs), int(np.ceil(0.65 * len(pair_costs)))))
    best_ord = np.argsort(pair_costs)[:n_keep]
    ms = src_idx[r_ind[best_ord]]
    mt = c_ind[best_ord]
    mean_cost = float(np.mean(pair_costs[best_ord]))

    Xs_m = src_view.X_resid[:, ms]
    Xt_m = tgt_view.X_resid[:, mt]
    s_inter = np.mean(Xs_m, axis=1) * src_view.lloc_z
    t_inter = np.mean(Xt_m, axis=1) * tgt_view.lloc_z
    Fs = np.column_stack([Xs_m, src_view.lloc_z, s_inter])
    Ft = np.column_stack([Xt_m, tgt_view.lloc_z, t_inter])
    probs = _calibrated_ensemble_predict(Fs, ys, Ft, seed=seed)
    return probs, mean_cost


def predict_idea02_srmatch_multi(
    src_views: List[Tuple[DeconfoundedView, np.ndarray, str]],
    tgt_view: DeconfoundedView,
    seed: int = 0,
    gate_sources: bool = True,
) -> Tuple[np.ndarray, List[np.ndarray], List[float]]:
    per_probs, costs = [], []
    for sv, ys, _ in src_views:
        p, c = predict_idea02_srmatch_per_source(sv, ys, tgt_view, seed=seed)
        per_probs.append(p)
        costs.append(c)
    c_arr = np.asarray(costs, dtype=float)
    if gate_sources and len(c_arr) > 2:
        # Keep top-60% most compatible sources (mimicking HDP-KS implicit filter without 0% failures!)
        k_top = max(2, int(np.ceil(0.60 * len(c_arr))))
        top_idx = np.argsort(c_arr)[:k_top]
        sel_c = c_arr[top_idx]
        w_sub = np.exp(-(sel_c - np.min(sel_c)) / max(float(np.std(sel_c)), 0.1))
        w_sub /= np.sum(w_sub)
        ens = np.sum(np.vstack([per_probs[i] for i in top_idx]) * w_sub[:, None], axis=0)
    else:
        ens = np.mean(per_probs, axis=0)
    return ens, per_probs, costs


# ---------------------------------------------------------------------------
# idea-04: OrthoFP-HDP (Scale-Orthogonal Polarity-Oriented Residual Fingerprint)
# ---------------------------------------------------------------------------
def _extract_ortho_fingerprint(view: DeconfoundedView) -> np.ndarray:
    """Fixed 15-dim schema-agnostic scale-orthogonal anomaly fingerprint."""
    X_res = view.X_resid
    rho = view.rho_loc
    strong = np.abs(rho) >= 0.15
    if np.any(strong):
        ori = X_res[:, strong] * np.sign(rho[strong])[None, :]
    else:
        ori = X_res
    low = ~strong
    low_abs_mean = np.mean(np.abs(X_res[:, low]), axis=1) if np.any(low) else np.zeros(len(X_res))

    f_mean = np.mean(ori, axis=1)
    f_med = np.median(ori, axis=1)
    f_std = np.std(ori, axis=1)
    q25 = np.quantile(ori, 0.25, axis=1)
    q75 = np.quantile(ori, 0.75, axis=1)
    f_iqr = q75 - q25
    q90 = np.quantile(ori, 0.90, axis=1)
    f_max = np.max(ori, axis=1)
    frac_gt1 = np.mean(ori > 1.0, axis=1)
    frac_gt2 = np.mean(ori > 2.0, axis=1)
    frac_ltm1 = np.mean(ori < -1.0, axis=1)
    f_skew = np.nan_to_num(skew(ori, axis=1), nan=0.0)
    f_inter = f_mean * view.lloc_z

    F = np.column_stack(
        [
            f_mean, f_med, f_std, f_iqr, q75, q90, f_max,
            frac_gt1, frac_gt2, frac_ltm1, f_skew, low_abs_mean,
            view.lloc_z, view.lloc_rank, f_inter,
        ]
    )
    return np.clip(_safe_z(F), -4.0, 4.0)


def predict_idea04_orthofp_multi(
    src_views: List[Tuple[DeconfoundedView, np.ndarray, str]],
    tgt_view: DeconfoundedView,
    seed: int = 0,
) -> np.ndarray:
    """Corpus-balanced calibrated learner on 15-dim scale-orthogonal fingerprints."""
    Xs_list, ys_list, w_list = [], [], []
    # Balance weight equally per source project so huge projects don't drown small corpora
    for sv, ys, _ in src_views:
        Fs = _extract_ortho_fingerprint(sv)
        Xs_list.append(Fs)
        ys_list.append(ys)
        w_list.append(np.full(len(ys), 1.0 / max(len(ys), 1), dtype=float))
    Xs_all = np.vstack(Xs_list)
    ys_all = np.concatenate(ys_list)
    w_all = np.concatenate(w_list)
    w_all = w_all * (len(w_all) / np.sum(w_all))
    Ft = _extract_ortho_fingerprint(tgt_view)
    return _calibrated_ensemble_predict(Xs_all, ys_all, Ft, seed=seed, sample_weight=w_all)


# ---------------------------------------------------------------------------
# idea-07: PriorBridge-HDP (Minimalist 3-Feature Polarity-Oriented Residual Probe)
# ---------------------------------------------------------------------------
def predict_idea07_priorbridge_multi(
    src_views: List[Tuple[DeconfoundedView, np.ndarray, str]],
    tgt_view: DeconfoundedView,
    seed: int = 0,
) -> np.ndarray:
    """Minimalist 3-feature cross-corpus calibrated probe: [lloc_z, ori_resid_mean, interaction]."""
    Xs_list, ys_list, w_list = [], [], []
    for sv, ys, _ in src_views:
        Fs = np.column_stack([sv.lloc_z, sv.ori_resid_mean, sv.lloc_z * sv.ori_resid_mean])
        Xs_list.append(Fs)
        ys_list.append(ys)
        w_list.append(np.full(len(ys), 1.0 / max(len(ys), 1), dtype=float))
    Xs_all = np.vstack(Xs_list)
    ys_all = np.concatenate(ys_list)
    w_all = np.concatenate(w_list)
    w_all = w_all * (len(w_all) / np.sum(w_all))
    Ft = np.column_stack([tgt_view.lloc_z, tgt_view.ori_resid_mean, tgt_view.lloc_z * tgt_view.ori_resid_mean])

    lr = LogisticRegression(C=0.5, max_iter=500, solver="lbfgs", random_state=seed)
    lr.fit(Xs_all, ys_all, sample_weight=w_all)
    return lr.predict_proba(Ft)[:, 1]


# ---------------------------------------------------------------------------
# idea-03: SafeGate-HDP (Epistemic Cross-Source Rank Consensus Gate + Calibrated Fallback)
# ---------------------------------------------------------------------------
def apply_idea03_safegate(
    per_source_probs: List[np.ndarray],
    base_prior_prob: np.ndarray,
    tau0: float = 0.20,
) -> Tuple[np.ndarray, float]:
    """
    Epistemic cross-source rank consensus gate (avoids EXT09 single-model MaxProb inversion):
      1. Compute S x S pairwise Spearman correlation among independent source experts on target.
      2. Prune dissenting/inverted sources with mean peer correlation <= 0 (or below median if >3).
      3. Reliability alpha_T = clip((mean_peer_corr - tau0) / (1 - tau0), 0, 1).
      4. Combine consensus HDP log-odds with calibrated base prior log-odds via alpha_T.
    Returns (gated_prob, alpha_T).
    """
    S = len(per_source_probs)
    if S < 2:
        return per_source_probs[0], 1.0
    R = np.eye(S, dtype=float)
    for i in range(S):
        for j in range(i + 1, S):
            c = spearmanr(per_source_probs[i], per_source_probs[j]).statistic
            c = 0.0 if np.isnan(c) else float(c)
            R[i, j] = R[j, i] = c
    peer_corr = (R.sum(axis=1) - 1.0) / (S - 1)
    # Keep positively agreeing experts (or top-2 if all low)
    good = np.where(peer_corr > max(0.0, float(np.median(peer_corr)) - 0.15))[0]
    if len(good) == 0:
        good = np.argsort(-peer_corr)[:2]

    w = np.maximum(peer_corr[good], 0.01)
    w /= np.sum(w)
    p_hdp = np.sum(np.vstack([per_source_probs[i] for i in good]) * w[:, None], axis=0)

    mean_agree = float(np.mean(peer_corr[good]))
    alpha_T = float(np.clip((mean_agree - tau0) / (1.0 - tau0), 0.0, 1.0))

    eta_hdp = logit(np.clip(p_hdp, 1e-4, 1.0 - 1e-4))
    eta_base = logit(np.clip(base_prior_prob, 1e-4, 1.0 - 1e-4))
    p_safe = expit(alpha_T * eta_hdp + (1.0 - alpha_T) * eta_base)
    return p_safe, alpha_T


# ---------------------------------------------------------------------------
# idea-05: Pareto-EA-HDP (Decoupled Target-Skewness-Adaptive EA-Z Frontier Head)
# ---------------------------------------------------------------------------
def apply_idea05_pareto_ea(
    probs: np.ndarray,
    loc: np.ndarray,
    loc_skewness: float,
    epistemic_disagreement: float = 0.0,
    gamma: float = 1.0,
) -> np.ndarray:
    """
    Skewness-and-uncertainty-adaptive EA-Z score:
      zeta(T) = 0.02 + 0.13 * (0.5 * skew_norm + 0.5 * epistemic_disagreement)
      score = ((1 - zeta) * p + zeta) / (LOC ** gamma)
    At gamma=1.0 -> maximizes Popt / Recall@20%LOC (compare vs EA-Z(ManualDown/CLAMI/Z-Sum)).
    At gamma=0.5 -> balanced SNM/SSC frontier (compare vs ONE).
    """
    skew_norm = float(np.clip(np.log1p(max(0.0, loc_skewness)) / 5.0, 0.0, 1.0))
    u = float(np.clip(epistemic_disagreement, 0.0, 1.0))
    zeta = 0.02 + 0.13 * (0.5 * skew_norm + 0.5 * u)
    p = np.asarray(probs, dtype=float)
    if np.min(p) < 0.0 or np.max(p) > 1.0:
        span = max(float(np.max(p) - np.min(p)), 1e-12)
        p = (p - np.min(p)) / span
    p_prime = (1.0 - zeta) * p + zeta
    return p_prime / (np.maximum(np.asarray(loc, dtype=float), 1.0) ** gamma)
