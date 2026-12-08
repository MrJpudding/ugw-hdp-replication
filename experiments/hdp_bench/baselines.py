"""
Faithful, reproducible baseline implementations for loop-01-deconfounded-ea-hdp.

Zero target labels are EVER passed to any method below.

Unsupervised / Size baselines:
  - ONE        (Liu et al., SCP 2024 / P22 Algorithm 1, p. 15)
  - ManualDown (Zhou et al., ACM TOSEM 2018 / P19)
  - ManualUp   (Zhou et al., ACM TOSEM 2018 / P19)
  - CLAMI      (Nam & Kim, ASE 2015 / P02_Nam_CLAMI_Baseline)

Supervised Cross-Schema HDP baselines (strictly C_S != C_T):
  - HDP-KS     (Nam et al., IEEE TSE 2018 / P02_Nam_HDP KSAnalyzer + MetricMatcher)
  - KSETE      (Tong et al., IEEE TSE 2021 / P15_Tong_KSETE KSETE.m + KHeMap.m)
  - CCA+       (Jing et al., ESEC/FSE 2015 / P11 UMR + CCA)
  - EMKCA      (Li et al., IEEE ICSME 2017 / P04 Multi-kernel + CORAL + weighted LR)
  - FedCPDP-Hash (Diagnostic from P21 fed_cpdp.py L174: string column-name hashing)
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _zscore(X: np.ndarray) -> np.ndarray:
    mu = np.mean(X, axis=0, keepdims=True)
    sd = np.std(X, axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd


def _fit_lr_predict_proba(
    Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, seed: int = 0
) -> np.ndarray:
    if len(np.unique(ys)) < 2:
        return np.full(len(Xt), float(np.mean(ys)), dtype=float)
    clf = LogisticRegression(max_iter=500, solver="lbfgs", C=1.0, random_state=seed)
    clf.fit(Xs, ys)
    return clf.predict_proba(Xt)[:, 1]


def _simple_smote(
    X: np.ndarray, y: np.ndarray, target_ratio: float = 0.85, k: int = 5, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """Lightweight SMOTE matching KSETE.m L26 (ratio=0.85, k=5)."""
    rng = np.random.RandomState(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) < 2 or len(pos_idx) >= target_ratio * len(neg_idx):
        return X.copy(), y.copy()
    n_needed = int(round(target_ratio * len(neg_idx))) - len(pos_idx)
    if n_needed <= 0:
        return X.copy(), y.copy()
    X_pos = X[pos_idx]
    k_eff = min(k, len(pos_idx) - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(X_pos)
    _, indices = nn.kneighbors(X_pos)
    synth = np.empty((n_needed, X.shape[1]), dtype=X.dtype)
    for i in range(n_needed):
        base_i = rng.randint(0, len(pos_idx))
        nbr_i = indices[base_i, rng.randint(1, k_eff + 1)]
        lam = rng.rand()
        synth[i] = X_pos[base_i] + lam * (X_pos[nbr_i] - X_pos[base_i])
    return np.vstack([X, synth]), np.concatenate([y, np.ones(n_needed, dtype=int)])


def _gain_ratio_scores(X: np.ndarray, y: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Discrete Gain Ratio for each feature (approximating Weka GainRatioAttributeEval)."""
    n, d = X.shape
    p1 = np.mean(y)
    if p1 <= 0 or p1 >= 1:
        return np.zeros(d)
    h_y = -(p1 * np.log2(p1) + (1 - p1) * np.log2(1 - p1))
    scores = np.zeros(d, dtype=float)
    for j in range(d):
        col = X[:, j]
        if np.std(col) < 1e-12:
            continue
        qs = np.unique(np.quantile(col, np.linspace(0, 1, n_bins + 1)))
        if len(qs) <= 2:
            bins = (col > np.median(col)).astype(int)
        else:
            bins = np.digitize(col, qs[1:-1], right=True)
        h_cond = 0.0
        split_info = 0.0
        for b in np.unique(bins):
            mask = bins == b
            w = np.mean(mask)
            if w <= 0:
                continue
            split_info -= w * np.log2(w)
            pb = np.mean(y[mask])
            if 0 < pb < 1:
                h_cond += w * (-(pb * np.log2(pb) + (1 - pb) * np.log2(1 - pb)))
        ig = max(0.0, h_y - h_cond)
        scores[j] = ig / split_info if split_info > 1e-12 else 0.0
    return scores


# ---------------------------------------------------------------------------
# Unsupervised / Size Baselines
# ---------------------------------------------------------------------------
def predict_one(loc: np.ndarray, exclude_pct: float = 0.20) -> np.ndarray:
    """
    Verbatim P22 MATTER Algorithm 1 (Liu et al. 2024, p. 15):
      1. Rank modules descending by SLOC.
      2. Split into E (top largest modules accounting for exclude_pct of total SLOC) and R.
      3. Rank E ascending by SLOC and append E to the end of R.
      Returns continuous rank scores (higher = inspected earlier).
    """
    s = np.asarray(loc, dtype=float)
    n = len(s)
    desc_idx = np.argsort(-s, kind="mergesort")
    cum_loc = np.cumsum(s[desc_idx])
    tot_loc = float(cum_loc[-1])
    cutoff_loc = exclude_pct * tot_loc
    # Modules in E accumulate up to exclude_pct of total SLOC
    e_end = int(np.searchsorted(cum_loc, cutoff_loc, side="left"))
    # Include the boundary module if strictly below cutoff_loc and at least 1 left for R
    if e_end < n - 1 and cum_loc[e_end] <= cutoff_loc:
        e_end += 1
    E = desc_idx[:e_end]
    R = desc_idx[e_end:]
    E_asc = E[np.argsort(s[E], kind="mergesort")]
    final_order = np.concatenate([R, E_asc])
    scores = np.empty(n, dtype=float)
    # Assign strictly decreasing scores in [0, 1] matching final_order
    scores[final_order] = np.linspace(1.0, 0.0, n)
    return scores


def predict_manual_down(loc: np.ndarray) -> np.ndarray:
    """Descending by LOC (rank-normalized to [0, 1])."""
    s = np.asarray(loc, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    scores = np.empty(len(s), dtype=float)
    scores[order] = np.linspace(1.0, 0.0, len(s))
    return scores


def predict_z_sum(Xt: np.ndarray) -> np.ndarray:
    """Generic control floor (S1 Critic E2): unsupervised sum of Z-scored target features."""
    sc = np.mean(_zscore(Xt), axis=1)
    # Rank-normalize to [0, 1] for monotone consistency
    return sc


def predict_resid_z_sum(Xt: np.ndarray, loc: np.ndarray) -> np.ndarray:
    """
    Generic control floor (S1 Critic E2): regress out cubic spline of log1p(LOC)
    from EVERY target feature (unsupervised!), then average Z-scored residuals.
    Measures how much pure unsupervised non-LOC complexity signal exists in Xt alone.
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import SplineTransformer

    lloc = np.log1p(np.maximum(np.asarray(loc, dtype=float), 0.0)).reshape(-1, 1)
    spl = SplineTransformer(n_knots=4, degree=3, include_bias=False)
    B = spl.fit_transform(lloc)
    Xz = _zscore(Xt)
    reg = Ridge(alpha=1.0).fit(B, Xz)
    resid = Xz - reg.predict(B)
    return np.mean(_zscore(resid), axis=1)


def apply_eaz(probs_or_scores: np.ndarray, loc: np.ndarray, zeta: float = 0.05) -> np.ndarray:
    """EXT07 EASE 2024 EA-Z ranking transform: ((1 - zeta) * p + zeta) / LOC."""
    p = np.asarray(probs_or_scores, dtype=float)
    # Min-max scale if arbitrary score
    if np.min(p) < 0.0 or np.max(p) > 1.0:
        span = max(float(np.max(p) - np.min(p)), 1e-12)
        p = (p - np.min(p)) / span
    p_prime = p * (1.0 - zeta) + zeta
    return p_prime / np.maximum(np.asarray(loc, dtype=float), 1.0)


def predict_manual_up(loc: np.ndarray) -> np.ndarray:
    """Ascending by LOC (rank-normalized to [0, 1])."""
    s = np.asarray(loc, dtype=float)
    order = np.argsort(s, kind="mergesort")
    scores = np.empty(len(s), dtype=float)
    scores[order] = np.linspace(1.0, 0.0, len(s))
    return scores


def predict_clami(Xt: np.ndarray, seed: int = 0) -> np.ndarray:
    """
    CLAMI (Nam & Kim, ASE 2015 / P02_Nam_CLAMI_Baseline):
      1. Compute median of each feature in target Xt; count violations K_i = #{j: x_ij > med_j}.
      2. Pseudo-label top half by K as defective (1), bottom half as clean (0).
      3. Metric selection: keep features with lowest metric-violation score (MV).
      4. Instance selection: drop instances violating median rule on selected features.
      5. Train LR on cleaned pseudo-labeled subset and predict probabilities on all Xt.
    """
    n, d = Xt.shape
    med = np.median(Xt, axis=0)
    above = (Xt > med).astype(int)
    K = np.sum(above, axis=1)
    k_med = np.median(K)
    pseudo_y = (K > k_med).astype(int)
    if len(np.unique(pseudo_y)) < 2:
        pseudo_y = (K >= k_med).astype(int)
    if len(np.unique(pseudo_y)) < 2:
        return (K / max(d, 1)).astype(float)

    # Metric violation score per feature
    # Violation: (x_ij > med_j and y_i == 0) or (x_ij <= med_j and y_i == 1)
    viol = ((above == 1) & (pseudo_y[:, None] == 0)) | ((above == 0) & (pseudo_y[:, None] == 1))
    mv = np.mean(viol, axis=0)
    min_mv = np.min(mv)
    # Keep features within bottom 25% MV (or tied with min_mv, at least 2 features)
    thresh = np.quantile(mv, 0.25)
    sel_cols = np.where(mv <= max(thresh, min_mv + 1e-12))[0]
    if len(sel_cols) == 0:
        sel_cols = np.arange(d)

    # Instance selection: keep instances with zero violations on sel_cols; relax if empty
    inst_viol = np.sum(viol[:, sel_cols], axis=1)
    keep = inst_viol == 0
    if len(np.unique(pseudo_y[keep])) < 2 or np.sum(keep) < 10:
        keep = inst_viol <= np.quantile(inst_viol, 0.5)
    if len(np.unique(pseudo_y[keep])) < 2 or np.sum(keep) < 6:
        keep = np.ones(n, dtype=bool)

    scaler = StandardScaler()
    X_sel = scaler.fit_transform(Xt[:, sel_cols])
    return _fit_lr_predict_proba(X_sel[keep], pseudo_y[keep], X_sel, seed=seed)


# ---------------------------------------------------------------------------
# Supervised Cross-Schema HDP Baselines (pair-level: 1 source -> 1 target)
# ---------------------------------------------------------------------------
def predict_hdp_ks_pair(
    Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, tau: float = 0.05, seed: int = 0
) -> Optional[np.ndarray]:
    """
    Faithful P02 Nam et al. (IEEE TSE 2018, KSAnalyzer.java + MetricMatcher.java):
      1. Source feature selection: Gain Ratio top 15% (at least 1 feature).
      2. Raw 2-sample KS p-value between every selected source feature and every target feature.
      3. Filter edges <= tau (set to -1.0); run Maximum Weight Bipartite Matching (MWBM).
      4. If 0 matched pairs survive > tau -> return None (infeasible / NaN, counted honestly!).
      5. Train LR on matched source features, predict probabilities on matched target features.
    """
    gr = _gain_ratio_scores(Xs, ys)
    k_sel = max(1, int(round(0.15 * Xs.shape[1])))
    src_idx = np.argsort(-gr)[:k_sel]
    n_s, n_t = len(src_idx), Xt.shape[1]

    weights = np.full((n_s, n_t), -1.0, dtype=float)
    for i, si in enumerate(src_idx):
        s_col = Xs[:, si]
        for j in range(n_t):
            p_val = float(ks_2samp(s_col, Xt[:, j]).pvalue)
            if p_val > tau:
                weights[i, j] = p_val

    row_ind, col_ind = linear_sum_assignment(-weights)
    matched_s, matched_t = [], []
    for r, c in zip(row_ind, col_ind):
        if weights[r, c] > tau:
            matched_s.append(src_idx[r])
            matched_t.append(c)

    if len(matched_s) == 0:
        return None

    scaler = StandardScaler()
    Xs_m = scaler.fit_transform(Xs[:, matched_s])
    Xt_m = scaler.transform(Xt[:, matched_t])
    return _fit_lr_predict_proba(Xs_m, ys, Xt_m, seed=seed)


def _khemap_linear_multikernel(
    Xs: np.ndarray, Xt: np.ndarray, rng: np.random.RandomState, max_n: int = 1200
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact translation of P15 KHeMap.m (isLinear=1, isMultiKen=true, k=1, beta=1):
      - For ori_nt <= max_n and ori_ns <= max_n: exact KHeMap.m behavior (row duplication + 2n x 2n eigsh).
      - For huge targets/sources (> max_n, e.g. JM1=9.5k, PC5=15.3k, JIT=19k): solves exact KHeMap on
        m = max_n landmarks and projects remaining target points via Nystrom out-of-sample eigenvector
        extension to prevent O(n^3) RAM blowup (>7 GB) on 16 GB local RAM.
    """
    ori_ns, ori_nt = len(Xs), len(Xt)
    gammas = (0.5, 1.0, 1.5)
    beta = 1.0

    use_nystrom = ori_nt > max_n or ori_ns > max_n
    if use_nystrom:
        m = min(max_n, max(ori_ns, ori_nt))
        if ori_ns > m:
            s_idx = rng.choice(ori_ns, size=m, replace=False)
            S = Xs[s_idx]
        else:
            S = Xs.copy()
            if len(S) < m:
                S = np.vstack([S, S[rng.randint(0, len(S), size=m - len(S))]])
        if ori_nt > m:
            t_idx = rng.choice(ori_nt, size=m, replace=False)
            T = Xt[t_idx]
        else:
            T = Xt.copy()
            if len(T) < m:
                T = np.vstack([T, T[rng.randint(0, len(T), size=m - len(T))]])
    else:
        S = Xs.copy()
        T = Xt.copy()
        if ori_ns > ori_nt:
            T = np.vstack([T, T[rng.randint(0, ori_nt, size=ori_ns - ori_nt)]])
        elif ori_ns < ori_nt:
            S = np.vstack([S, S[rng.randint(0, ori_ns, size=ori_nt - ori_ns)]])

    n = len(S)
    rbf_s = max(float(np.sum(np.var(S, axis=0, ddof=1))), 1e-8)
    rbf_t = max(float(np.sum(np.var(T, axis=0, ddof=1))), 1e-8)
    ds2 = cdist(S, S, metric="sqeuclidean")
    dt2 = cdist(T, T, metric="sqeuclidean")

    Kss = sum(np.exp(-ds2 / (g * rbf_s)) for g in gammas) / len(gammas)
    Ktt = sum(np.exp(-dt2 / (g * rbf_t)) for g in gammas) / len(gammas)

    A1 = 2.0 * Ktt + (beta ** 2) / 2.0 * Kss
    A2 = beta * (Kss + Ktt)
    A4 = 2.0 * Kss + (beta ** 2) / 2.0 * Ktt
    A = np.block([[A1, A2], [A2, A4]])

    vals, vecs = eigsh(A, k=1, which="LA", tol=1e-3)
    lam = max(float(vals[0]), 1e-8)
    u = vecs[:, 0]
    u_t = u[:n]
    u_s = u[n:]

    if not use_nystrom:
        return u_s[:ori_ns].reshape(-1, 1), u_t[:ori_nt].reshape(-1, 1)

    # Nystrom out-of-sample projection for full source & target sets
    const_t = float(np.mean(0.5 * (Kss @ u_t) + (Kss @ u_s)))
    const_s = float(np.mean(0.5 * (Ktt @ u_s) + (Ktt @ u_t)))
    w_t = 2.0 * u_t + u_s
    w_s = 2.0 * u_s + u_t

    # Compute in chunks of 2000 rows to bound peak memory < 40 MB
    def _proj(X_all: np.ndarray, Land: np.ndarray, rbf: float, w_vec: np.ndarray, c_off: float) -> np.ndarray:
        out = np.empty(len(X_all), dtype=np.float64)
        for st in range(0, len(X_all), 2000):
            ed = min(st + 2000, len(X_all))
            d2 = cdist(X_all[st:ed], Land, metric="sqeuclidean")
            K_blk = sum(np.exp(-d2 / (g * rbf)) for g in gammas) / len(gammas)
            out[st:ed] = (K_blk @ w_vec + c_off) / lam
        return out.reshape(-1, 1)

    Bs = u_s[:ori_ns].reshape(-1, 1) if ori_ns <= n else _proj(Xs, S, rbf_s, w_s, const_s)
    Bt = u_t[:ori_nt].reshape(-1, 1) if ori_nt <= n else _proj(Xt, T, rbf_t, w_t, const_t)
    return Bs, Bt


def predict_ksete_pair(
    Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, K: int = 5, seed: int = 0
) -> np.ndarray:
    """Faithful P15 Tong et al. (IEEE TSE 2021, KSETE.m + KHeMap.m)."""
    rng = np.random.RandomState(seed)
    Xs_sm, ys_sm = _simple_smote(Xs, ys, target_ratio=0.85, k=5, seed=seed)
    # Cap extreme source size for spectral decomposition tractability on >1000-row sources
    if len(Xs_sm) > 1000:
        sub = rng.choice(len(Xs_sm), size=1000, replace=False)
        Xs_sm, ys_sm = Xs_sm[sub], ys_sm[sub]

    probs = np.zeros((len(Xt), K), dtype=float)
    ns, ds = Xs_sm.shape
    sub_Xt = _zscore(Xt)
    for i in range(K):
        idx_row = rng.randint(0, ns, size=ns)
        idx_col = rng.randint(0, ds, size=ds)
        sub_Xs = _zscore(Xs_sm[idx_row][:, idx_col])
        sub_ys = ys_sm[idx_row]
        Bs, Bt = _khemap_linear_multikernel(sub_Xs, sub_Xt, rng, max_n=800)
        probs[:, i] = _fit_lr_predict_proba(Bs, sub_ys, Bt, seed=seed + i)
    return np.mean(probs, axis=1)


def predict_cca_plus_pair(
    Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, loc_s: np.ndarray, loc_t: np.ndarray, seed: int = 0
) -> np.ndarray:
    """
    Repaired CCA+ (S1 Critic catch):
    Original Jing et al. (FSE 2015) UMR+CCA+ requires paired rows when n_s != n_t.
    Rather than pairing random unrelated rows (which makes E[Xs^T Xt] = 0), we align
    quantile-matched rows by log(LOC) so CCA receives physically comparable scale strata,
    with UMR zero-padding to unified dimension when feature dims differ.
    """
    Xs_z = _zscore(Xs)
    Xt_z = _zscore(Xt)
    # Quantile-match rows along log(LOC) to avoid E[Xs^T Xt]=0 random-row artifact
    n_min = min(len(Xs_z), len(Xt_z))
    ord_s = np.argsort(loc_s)
    ord_t = np.argsort(loc_t)
    q_idx_s = ord_s[np.linspace(0, len(ord_s) - 1, n_min).astype(int)]
    q_idx_t = ord_t[np.linspace(0, len(ord_t) - 1, n_min).astype(int)]

    n_comp = max(1, min(10, Xs_z.shape[1], Xt_z.shape[1], n_min // 3))
    cca = CCA(n_components=n_comp, max_iter=500)
    cca.fit(Xs_z[q_idx_s], Xt_z[q_idx_t])
    Zs = cca.transform(Xs_z)
    Zt = ((Xt_z - cca._y_mean) / np.where(cca._y_std < 1e-12, 1.0, cca._y_std)) @ cca.y_rotations_
    return _fit_lr_predict_proba(Zs, ys, Zt, seed=seed)


def _icd_low_rank(X: np.ndarray, kernel_type: str, scale: float, med_d2: float, rank: int, rng: np.random.RandomState) -> np.ndarray:
    """
    Spectral-ordered Nystrom / ICD low-rank kernel embedding (S1 Critic L05 fix):
    Projects into orthonormal eigen-basis sorted by descending eigenvalue so coordinates
    are ordered by variance (principal kernel components) rather than random pivot indices.
    """
    n = len(X)
    r = max(2, min(rank, n - 1))
    piv = rng.choice(n, size=r, replace=False) if n > r else np.arange(n)
    Xp = X[piv]
    if kernel_type == "rbf":
        C = np.exp(-cdist(X, Xp, metric="sqeuclidean") / (scale * med_d2))
        W = np.exp(-cdist(Xp, Xp, metric="sqeuclidean") / (scale * med_d2))
    else:
        d = max(X.shape[1], 1)
        C = (X @ Xp.T) / d
        W = (Xp @ Xp.T) / d
    W = 0.5 * (W + W.T)
    vals, vecs = np.linalg.eigh(W)
    vals = np.maximum(vals, 1e-8)
    order = np.argsort(-vals)
    vals, vecs = vals[order], vecs[:, order]
    # Eigen-ordered feature map: C @ V @ diag(1/sqrt(lambda))
    F = C @ vecs @ np.diag(1.0 / np.sqrt(vals))
    # Re-diagonalize F^T F so columns are strictly sorted principal kernel components
    G = F.T @ F
    gv, gU = np.linalg.eigh(0.5 * (G + G.T))
    gord = np.argsort(-gv)
    return F @ gU[:, gord]


def predict_emkca_pair(
    Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, seed: int = 0
) -> np.ndarray:
    """
    Repaired EMKCA (Li et al., IEEE ICSME 2017 / P04; S1 Critic L05 fixes):
      10 base kernels -> principal eigen-ordered low-rank ICD (r=min(60, n-1))
      -> CORAL covariance alignment -> inverse PRE-ALIGNMENT Frobenius distance weights.
    """
    rng = np.random.RandomState(seed)
    Xs_z = _zscore(Xs)
    Xt_z = _zscore(Xt)
    if len(Xs_z) > 1500:
        sub = rng.choice(len(Xs_z), size=1500, replace=False)
        Xs_z, ys = Xs_z[sub], ys[sub]

    sub_s = Xs_z[rng.choice(len(Xs_z), min(300, len(Xs_z)), replace=False)]
    sub_t = Xt_z[rng.choice(len(Xt_z), min(300, len(Xt_z)), replace=False)]
    ds2_sub = cdist(sub_s, sub_s, metric="sqeuclidean")
    dt2_sub = cdist(sub_t, sub_t, metric="sqeuclidean")
    med_s = max(float(np.median(ds2_sub[ds2_sub > 0])), 1e-4)
    med_t = max(float(np.median(dt2_sub[dt2_sub > 0])), 1e-4)
    r = max(2, min(60, len(Xs_z) - 1, len(Xt_z) - 1))

    scales = [2.0 ** k for k in range(-4, 5)]
    probs_list = []
    weights_list = []

    def _coral_align(S_rep: np.ndarray, T_rep: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        d = S_rep.shape[1]
        Cs_raw = np.cov(S_rep, rowvar=False)
        Ct_raw = np.cov(T_rep, rowvar=False)
        # Pre-alignment distribution distance (fixes bug where post-alignment mean diff == 0)
        pre_dist = float(np.linalg.norm(Cs_raw - Ct_raw, "fro") / max(d, 1)) + float(
            np.linalg.norm(np.mean(S_rep, axis=0) - np.mean(T_rep, axis=0))
        )
        Cs = Cs_raw + np.eye(d) * 1.0
        Ct = Ct_raw + np.eye(d) * 1.0
        es, Vs = np.linalg.eigh(Cs)
        et, Vt = np.linalg.eigh(Ct)
        Cs_inv_sqrt = Vs @ np.diag(1.0 / np.sqrt(np.maximum(es, 1e-6))) @ Vs.T
        Ct_sqrt = Vt @ np.diag(np.sqrt(np.maximum(et, 1e-6))) @ Vt.T
        S_c = (S_rep - np.mean(S_rep, axis=0)) @ Cs_inv_sqrt @ Ct_sqrt + np.mean(T_rep, axis=0)
        return S_c, T_rep, pre_dist

    for idx_k in range(len(scales) + 1):
        if idx_k < len(scales):
            sc = scales[idx_k]
            Fs = _icd_low_rank(Xs_z, "rbf", sc, med_s, r, rng)
            Ft = _icd_low_rank(Xt_z, "rbf", sc, med_t, r, rng)
        else:
            Fs = _icd_low_rank(Xs_z, "linear", 1.0, 1.0, r, rng)
            Ft = _icd_low_rank(Xt_z, "linear", 1.0, 1.0, r, rng)

        c_dim = min(Fs.shape[1], Ft.shape[1])
        Fs, Ft = Fs[:, :c_dim], Ft[:, :c_dim]
        Fs_al, Ft_al, pre_dist = _coral_align(Fs, Ft)

        p = _fit_lr_predict_proba(Fs_al, ys, Ft_al, seed=seed + idx_k)
        probs_list.append(p)
        weights_list.append(1.0 / (pre_dist + 1e-3))

    w = np.asarray(weights_list, dtype=float)
    w /= np.sum(w)
    return np.sum(np.vstack(probs_list) * w[:, None], axis=0)


def predict_fedcpdp_hash_multi(
    sources: List[Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]],
    Xt: np.ndarray,
    t_names: Tuple[str, ...],
    hash_dim: int = 1024,
    seed: int = 0,
) -> np.ndarray:
    """
    Diagnostic reproduction of P21 FedCPDP feature hashing (`fed_cpdp.py` L173-199):
    Hashes raw column names into fixed 1024-dim vector; demonstrates empirically how
    column-name hashing behaves under STRICT cross-schema Leave-One-Corpus-Out transfer.
    """
    def _hash_mat(X: np.ndarray, names: Tuple[str, ...]) -> np.ndarray:
        Xz = _zscore(X)
        H = np.zeros((len(X), hash_dim), dtype=np.float32)
        for j, col in enumerate(names):
            # Deterministic equivalent of abs(hash(col)) % hash_dim
            idx = int(hashlib.md5(col.encode("utf-8")).hexdigest(), 16) % hash_dim
            H[:, idx] += Xz[:, j]
        return H

    Xs_all = np.vstack([_hash_mat(X, nm) for X, _, nm in sources])
    ys_all = np.concatenate([y for _, y, _ in sources])
    Ht = _hash_mat(Xt, t_names)
    return _fit_lr_predict_proba(Xs_all, ys_all, Ht, seed=seed)
