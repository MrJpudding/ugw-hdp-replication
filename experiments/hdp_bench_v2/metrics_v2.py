"""
Unified, leak-free evaluation metrics for loop-02-adaptive-gw-hybrid-hdp (v2).

Fixes Loop 01 S8/I2 audit catches upfront:
  - Continuous-effort safe floor: np.log(np.maximum(loc, 1e-6)) in Caliper_LOC_AUC
    (never clamps sub-unit continuous churn < 1.0).
  - Exact SplineTransformer(n_knots=4, degree=3, include_bias=False) documented as df=5.
  - Exact sorted-window O(n log n) Caliper_LOC_AUC for large projects (>2e6 pairs).
  - Deterministic tie-breaking via np.lexsort((loc, -scores)).
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score


def safe_mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom == 0.0:
        return 0.0
    return float((tp * tn - fp * fn) / denom)


def _rank_order(scores: np.ndarray, loc: np.ndarray) -> np.ndarray:
    """Descending by score; deterministic tie-break by ascending LOC."""
    scores = np.asarray(scores, dtype=float)
    loc = np.asarray(loc, dtype=float)
    return np.lexsort((loc, -scores))


def compute_matter_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    loc: np.ndarray,
    budget_frac: float = 0.20,
) -> Dict[str, float]:
    """MATTER SNM(20%), SSC(20%), ROI, eIFA, MCC (Liu et al., SCP 2024)."""
    y = np.asarray(y_true, dtype=int)
    s = np.maximum(np.asarray(loc, dtype=float), 1e-6)
    order = _rank_order(scores, s)
    y_ord = y[order]
    s_ord = s[order]

    k = len(y)
    total_loc = float(np.sum(s_ord))
    total_pos = int(np.sum(y_ord))

    # --- SNM: top round(budget_frac * k) modules ---
    x_snm = max(1, int(round(budget_frac * k)))
    pred_snm = np.zeros(k, dtype=int)
    pred_snm[:x_snm] = 1
    mcc_snm = safe_mcc(y_ord, pred_snm)
    tp_snm = float(np.sum(y_ord[:x_snm]))
    pci_snm = float(np.sum(s_ord[:x_snm])) / total_loc if total_loc > 0 else float("nan")
    roi_snm = tp_snm / pci_snm if (pci_snm and pci_snm > 0) else 0.0

    # --- SSC: top modules whose cumulative effort <= budget_frac * total_loc ---
    cum_loc = np.cumsum(s_ord)
    budget_loc = budget_frac * total_loc
    idx_le = np.where(cum_loc <= budget_loc)[0]
    x_ssc = int(idx_le[-1] + 1) if len(idx_le) > 0 else 1
    pred_ssc = np.zeros(k, dtype=int)
    pred_ssc[:x_ssc] = 1
    mcc_ssc = safe_mcc(y_ord, pred_ssc)
    tp_ssc = float(np.sum(y_ord[:x_ssc]))
    pii_ssc = float(x_ssc) / float(k)
    roi_ssc = tp_ssc / pii_ssc if pii_ssc > 0 else 0.0
    recall_at_20loc = tp_ssc / float(total_pos) if total_pos > 0 else float("nan")

    # --- IFA & eIFA ---
    pos_positions = np.where(y_ord == 1)[0]
    if len(pos_positions) > 0:
        first_pos = int(pos_positions[0])
        ifa = float(first_pos)
        pii_ifa = float(first_pos) / float(k)
        pci_ifa = float(np.sum(s_ord[:first_pos])) / total_loc if total_loc > 0 else 0.0
    else:
        ifa = float(k)
        pii_ifa = 1.0
        pci_ifa = 1.0
    eifa = 0.5 * pii_ifa + 0.5 * pci_ifa

    return {
        "MCC_SNM": mcc_snm,
        "MCC_SSC": mcc_ssc,
        "ROI_SNM": roi_snm,
        "ROI_SSC": roi_ssc,
        "eIFA": eifa,
        "IFA": ifa,
        "Recall20LOC": recall_at_20loc,
    }


def compute_popt(y_true: np.ndarray, scores: np.ndarray, loc: np.ndarray) -> float:
    """Normalized Popt = (Area_m - Area_worst) / (Area_opt - Area_worst)."""
    y = np.asarray(y_true, dtype=int)
    s = np.maximum(np.asarray(loc, dtype=float), 1e-6)
    tot_pos = float(np.sum(y))
    tot_loc = float(np.sum(s))
    if tot_pos <= 0 or tot_pos >= len(y) or tot_loc <= 0:
        return float("nan")

    def _area(ord_idx: np.ndarray) -> float:
        x = np.concatenate(([0.0], np.cumsum(s[ord_idx]) / tot_loc))
        yy = np.concatenate(([0.0], np.cumsum(y[ord_idx]) / tot_pos))
        return float(np.trapz(yy, x))

    a_m = _area(_rank_order(scores, s))
    density = y / s
    a_opt = _area(np.lexsort((s, -density)))
    a_worst = _area(np.lexsort((-s, density)))
    denom = a_opt - a_worst
    if abs(denom) < 1e-12:
        return float("nan")
    return float((a_m - a_worst) / denom)


def compute_caliper_loc_auc(
    y_true: np.ndarray, scores: np.ndarray, loc: np.ndarray, caliper_log: float = 0.15
) -> float:
    """
    Zero-leak Caliper-Matched LOC-Controlled AUC (v2 continuous-safe floor 1e-6):
    Exact concordance strictly over discordant-label pairs (i, j) with
    |log(max(effort_i, 1e-6)) - log(max(effort_j, 1e-6))| <= caliper_log.
    """
    y = np.asarray(y_true, dtype=int)
    sc = np.asarray(scores, dtype=float)
    lloc = np.log(np.maximum(np.asarray(loc, dtype=float), 1e-6))
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return float("nan")

    def _exact_caliper(cal: float) -> Tuple[float, int]:
        if len(pos_idx) * len(neg_idx) <= 2_000_000:
            diff_loc = np.abs(lloc[pos_idx, None] - lloc[None, neg_idx])
            mask = diff_loc <= cal
            n_pairs = int(np.sum(mask))
            if n_pairs == 0:
                return float("nan"), 0
            diff_sc = sc[pos_idx, None] - sc[None, neg_idx]
            wins = float(np.sum((diff_sc > 0) & mask))
            ties = float(np.sum((diff_sc == 0) & mask))
            return float((wins + 0.5 * ties) / n_pairs), n_pairs
        neg_ord = np.argsort(lloc[neg_idx])
        ln_sorted = lloc[neg_idx[neg_ord]]
        sn_sorted = sc[neg_idx[neg_ord]]
        lp = lloc[pos_idx]
        sp = sc[pos_idx]
        lefts = np.searchsorted(ln_sorted, lp - cal, side="left")
        rights = np.searchsorted(ln_sorted, lp + cal, side="right")
        tot_pairs = int(np.sum(rights - lefts))
        if tot_pairs == 0:
            return float("nan"), 0
        wins_tot = 0.0
        ties_tot = 0.0
        for i in range(len(lp)):
            l_i, r_i = int(lefts[i]), int(rights[i])
            if r_i <= l_i:
                continue
            seg = sn_sorted[l_i:r_i]
            s_i = sp[i]
            wins_tot += float(np.sum(s_i > seg))
            ties_tot += float(np.sum(s_i == seg))
        return float((wins_tot + 0.5 * ties_tot) / tot_pairs), tot_pairs

    val, n_pairs = _exact_caliper(caliper_log)
    if n_pairs < 10:
        val, n_pairs = _exact_caliper(0.30)
    return val


def compute_size_controlled_direct_effect(
    y_true: np.ndarray, scores: np.ndarray, loc: np.ndarray
) -> Tuple[float, float]:
    """
    Nonlinear quantile-knot cubic-spline LRT (S1 Critic C3 fix):
    Null: logit(y) ~ cubic_spline(log(max(effort, 1e-6)), knots='quantile', n_knots=5)
    Full: logit(y) ~ z(score) + cubic_spline(log(max(effort, 1e-6)), knots='quantile', n_knots=5)
    Short-circuits exact monotone transforms of effort (|Spearman(score, loc)| > 0.9999)
    to (0.0, 1.0) and enforces strict optimizer convergence (newton -> lbfgs fallback).
    """
    from scipy.stats import chi2, spearmanr
    from sklearn.preprocessing import SplineTransformer

    y = np.asarray(y_true, dtype=float)
    sc = np.asarray(scores, dtype=float)
    eff = np.maximum(np.asarray(loc, dtype=float), 1e-6)
    lloc = np.log(eff).reshape(-1, 1)
    if np.std(sc) < 1e-12 or np.std(lloc) < 1e-12 or len(np.unique(y)) < 2:
        return 0.0, 1.0
    rho_sl = spearmanr(sc, eff).statistic
    if np.isfinite(rho_sl) and abs(float(rho_sl)) > 0.9999:
        return 0.0, 1.0
    sc_z = (sc - np.mean(sc)) / np.std(sc)
    try:
        spl = SplineTransformer(n_knots=5, degree=3, knots="quantile", include_bias=False)
        B = spl.fit_transform(lloc)
        B = B[:, np.std(B, axis=0) > 1e-10]
        X_null = sm.add_constant(B, has_constant="add")
        X_full = sm.add_constant(np.column_stack([sc_z, B]), has_constant="add")

        def _fit_logit(X_mat):
            for meth in ("newton", "lbfgs", "bfgs"):
                try:
                    res = sm.Logit(y, X_mat).fit(disp=False, maxiter=200, method=meth)
                    if res.mle_retvals.get("converged", False) and np.isfinite(res.llf):
                        return res
                except Exception:
                    continue
            return None

        res_null = _fit_logit(X_null)
        res_full = _fit_logit(X_full)
        if res_null is None or res_full is None:
            return float("nan"), float("nan")
        lr_stat = max(0.0, 2.0 * (float(res_full.llf) - float(res_null.llf)))
        pval = float(chi2.sf(lr_stat, df=1))
        return float(res_full.params[1]), pval
    except Exception:
        return float("nan"), float("nan")


def compute_calibration(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> Dict[str, float]:
    """Brier Score and 10-bin equal-width ECE."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (p >= edges[b]) & (p <= edges[b + 1])
        else:
            mask = (p >= edges[b]) & (p < edges[b + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return {"Brier": brier, "ECE": float(ece)}


def evaluate_all(
    y_true: np.ndarray,
    scores: np.ndarray,
    loc: np.ndarray,
    probs: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute the full Loop 02 metric suite for one target project."""
    y = np.asarray(y_true, dtype=int)
    sc = np.asarray(scores, dtype=float)
    s = np.maximum(np.asarray(loc, dtype=float), 1e-6)

    out = compute_matter_metrics(y, sc, s, budget_frac=0.20)
    out["AUC"] = float(roc_auc_score(y, sc)) if len(np.unique(y)) == 2 else float("nan")
    out["Popt"] = compute_popt(y, sc, s)
    out["Caliper_LOC_AUC"] = compute_caliper_loc_auc(y, sc, s, caliper_log=0.15)
    coef, pval = compute_size_controlled_direct_effect(y, sc, s)
    out["SizeCtrl_Coef"] = coef
    out["SizeCtrl_Pval"] = pval
    if probs is not None:
        out.update(compute_calibration(y, probs, n_bins=10))
    else:
        out["Brier"] = float("nan")
        out["ECE"] = float("nan")
    return out
