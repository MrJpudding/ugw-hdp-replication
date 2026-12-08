"""
Paired statistical audit engine for loop-02-adaptive-gw-hybrid-hdp.

Built-in from S0:
  - Exact two-sided paired sign-flip permutation test (N <= 16 exact; N > 16 20,000 MC)
  - 5,000-resample unit-level bootstrap 95% CI
  - Non-parametric Cliff's delta
  - Step-down Holm-Bonferroni correction across baseline families
  - Metric-specific tie tolerance: 0.002 for eIFA, 0.005 for all other metrics
"""
from __future__ import annotations

import itertools
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

LOWER_IS_BETTER = {"Brier", "ECE", "eIFA", "IFA"}
TIE_TOL_BY_METRIC = {"eIFA": 0.002}
DEFAULT_TIE_TOL = 0.005


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a[:, None] - b[None, :]
    n = len(a) * len(b)
    if n == 0:
        return float("nan")
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / n)


def paired_sign_flip_pvalue(diffs: np.ndarray, n_mc: int = 20000, seed: int = 20261207) -> float:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(float(np.mean(d)))
    if obs < 1e-15:
        return 1.0
    if n <= 16:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=float)
        means = np.abs(signs @ d) / n
        return float(np.mean(means >= obs - 1e-12))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_mc, n))
    means = np.abs(signs @ d) / n
    return float((1 + np.sum(means >= obs - 1e-12)) / (n_mc + 1))


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 5000, seed: int = 20261207) -> Tuple[float, float]:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(d[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort([1.0 if np.isnan(p) else p for p in pvals])
    adj = [float("nan")] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        p = pvals[idx]
        if np.isnan(p):
            adj[idx] = float("nan")
        else:
            val = min(1.0, p * (m - rank))
            running_max = max(running_max, val)
            adj[idx] = running_max
    return adj


def compare_methods(
    df: pd.DataFrame,
    cand_method: str,
    baselines: List[str],
    metrics: List[str],
    unit_col: str = "unit_id",
) -> pd.DataFrame:
    """Compare cand_method vs each baseline across metrics, with Holm-Bonferroni per metric."""
    sub_c = df[df["method"] == cand_method].set_index(unit_col)
    rows = []
    for metric in metrics:
        lower = metric in LOWER_IS_BETTER
        tol = TIE_TOL_BY_METRIC.get(metric, DEFAULT_TIE_TOL)
        metric_rows = []
        for base in baselines:
            sub_b = df[df["method"] == base].set_index(unit_col)
            common = sub_c.index.intersection(sub_b.index)
            if len(common) == 0:
                continue
            vc = sub_c.loc[common, metric].to_numpy(dtype=float)
            vb = sub_b.loc[common, metric].to_numpy(dtype=float)
            valid = (~np.isnan(vc)) & (~np.isnan(vb))
            vc, vb = vc[valid], vb[valid]
            if len(vc) == 0:
                continue
            # Positive gain = candidate better than baseline
            gains = (vb - vc) if lower else (vc - vb)
            raw_delta = float(np.mean(vc - vb))
            gain_mean = float(np.mean(gains))
            wins = int(np.sum(gains > tol))
            losses = int(np.sum(gains < -tol))
            ties = int(len(gains) - wins - losses)
            pval = paired_sign_flip_pvalue(gains)
            ci_lo, ci_hi = bootstrap_ci(gains)
            cdelta = cliffs_delta(vb, vc) if lower else cliffs_delta(vc, vb)
            metric_rows.append(
                {
                    "candidate": cand_method,
                    "baseline": base,
                    "metric": metric,
                    "n_units": int(len(vc)),
                    "cand_mean": float(np.mean(vc)),
                    "base_mean": float(np.mean(vb)),
                    "raw_diff": raw_delta,
                    "gain_mean": gain_mean,
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "cliffs_delta": cdelta,
                    "ci95_lo": ci_lo,
                    "ci95_hi": ci_hi,
                    "p_raw": pval,
                }
            )
        p_adj = holm_bonferroni([r["p_raw"] for r in metric_rows])
        for r, ph in zip(metric_rows, p_adj):
            r["p_holm"] = ph
        rows.extend(metric_rows)
    return pd.DataFrame(rows)
