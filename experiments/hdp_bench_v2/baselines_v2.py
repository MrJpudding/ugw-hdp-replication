"""
Unified v2 baseline & Loop-01 frozen anchor wrapper for loop-02-adaptive-gw-hybrid-hdp.

S1 Critic Fixes Applied (C1, C6):
  - Tie-preserving ManualDown (rankdata(eff, method='average')/n), ManualUp (rankdata(-eff, method='average')/n),
    and tie-preserving ONE (never breaks LOC ties by CSV row order!).
  - apply_eaz_v2 matches Loop 01 apply_eaz exactly (only min-max stretches if score outside [0,1]).
  - Adds Loop01_FUGW_Unweighted alongside Loop01_PureGW_Unweighted so SafeGate & Anchor are independently testable.
  - EA-Z(Loop01_PureGW) wraps p_gw_sg (Loop01_PureGW) consistently.
Zero target labels are EVER passed to any method below.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import rankdata

V1_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\experiments\hdp_bench")
if str(V1_DIR) not in sys.path:
    sys.path.insert(0, str(V1_DIR))

import baselines as B1
import candidates as C1
import run_s5_refined_audit as S5_1


def apply_eaz_v2(scores: np.ndarray, loc: np.ndarray, zeta: float = 0.05) -> np.ndarray:
    """Continuous-safe EA-Z (Guo et al., EASE 2024): matches Loop 01 apply_eaz with 1e-6 floor."""
    p = np.asarray(scores, dtype=float)
    if float(np.min(p)) < 0.0 or float(np.max(p)) > 1.0:
        lo, hi = float(np.min(p)), float(np.max(p))
        p = (p - lo) / (hi - lo) if hi - lo > 1e-12 else np.full_like(p, 0.5)
    p_prime = p * (1.0 - zeta) + zeta
    eff = np.maximum(np.asarray(loc, dtype=float), 1e-6)
    return p_prime / eff


def predict_manual_down_tie_safe(loc: np.ndarray) -> np.ndarray:
    """Tie-preserving ManualDown in [0, 1] (zero row-order tie leakage)."""
    eff = np.maximum(np.asarray(loc, dtype=float), 1e-6)
    return rankdata(eff, method="average") / float(len(eff))


def predict_manual_up_tie_safe(loc: np.ndarray) -> np.ndarray:
    """Tie-preserving ManualUp in [0, 1] (zero row-order tie leakage)."""
    eff = np.maximum(np.asarray(loc, dtype=float), 1e-6)
    return rankdata(-eff, method="average") / float(len(eff))


def predict_one_tie_safe(loc: np.ndarray, exclude_pct: float = 0.20) -> np.ndarray:
    """
    Tie-preserving MATTER Algorithm 1 (Liu et al., SCP 2024):
    Split into E (largest modules accounting for top exclude_pct total LOC) and R (remaining).
    Assign tie-preserving descending LOC rank inside R (>0.5) and inside E (<=0.5).
    """
    eff = np.maximum(np.asarray(loc, dtype=float), 1e-6)
    n = len(eff)
    order_desc = np.argsort(-eff, kind="mergesort")
    cum = np.cumsum(eff[order_desc])
    thresh_loc = exclude_pct * float(np.sum(eff))
    n_e = int(np.searchsorted(cum, thresh_loc, side="left")) + 1
    n_e = min(max(n_e, 1), max(n - 1, 1))
    # Cut strictly on unique value boundary to avoid arbitrary tie splitting when possible
    e_cutoff_val = eff[order_desc[n_e - 1]]
    in_e = eff > e_cutoff_val
    if int(np.sum(in_e)) == 0:
        in_e[order_desc[:n_e]] = True
    in_r = ~in_e
    scores = np.zeros(n, dtype=float)
    if np.any(in_r):
        scores[in_r] = 0.5 + 0.5 * (rankdata(eff[in_r], method="average") / float(np.sum(in_r)))
    if np.any(in_e):
        scores[in_e] = 0.5 * (rankdata(eff[in_e], method="average") / float(np.sum(in_e)))
    return scores


def predict_unsupervised_suite(
    Xt: np.ndarray, loc_t: np.ndarray, seeds: List[int] = [0, 1, 2, 3, 4]
) -> Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Return dict: method_name -> (scores, probs_or_None) for all unsupervised controls."""
    out: Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]] = {}
    eff = np.maximum(np.asarray(loc_t, dtype=float), 1e-6)

    s_one = predict_one_tie_safe(eff)
    s_md = predict_manual_down_tie_safe(eff)
    s_mu = predict_manual_up_tie_safe(eff)
    s_zsum = B1.predict_z_sum(Xt)
    s_rzsum = B1.predict_resid_z_sum(Xt, eff)

    out["ONE"] = (s_one, None)
    out["ManualDown"] = (s_md, None)
    out["ManualUp"] = (s_mu, None)
    out["Z-Sum"] = (s_zsum, None)
    out["Resid-Z-Sum"] = (s_rzsum, None)

    clami_runs = [B1.predict_clami(Xt, seed=sd) for sd in seeds]
    p_clami = np.mean(clami_runs, axis=0)
    out["CLAMI"] = (p_clami, p_clami)

    out["EA-Z(ManualDown)"] = (apply_eaz_v2(s_md, eff, zeta=0.05), None)
    out["EA-Z(Z-Sum)"] = (apply_eaz_v2(s_zsum, eff, zeta=0.05), None)
    out["EA-Z(CLAMI)"] = (apply_eaz_v2(p_clami, eff, zeta=0.05), None)
    return out


def predict_loop01_frozen_anchors(
    src_views: List[Tuple[S5_1.RankGaussView, np.ndarray, str]],
    tv: S5_1.RankGaussView,
    loc_t: np.ndarray,
) -> Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """
    Exact Loop 01 frozen SOTA anchors (2x2 Anchor x SafeGate factorial cleanly separated):
      - Loop01_SafeGate-FUGW: verbatim frozen S5-Refined primary system
      - Loop01_FUGW_Unweighted: LOC-anchored FUGW without SafeGate wrapper
      - Loop01_PureGW: verbatim Ab2_PureGW (unanchored GW + SafeGate)
      - Loop01_PureGW_Unweighted: parsimonious unweighted PureGW mean (no SafeGate wrapper)
      - EA-Z(Loop01_PureGW): effort-aware control on Loop01_PureGW
    """
    p_loc = S5_1._cal_loc_lr(src_views, tv)
    per_fugw = [
        S5_1._fugw_rg_expert(sv, ys, tv, use_anchor=True, use_disc_shrink=True, use_joint_loc=True)
        for sv, ys, _ in src_views
    ]
    p_fugw_sg, _ = C1.apply_idea03_safegate(per_fugw, p_loc, tau0=0.20)
    p_fugw_mean = np.mean(per_fugw, axis=0)

    per_gw = [
        S5_1._fugw_rg_expert(sv, ys, tv, use_anchor=False, use_disc_shrink=True, use_joint_loc=True)
        for sv, ys, _ in src_views
    ]
    p_gw_sg, _ = C1.apply_idea03_safegate(per_gw, p_loc, tau0=0.20)
    p_gw_mean = np.mean(per_gw, axis=0)

    eff = np.maximum(np.asarray(loc_t, dtype=float), 1e-6)
    return {
        "Loop01_SafeGate-FUGW": (p_fugw_sg, p_fugw_sg),
        "Loop01_FUGW_Unweighted": (p_fugw_mean, p_fugw_mean),
        "Loop01_PureGW": (p_gw_sg, p_gw_sg),
        "Loop01_PureGW_Unweighted": (p_gw_mean, p_gw_mean),
        "EA-Z(Loop01_PureGW)": (apply_eaz_v2(p_gw_sg, eff, zeta=0.05), None),
    }


def predict_supervised_hdp_anchors(
    sources: List[Tuple[np.ndarray, np.ndarray, np.ndarray, str]],
    Xt: np.ndarray,
    loc_t: np.ndarray,
    *,
    include_heavy_kernels: bool = True,
    seeds: List[int] = [0, 1, 2, 3, 4],
) -> Tuple[Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]], Dict[str, float]]:
    """
    Reproduce published cross-schema HDP anchors: HDP-KS, CCA+(LOC-align), and
    (for static targets n <= 16000) KSETE & EMKCA.
    """
    preds: Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]] = {}
    covs: Dict[str, float] = {}
    n_src = len(sources)
    eff_t = np.maximum(np.asarray(loc_t, dtype=float), 1e-6)

    ks_ps = []
    for Xs, ys, _, _ in sources:
        p = B1.predict_hdp_ks_pair(Xs, ys, Xt)
        if p is not None:
            ks_ps.append(p)
    covs["HDP-KS"] = len(ks_ps) / max(n_src, 1)
    if ks_ps:
        p_ks = np.mean(ks_ps, axis=0)
        preds["HDP-KS"] = (p_ks, p_ks)
    else:
        preds["HDP-KS"] = (np.full(len(Xt), 0.5, dtype=float), np.full(len(Xt), 0.5, dtype=float))

    cca_ps = []
    for Xs, ys, locs, _ in sources:
        p = B1.predict_cca_plus_pair(Xs, ys, Xt, loc_s=np.maximum(locs, 1e-6), loc_t=eff_t)
        if p is not None:
            cca_ps.append(p)
    covs["CCA+(LOC-align)"] = len(cca_ps) / max(n_src, 1)
    p_cca = np.mean(cca_ps, axis=0) if cca_ps else np.full(len(Xt), 0.5, dtype=float)
    preds["CCA+(LOC-align)"] = (p_cca, p_cca)

    if include_heavy_kernels and len(Xt) <= 16000:
        ksete_ps = []
        for Xs, ys, _, _ in sources:
            seed_ps = []
            for sd in seeds:
                p = B1.predict_ksete_pair(Xs, ys, Xt, seed=sd)
                if p is not None:
                    seed_ps.append(p)
            if seed_ps:
                ksete_ps.append(np.mean(seed_ps, axis=0))
        covs["KSETE"] = len(ksete_ps) / max(n_src, 1)
        p_ks_e = np.mean(ksete_ps, axis=0) if ksete_ps else np.full(len(Xt), 0.5, dtype=float)
        preds["KSETE"] = (p_ks_e, p_ks_e)

        emk_ps = []
        for Xs, ys, _, _ in sources:
            seed_ps = []
            for sd in seeds:
                p = B1.predict_emkca_pair(Xs, ys, Xt, seed=sd)
                if p is not None:
                    seed_ps.append(p)
            if seed_ps:
                emk_ps.append(np.mean(seed_ps, axis=0))
        covs["EMKCA"] = len(emk_ps) / max(n_src, 1)
        p_emk = np.mean(emk_ps, axis=0) if emk_ps else np.full(len(Xt), 0.5, dtype=float)
        preds["EMKCA"] = (p_emk, p_emk)

    return preds, covs
