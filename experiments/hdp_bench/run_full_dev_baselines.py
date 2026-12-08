"""
S3-Full Dev Grid Baseline Runner (31 independent units, 5 seeds, 14 baselines).
Strictly cross-corpus (C_S != C_T), zero target labels, parallelized across 6 CPU cores.
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

# Prevent BLAS thread oversubscription inside multiprocessing workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import ks_2samp
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import baselines as B
import data_loader as DL
import metrics as M

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp")
EXP_DIR = LOOP_DIR / "03_experiments" / "s3_full_dev"
EXP_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]


def _hdp_ks_match_once(Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, tau: float = 0.05):
    gr = B._gain_ratio_scores(Xs, ys)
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
    ms, mt = [], []
    for r, c in zip(row_ind, col_ind):
        if weights[r, c] > tau:
            ms.append(src_idx[r])
            mt.append(c)
    if not ms:
        return None
    scaler = StandardScaler()
    Xs_m = scaler.fit_transform(Xs[:, ms])
    Xt_m = scaler.transform(Xt[:, mt])
    return Xs_m, Xt_m


def _cca_transform_once(Xs: np.ndarray, Xt: np.ndarray, loc_s: np.ndarray, loc_t: np.ndarray):
    Xs_z = B._zscore(Xs)
    Xt_z = B._zscore(Xt)
    n_min = min(len(Xs_z), len(Xt_z))
    ord_s = np.argsort(loc_s)
    ord_t = np.argsort(loc_t)
    q_idx_s = ord_s[np.linspace(0, len(ord_s) - 1, n_min).astype(int)]
    q_idx_t = ord_t[np.linspace(0, len(ord_t) - 1, n_min).astype(int)]
    n_comp = max(1, min(10, Xs_z.shape[1], Xt_z.shape[1], max(1, n_min // 3)))
    cca = CCA(n_components=n_comp, max_iter=500)
    cca.fit(Xs_z[q_idx_s], Xt_z[q_idx_t])
    Zs = cca.transform(Xs_z)
    Zt = ((Xt_z - cca._y_mean) / np.where(cca._y_std < 1e-12, 1.0, cca._y_std)) @ cca.y_rotations_
    return Zs, Zt


def _eval_one_target(t_name: str) -> Tuple[str, float, List[Dict]]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    pool = DL.load_dev_pool(subset_only=False)
    target = pool[t_name]
    sources = DL.get_cross_corpus_sources(target, pool)

    rows: List[Dict] = []

    def _rec(method: str, scores: np.ndarray, probs: np.ndarray | None, cov: float = 1.0) -> None:
        res = M.evaluate_all(target.y, scores, target.loc, probs=probs)
        rows.append(
            {
                "method": method,
                "corpus": target.corpus,
                "unit_id": t_name,
                "n": len(target.y),
                "d": target.X.shape[1],
                "fingerprint": target.fingerprint,
                "coverage": cov,
                **res,
            }
        )

    # 1. Deterministic Unsupervised / Size / Generic Controls
    s_one = B.predict_one(target.loc)
    s_md = B.predict_manual_down(target.loc)
    s_mu = B.predict_manual_up(target.loc)
    s_zs = B.predict_z_sum(target.X)
    s_rzs = B.predict_resid_z_sum(target.X, target.loc)
    _rec("ONE", s_one, None)
    _rec("ManualDown", s_md, None)
    _rec("ManualUp", s_mu, None)
    _rec("Z-Sum", s_zs, None)
    _rec("Resid-Z-Sum", s_rzs, None)
    _rec("EA-Z(ManualDown)", B.apply_eaz(s_md, target.loc), None)
    _rec("EA-Z(Z-Sum)", B.apply_eaz(s_zs, target.loc), None)

    # 2. CLAMI + EA-Z(CLAMI) across 5 seeds
    p_clami_s = [B.predict_clami(target.X, seed=sd) for sd in SEEDS]
    p_clami = np.mean(p_clami_s, axis=0)
    _rec("CLAMI", p_clami, p_clami)
    _rec("EA-Z(CLAMI)", B.apply_eaz(p_clami, target.loc), None)

    # 3. HDP-KS (precompute deterministic KS matching once per source, LR across 5 seeds)
    ks_preds = []
    feasible_cnt = 0
    for src in sources:
        matched = _hdp_ks_match_once(src.X, src.y, target.X, tau=0.05)
        if matched is None:
            continue
        feasible_cnt += 1
        Xs_m, Xt_m = matched
        p_sd = [B._fit_lr_predict_proba(Xs_m, src.y, Xt_m, seed=sd) for sd in SEEDS]
        ks_preds.append(np.mean(p_sd, axis=0))
    cov_ks = feasible_cnt / max(len(sources), 1)
    if ks_preds:
        p_ks = np.mean(ks_preds, axis=0)
        _rec("HDP-KS", p_ks, p_ks, cov=cov_ks)
    else:
        # Honest abstention -> NaN metrics except coverage=0.0
        rows.append(
            {
                "method": "HDP-KS",
                "corpus": target.corpus,
                "unit_id": t_name,
                "n": len(target.y),
                "d": target.X.shape[1],
                "fingerprint": target.fingerprint,
                "coverage": 0.0,
            }
        )

    # 4. CCA+(LOC-align) (precompute CCA once per source, LR across 5 seeds)
    cca_preds = []
    for src in sources:
        Zs, Zt = _cca_transform_once(src.X, target.X, src.loc, target.loc)
        p_sd = [B._fit_lr_predict_proba(Zs, src.y, Zt, seed=sd) for sd in SEEDS]
        cca_preds.append(np.mean(p_sd, axis=0))
    p_cca = np.mean(cca_preds, axis=0)
    _rec("CCA+(LOC-align)", p_cca, p_cca)

    # 5. KSETE (5 seeds across all cross-corpus sources)
    ksete_seed_preds = []
    for sd in SEEDS:
        ps = [B.predict_ksete_pair(src.X, src.y, target.X, K=5, seed=sd) for src in sources]
        ksete_seed_preds.append(np.mean(ps, axis=0))
    p_ksete = np.mean(ksete_seed_preds, axis=0)
    _rec("KSETE", p_ksete, p_ksete)

    # 6. EMKCA (5 seeds across all cross-corpus sources)
    emkca_seed_preds = []
    for sd in SEEDS:
        ps = [B.predict_emkca_pair(src.X, src.y, target.X, seed=sd) for src in sources]
        emkca_seed_preds.append(np.mean(ps, axis=0))
    p_emkca = np.mean(emkca_seed_preds, axis=0)
    _rec("EMKCA", p_emkca, p_emkca)

    # 7. FedCPDP-Hash (strict cross-schema diagnostic, 5 seeds)
    # Cap huge sources to 2000 rows per source so stacked hash matrix stays fast and balanced
    src_tuples = []
    rng_f = np.random.RandomState(42)
    for src in sources:
        if len(src.y) > 2000:
            idx = rng_f.choice(len(src.y), size=2000, replace=False)
            src_tuples.append((src.X[idx], src.y[idx], src.feature_names))
        else:
            src_tuples.append((src.X, src.y, src.feature_names))
    fed_preds = [B.predict_fedcpdp_hash_multi(src_tuples, target.X, target.feature_names, seed=sd) for sd in SEEDS]
    p_fed = np.mean(fed_preds, axis=0)
    _rec("FedCPDP-Hash", p_fed, p_fed)

    return t_name, time.time() - t0, rows


def main() -> None:
    t_all = time.time()
    pool = DL.load_dev_pool(subset_only=False)
    # Schedule largest units first for optimal multi-core load balancing
    ordered_names = sorted(pool.keys(), key=lambda k: -len(pool[k].y))
    print(f"Launching S3-Full Baselines on {len(ordered_names)} units (6 workers, 5 seeds)...")

    all_rows: List[Dict] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_eval_one_target, name): name for name in ordered_names}
        done_cnt = 0
        for fut in as_completed(futs):
            t_name, dt, rows = fut.result()
            all_rows.extend(rows)
            done_cnt += 1
            print(f"  [{done_cnt:2d}/{len(ordered_names)}] {t_name:12s} done in {dt:5.1f}s", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(EXP_DIR / "full_dev_baselines_unit_metrics.csv", index=False)

    cols_show = ["coverage", "MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier", "ECE"]
    summ = df.groupby("method", sort=False)[cols_show].mean()
    summ["SplineLRT_SigPos"] = (
        df.assign(sig=(df["SizeCtrl_Coef"] > 0) & (df["SizeCtrl_Pval"] < 0.05))
        .groupby("method", sort=False)["sig"].mean()
    )
    summ["Worst_MCC_SNM"] = df.groupby("method", sort=False)["MCC_SNM"].min()
    summ["Med_ROI_SSC"] = df.groupby("method", sort=False)["ROI_SSC"].median()
    summ["ValidUnits"] = df.groupby("method", sort=False)["MCC_SNM"].count()

    md = [
        "# S3-Full Dev Grid Baseline Report (31 Independent Units, 5 Seeds)",
        "",
        f"- Total elapsed: `{time.time() - t_all:.1f}s` | Corpora: 5 legacy static schemas (AEEEM 4, NASA 10 incl. KC1[D'], PROMISE 11 incl. redktor/skarbonka, ReLink 2, SOFTLAB 4).",
        "",
        summ.round(4).to_markdown(),
        "",
    ]
    (EXP_DIR / "full_dev_baselines_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n=== S3-FULL BASELINES SUMMARY (31 units, {time.time()-t_all:.1f}s) ===")
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
