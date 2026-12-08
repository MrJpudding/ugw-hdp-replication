"""
S4 Trace Diagnostic:
  1. Compare total-logit cross-source Spearman consensus vs LOC-deconfounded RESIDUAL-logit consensus
     across 31 Full Dev units + 3 Track B JIT Dev units.
  2. Inspect lloc_z extreme tail leverage on Track A & Track B JIT (explaining eIFA=0.32 on JIT).
  3. Inspect SOFTLAB / redktor / Apache / PC4 per-unit feature-residual signal.
Strictly Dev-only (zero Held-Out data).
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import candidates as C
import data_loader as DL
import run_full_dev_candidates as RFC


def deconfound_logit(probs: np.ndarray, loc: np.ndarray) -> np.ndarray:
    eta = logit(np.clip(probs, 1e-4, 1.0 - 1e-4))
    lloc = np.log1p(np.maximum(loc, 1.0)).reshape(-1, 1)
    B = SplineTransformer(n_knots=4, degree=3, include_bias=False).fit_transform(lloc)
    reg = Ridge(alpha=1.0).fit(B, eta)
    return eta - reg.predict(B)


def peer_corr_mean(mat_list: list[np.ndarray]) -> float:
    S = len(mat_list)
    if S < 2:
        return 0.0
    cs = []
    for i in range(S):
        for j in range(i + 1, S):
            c = spearmanr(mat_list[i], mat_list[j]).statistic
            cs.append(0.0 if np.isnan(c) else float(c))
    return float(np.mean(cs))


def main() -> None:
    pool = DL.load_dev_pool(subset_only=False)
    views = {k: C.build_deconfounded_view(ds.X, ds.loc) for k, ds in pool.items()}

    # Inspect representative units including problem cases + strong cases
    check_units = ["redktor", "Apache", "PC4", "PC1", "ar1", "ar6", "EQ", "PDE", "ant-1.7", "camel-1.6"]
    print("=== 1. TOTAL-PROB vs RESIDUAL-LOGIT CROSS-SOURCE CONSENSUS (FUGW_v2) ===")
    print(f"{'Unit':12s} | {'Corpus':8s} | {'max_lloc_z':10s} | {'TotalCorr':9s} | {'ResidCorr':9s} | {'ResidPosFrac':12s}")
    for name in check_units:
        ds = pool[name]
        tv = views[name]
        srcs = DL.get_cross_corpus_sources(ds, pool)
        tot_ps = []
        res_etas = []
        for s in srcs:
            p, _ = RFC._fugw_v2_pair(views[s.name], s.y, tv)
            tot_ps.append(p)
            res_etas.append(deconfound_logit(p, ds.loc))
        tc = peer_corr_mean(tot_ps)
        rc = peer_corr_mean(res_etas)
        # Fraction of sources positively correlated with consensus residual
        S = len(res_etas)
        R = np.eye(S)
        for i in range(S):
            for j in range(i + 1, S):
                v = spearmanr(res_etas[i], res_etas[j]).statistic
                R[i, j] = R[j, i] = 0.0 if np.isnan(v) else float(v)
        pc = (R.sum(axis=1) - 1.0) / max(S - 1, 1)
        pos_f = float(np.mean(pc > 0.1))
        print(f"{name:12s} | {ds.corpus:8s} | {tv.lloc_z.max():10.2f} | {tc:9.3f} | {rc:9.3f} | {pos_f:12.2f}")

    print("\n=== 2. TRACK B JIT TAIL & FEATURE POLARITY DIAGNOSTIC ===")
    jit = DL.load_track_b_jit_dev()
    for name, ds in jit.items():
        tv = C.build_deconfounded_view(ds.X, ds.loc)
        top10_y = ds.y[np.argsort(-ds.loc)[:10]]
        top10_loc = np.sort(ds.loc)[-10:][::-1]
        print(f"\nJIT/{name} (n={len(ds.y)}, max_lloc_z={tv.lloc_z.max():.2f}, loc_skew={tv.loc_skewness:.1f}):")
        print(f"  Top-10 largest churn commits: loc={np.round(top10_loc,0).astype(int).tolist()}, y={top10_y.tolist()}")
        # Print rho_loc vs true Spearman(x, y) (Dev diagnostic only!)
        for j, fn in enumerate(ds.feature_names):
            ry = float(spearmanr(ds.X[:, j], ds.y).statistic)
            print(f"    {fn:10s}: rho_churn={tv.rho_loc[j]:+.3f}, rho_y={ry:+.3f}, r2_churn={tv.r2_loc[j]:.3f}")


if __name__ == "__main__":
    main()
