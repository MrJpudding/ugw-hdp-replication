"""
Purely unlabeled Dev diagnostic: measure target feature-effort coupling strength
(mean/median/top-quartile Spearman rho^2 between features and effort) across
Loop-01 Static Dev-31, GitHub-15 Dev-6, and ApacheJIT Dev-6.
Zero target labels used! Zero held-out data touched!
"""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, r"e:\Antigravity_Project\PhD_Thesis\experiments\hdp_bench_v2")
sys.path.insert(0, r"e:\Antigravity_Project\PhD_Thesis\experiments\hdp_bench")

import data_loader as DL1
import data_loader_v2 as DL2


def coupling_stats(X: np.ndarray, loc: np.ndarray):
    rhos = []
    for j in range(X.shape[1]):
        if np.std(X[:, j]) > 1e-12:
            r = spearmanr(X[:, j], loc).statistic
            if np.isfinite(r):
                rhos.append(float(r))
    r = np.array(rhos, dtype=float)
    r2 = r ** 2
    frac_neg = float(np.mean(r < -0.05))
    frac_weak = float(np.mean(np.abs(r) < 0.25))
    return float(np.mean(r2)), float(np.median(r2)), float(np.quantile(r2, 0.75)), frac_neg, frac_weak


for tag, pool in [
    ("Loop01_Static_Dev31", DL1.load_dev_pool(subset_only=False)),
    ("GitHub15_Static_Dev6", DL2.load_github15_dev()),
    ("DefectorsPy_Dev12", DL2.load_defectors_py_dev()),
    ("ApacheJIT_Commit_Dev6", DL2.load_apachejit_dev()),
]:
    rows = [coupling_stats(ds.X, ds.loc) for ds in pool.values()]
    arr = np.array(rows)
    print(
        f"{tag:24s} (N={len(rows):2d}) | mean_r2={arr[:,0].mean():.3f} [{arr[:,0].min():.3f}-{arr[:,0].max():.3f}] "
        f"| med_r2={arr[:,1].mean():.3f} | q75_r2={arr[:,2].mean():.3f} "
        f"| frac_neg={arr[:,3].mean():.3f} | frac_weak={arr[:,4].mean():.3f}"
    )
