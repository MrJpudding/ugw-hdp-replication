"""
Unified v2 baseline + Loop-01 frozen SOTA anchor runner for Fresh Dev suites
(`github15`, `defectors_py`, `apachejit`).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
V1_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\experiments\hdp_bench")
sys.path.insert(0, str(V1_DIR))

import baselines_v2 as B2
import data_loader_v2 as DL2
import metrics_v2 as M2
import run_s5_refined_audit as S5_1

OUT_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp\03_experiments\baseline")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_suite(suite: str):
    if suite == "github15":
        return DL2.load_github15_dev(), True
    if suite == "defectors_py":
        return DL2.load_defectors_py_dev(), True
    if suite == "apachejit":
        return DL2.load_apachejit_dev(), False
    raise ValueError(f"Unknown suite: {suite}")


def _eval_one(suite: str, uid: str, include_heavy: bool):
    warnings.filterwarnings("ignore")
    t0 = time.time()
    src_pool = DL2.load_loop01_static_source_pool()
    dev_map, _ = _load_suite(suite)
    target = dev_map[uid]
    srcs = DL2.filter_sources_for_target(target.name, target.corpus, src_pool)

    rows = []
    unsup = B2.predict_unsupervised_suite(target.X, target.loc, seeds=[0, 1, 2, 3, 4])
    for m, (sc, pr) in unsup.items():
        res = M2.evaluate_all(target.y, sc, target.loc, probs=pr)
        rows.append({"suite": suite, "method": m, "corpus": target.corpus, "unit_id": uid, "n": len(target.y), "d": target.X.shape[1], "n_sources": len(srcs), "coverage": 1.0, **res})

    src_views = [(S5_1.RankGaussView(s.X, s.loc), s.y, s.name) for s in srcs]
    tv = S5_1.RankGaussView(target.X, target.loc)
    l1 = B2.predict_loop01_frozen_anchors(src_views, tv, target.loc)
    for m, (sc, pr) in l1.items():
        res = M2.evaluate_all(target.y, sc, target.loc, probs=pr)
        rows.append({"suite": suite, "method": m, "corpus": target.corpus, "unit_id": uid, "n": len(target.y), "d": target.X.shape[1], "n_sources": len(srcs), "coverage": 1.0, **res})

    src_tuples = [(s.X, s.y, s.loc, s.name) for s in srcs]
    sup, covs = B2.predict_supervised_hdp_anchors(src_tuples, target.X, target.loc, include_heavy_kernels=include_heavy, seeds=[0, 1, 2, 3, 4])
    for m, (sc, pr) in sup.items():
        res = M2.evaluate_all(target.y, sc, target.loc, probs=pr)
        rows.append({"suite": suite, "method": m, "corpus": target.corpus, "unit_id": uid, "n": len(target.y), "d": target.X.shape[1], "n_sources": len(srcs), "coverage": covs.get(m, 1.0), **res})

    print(f"[{suite}] {uid:26s} n={len(target.y):5d} d={target.X.shape[1]:2d} n_src={len(srcs):2d} done in {time.time()-t0:.1f}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["github15", "defectors_py", "apachejit"])
    ap.add_argument("--no-heavy", action="store_true")
    args = ap.parse_args()

    dev_map, default_heavy = _load_suite(args.suite)
    include_heavy = default_heavy and (not args.no_heavy)
    uids = sorted(dev_map.keys(), key=lambda k: -len(dev_map[k].y))

    all_rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(_eval_one, args.suite, u, include_heavy) for u in uids]):
            all_rows.extend(fut.result())

    df = pd.DataFrame(all_rows)
    out_csv = OUT_DIR / f"{args.suite}_dev_baselines.csv"
    df.to_csv(out_csv, index=False)

    agg = (
        df.groupby("method", sort=False)
        .agg(
            coverage=("coverage", "mean"),
            MCC_SNM=("MCC_SNM", "mean"),
            Caliper_LOC_AUC=("Caliper_LOC_AUC", "mean"),
            AUC=("AUC", "mean"),
            MCC_SSC=("MCC_SSC", "mean"),
            Popt=("Popt", "mean"),
            Recall20LOC=("Recall20LOC", "mean"),
            eIFA=("eIFA", "mean"),
            Brier=("Brier", "mean"),
            ECE=("ECE", "mean"),
            SplineLRT_SigPos=("SizeCtrl_Pval", lambda s: float(np.mean((s < 0.05) & (df.loc[s.index, "SizeCtrl_Coef"] > 0)))),
        )
        .reset_index()
    )
    print(f"\n=== {args.suite.upper()} Dev ({len(uids)} projects) ===")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
