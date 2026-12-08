"""
Unified leak-free data loader for loop-02-adaptive-gw-hybrid-hdp (v2).

Strict Data Role Hygiene:
  - Loop 01's 47 static Java/C++ project families serve ONLY as the cross-corpus
    Source Pool (and optional Legacy Dev-31 regression guard). Loop 01's opened
    G2 split is NEVER used as a locked test set in Loop 02.
  - All fresh Loop 02 corpora (ApacheJIT, GitHub-15 OpenStaticAnalyzer, Defectors Python)
    have strict physical directory separation between *_dev/ and *_heldout_locked/.
  - Held-out locked loaders require an explicit `allow_locked_g2=True` guard.
"""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

V1_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\experiments\hdp_bench")
if str(V1_DIR) not in sys.path:
    sys.path.insert(0, str(V1_DIR))

import data_loader as DL1

EXT_L2 = Path(r"E:\Antigravity_Project\PhD_Thesis\data\ext_loop02")


@dataclass
class DatasetV2:
    name: str
    corpus: str
    X: np.ndarray
    y: np.ndarray
    loc: np.ndarray
    feature_names: List[str]
    fingerprint: str


def _fingerprint_arrays(X: np.ndarray, y: np.ndarray, loc: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(loc, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def load_loop01_static_source_pool() -> Dict[str, DatasetV2]:
    """
    Load all 47 static Java/C++ project families from Loop 01 (31 Dev + 16 opened Loop-01 Test)
    strictly as Loop 02's cross-schema Source Pool.
    """
    pool: Dict[str, DatasetV2] = {}
    all_units = list(DL1.FULL_DEV_UNITS) + list(DL1.HELD_OUT_TEST_UNITS)
    for corpus, name in all_units:
        ds = DL1.load_project(corpus, name, allow_heldout_g2=True)
        pool[ds.name] = DatasetV2(
            name=ds.name,
            corpus=ds.corpus,
            X=np.asarray(ds.X, dtype=np.float64),
            y=np.asarray(ds.y, dtype=int),
            loc=np.maximum(np.asarray(ds.loc, dtype=np.float64), 1e-6),
            feature_names=list(ds.feature_names),
            fingerprint=ds.fingerprint,
        )
    return pool


def filter_sources_for_target(target_name: str, target_corpus: str, source_pool: Dict[str, DatasetV2]) -> List[DatasetV2]:
    """
    Return strictly disjoint cross-corpus sources, ALSO excluding any project whose
    base family name matches the target (e.g., excluding JIRA/activemq-* when predicting
    ApacheJIT/activemq, or PROMISE/camel-* when predicting ApacheJIT/camel).
    """
    t_short = target_name.split("/")[-1].lower().split("-")[0].split("_")[0]
    out: List[DatasetV2] = []
    for s in source_pool.values():
        if s.corpus == target_corpus:
            continue
        s_short = s.name.split("/")[-1].lower().split("-")[0].split("_")[0]
        if s_short == t_short:
            continue
        out.append(s)
    return out


def _load_csv_folder(folder: Path, corpus_tag: str, label_col: str, effort_col: str) -> Dict[str, DatasetV2]:
    out: Dict[str, DatasetV2] = {}
    if not folder.exists():
        return out
    for p in sorted(folder.glob("*.csv")):
        df = pd.read_csv(p)
        feat_cols = [c for c in df.columns if c not in (label_col, effort_col)]
        X = df[feat_cols].to_numpy(dtype=np.float64)
        y = df[label_col].to_numpy(dtype=int)
        loc = np.maximum(df[effort_col].to_numpy(dtype=np.float64), 1e-6)
        # Drop constant columns cleanly
        std = np.std(X, axis=0)
        keep = std > 1e-12
        X = X[:, keep]
        feat_cols = [c for c, k in zip(feat_cols, keep) if k]
        uid = f"{corpus_tag}/{p.stem}"
        out[uid] = DatasetV2(
            name=uid,
            corpus=corpus_tag,
            X=X,
            y=y,
            loc=loc,
            feature_names=feat_cols,
            fingerprint=_fingerprint_arrays(X, y, loc),
        )
    return out


def load_apachejit_dev() -> Dict[str, DatasetV2]:
    return _load_csv_folder(EXT_L2 / "apachejit_dev", "ApacheJIT", label_col="buggy", effort_col="effort_churn")


def load_apachejit_locked(*, allow_locked_g2: bool = False) -> Dict[str, DatasetV2]:
    if not allow_locked_g2:
        raise PermissionError("ApacheJIT locked held-out split cannot be loaded before G2 approval!")
    return _load_csv_folder(EXT_L2 / "apachejit_heldout_locked", "ApacheJIT", label_col="buggy", effort_col="effort_churn")


def load_github15_dev() -> Dict[str, DatasetV2]:
    return _load_csv_folder(EXT_L2 / "github15_dev", "GitHub15", label_col="buggy", effort_col="effort_loc")


def load_github15_locked(*, allow_locked_g2: bool = False) -> Dict[str, DatasetV2]:
    if not allow_locked_g2:
        raise PermissionError("GitHub-15 locked held-out split cannot be loaded before G2 approval!")
    return _load_csv_folder(EXT_L2 / "github15_heldout_locked", "GitHub15", label_col="buggy", effort_col="effort_loc")


def load_defectors_py_dev() -> Dict[str, DatasetV2]:
    return _load_csv_folder(EXT_L2 / "defectors_py_dev", "DefectorsPy", label_col="buggy", effort_col="effort_loc")


def load_defectors_py_locked(*, allow_locked_g2: bool = False) -> Dict[str, DatasetV2]:
    if not allow_locked_g2:
        raise PermissionError("Defectors Python locked held-out split cannot be loaded before G2 approval!")
    return _load_csv_folder(EXT_L2 / "defectors_py_heldout_locked", "DefectorsPy", label_col="buggy", effort_col="effort_loc")
