"""
Unified leak-free HDP dataset loader with hard G2 Held-Out Test protection (Plan B).

Covers:
  - Track A (Static Module/File-Level HDP, 6 strictly heterogeneous schemas, 47 independent families):
      * Dev Subset (8 units): EQ, PDE, CM1, PC3, ant-1.7, camel-1.6, Apache, ar1
      * Full Dev Grid (31 units): 4 AEEEM + 10 NASA (+KC1 Shepperd D') + 11 PROMISE (+redktor, +skarbonka)
        + 2 ReLink + 4 SOFTLAB
      * Locked Held-Out Test (16 units, G2-locked): 7 JIRA (unseen 65-feature schema)
        + 8 legacy families + 1 industrial proprietary representative (PROMISE/prop-5; all prop-1..6 locked)
  - Track B (Cross-Granularity Commit-Level JIT, 7th heterogeneous 14-feature process schema, effort=la+ld):
      * Track B Dev (3 units): bugzilla, columba, postgres
      * Track B Locked Held-Out (2 units, G2-locked): mozilla, platform
        (Eclipse jdt excluded to prevent project-name overlap with AEEEM/JDT.)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(r"e:\Antigravity_Project\PhD_Thesis")
P21_DIR = ROOT / "data" / "p21_csvs" / "csv_data"
EXT_PLAN_B_DIR = ROOT / "data" / "ext_plan_b"
P10_DIR = (
    ROOT
    / "literature"
    / "HDP_KB"
    / "00_Paper_Originals_and_Downloader (论文原文与一键下载)"
    / "Official_Source_Code"
    / "P10_Jahanshahi_Replication_HDP"
    / "Datasets"
)
P15_JIRA_DIR = (
    ROOT
    / "literature"
    / "HDP_KB"
    / "00_Paper_Originals_and_Downloader (论文原文与一键下载)"
    / "Official_Source_Code"
    / "P15_Tong_KSETE"
    / "Datasets"
    / "JIRA"
)

CORPUS_LOC_COL: Dict[str, str] = {
    "AEEEM": "ck_oo_numberOfLinesOfCode",
    "NASA": "LOC_TOTAL",
    "PROMISE": "loc",
    "ReLink": "CountLineCode",
    "SOFTLAB": "total_loc",
    "JIRA": "CountLineCode",
    "JIT": "la+ld",
}

JIT_FEATURE_COLS: Tuple[str, ...] = (
    "ns", "nm", "nf", "entropy", "la", "ld", "lt",
    "fix", "ndev", "pd", "npt", "exp", "rexp", "sexp",
)

DEV_SUBSET_UNITS: List[Tuple[str, str]] = [
    ("AEEEM", "EQ"),
    ("AEEEM", "PDE"),
    ("NASA", "CM1"),
    ("NASA", "PC3"),
    ("PROMISE", "ant-1.7"),
    ("PROMISE", "camel-1.6"),
    ("ReLink", "Apache"),
    ("SOFTLAB", "ar1"),
]

FULL_DEV_UNITS: List[Tuple[str, str]] = [
    # AEEEM (4)
    ("AEEEM", "EQ"), ("AEEEM", "JDT"), ("AEEEM", "ML"), ("AEEEM", "PDE"),
    # NASA (10) - KC1 added via Plan B (Shepperd D' cleaned)
    ("NASA", "CM1"), ("NASA", "JM1"), ("NASA", "KC1"), ("NASA", "KC3"), ("NASA", "MC2"),
    ("NASA", "MW1"), ("NASA", "PC1"), ("NASA", "PC3"), ("NASA", "PC4"), ("NASA", "PC5"),
    # PROMISE (11) - redktor & skarbonka added via Plan B; lucene-2.4 omitted (LC held out)
    ("PROMISE", "ant-1.7"), ("PROMISE", "arc"), ("PROMISE", "camel-1.6"),
    ("PROMISE", "ivy-2.0"), ("PROMISE", "jedit-4.0"), ("PROMISE", "log4j-1.0"),
    ("PROMISE", "poi-3.0"), ("PROMISE", "redktor"), ("PROMISE", "skarbonka"),
    ("PROMISE", "tomcat"), ("PROMISE", "xalan-2.4"),
    # ReLink (2)
    ("ReLink", "Apache"), ("ReLink", "Zxing"),
    # SOFTLAB (4)
    ("SOFTLAB", "ar1"), ("SOFTLAB", "ar3"), ("SOFTLAB", "ar4"), ("SOFTLAB", "ar6"),
]

HELD_OUT_TEST_UNITS: List[Tuple[str, str]] = [
    # Unseen 65-feature modern JIRA corpus (7)
    ("JIRA", "activemq-5.0.0"), ("JIRA", "derby-10.5.1.1"), ("JIRA", "groovy-1_6_BETA_1"),
    ("JIRA", "hbase-0.94.0"), ("JIRA", "hive-0.9.0"), ("JIRA", "jruby-1.1"),
    ("JIRA", "wicket-1.3.0-beta2"),
    # Held-out legacy families across all 5 corpora (8) + industrial proprietary representative (1)
    ("AEEEM", "LC"),
    ("NASA", "MC1"), ("NASA", "PC2"),
    ("PROMISE", "synapse-1.2"), ("PROMISE", "velocity-1.6"), ("PROMISE", "xerces-1.3"),
    ("PROMISE", "prop-5"),
    ("ReLink", "Safe"),
    ("SOFTLAB", "ar5"),
]

TRACK_B_JIT_DEV_UNITS: List[Tuple[str, str]] = [
    ("JIT", "bugzilla"),
    ("JIT", "columba"),
    ("JIT", "postgres"),
]

TRACK_B_JIT_HELDOUT_UNITS: List[Tuple[str, str]] = [
    ("JIT", "mozilla"),
    ("JIT", "platform"),
]

DEV_EXTRA_PROMISE_RELEASES: List[Tuple[str, str]] = [
    ("PROMISE", "ant-1.3"), ("PROMISE", "ant-1.4"), ("PROMISE", "ant-1.5"), ("PROMISE", "ant-1.6"),
    ("PROMISE", "camel-1.0"), ("PROMISE", "camel-1.2"), ("PROMISE", "camel-1.4"),
    ("PROMISE", "ivy-1.1"), ("PROMISE", "ivy-1.4"),
    ("PROMISE", "jedit-3.2"), ("PROMISE", "jedit-4.1"), ("PROMISE", "jedit-4.2"), ("PROMISE", "jedit-4.3"),
    ("PROMISE", "log4j-1.1"), ("PROMISE", "log4j-1.2"),
    ("PROMISE", "poi-1.5"), ("PROMISE", "poi-2.0"), ("PROMISE", "poi-2.5"),
    ("PROMISE", "xalan-2.5"), ("PROMISE", "xalan-2.6"), ("PROMISE", "xalan-2.7"),
]

_HELD_OUT_SET = (
    {name for _, name in HELD_OUT_TEST_UNITS}
    | {name for _, name in TRACK_B_JIT_HELDOUT_UNITS}
    | {f"prop-{i}" for i in range(1, 7)}
    | {
        "synapse-1.0", "synapse-1.1",
        "velocity-1.4", "velocity-1.5",
        "xerces-init", "xerces-1.2", "xerces-1.4",
        "lucene-2.0", "lucene-2.2", "lucene-2.4",
    }
)


@dataclass(frozen=True)
class ProjectDataset:
    corpus: str
    name: str
    X: np.ndarray
    y: np.ndarray
    loc: np.ndarray
    feature_names: Tuple[str, ...]
    loc_col: str
    source_path: str
    n_raw: int
    n_dropped_zero_loc: int
    fingerprint: str


def _parse_arff(path: Path) -> pd.DataFrame:
    cols: List[str] = []
    rows: List[List[str]] = []
    in_data = False
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        low = line.lower()
        if not in_data:
            if low.startswith("@attribute"):
                parts = line.split()
                cols.append(parts[1].strip("'\""))
            elif low == "@data":
                in_data = True
        else:
            vals = [v.strip() for v in line.split(",")]
            if len(vals) == len(cols):
                rows.append(vals)
    df = pd.DataFrame(rows, columns=cols)
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _resolve_path(corpus: str, name: str) -> Path:
    if corpus == "JIRA":
        p = P15_JIRA_DIR / f"{name}.arff"
        if p.exists():
            return p
        raise FileNotFoundError(f"Missing JIRA ARFF: {p}")
    if corpus == "JIT":
        p = P10_DIR / f"{name}.csv"
        if p.exists():
            return p
        raise FileNotFoundError(f"Missing JIT CSV: {p}")
    search_order = [
        P21_DIR / f"{name}.csv",
        EXT_PLAN_B_DIR / f"{name}.csv",
        EXT_PLAN_B_DIR / "promise_multirelease_dev" / f"{name}.csv",
        EXT_PLAN_B_DIR / "prop_heldout_locked" / f"{name}.csv",
        P10_DIR / f"{name}.csv",
        P10_DIR / f"{name.lower()}.csv",
    ]
    for cand in search_order:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Missing dataset {corpus}/{name}")


def load_project(
    corpus: str, name: str, *, allow_heldout_g2: bool = False
) -> ProjectDataset:
    if name in _HELD_OUT_SET and not allow_heldout_g2:
        raise PermissionError(
            f"G2 LOCK VIOLATION: '{corpus}/{name}' is in the locked held-out test set. "
            "Do not access held-out projects before G2 approval!"
        )
    path = _resolve_path(corpus, name)
    df = _parse_arff(path) if path.suffix.lower() == ".arff" else pd.read_csv(path)
    n_raw = len(df)

    # Identify label column (last column)
    label_col = df.columns[-1]
    y_raw = df[label_col]
    if y_raw.dtype == object or str(y_raw.dtype) == "bool":
        y_num = y_raw.astype(str).str.lower().isin(["1", "true", "yes", "buggy", "y"]).astype(int).values
    else:
        y_num = (pd.to_numeric(y_raw, errors="coerce").fillna(0) > 0).astype(int).values

    if corpus == "JIT":
        loc_col = "la+ld"
        la = pd.to_numeric(df["la"], errors="coerce").fillna(0.0).values.astype(float)
        ld = pd.to_numeric(df["ld"], errors="coerce").fillna(0.0).values.astype(float)
        loc_raw = la + ld
        feat_cols = [c for c in JIT_FEATURE_COLS if c in df.columns]
    else:
        loc_col = CORPUS_LOC_COL[corpus]
        if loc_col not in df.columns:
            fallback = [c for c in df.columns if "loc" in c.lower() or "countline" in c.lower()]
            if not fallback:
                raise KeyError(f"No LOC column found in {corpus}/{name}")
            loc_col = fallback[0]
        loc_raw = pd.to_numeric(df[loc_col], errors="coerce").fillna(0.0).values.astype(float)
        feat_cols = [
            c for c in df.columns[:-1]
            if pd.api.types.is_numeric_dtype(pd.to_numeric(df[c], errors="coerce"))
        ]

    # Clean zero/negative LOC (or churn) rows identically for ALL methods (per S0 & EXT07 p. 5)
    valid_mask = np.isfinite(loc_raw) & (loc_raw > 0.0)
    n_dropped = int(np.sum(~valid_mask))

    X_df = df.loc[valid_mask, feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = X_df.values.astype(np.float64)
    y = y_num[valid_mask]
    loc = loc_raw[valid_mask]

    # Deterministic fingerprint for audit_pairs.py verification
    h = hashlib.sha256()
    h.update(f"{corpus}:{name}:{len(y)}:{X.shape[1]}:{loc_col}".encode("utf-8"))
    h.update(y.tobytes())
    h.update(np.round(loc, 6).tobytes())
    fp = h.hexdigest()[:16]

    return ProjectDataset(
        corpus=corpus,
        name=name,
        X=X,
        y=y,
        loc=loc,
        feature_names=tuple(feat_cols),
        loc_col=loc_col,
        source_path=str(path),
        n_raw=n_raw,
        n_dropped_zero_loc=n_dropped,
        fingerprint=fp,
    )


def load_dev_pool(subset_only: bool = False) -> Dict[str, ProjectDataset]:
    """Load Track A static dev projects (subset 8 or full dev 31). Never touches held-out test set."""
    units = DEV_SUBSET_UNITS if subset_only else FULL_DEV_UNITS
    return {name: load_project(corpus, name, allow_heldout_g2=False) for corpus, name in units}


def load_track_b_jit_dev() -> Dict[str, ProjectDataset]:
    """Load Track B cross-granularity JIT dev projects (3 units: bugzilla, columba, postgres)."""
    return {name: load_project(corpus, name, allow_heldout_g2=False) for corpus, name in TRACK_B_JIT_DEV_UNITS}


def get_cross_corpus_sources(
    target: ProjectDataset, pool: Dict[str, ProjectDataset]
) -> List[ProjectDataset]:
    """Strictly return projects from DIFFERENT corpora (disjoint schemas, zero family overlap)."""
    return [ds for ds in pool.values() if ds.corpus != target.corpus and ds.name != target.name]
