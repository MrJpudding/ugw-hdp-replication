"""
Read-only schema & metadata auditor for E:\数据集 and local KB dataset folders.
Strictly avoids printing label distributions or defect rates to preserve G2 hygiene
for any datasets that may be assigned to the locked Held-Out Test Set.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import pandas as pd
import numpy as np

from data_loader import (
    CORPUS_LOC_COL,
    FULL_DEV_UNITS,
    HELD_OUT_TEST_UNITS,
    P10_DIR,
    P15_JIRA_DIR,
    P21_DIR,
    ROOT,
)

EXT_DIR = Path(r"E:\数据集")


def quick_csv_schema(path: Path, corpus_hint: str) -> dict:
    df = pd.read_csv(path)
    cols = list(df.columns)
    n_rows = len(df)
    label_col = cols[-1]
    feat_cols = cols[:-1]
    numeric_feats = [
        c for c in feat_cols
        if pd.api.types.is_numeric_dtype(pd.to_numeric(df[c], errors="coerce"))
        and not df[c].isna().all()
    ]
    non_num_feats = [c for c in feat_cols if c not in numeric_feats]

    loc_col = CORPUS_LOC_COL.get(corpus_hint, "")
    if loc_col not in cols:
        cands = [c for c in cols if "loc" in c.lower() or "countline" in c.lower()]
        loc_col = cands[0] if cands else "MISSING"

    if loc_col != "MISSING":
        loc_vals = pd.to_numeric(df[loc_col], errors="coerce").fillna(0.0).values
        n_valid_loc = int(np.sum(np.isfinite(loc_vals) & (loc_vals > 0)))
        n_zero_loc = n_rows - n_valid_loc
    else:
        n_valid_loc = 0
        n_zero_loc = n_rows

    # Check exact duplicate feature rows (important for NASA Shepperd D vs D' check)
    n_dup_feat = int(df[numeric_feats].duplicated().sum()) if numeric_feats else 0
    # Check unique label token count ONLY (not distribution/balance) to verify binary/count column
    y_nonnull = int(df[label_col].notna().sum())

    return {
        "file": path.name,
        "n_rows": n_rows,
        "n_valid_loc": n_valid_loc,
        "n_zero_loc": n_zero_loc,
        "n_cols_total": len(cols),
        "n_num_feats": len(numeric_feats),
        "non_num_feats": non_num_feats,
        "loc_col": loc_col,
        "label_col": label_col,
        "label_nonnull": y_nonnull,
        "n_dup_feat_rows": n_dup_feat,
        "cols_hash": hashlib.md5("|".join(cols).encode("utf-8")).hexdigest()[:8],
    }


def main() -> None:
    existing_dev = {name for _, name in FULL_DEV_UNITS}
    existing_ho = {name for _, name in HELD_OUT_TEST_UNITS}
    existing_all = existing_dev | existing_ho

    print("=== 1. AUDIT OF E:\\数据集 (SCHEMA & OVERLAP ONLY; NO LABEL STATS) ===")
    for sub in sorted(EXT_DIR.iterdir()):
        if not sub.is_dir():
            continue
        corpus_map = {
            "AEEEM": "AEEEM",
            "NASA": "NASA",
            "PROMISE": "PROMISE",
            "RELINK": "ReLink",
            "SOFTLAB": "SOFTLAB",
        }
        corpus = corpus_map.get(sub.name.upper(), sub.name)
        csvs = sorted(sub.glob("*.csv"))
        print(f"\n[{sub.name}] -> mapped corpus={corpus}, files={len(csvs)}")
        rows = []
        for p in csvs:
            stem = p.stem
            info = quick_csv_schema(p, corpus)
            if stem in existing_dev:
                status = "IN_DEV"
            elif stem in existing_ho:
                status = "IN_HELDOUT"
            else:
                status = "NEW_CANDIDATE"
            info["status"] = status

            # Compare row count with current benchmark file if it already exists
            cur_rows = None
            cur_nfeats = None
            for cand in (P21_DIR / f"{stem}.csv", P10_DIR / f"{stem}.csv", P10_DIR / f"{stem.lower()}.csv"):
                if cand.exists():
                    cdf = pd.read_csv(cand)
                    cur_rows = len(cdf)
                    cur_nfeats = len(cdf.columns) - 1
                    break
            info["cur_rows"] = cur_rows
            info["cur_nfeats"] = cur_nfeats
            rows.append(info)

        rdf = pd.DataFrame(rows)
        print(
            rdf[
                [
                    "file",
                    "status",
                    "n_rows",
                    "n_valid_loc",
                    "n_num_feats",
                    "loc_col",
                    "label_col",
                    "n_dup_feat_rows",
                    "cols_hash",
                    "cur_rows",
                    "cur_nfeats",
                ]
            ].to_string(index=False)
        )

    print("\n=== 2. CHECK PROP-1..6 FIRST-COLUMN / IDENTIFIER OVERLAP (SAME SYSTEM VS DIFFERENT?) ===")
    prop_dir = EXT_DIR / "PROMISE"
    prop_files = sorted(prop_dir.glob("prop-*.csv"))
    for p in prop_files:
        df = pd.read_csv(p, nrows=3)
        print(f"{p.name}: cols={list(df.columns)[:6]} ... {list(df.columns)[-3:]}")

    print("\n=== 3. CHECK OTHER LOCAL DATASET FOLDERS IN WORKSPACE (HDP_KB & data) ===")
    kb_code = ROOT / "literature" / "HDP_KB" / "00_Paper_Originals_and_Downloader (论文原文与一键下载)" / "Official_Source_Code"
    for d in sorted(kb_code.iterdir()):
        if not d.is_dir():
            continue
        data_files = list(d.rglob("*.csv")) + list(d.rglob("*.arff")) + list(d.rglob("*.mat"))
        if data_files:
            # group by parent folder
            by_parent = {}
            for f in data_files:
                rel = str(f.parent.relative_to(kb_code))
                by_parent.setdefault(rel, []).append(f.name)
            for rel, names in sorted(by_parent.items()):
                sample = ", ".join(sorted(names)[:8])
                extra = f" ... (+{len(names)-8} more)" if len(names) > 8 else ""
                print(f"  {rel}: {len(names)} files [{sample}{extra}]")


if __name__ == "__main__":
    main()
