"""
Check (1) cross-file row overlap among E:\数据集\PROMISE\prop-1..6.csv,
(2) schema/LOC/overlap of unused files in P10_Jahanshahi_Replication_HDP\Datasets.
Read-only metadata check (no label balance / defect rate printed).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import pandas as pd
import numpy as np

from data_loader import P10_DIR, CORPUS_LOC_COL

EXT_PROMISE = Path(r"E:\数据集\PROMISE")


def row_hashes(df: pd.DataFrame, feat_cols: list[str]) -> set[str]:
    vals = df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    return {hashlib.md5(row.tobytes()).hexdigest()[:12] for row in vals}


def main() -> None:
    print("=== 1. PROP-1..6 FEATURE-VECTOR OVERLAP (JACCARD) ===")
    prop_hashes = {}
    for i in range(1, 7):
        p = EXT_PROMISE / f"prop-{i}.csv"
        df = pd.read_csv(p)
        fcols = list(df.columns[:-1])
        h = row_hashes(df, fcols)
        prop_hashes[f"prop-{i}"] = (len(df), h)
        print(f"prop-{i}: n_rows={len(df)}, unique_feat_rows={len(h)}")

    names = list(prop_hashes.keys())
    print("\nPairwise overlap fraction (|A & B| / min(|A|, |B|)):")
    for i in range(len(names)):
        row_str = f"{names[i]:7s}:"
        for j in range(len(names)):
            ha, hb = prop_hashes[names[i]][1], prop_hashes[names[j]][1]
            ov = len(ha & hb) / max(1, min(len(ha), len(hb)))
            row_str += f"  {ov:5.2f}"
        print(row_str)

    print("\n=== 2. UNUSED DATASETS ALREADY IN P10_Jahanshahi_Replication_HDP/Datasets ===")
    extras = [
        "bugzilla.csv", "columba.csv", "Eclipse jdt.csv", "jdt.csv",
        "mozilla.csv", "platform.csv", "postgres.csv", "redaktor.csv", "skarbonka.csv",
    ]
    for fn in extras:
        p = P10_DIR / fn
        if not p.exists():
            continue
        df = pd.read_csv(p)
        cols = list(df.columns)
        fcols = cols[:-1]
        num_f = [c for c in fcols if pd.api.types.is_numeric_dtype(pd.to_numeric(df[c], errors="coerce")) and not df[c].isna().all()]
        loc_cands = [c for c in cols if any(k in c.lower() for k in ("loc", "line", "size", "la", "ld", "lt", "sloc"))]
        loc_info = "NONE"
        if loc_cands:
            lc = loc_cands[0]
            lv = pd.to_numeric(df[lc], errors="coerce").fillna(0.0).values
            loc_info = f"{lc} (valid>0: {int(np.sum(lv > 0))}/{len(df)})"
        print(f"\n[{fn}] rows={len(df)}, total_cols={len(cols)}, num_feats={len(num_f)}, label_col='{cols[-1]}'")
        print(f"  LOC candidates: {loc_cands} -> first: {loc_info}")
        print(f"  First 10 cols: {cols[:10]}")
        print(f"  Last 5 cols:   {cols[-5:]}")

    print("\n=== 3. CHECK KC1.csv vs NASA CLEANED (duplicate & contradictory row check, no balance) ===")
    kc1 = pd.read_csv(Path(r"E:\数据集\NASA\KC1.csv"))
    fcols = list(kc1.columns[:-1])
    lcol = kc1.columns[-1]
    exact_dup = int(kc1.duplicated().sum())
    feat_dup_groups = kc1.groupby(fcols)[lcol].nunique()
    inconsistent_groups = int((feat_dup_groups > 1).sum())
    print(f"KC1.csv: n_raw={len(kc1)}, exact_dup_rows={exact_dup}, unique_feat_vectors={len(feat_dup_groups)}, inconsistent_feat_groups={inconsistent_groups}")
    print(f"KC1 cols ({len(fcols)}): {fcols}")

    print("\n=== 4. COMPARE E:\\数据集\\PROMISE\\redktor.csv vs P10\\redaktor.csv ===")
    r1 = pd.read_csv(EXT_PROMISE / "redktor.csv")
    r2 = pd.read_csv(P10_DIR / "redaktor.csv")
    print(f"E:\\数据集\\PROMISE\\redktor.csv: shape={r1.shape}, cols_match={list(r1.columns)==list(r2.columns)}")
    print(f"P10\\redaktor.csv:             shape={r2.shape}")


if __name__ == "__main__":
    main()
