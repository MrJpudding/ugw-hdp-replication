"""
Stage Plan B external datasets from E:\数据集 into e:\Antigravity_Project\PhD_Thesis\data\ext_plan_b\.
- NASA/KC1 -> Shepperd (2013) D' cleaning (Dev unit; removes exact duplicates & inconsistent X groups).
- PROMISE/redktor.csv -> copied to ext_plan_b/ (Dev unit).
- PROMISE 24 extra Dev-family releases -> copied to ext_plan_b/promise_multirelease_dev/.
- PROMISE/prop-1..6.csv -> BLIND binary file copy to ext_plan_b/prop_heldout_locked/ (ZERO label reading!).
"""
from __future__ import annotations

import shutil
from pathlib import Path
import pandas as pd

EXT_DIR = Path(r"E:\数据集")
OUT_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\data\ext_plan_b")
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "prop_heldout_locked").mkdir(parents=True, exist_ok=True)
(OUT_DIR / "promise_multirelease_dev").mkdir(parents=True, exist_ok=True)


def stage_kc1_dprime() -> None:
    src = EXT_DIR / "NASA" / "KC1.csv"
    df = pd.read_csv(src)
    n_raw = len(df)
    fcols = list(df.columns[:-1])
    lcol = df.columns[-1]

    # Shepperd 2013 D' rule:
    # 1. Remove contradictory feature groups (identical X with >1 distinct label)
    nunique_per_x = df.groupby(fcols, dropna=False)[lcol].transform("nunique")
    n_inconsistent_rows = int((nunique_per_x > 1).sum())
    df_clean = df[nunique_per_x == 1].copy()
    # 2. Remove exact duplicate rows
    before_dedup = len(df_clean)
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)
    n_dup_removed = before_dedup - len(df_clean)

    out_path = OUT_DIR / "KC1.csv"
    df_clean.to_csv(out_path, index=False)
    print(
        f"KC1 Shepperd D' staged -> {out_path.name}: "
        f"raw={n_raw}, dropped_inconsistent={n_inconsistent_rows}, "
        f"dropped_exact_dups={n_dup_removed}, clean_rows={len(df_clean)}"
    )


def stage_redktor() -> None:
    src = EXT_DIR / "PROMISE" / "redktor.csv"
    dst = OUT_DIR / "redktor.csv"
    shutil.copy2(src, dst)
    print(f"redktor staged -> {dst.name}")


def stage_prop_locked_blind() -> None:
    for i in range(1, 7):
        src = EXT_DIR / "PROMISE" / f"prop-{i}.csv"
        dst = OUT_DIR / "prop_heldout_locked" / f"prop-{i}.csv"
        shutil.copy2(src, dst)
    print("prop-1..6.csv blind-copied to prop_heldout_locked/ (zero label inspection)")


def stage_dev_multirelease() -> None:
    dev_extra_releases = [
        "ant-1.3.csv", "ant-1.4.csv", "ant-1.5.csv", "ant-1.6.csv",
        "camel-1.0.csv", "camel-1.2.csv", "camel-1.4.csv",
        "ivy-1.1.csv", "ivy-1.4.csv",
        "jedit-3.2.csv", "jedit-4.1.csv", "jedit-4.2.csv", "jedit-4.3.csv",
        "log4j-1.1.csv", "log4j-1.2.csv",
        "poi-1.5.csv", "poi-2.0.csv", "poi-2.5.csv",
        "xalan-2.5.csv", "xalan-2.6.csv", "xalan-2.7.csv",
    ]
    for fn in dev_extra_releases:
        src = EXT_DIR / "PROMISE" / fn
        dst = OUT_DIR / "promise_multirelease_dev" / fn
        shutil.copy2(src, dst)
    print(f"Staged {len(dev_extra_releases)} extra Dev-family PROMISE releases -> promise_multirelease_dev/")


if __name__ == "__main__":
    stage_kc1_dprime()
    stage_redktor()
    stage_prop_locked_blind()
    stage_dev_multirelease()
