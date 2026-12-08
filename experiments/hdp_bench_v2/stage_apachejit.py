"""
Stage ApacheJIT (Keshavarz & Nagappan, MSR 2022) into strict Dev (6 families) vs
G2-Locked Held-Out (7 strictly zero-overlap Apache families).
Zero labels are inspected on the locked split; hadoop-hdfs and hadoop-mapreduce are
excluded from primary N to preserve strict independent project-family hygiene.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd

RAW_ZIP = Path(r"E:\Antigravity_Project\PhD_Thesis\data\ext_loop02\raw\apachejit_dataset_replication.zip")
OUT_DEV = Path(r"E:\Antigravity_Project\PhD_Thesis\data\ext_loop02\apachejit_dev")
OUT_LOCKED = Path(r"E:\Antigravity_Project\PhD_Thesis\data\ext_loop02\apachejit_heldout_locked")
OUT_DEV.mkdir(parents=True, exist_ok=True)
OUT_LOCKED.mkdir(parents=True, exist_ok=True)

DEV_PROJECTS = [
    "apache/activemq",
    "apache/camel",
    "apache/groovy",
    "apache/hbase",
    "apache/hive",
    "apache/zeppelin",
]
LOCKED_PROJECTS = [
    "apache/cassandra",
    "apache/flink",
    "apache/hadoop",
    "apache/ignite",
    "apache/kafka",
    "apache/spark",
    "apache/zookeeper",
]
FEATURE_COLS = ["fix", "la", "ld", "nf", "nd", "ns", "ent", "ndev", "age", "nuc", "aexp", "arexp", "asexp"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    with zipfile.ZipFile(RAW_ZIP) as zf:
        with zf.open("apachejit/dataset/apachejit_total.csv") as f:
            df = pd.read_csv(f)

    df["fix"] = df["fix"].astype(int)
    df["buggy"] = df["buggy"].astype(int)
    df["effort_churn"] = df["la"].astype(float) + df["ld"].astype(float)
    keep_cols = FEATURE_COLS + ["effort_churn", "buggy"]

    manifest = {"dev": [], "locked_heldout": [], "excluded_same_family": ["apache/hadoop-hdfs", "apache/hadoop-mapreduce"]}

    for split_name, proj_list, out_dir in [
        ("dev", DEV_PROJECTS, OUT_DEV),
        ("locked_heldout", LOCKED_PROJECTS, OUT_LOCKED),
    ]:
        for proj in proj_list:
            sub = df[df["project"] == proj][keep_cols].dropna().reset_index(drop=True)
            short = proj.split("/", 1)[1]
            uid = f"ApacheJIT/{short}"
            seed = int(hashlib.sha256(uid.encode("utf-8")).hexdigest()[:8], 16)
            sub = sub.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            out_path = out_dir / f"{short}.csv"
            sub.to_csv(out_path, index=False)
            rec = {
                "unit_id": f"ApacheJIT/{short}",
                "project": proj,
                "n_rows": int(len(sub)),
                "n_features": len(FEATURE_COLS),
                "effort_min": float(sub["effort_churn"].min()),
                "effort_median": float(sub["effort_churn"].median()),
                "sha256": sha256_file(out_path),
            }
            if split_name == "dev":
                rec["pos_rate"] = round(float(sub["buggy"].mean()), 4)
            manifest[split_name].append(rec)
            print(f"[{split_name:14s}] {short:12s} n={len(sub):6d} d={len(FEATURE_COLS)} min_churn={rec['effort_min']:.1f}", flush=True)

    mpath = Path(r"E:\Antigravity_Project\PhD_Thesis\data\ext_loop02\APACHEJIT_MANIFEST.json")
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Saved:", mpath)


if __name__ == "__main__":
    main()
