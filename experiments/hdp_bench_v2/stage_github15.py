"""
Stage UnifiedBugDataset-1.2 GitHub-15 (Toth et al. 2016 / Ferenc et al. SQJ 2020)
into strict Dev (6 projects) vs G2-Locked Held-Out (9 projects), stratified by project size
before inspecting any target labels. Uses all 60 OpenStaticAnalyzer static metrics;
effort = LOC (> 0), label = (bug > 0).
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW_ZIP = Path(r"E:\Antigravity_Project\PhD_Thesis\data\ext_loop02\raw\UnifiedBugDataset-1.2.zip")
OUT_DEV = Path(r"E:\Antigravity_Project\PhD_Thesis\data\ext_loop02\github15_dev")
OUT_LOCKED = Path(r"E:\Antigravity_Project\PhD_Thesis\data\ext_loop02\github15_heldout_locked")
OUT_DEV.mkdir(parents=True, exist_ok=True)
OUT_LOCKED.mkdir(parents=True, exist_ok=True)

DEV_MAP = {
    "mcMMO": "UnifiedBugDataset-1.2/GitHub/csv-class/mcMMO-1.4.06-Unified.csv",
    "antlr4": "UnifiedBugDataset-1.2/GitHub/csv-class/antlr4-4.2-Unified.csv",
    "netty": "UnifiedBugDataset-1.2/GitHub/csv-class/Netty-Unified.csv",
    "mct": "UnifiedBugDataset-1.2/GitHub/csv-class/mct-1.7b1-Unified.csv",
    "hazelcast": "UnifiedBugDataset-1.2/GitHub/csv-class/hazelcast-3.3-EA-Unified.csv",
    "neo4j": "UnifiedBugDataset-1.2/GitHub/csv-class/Neo4j-Unified.csv",
}
LOCKED_MAP = {
    "android-uil": "UnifiedBugDataset-1.2/GitHub/csv-class/Android-Universal-Image-Loader-1.7.0-Unified.csv",
    "mapdb": "UnifiedBugDataset-1.2/GitHub/csv-class/mapdb-mapdb-0.9.6-Unified.csv",
    "oryx": "UnifiedBugDataset-1.2/GitHub/csv-class/oryx-Unified.csv",
    "junit": "UnifiedBugDataset-1.2/GitHub/csv-class/JUnit-Unified.csv",
    "ceylon-ide": "UnifiedBugDataset-1.2/GitHub/csv-class/ceylon-ide-eclipse-1.1.0-Unified.csv",
    "titan": "UnifiedBugDataset-1.2/GitHub/csv-class/titan-0.5.1-Unified.csv",
    "broadleaf": "UnifiedBugDataset-1.2/GitHub/csv-class/BroadleafCommerce-broadleaf-3.0.10-GA-Unified.csv",
    "orientdb": "UnifiedBugDataset-1.2/GitHub/csv-class/orientdb-1.6.2-Unified.csv",
    "elasticsearch": "UnifiedBugDataset-1.2/GitHub/csv-class/Elasticsearch-0.90.11-Unified.csv",
}

META_COLS = {"ID", "Type", "Name", "LongName", "Parent", "Component", "Path", "Line", "Column", "EndLine", "EndColumn", "bug"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    manifest = {"dev": [], "locked_heldout": []}
    with zipfile.ZipFile(RAW_ZIP) as zf:
        for split_name, fmap, out_dir in [
            ("dev", DEV_MAP, OUT_DEV),
            ("locked_heldout", LOCKED_MAP, OUT_LOCKED),
        ]:
            for short, zip_member in fmap.items():
                with zf.open(zip_member) as f:
                    df = pd.read_csv(f)
                feat_cols = [c for c in df.columns if c not in META_COLS]
                loc_raw = pd.to_numeric(df["LOC"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                valid = np.isfinite(loc_raw) & (loc_raw > 0.0)
                sub = df.loc[valid, feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).reset_index(drop=True)
                sub["effort_loc"] = loc_raw[valid]
                sub["buggy"] = (pd.to_numeric(df.loc[valid, "bug"], errors="coerce").fillna(0.0).to_numpy(dtype=float) > 0).astype(int)
                uid = f"GitHub15/{short}"
                seed = int(hashlib.sha256(uid.encode("utf-8")).hexdigest()[:8], 16)
                sub = sub.sample(frac=1.0, random_state=seed).reset_index(drop=True)
                out_path = out_dir / f"{short}.csv"
                sub.to_csv(out_path, index=False)
                rec = {
                    "unit_id": f"GitHub15/{short}",
                    "source_member": zip_member,
                    "n_raw": int(len(df)),
                    "n_valid": int(len(sub)),
                    "n_features": len(feat_cols),
                    "effort_min": float(sub["effort_loc"].min()),
                    "effort_median": float(sub["effort_loc"].median()),
                    "sha256": sha256_file(out_path),
                }
                if split_name == "dev":
                    rec["pos_rate"] = round(float(sub["buggy"].mean()), 4)
                manifest[split_name].append(rec)
                print(f"[{split_name:14s}] {short:14s} n={len(sub):5d}/{len(df):5d} d={len(feat_cols)} min_loc={rec['effort_min']:.1f}", flush=True)

    mpath = Path(r"E:\Antigravity_Project\PhD_Thesis\data\ext_loop02\GITHUB15_MANIFEST.json")
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Saved:", mpath)


if __name__ == "__main__":
    main()
