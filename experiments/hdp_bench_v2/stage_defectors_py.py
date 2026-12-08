"""
Stage Defectors (Mahbub et al., MSR 2023, Zenodo 7708984) into a 100% deduplicated,
forward-in-time static file-level Python benchmark (24 modern Python projects, 30 native
Python AST/Complexity/Halstead/OO metrics extracted from each unique filepath's EARLIEST
observed snapshot, effort = physical SLOC >= 1, label = file-level defect-proneness
ever_buggy = max(len(lines) > 0) across the observation window — matching the standard
file-level defect definition of PROMISE/AEEEM/JIRA/GitHub-15 with zero post-fix leakage).

Strict Split Hygiene:
  - 12 Dev vs 12 G2-Locked Held-Out partitioned strictly by unique_files metadata
    BEFORE inspecting any target labels.
  - Zero label statistics are printed or recorded for the locked held-out split.
  - Seals master LOCKED_MANIFEST.json across all 3 fresh Loop 02 corpora (28 locked units).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from python_ast_metrics import PYTHON_METRIC_COLS, extract_python_metrics

RAW_ZIP = Path(r"E:\Antigravity_Project\PhD_Thesis\data\ext_loop02\raw\defectors.zip")
EXT_DIR = Path(r"E:\Antigravity_Project\PhD_Thesis\data\ext_loop02")
OUT_DEV = EXT_DIR / "defectors_py_dev"
OUT_LOCKED = EXT_DIR / "defectors_py_heldout_locked"
OUT_DEV.mkdir(parents=True, exist_ok=True)
OUT_LOCKED.mkdir(parents=True, exist_ok=True)

DEV_REPOS = [
    "pipenv",
    "django-rest-framework",
    "jax",
    "scrapy",
    "openpilot",
    "celery",
    "spaCy",
    "transformers",
    "django",
    "cpython",
    "ray",
    "core",
]
LOCKED_REPOS = [
    "yolov5",
    "black",
    "redash",
    "localstack",
    "numpy",
    "poetry",
    "pandas",
    "scikit-learn",
    "lightning",
    "airflow",
    "sentry",
    "ansible",
]


def _extract_batch(sources):
    out = []
    for src in sources:
        if isinstance(src, bytes):
            src = src.decode("utf-8", errors="replace")
        m = extract_python_metrics(src)
        out.append([m[c] for c in PYTHON_METRIC_COLS])
    return out


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    t0 = time.time()
    all_target_repos = set(DEV_REPOS) | set(LOCKED_REPOS)
    # Pass 1: find exact EARLIEST (part, row_idx) snapshot AND file-level ever_buggy for every unique (repo, filepath)
    print("[Defectors] Pass 1: indexing earliest snapshot + file-level ever_buggy per (repo, filepath)...", flush=True)
    zf = zipfile.ZipFile(RAW_ZIP)
    parts = ["train", "val", "test"]
    meta_frames = []
    for part_ord, part in enumerate(parts):
        m = f"line_bug_prediction_splits/time/{part}.parquet.gzip"
        with zf.open(m) as f:
            pf = pq.ParquetFile(io.BytesIO(f.read()))
        df_m = pf.read(columns=["repo", "filepath", "datetime", "lines"]).to_pandas()
        df_m["part"] = part
        df_m["part_ord"] = part_ord
        df_m["row_pos"] = np.arange(len(df_m), dtype=np.int64)
        df_m = df_m[df_m["repo"].isin(all_target_repos)].copy()
        df_m["row_buggy"] = df_m["lines"].apply(lambda x: 1 if (x is not None and len(x) > 0) else 0).astype(np.int8)
        df_m.drop(columns=["lines"], inplace=True)
        meta_frames.append(df_m)
    meta_all = pd.concat(meta_frames, ignore_index=True)
    ever_map = meta_all.groupby(["repo", "filepath"], as_index=False)["row_buggy"].max().rename(columns={"row_buggy": "ever_buggy"})
    # Forward-in-time: extract static AST metrics from EARLIEST snapshot (chronological part_ord tie-break)
    # Mitigate right-censoring (S1 Critic C4): keep files first observed in `train` window so all files
    # share full forward observation horizon into val/test!
    meta = meta_all.sort_values(["datetime", "part_ord", "row_pos"]).groupby(["repo", "filepath"], as_index=False).head(1)
    meta = meta[meta["part"] == "train"].copy()
    meta = meta.merge(ever_map, on=["repo", "filepath"], how="left")
    print(f"[Defectors] Indexed {len(meta)} unique train-origin earliest-snapshot Python files across {meta['repo'].nunique()} repos in {time.time()-t0:.1f}s", flush=True)

    # Pass 2: stream small batches (2048 rows) to avoid PyArrow 32-bit binary offset overflow,
    # extract AST metrics on-the-fly across 6 cores, and drop raw source code immediately!
    metric_rows = []
    repo_list_out = []
    buggy_list_out = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for part in parts:
            sub_m = meta[meta["part"] == part]
            if sub_m.empty:
                continue
            pos_to_label = dict(zip(sub_m["row_pos"].tolist(), sub_m["ever_buggy"].tolist()))
            m = f"line_bug_prediction_splits/time/{part}.parquet.gzip"
            with zf.open(m) as f:
                pf = pq.ParquetFile(io.BytesIO(f.read()))
            offset = 0
            pending_src = []
            for batch in pf.iter_batches(batch_size=2048, columns=["repo", "content"]):
                b_len = batch.num_rows
                local_wanted = [p - offset for p in range(offset, offset + b_len) if p in pos_to_label]
                if local_wanted:
                    repos_col = batch.column(0)
                    cont_col = batch.column(1)
                    for idx in local_wanted:
                        repo_list_out.append(repos_col[idx].as_py())
                        pending_src.append(cont_col[idx].as_py())
                        buggy_list_out.append(int(pos_to_label[offset + idx]))
                offset += b_len
                if len(pending_src) >= 1800:
                    sub_chunks = [pending_src[i : i + 300] for i in range(0, len(pending_src), 300)]
                    for res in ex.map(_extract_batch, sub_chunks):
                        metric_rows.extend(res)
                    pending_src.clear()
            if pending_src:
                sub_chunks = [pending_src[i : i + 300] for i in range(0, len(pending_src), 300)]
                for res in ex.map(_extract_batch, sub_chunks):
                    metric_rows.extend(res)
                pending_src.clear()
            print(f"  extracted {part} (cumulative {len(metric_rows)}/{len(meta)} files) @ {time.time()-t0:.1f}s", flush=True)

    feat_df = pd.DataFrame(metric_rows, columns=PYTHON_METRIC_COLS)
    feat_df["repo"] = repo_list_out
    feat_df["effort_loc"] = np.maximum(feat_df["SLOC"].to_numpy(dtype=float), 1.0)
    feat_df["buggy"] = np.asarray(buggy_list_out, dtype=int)
    print(f"[Defectors] AST extraction complete for {len(feat_df)} files in {time.time()-t0:.1f}s!", flush=True)

    manifest = {"dev": [], "locked_heldout": [], "excluded_n1": ["freqtrade"]}
    keep_cols = PYTHON_METRIC_COLS + ["effort_loc", "buggy"]
    for split_name, repo_list, out_dir in [
        ("dev", DEV_REPOS, OUT_DEV),
        ("locked_heldout", LOCKED_REPOS, OUT_LOCKED),
    ]:
        for repo in repo_list:
            sub = feat_df[feat_df["repo"] == repo][keep_cols].reset_index(drop=True)
            uid = f"DefectorsPy/{repo}"
            seed = int(hashlib.sha256(uid.encode("utf-8")).hexdigest()[:8], 16)
            sub = sub.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            out_path = out_dir / f"{repo}.csv"
            sub.to_csv(out_path, index=False)
            rec = {
                "unit_id": f"DefectorsPy/{repo}",
                "repo": repo,
                "n_valid": int(len(sub)),
                "n_features": len(PYTHON_METRIC_COLS),
                "effort_min": float(sub["effort_loc"].min()),
                "effort_median": float(sub["effort_loc"].median()),
                "sha256": sha256_file(out_path),
            }
            if split_name == "dev":
                rec["pos_rate"] = round(float(sub["buggy"].mean()), 4)
            manifest[split_name].append(rec)
            print(f"[{split_name:14s}] {repo:22s} n={len(sub):5d} d={len(PYTHON_METRIC_COLS)} med_sloc={rec['effort_median']:.1f}", flush=True)

    mpath = EXT_DIR / "DEFECTORS_PY_MANIFEST.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Seal master LOCKED_MANIFEST.json across all 3 fresh Loop 02 corpora
    m_jit = json.loads((EXT_DIR / "APACHEJIT_MANIFEST.json").read_text(encoding="utf-8"))
    m_gh = json.loads((EXT_DIR / "GITHUB15_MANIFEST.json").read_text(encoding="utf-8"))
    master_locked = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "loop_id": "loop-02-adaptive-gw-hybrid-hdp",
        "policy": "100% fresh never-touched held-out split; zero overlap with Loop 01; zero label inspection prior to G2 approval",
        "counts": {
            "defectors_py_locked": len(manifest["locked_heldout"]),
            "github15_locked": len(m_gh["locked_heldout"]),
            "apachejit_locked": len(m_jit["locked_heldout"]),
            "total_locked": len(manifest["locked_heldout"]) + len(m_gh["locked_heldout"]) + len(m_jit["locked_heldout"]),
        },
        "defectors_py": manifest["locked_heldout"],
        "github15": m_gh["locked_heldout"],
        "apachejit": m_jit["locked_heldout"],
    }
    master_path = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp\LOCKED_MANIFEST.json")
    master_path.write_text(json.dumps(master_locked, indent=2), encoding="utf-8")
    print(f"\nMASTER G2 LOCKED MANIFEST SEALED ({master_locked['counts']['total_locked']} units):", master_path, flush=True)


if __name__ == "__main__":
    main()
