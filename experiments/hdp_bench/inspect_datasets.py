import sys
sys.path.insert(0, r"e:\Antigravity_Project\PhD_Thesis\experiments\hdp_bench")
import numpy as np
import pandas as pd
from scipy.stats import skew
import data_loader as DL

dev_sub_set = {n for _, n in DL.DEV_SUBSET_UNITS}
pool = DL.load_dev_pool(subset_only=False)

print("=== FULL DEV GRID (28 Units; 8 Dev Subset marked DevSub) ===")
print(f"{'Role':6s} | {'Corpus':7s} | {'Project':11s} | {'RawN':5s} | {'CleanN':6s} | {'0LOC':4s} | {'Dim':3s} | {'Pos':4s} | {'Def%':5s} | {'MedLOC':6s} | {'SkewLOC':7s} | {'LOC_Col':26s} | {'Source'}")
tot_raw = tot_clean = tot_pos = 0
for corpus, name in DL.FULL_DEV_UNITS:
    ds = pool[name]
    role = "DevSub" if name in dev_sub_set else "DevFul"
    src = "P21_Zip" if "p21_csvs" in ds.source_path else "P10_Repo"
    tot_raw += ds.n_raw
    tot_clean += len(ds.y)
    tot_pos += int(ds.y.sum())
    print(f"{role:6s} | {corpus:7s} | {name:11s} | {ds.n_raw:5d} | {len(ds.y):6d} | {ds.n_dropped_zero_loc:4d} | {ds.X.shape[1]:3d} | {int(ds.y.sum()):4d} | {100*ds.y.mean():5.1f} | {np.median(ds.loc):6.1f} | {skew(ds.loc):7.2f} | {ds.loc_col:26s} | {src}")
print(f"TOTAL DEV (28 units): RawN={tot_raw}, CleanN={tot_clean}, Pos={tot_pos} ({100*tot_pos/tot_clean:.1f}%)")

print("\n=== LOCKED HELD-OUT TEST SET (15 Units; G2 LOCKED - headers & row counts only, NO labels read) ===")
tot_lock = 0
for corpus, name in DL.HELD_OUT_TEST_UNITS:
    p = DL._resolve_path(corpus, name)
    if p.suffix.lower() == ".arff":
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        attrs = [l.split()[1] for l in lines if l.lower().startswith("@attribute")]
        d_idx = next((i for i, l in enumerate(lines) if l.strip().lower() == "@data"), len(lines))
        nrows = sum(1 for l in lines[d_idx+1:] if l.strip() and not l.strip().startswith("%"))
        dim = len(attrs) - 1
    else:
        hdr = pd.read_csv(p, nrows=0)
        dim = len(hdr.columns) - 1
        nrows = sum(1 for _ in open(p, encoding="utf-8", errors="ignore")) - 1
    tot_lock += nrows
    src = "P15_JIRA" if corpus == "JIRA" else ("P21_Zip" if "p21_csvs" in str(p) else "P10_Repo")
    print(f"LOCKED | {corpus:7s} | {name:18s} | RawN={nrows:5d} | Dim={dim:2d} | LOC_Col={DL.CORPUS_LOC_COL[corpus]:26s} | Exists={p.exists()} | {src}")
print(f"TOTAL HELD-OUT (15 units): RawN={tot_lock}")
