"""
S8 Integrity Audit Check I1 (Score Reproducibility) + I2 (SHA-256 Freeze Verification)
+ Exact Holm-Bonferroni Multiple-Testing Check (supplementary dev/test analysis for S6 rebuttal).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import data_loader as DL
import metrics as M
import run_s5_refined_audit as S5R

G2_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp\03_experiments\g2_heldout_test")
S5_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp\03_experiments\s5_ablation")


def main() -> None:
    warnings.filterwarnings("ignore")
    print("=== 1. I2 SHA-256 FREEZE MANIFEST VERIFICATION ===")
    manifest = json.loads((G2_DIR / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    all_match = True
    for fn, expected in manifest["files_sha256"].items():
        actual = hashlib.sha256((THIS_DIR / fn).read_bytes()).hexdigest()
        ok = (actual == expected)
        all_match = all_match and ok
        print(f"  {fn:34s}: {'MATCH' if ok else 'MISMATCH'} ({actual[:12]})")
    print(f"I2_SHA256_ALL_MATCH = {all_match}")

    print("\n=== 2. I1 DETERMINISTIC SCORE REPRODUCTION CHECK (3 Dev + 3 Held-Out JIRA/Legacy) ===")
    dev_pool = DL.load_dev_pool(subset_only=False)
    dev_views = {k: S5R.RankGaussView(ds.X, ds.loc) for k, ds in dev_pool.items()}
    df_s5 = pd.read_csv(S5_DIR / "s5_refined_track_a_metrics.csv")
    df_g2 = pd.read_csv(G2_DIR / "g2_track_a_test_unit_metrics.csv")

    checks = [
        ("DEV", "AEEEM", "EQ", df_s5, "S5_Refined_SafeGate-FUGW"),
        ("DEV", "NASA", "KC1", df_s5, "S5_Refined_SafeGate-FUGW"),
        ("DEV", "PROMISE", "ant-1.7", df_s5, "S5_Refined_SafeGate-FUGW"),
        ("G2", "JIRA", "activemq-5.0.0", df_g2, "SafeGate-FUGW(Frozen)"),
        ("G2", "JIRA", "jruby-1.1", df_g2, "SafeGate-FUGW(Frozen)"),
        ("G2", "PROMISE", "prop-5", df_g2, "SafeGate-FUGW(Frozen)"),
    ]
    max_err = 0.0
    for split, corpus, name, ref_df, mname in checks:
        t0 = time.time()
        target = DL.load_project(corpus, name, allow_heldout_g2=(split == "G2"))
        srcs = [(dev_views[s.name], s.y, s.name) for s in dev_pool.values() if s.corpus != corpus and s.name != name]
        tv = S5R.RankGaussView(target.X, target.loc)
        p_full, _, _ = S5R.predict_s5_refined(srcs, tv)
        res = M.evaluate_all(target.y, p_full, target.loc, probs=p_full)
        ref = ref_df[(ref_df["method"] == mname) & (ref_df["unit_id"] == name)].iloc[0]
        errs = {k: abs(float(res[k]) - float(ref[k])) for k in ("MCC_SNM", "Caliper_LOC_AUC", "AUC", "Brier")}
        m_e = max(errs.values())
        max_err = max(max_err, m_e)
        print(f"  [{split:3s}] {corpus:7s}/{name:15s} ({time.time()-t0:4.2f}s) | max_abs_diff={m_e:.2e} | AUC={res['AUC']:.4f} (ref {ref['AUC']:.4f}) | MCC={res['MCC_SNM']:.4f} (ref {ref['MCC_SNM']:.4f})")
    print(f"I1_MAX_ABS_DIFF = {max_err:.2e} -> {'PASS' if max_err < 1e-6 else 'FAIL'}")

    print("\n=== 3. HOLM-BONFERRONI ADJUSTED P-VALUES (DEV N=31 & G2 ALL-16 / JIRA-7) ===")
    for label, jpath, prefix in [
        ("DEV-31", S5_DIR / "audit_pairs_s5_refined.json", "S5_Refined_vs_"),
        ("G2-ALL16", G2_DIR / "audit_pairs_test.json", "Frozen_vs_"),
        ("G2-JIRA7", G2_DIR / "audit_pairs_test_jira7.json", "Frozen_vs_"),
    ]:
        aud = json.loads(jpath.read_text(encoding="utf-8"))
        baselines_8 = ["ManualDown", "Z-Sum", "CLAMI", "ONE", "HDP-KS", "KSETE", "EMKCA", "CCA+(LOC-align)"]
        print(f"\n[{label}] Holm-Bonferroni across 8 primary baselines:")
        for met in ("AUC", "Caliper_LOC_AUC", "MCC_SNM"):
            items = []
            for c in aud["comparisons"]:
                if c["metric"] == met and c["comparison_id"].startswith(prefix):
                    b = c["comparison_id"][len(prefix):]
                    if b in baselines_8:
                        items.append((b, c["mean_of_unit_deltas"], c["sign_flip_p_two_sided"]))
            items.sort(key=lambda x: x[2])
            m = len(items)
            adj = []
            prev = 0.0
            for idx, (b, d, p) in enumerate(items):
                p_h = min(1.0, max(prev, p * (m - idx)))
                prev = p_h
                adj.append((b, d, p, p_h))
            sig_list = [f"{b}(d={d:+.3f},p={p:.4f},p_H={ph:.4f})" for b, d, p, ph in adj if ph < 0.05]
            print(f"  {met:15s}: {len(sig_list)}/{m} Holm-sig -> {', '.join(sig_list) if sig_list else 'none'}")


if __name__ == "__main__":
    main()
