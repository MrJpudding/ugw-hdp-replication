#!/usr/bin/env python3
"""Cross-platform SHA-256 freeze verification, UGW monotonicity, and raw-CSV statistical audit."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments" / "hdp_bench_v2"))
import audit_pairs_v2 as AP2
import ugw_solver as UGW


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    print("=== 1. Verifying Study I SHA-256 Freeze Manifest (6/6 files) ===")
    m1_path = ROOT / "research/loops/loop-01-deconfounded-ea-hdp/03_experiments/g2_heldout_test/FREEZE_MANIFEST.json"
    m1 = json.loads(m1_path.read_text(encoding="utf-8"))
    for fname, expected in m1["files_sha256"].items():
        fpath = ROOT / "experiments/hdp_bench" / fname
        actual = sha256_file(fpath)
        assert actual == expected, f"Study I SHA-256 mismatch on {fname}: {actual} != {expected}"
        print(f"  [PASS] {fname}: {actual[:16]}...")

    print("\n=== 2. Verifying Study II SHA-256 Freeze Manifest (8/8 files) ===")
    m2_path = ROOT / "research/loops/loop-02-adaptive-gw-hybrid-hdp/FREEZE_MANIFEST.json"
    m2 = json.loads(m2_path.read_text(encoding="utf-8"))
    for entry in m2["files"]:
        fname = entry["file"]
        expected = entry["sha256"]
        if fname == "LOCKED_MANIFEST.json":
            fpath = ROOT / "research/loops/loop-02-adaptive-gw-hybrid-hdp/LOCKED_MANIFEST.json"
        else:
            fpath = ROOT / "experiments/hdp_bench_v2" / fname
        actual = sha256_file(fpath)
        assert actual == expected, f"Study II SHA-256 mismatch on {fname}: {actual} != {expected}"
        print(f"  [PASS] {fname}: {actual[:16]}...")

    print("\n=== 3. Verifying Exact Quadratic-KL UGW Solver Monotonicity ===")
    rng = np.random.default_rng(20261207)
    Cs = np.corrcoef(rng.standard_normal((80, 12)), rowvar=False)
    Ct = np.corrcoef(rng.standard_normal((90, 15)), rowvar=False)
    M = rng.uniform(0.0, 1.0, size=(12, 15))
    max_inc = 0.0
    for alpha in [0.0, 0.45, 0.70, 1.0]:
        _, _, objs = UGW.solve_exact_fugw(Cs, Ct, M, alpha=alpha, eps=0.12, rho_kl=0.50, return_history=True)
        diffs = np.diff(objs)
        if len(diffs) > 0:
            max_inc = max(max_inc, float(np.max(diffs)))
    assert max_inc <= 1e-12, f"Non-monotone BCD increase: {max_inc}"
    print(f"  [PASS] Exact UGW BCD monotone descent verified (max_inc = {max_inc:.3e})")

    print("\n=== 4. Recomputing All 6 Study II Confirmatory Audit Tables from Raw CSVs ===")
    g2_dir = ROOT / "research/loops/loop-02-adaptive-gw-hybrid-hdp/03_experiments/g2_heldout_test"
    df_raw = pd.read_csv(g2_dir / "g2_heldout_28_all.csv")
    df_g2 = df_raw[df_raw["unit_id"] != "ApacheJIT/hadoop"].copy()
    assert df_g2["unit_id"].nunique() == 27

    ext9 = ["ONE", "ManualDown", "Z-Sum", "Resid-Z-Sum", "CLAMI", "HDP-KS", "CCA+(LOC-align)", "Loop01_SafeGate-FUGW", "Loop01_PureGW"]
    ext11 = ext9 + ["Loop01_FUGW_Unweighted", "Loop01_PureGW_Unweighted"]
    ab_methods = [
        "Ab1_PureGW-Exact(a=1.0)", "Ab2_FixedAnchor(a=0.45)", "Ab3_NoPoE(WeightedLin)",
        "Ab3b_NoPoE(UnifLin)", "Ab4_NoGWPrec(UnifPoE)", "Ab4b_GWOnly(NoSqrtN)",
        "Ab5_NoJointLOC", "Ab6_DualSpace-MPoE",
    ]
    ea_ctrls = ["ManualUp", "EA-Z(ManualDown)", "EA-Z(Z-Sum)", "EA-Z(CLAMI)", "EA-Z(Loop01_PureGW)", "EA_EAZ(0.05)_Full", "EA_RawRatio(p/LOC)_Full"]
    num_cols = ["cand_mean", "base_mean", "gain_mean", "ci95_lo", "ci95_hi", "cliffs_delta", "p_raw", "p_holm"]

    def diff_audit(re_df: pd.DataFrame, fname: str) -> float:
        sv = pd.read_csv(g2_dir / fname)
        return float(np.nanmax(np.abs(re_df[num_cols].to_numpy(dtype=float) - sv[num_cols].to_numpy(dtype=float))))

    d_ext9 = diff_audit(AP2.compare_methods(df_g2, "CA-UGW-MPoE(Full)", ext9, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"]), "g2_audit_full_vs_ext9_27.csv")
    d_ext11 = diff_audit(AP2.compare_methods(df_g2, "CA-UGW-MPoE(Full)", ext11, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"]), "g2_audit_full_vs_ext11_27.csv")
    d_ab = diff_audit(AP2.compare_methods(df_g2, "CA-UGW-MPoE(Full)", ab_methods, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier"]), "g2_audit_full_vs_ablations_27.csv")
    d_eb = diff_audit(AP2.compare_methods(df_g2, "EA_EBDensity(q05)_Full", ea_ctrls, ["Popt", "Recall20LOC", "eIFA", "Caliper_LOC_AUC"]), "g2_audit_eb_q05_27.csv")

    df_h = pd.read_csv(g2_dir / "g2_heavy_kernels_static21.csv")
    df_s21 = pd.concat([df_g2[df_g2["suite"].isin(["defectors_py", "github15"])], df_h.drop(columns=["runtime_s"])], ignore_index=True)
    d_s21 = diff_audit(AP2.compare_methods(df_s21, "CA-UGW-MPoE(Full)", ext9 + ["KSETE", "EMKCA"], ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"]), "g2_audit_static21_unified_m11.csv")
    d_n100 = diff_audit(AP2.compare_methods(df_g2[df_g2["n"] >= 100], "CA-UGW-MPoE(Full)", ext9, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC"]), "g2_audit_n_ge_100_24.csv")

    max_diff = max(d_ext9, d_ext11, d_ab, d_eb, d_s21, d_n100)
    assert max_diff <= 1e-10, f"Audit table mismatch: {max_diff}"
    print(f"  [PASS] All 6 confirmatory audit tables verified (max_abs_diff = {max_diff:.3e})")

    df_g2["SplineLRT_SigPos"] = ((df_g2["SizeCtrl_Pval"] < 0.05) & (df_g2["SizeCtrl_Coef"] > 0)).astype(float)
    md_lrt = float(df_g2[df_g2["method"] == "ManualDown"]["SplineLRT_SigPos"].mean())
    mu_lrt = float(df_g2[df_g2["method"] == "ManualUp"]["SplineLRT_SigPos"].mean())
    assert md_lrt == 0.0 and mu_lrt == 0.0
    print(f"  [PASS] Zero row-order tie leakage verified: ManualDown={md_lrt:.4f}, ManualUp={mu_lrt:.4f}")
    print("\nALL REPLICATION INTEGRITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
