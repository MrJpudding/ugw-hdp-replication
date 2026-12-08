"""
Independent S8 Integrity Audit (I1 & I2) Recomputation Script for Loop 02
(`loop-02-adaptive-gw-hybrid-hdp`).

Independently verifies:
  1. 8/8 FREEZE_MANIFEST.json SHA-256 hashes & 28/28 LOCKED_MANIFEST.json CSV hashes on disk.
  2. Strict 3-way disjointness (Dev-24 vs Locked-28 vs Loop 01 47-source pool, exact AND base-family short names).
  3. Exact UGW solver monotonicity at BOTH eps=0.05 AND frozen eps=0.12 (rho_kl=0.50) across alpha in {0.0, 0.45, 0.70, 1.0}.
  4. Independent recomputation of ALL saved G2 audit CSVs (`ext9`, `ext11`, `ablations`, `eb_q05`, `static21_m11`, `n_ge_100`)
     and `SplineLRT_SigPos` (`Pval < 0.05 & Coef > 0`), verifying max_abs_diff < 1e-8.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp")
EXT_L2 = Path(r"E:\Antigravity_Project\PhD_Thesis\data\ext_loop02")
G2_DIR = LOOP_DIR / "03_experiments" / "g2_heldout_test"
S5_DIR = LOOP_DIR / "03_experiments" / "s5_ablation"
AUD_DIR = LOOP_DIR / "08_audit"
AUD_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(r"e:\Antigravity_Project\PhD_Thesis\experiments\hdp_bench_v2")))
import audit_pairs_v2 as AP2
import data_loader_v2 as DL2
import ugw_solver as UGW


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _short_name(uid: str) -> str:
    return uid.split("/")[-1].lower().split("-")[0].split("_")[0]


def main():
    # 1. Cryptographic SHA-256 verification
    freeze = json.loads((LOOP_DIR / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    locked = json.loads((LOOP_DIR / "LOCKED_MANIFEST.json").read_text(encoding="utf-8"))

    freeze_ok = sum(1 for e in freeze["files"] if _sha256(Path(e["path"])) == e["sha256"])
    suite_dirs = {
        "defectors_py": EXT_L2 / "defectors_py_heldout_locked",
        "github15": EXT_L2 / "github15_heldout_locked",
        "apachejit": EXT_L2 / "apachejit_heldout_locked",
    }
    locked_ok = 0
    locked_total = 0
    locked_ids = set()
    for s, folder in suite_dirs.items():
        for e in locked[s]:
            locked_total += 1
            locked_ids.add(e["unit_id"])
            p = folder / f"{e['unit_id'].split('/')[-1]}.csv"
            if _sha256(p) == e["sha256"]:
                locked_ok += 1

    # 2. Strict 3-way disjointness (exact AND base-family short names)
    df_dev = pd.read_csv(S5_DIR / "s5_ablation_fresh24.csv")
    dev_ids = set(df_dev["unit_id"].unique())
    src_pool = DL2.load_loop01_static_source_pool()
    src_ids = set(src_pool.keys())

    dev_shorts = {_short_name(u) for u in dev_ids}
    locked_shorts = {_short_name(u) for u in locked_ids}
    src_shorts = {_short_name(u) for u in src_ids}

    overlap_dev_locked = sorted(dev_ids & locked_ids)
    overlap_dev_locked_short = sorted(dev_shorts & locked_shorts)
    overlap_src_locked = sorted(src_ids & locked_ids)
    overlap_src_locked_short = sorted(src_shorts & locked_shorts)

    # 3. Verify frozen UGW solver strict monotonicity at BOTH eps=0.05 and frozen eps=0.12
    rng = np.random.default_rng(42)
    A = rng.normal(size=(80, 12))
    B = rng.normal(size=(80, 15))
    Cs = np.corrcoef(A, rowvar=False)
    Ct = np.corrcoef(B, rowvar=False)
    M = np.abs(rng.normal(size=(12, 15)))
    ugw_mono_max_inc = {}
    for eps_val in (0.05, 0.12):
        worst_inc = 0.0
        for a in (0.0, 0.45, 0.70, 1.0):
            _, _, hist = UGW.solve_exact_fugw(Cs, Ct, M, alpha=a, eps=eps_val, rho_kl=0.50, return_history=True)
            diffs = np.diff(hist)
            inc = float(np.max(diffs)) if len(diffs) else 0.0
            worst_inc = max(worst_inc, inc)
        ugw_mono_max_inc[f"eps_{eps_val}"] = worst_inc

    # 4. Raw G2 Held-Out recomputation (N=27 non-degenerate)
    df_g2_raw = pd.read_csv(G2_DIR / "g2_heldout_28_all.csv")
    df_meta = pd.read_csv(G2_DIR / "g2_heldout_28_meta.csv")
    degen = sorted(df_meta[df_meta["n_pos"] == 0]["unit_id"].tolist())
    df_g2 = df_g2_raw[~df_g2_raw["unit_id"].isin(degen)].copy()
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

    def _diff_audit(re_df: pd.DataFrame, saved_path: Path) -> float:
        sv = pd.read_csv(saved_path)
        return float(np.nanmax(np.abs(re_df[num_cols].to_numpy(dtype=float) - sv[num_cols].to_numpy(dtype=float))))

    max_diff_ext9 = _diff_audit(AP2.compare_methods(df_g2, "CA-UGW-MPoE(Full)", ext9, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"]), G2_DIR / "g2_audit_full_vs_ext9_27.csv")
    max_diff_ext11 = _diff_audit(AP2.compare_methods(df_g2, "CA-UGW-MPoE(Full)", ext11, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"]), G2_DIR / "g2_audit_full_vs_ext11_27.csv")
    max_diff_ab = _diff_audit(AP2.compare_methods(df_g2, "CA-UGW-MPoE(Full)", ab_methods, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier"]), G2_DIR / "g2_audit_full_vs_ablations_27.csv")
    max_diff_eb05 = _diff_audit(AP2.compare_methods(df_g2, "EA_EBDensity(q05)_Full", ea_ctrls, ["Popt", "Recall20LOC", "eIFA", "Caliper_LOC_AUC"]), G2_DIR / "g2_audit_eb_q05_27.csv")

    df_h = pd.read_csv(G2_DIR / "g2_heavy_kernels_static21.csv")
    df_s21 = pd.concat([df_g2[df_g2["suite"].isin(["defectors_py", "github15"])], df_h.drop(columns=["runtime_s"])], ignore_index=True)
    max_diff_s21_m11 = _diff_audit(AP2.compare_methods(df_s21, "CA-UGW-MPoE(Full)", ext9 + ["KSETE", "EMKCA"], ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"]), G2_DIR / "g2_audit_static21_unified_m11.csv")
    max_diff_n100 = _diff_audit(AP2.compare_methods(df_g2[df_g2["n"] >= 100], "CA-UGW-MPoE(Full)", ext9, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC"]), G2_DIR / "g2_audit_n_ge_100_24.csv")

    # SplineLRT_SigPos exact check
    df_g2["SplineLRT_SigPos"] = ((df_g2["SizeCtrl_Pval"] < 0.05) & (df_g2["SizeCtrl_Coef"] > 0)).astype(float)
    md_lrt = float(df_g2[df_g2["method"] == "ManualDown"]["SplineLRT_SigPos"].mean())
    mu_lrt = float(df_g2[df_g2["method"] == "ManualUp"]["SplineLRT_SigPos"].mean())

    max_all = max(max_diff_ext9, max_diff_ext11, max_diff_ab, max_diff_eb05, max_diff_s21_m11, max_diff_n100)
    report = {
        "freeze_sha256_pass": f"{freeze_ok}/{len(freeze['files'])}",
        "locked_csv_sha256_pass": f"{locked_ok}/{locked_total}",
        "dev_vs_locked_overlap": overlap_dev_locked,
        "dev_vs_locked_short_overlap": overlap_dev_locked_short,
        "src_vs_locked_overlap": overlap_src_locked,
        "src_vs_locked_short_overlap": overlap_src_locked_short,
        "ugw_monotonicity_max_inc": ugw_mono_max_inc,
        "degenerate_single_class_units": degen,
        "evaluable_locked_units": int(df_g2["unit_id"].nunique()),
        "manual_down_spline_lrt_sigpos": md_lrt,
        "manual_up_spline_lrt_sigpos": mu_lrt,
        "max_abs_diff_ext9": max_diff_ext9,
        "max_abs_diff_ext11": max_diff_ext11,
        "max_abs_diff_ablations": max_diff_ab,
        "max_abs_diff_eb05": max_diff_eb05,
        "max_abs_diff_static21_m11": max_diff_s21_m11,
        "max_abs_diff_n_ge_100": max_diff_n100,
        "overall_i1_i2_pass": bool(
            freeze_ok == len(freeze["files"])
            and locked_ok == locked_total
            and len(overlap_dev_locked) == 0
            and len(overlap_dev_locked_short) == 0
            and len(overlap_src_locked) == 0
            and len(overlap_src_locked_short) == 0
            and max(ugw_mono_max_inc.values()) <= 1e-12
            and md_lrt == 0.0
            and mu_lrt == 0.0
            and max_all < 1e-8
        ),
    }
    out_json = AUD_DIR / "i1_i2_recompute_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
