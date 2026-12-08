"""
Summarize saved single-shot G2 Held-Out CSVs (`g2_heldout_28_all.csv`,
`g2_defectors_py_stub_sensitivity.csv`, `g2_heldout_28_meta.csv`,
`g2_heavy_kernels_static21.csv`) with ZERO re-runs or model edits.

Post-Pass-A / S8 Fixes (strictly post-hoc on saved CSVs):
  - Fixes `SplineLRT` to match S0/S5 `SplineLRT_SigPos`: (SizeCtrl_Pval < 0.05) & (SizeCtrl_Coef > 0).
  - Adds unified Static-21 Holm-Bonferroni (`m=11`: ext_9 + KSETE + EMKCA) with 95% CIs (`g2_audit_static21_unified_m11.csv`).
  - Adds post-hoc `n >= 100` (`N=24`) sensitivity audit excluding tiny projects (`yolov5`, `black`, `android-uil`).
  - Adds `HDP-KS` mechanistic `Recall20LOC` / `Popt` / `MCC_SSC` table across all 3 suites.
  - Populates canonical `ledger_dev.csv` and `ledger_test.csv` from raw CSVs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import audit_pairs_v2 as AP2

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp")
OUT_DIR = LOOP_DIR / "03_experiments" / "g2_heldout_test"
S5_DIR = LOOP_DIR / "03_experiments" / "s5_ablation"


def _fmt_table(df: pd.DataFrame, methods: List[str], cols: List[str]) -> str:
    d = df.copy()
    d["SplineLRT_SigPos"] = ((d["SizeCtrl_Pval"] < 0.05) & (d["SizeCtrl_Coef"] > 0)).astype(float)
    sub = d[d["method"].isin(methods)].groupby("method")[cols].mean().reindex(methods)
    if "MCC_SNM" in cols:
        worst = d[d["method"].isin(methods)].groupby("method")["MCC_SNM"].min().reindex(methods)
        sub["Worst_MCC"] = worst
    sub = sub.reset_index()
    for c in sub.columns:
        if c != "method":
            sub[c] = sub[c].round(4)
    return sub.to_markdown(index=False)


def main():
    ver = json.loads((OUT_DIR / "sha256_verification.json").read_text(encoding="utf-8"))
    df_raw = pd.read_csv(OUT_DIR / "g2_heldout_28_all.csv")
    df_stub = pd.read_csv(OUT_DIR / "g2_defectors_py_stub_sensitivity.csv")
    df_meta = pd.read_csv(OUT_DIR / "g2_heldout_28_meta.csv")
    df_heavy = pd.read_csv(OUT_DIR / "g2_heavy_kernels_static21.csv")

    degenerate = sorted(df_meta[df_meta["n_pos"] == 0]["unit_id"].tolist())
    df = df_raw[~df_raw["unit_id"].isin(degenerate)].copy()
    n_eval = df["unit_id"].nunique()
    assert n_eval == 27, f"Expected 27 evaluable units, got {n_eval}"

    df["SplineLRT_SigPos"] = ((df["SizeCtrl_Pval"] < 0.05) & (df["SizeCtrl_Coef"] > 0)).astype(float)
    md_lrt = float(df[df["method"] == "ManualDown"]["SplineLRT_SigPos"].mean())
    mu_lrt = float(df[df["method"] == "ManualUp"]["SplineLRT_SigPos"].mean())
    print(f"[G2-Sum] Evaluable locked projects: {n_eval}/28 (excluded single-class n_pos=0: {degenerate})")
    print(f"[G2-Sum] Tie-Leakage Guard (SigPos): ManualDown={md_lrt:.4f}, ManualUp={mu_lrt:.4f}")

    ext_9 = [
        "ONE", "ManualDown", "Z-Sum", "Resid-Z-Sum", "CLAMI",
        "HDP-KS", "CCA+(LOC-align)", "Loop01_SafeGate-FUGW", "Loop01_PureGW",
    ]
    ext_11 = ext_9 + ["Loop01_FUGW_Unweighted", "Loop01_PureGW_Unweighted"]
    ab_methods = [
        "Ab1_PureGW-Exact(a=1.0)",
        "Ab2_FixedAnchor(a=0.45)",
        "Ab3_NoPoE(WeightedLin)",
        "Ab3b_NoPoE(UnifLin)",
        "Ab4_NoGWPrec(UnifPoE)",
        "Ab4b_GWOnly(NoSqrtN)",
        "Ab5_NoJointLOC",
        "Ab6_DualSpace-MPoE",
    ]
    ea_ctrls = [
        "ManualUp", "EA-Z(ManualDown)", "EA-Z(Z-Sum)", "EA-Z(CLAMI)",
        "EA-Z(Loop01_PureGW)", "EA_EAZ(0.05)_Full", "EA_RawRatio(p/LOC)_Full",
    ]

    aud_ext9 = AP2.compare_methods(df, "CA-UGW-MPoE(Full)", ext_9, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"])
    aud_ext11 = AP2.compare_methods(df, "CA-UGW-MPoE(Full)", ext_11, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"])
    aud_ab = AP2.compare_methods(df, "CA-UGW-MPoE(Full)", ab_methods, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier"])
    aud_eb05 = AP2.compare_methods(df, "EA_EBDensity(q05)_Full", ea_ctrls, ["Popt", "Recall20LOC", "eIFA", "Caliper_LOC_AUC"])
    aud_eb10 = AP2.compare_methods(df, "EA_EBDensity(q10)_Full", ea_ctrls, ["Popt", "Recall20LOC", "eIFA", "Caliper_LOC_AUC"])

    # Unified Static-21 Holm-Bonferroni (m=11: ext_9 + KSETE + EMKCA)
    df_s21 = pd.concat([df[df["suite"].isin(["defectors_py", "github15"])], df_heavy.drop(columns=["runtime_s"])], ignore_index=True)
    aud_s21_m11 = AP2.compare_methods(
        df_s21, "CA-UGW-MPoE(Full)", ext_9 + ["KSETE", "EMKCA"],
        ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"],
    )
    # Also unified Static-21 m=13 (ext_11 + KSETE + EMKCA)
    aud_s21_m13 = AP2.compare_methods(
        df_s21, "CA-UGW-MPoE(Full)", ext_11 + ["KSETE", "EMKCA"],
        ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"],
    )

    # Post-hoc n >= 100 sensitivity (N=24, excluding yolov5 n=40, black n=49, android-uil n=84)
    df_n100 = df[df["n"] >= 100].copy()
    assert df_n100["unit_id"].nunique() == 24
    aud_n100 = AP2.compare_methods(df_n100, "CA-UGW-MPoE(Full)", ext_9, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC"])

    aud_ext9.to_csv(OUT_DIR / "g2_audit_full_vs_ext9_27.csv", index=False)
    aud_ext11.to_csv(OUT_DIR / "g2_audit_full_vs_ext11_27.csv", index=False)
    aud_ab.to_csv(OUT_DIR / "g2_audit_full_vs_ablations_27.csv", index=False)
    aud_eb05.to_csv(OUT_DIR / "g2_audit_eb_q05_27.csv", index=False)
    aud_eb10.to_csv(OUT_DIR / "g2_audit_eb_q10_27.csv", index=False)
    aud_s21_m11.to_csv(OUT_DIR / "g2_audit_static21_unified_m11.csv", index=False)
    aud_s21_m13.to_csv(OUT_DIR / "g2_audit_static21_unified_m13.csv", index=False)
    aud_n100.to_csv(OUT_DIR / "g2_audit_n_ge_100_24.csv", index=False)

    # HDP-KS mechanistic Recall20LOC / Popt / MCC_SSC diagnostic across all 3 suites
    hdpks_diag = (
        df[df["method"].isin(["CA-UGW-MPoE(Full)", "Ab1_PureGW-Exact(a=1.0)", "HDP-KS", "ManualDown", "CLAMI"])]
        .groupby(["suite", "method"])[["MCC_SNM", "MCC_SSC", "Recall20LOC", "Popt", "eIFA", "coverage"]]
        .mean()
        .round(4)
        .reset_index()
    )
    hdpks_diag.to_csv(OUT_DIR / "g2_hdpks_recall20_diagnostic.csv", index=False)

    # Populate canonical ledger_dev.csv & ledger_test.csv cleanly
    df_s5 = pd.read_csv(S5_DIR / "s5_ablation_fresh24.csv")
    df_s5.to_csv(LOOP_DIR / "03_experiments" / "ledger_dev.csv", index=False)
    df_raw.to_csv(LOOP_DIR / "03_experiments" / "ledger_test.csv", index=False)

    main_methods = [
        "ONE", "ManualDown", "Z-Sum", "Resid-Z-Sum", "CLAMI",
        "HDP-KS", "CCA+(LOC-align)",
        "Loop01_SafeGate-FUGW", "Loop01_FUGW_Unweighted",
        "Loop01_PureGW", "Loop01_PureGW_Unweighted",
        "CA-UGW-MPoE(Full)",
        *ab_methods,
    ]
    ea_methods = [
        "ManualUp", "EA-Z(ManualDown)", "EA-Z(Z-Sum)", "EA-Z(CLAMI)", "EA-Z(Loop01_PureGW)",
        "EA_EBDensity(q05)_Full", "EA_EBDensity(q10)_Full", "EA_RawRatio(p/LOC)_Full", "EA_EAZ(0.05)_Full",
    ]
    main_cols = ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "eIFA", "Brier", "ECE", "SplineLRT_SigPos", "coverage"]
    suite_cols = ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "eIFA", "Brier", "coverage"]
    ea_cols = ["Popt", "Recall20LOC", "eIFA", "Caliper_LOC_AUC", "MCC_SNM", "MCC_SSC"]
    aud_cols = ["baseline", "metric", "cand_mean", "base_mean", "gain_mean", "ci95_lo", "ci95_hi", "wins", "ties", "losses", "cliffs_delta", "p_raw", "p_holm"]

    lines = [
        "# Loop 02 G2 Single-Shot Frozen Confirmatory Report (N=27 Evaluable Brand-New Locked Projects)\n",
        f"- **Freeze Integrity**: `{ver['freeze_files_passed']}/{ver['freeze_files_total']}` frozen code/manifest SHA-256 verified; `{ver['locked_csvs_passed']}/{ver['locked_csvs_total']}` locked Held-Out CSV SHA-256 verified (`sha256_verification.json`).",
        "- **Blind-Lock Single-Class Disclosure**: Upon G2 unlock, `ApacheJIT/hadoop` ($n=11{,}964$) was found to contain **`n_pos = 0`** and constant `fix = 0` (`d = 12`) in upstream Zenodo `ApacheJIT` (`5907847`), making binary discrimination metrics undefined (`NaN`). All 28 units are preserved verbatim in `g2_heldout_28_all.csv`; all summary tables and paired statistical tests below evaluate the **`N = 27`** non-degenerate two-class locked projects (`12 DefectorsPy` + `9 GitHub15` + `6 ApacheJIT`).",
        f"- **Tie-Leakage Guard (`SplineLRT_SigPos`: `Pval < 0.05 & Coef > 0`)**: `ManualDown = {md_lrt:.4f}`, `ManualUp = {mu_lrt:.4f}`.\n",
        "## 1. Overall Held-Out Leaderboard (N=27: 12 Python DefectorsPy + 9 GitHub15 + 6 ApacheJIT)\n",
        _fmt_table(df, main_methods, main_cols),
        "\n## 2. Per-Suite Held-Out Breakdown\n",
    ]
    for suite_key, title in [
        ("defectors_py", "DefectorsPy Python Locked (N=12)"),
        ("github15", "GitHub-15 Modern Java Locked (N=9)"),
        ("apachejit", "ApacheJIT Raw-Churn Locked (N=6 Evaluable; hadoop n_pos=0 excluded)"),
    ]:
        lines.append(f"### {title}\n")
        lines.append(_fmt_table(df[df["suite"] == suite_key], main_methods, suite_cols))
        lines.append("")

    stub_order = [
        "CA-UGW-MPoE(Full)", "Ab5_NoJointLOC", "Loop01_PureGW", "Loop01_SafeGate-FUGW",
        "ManualDown", "CLAMI", "EA_EBDensity(q05)_Full", "EA_EBDensity(q10)_Full",
        "EA-Z(Loop01_PureGW)", "EA-Z(CLAMI)", "ManualUp",
    ]
    lines.extend([
        "## 3. Decoupled Effort-Aware Head Leaderboard (N=27 Locked)\n",
        _fmt_table(df, ea_methods, ea_cols),
        "\n### Paired Audit: `EA_EBDensity(q05)_Full` vs EA Controls (N=27, with 95% Bootstrap CIs)\n",
        aud_eb05[aud_cols].round(4).to_markdown(index=False),
        "\n### Paired Audit: `EA_EBDensity(q10)_Full` vs EA Controls (N=27, with 95% Bootstrap CIs)\n",
        aud_eb10[aud_cols].round(4).to_markdown(index=False),
        "\n## 4. DefectorsPy Locked Stub-Exclusion Sensitivity (`SLOC > 5` Post-Hoc Evaluation Mask, N=12 Python)\n",
        df_stub.groupby("method")[["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Popt", "eIFA", "Brier"]].mean().reindex(stub_order).round(4).reset_index().to_markdown(index=False),
        "\n## 5. Paired Audit: `CA-UGW-MPoE(Full)` vs Full `ext_11` Baseline Family (N=27, with 95% Bootstrap CIs)\n",
        aud_ext11[aud_cols].round(4).to_markdown(index=False),
        "\n## 6. Paired Audit: `CA-UGW-MPoE(Full)` vs 8 Pre-Registered Component Ablations (N=27, with 95% Bootstrap CIs)\n",
        aud_ab[aud_cols].round(4).to_markdown(index=False),
        "\n## 7. Unified Static-21 Paired Audit (`m = 11`: ext_9 + KSETE + EMKCA, N=21)\n",
        aud_s21_m11[aud_cols].round(4).to_markdown(index=False),
        "\n## 8. Post-Hoc `n >= 100` Sensitivity Check (N=24, excluding `yolov5`, `black`, `android-uil`)\n",
        aud_n100[aud_cols].round(4).to_markdown(index=False),
        "\n## 9. HDP-KS Mechanistic `MCC_SSC` / `Recall20LOC` / `Popt` Diagnostic by Suite\n",
        hdpks_diag.to_markdown(index=False),
        "\n## 10. Per-Project Locked Metadata & Adaptive Coupling Diagnostics (All 28 Sealed Units)\n",
        df_meta[["suite", "unit_id", "n", "d", "n_pos", "pos_rate", "effort_median", "c_T", "alpha_T", "hdp_ks_cov", "cca_cov", "ca_suite_s"]].round(4).to_markdown(index=False),
    ])

    summary_path = OUT_DIR / "g2_heldout_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[G2-Sum] Wrote updated {summary_path} (SplineLRT_SigPos + ext11 + Static21 m=11 + n>=100 + CIs + canonical ledgers)")


if __name__ == "__main__":
    main()
