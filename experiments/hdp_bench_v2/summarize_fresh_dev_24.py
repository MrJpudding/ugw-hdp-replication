"""
Aggregate all 24 Fresh Dev projects (12 DefectorsPy + 6 GitHub15 + 6 ApacheJIT)
into a single auditable summary with built-in Holm-Bonferroni & Cliff's delta.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"e:\Antigravity_Project\PhD_Thesis\experiments\hdp_bench_v2")
import audit_pairs_v2 as AP2

BASE_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp\03_experiments\baseline")

df_py = pd.read_csv(BASE_DIR / "defectors_py_dev_baselines.csv")
df_gh = pd.read_csv(BASE_DIR / "github15_dev_baselines.csv")
df_jit = pd.read_csv(BASE_DIR / "apachejit_dev_baselines.csv")
df_jit["suite"] = "apachejit"

df_all = pd.concat([df_py, df_gh, df_jit], ignore_index=True)
df_all.to_csv(BASE_DIR / "fresh_dev_24_baselines.csv", index=False)


def summarize(sub: pd.DataFrame) -> pd.DataFrame:
    agg = (
        sub.groupby("method", sort=False)
        .agg(
            n_units=("unit_id", "nunique"),
            coverage=("coverage", "mean"),
            MCC_SNM=("MCC_SNM", "mean"),
            Caliper=("Caliper_LOC_AUC", "mean"),
            AUC=("AUC", "mean"),
            MCC_SSC=("MCC_SSC", "mean"),
            Popt=("Popt", "mean"),
            Rec20LOC=("Recall20LOC", "mean"),
            eIFA=("eIFA", "mean"),
            Brier=("Brier", "mean"),
            ECE=("ECE", "mean"),
            SplineLRT=("SizeCtrl_Pval", lambda s: float(np.mean((s < 0.05) & (sub.loc[s.index, "SizeCtrl_Coef"] > 0)))),
            Worst_MCC=("MCC_SNM", "min"),
        )
        .reset_index()
    )
    return agg


lines = [
    "# Loop 02 Fresh Dev-24 Baseline & Loop-01 Frozen Anchor Report",
    "",
    "- **Total Fresh Dev Units**: **24 independent projects** across 3 brand-new schemas/languages (zero overlap with Loop 01 G2 Locked Test):",
    "  - `DefectorsPy` (12 modern Python projects, 30 native forward-in-time static AST metrics, `ever_buggy`)",
    "  - `GitHub15` (6 modern GitHub Java projects, 60 OpenStaticAnalyzer static metrics)",
    "  - `ApacheJIT` (6 modern Apache projects, 13 Kamei commit-process metrics, raw integer `la+ld >= 1`)",
    "- **Source Pool**: Loop 01's 47 static Java/C++ families (strictly cross-corpus & same-family-name excluded).",
    "",
    "## 1. Overall Fresh Dev-24 Leaderboard (N=24)",
    "",
    summarize(df_all).round(4).to_markdown(index=False),
    "",
    "## 2. Per-Suite Breakdowns",
    "",
    "### 2.1 Track A-Py: Cross-Language Static Python (`DefectorsPy`, N=12)",
    "",
    summarize(df_py).round(4).to_markdown(index=False),
    "",
    "### 2.2 Track A-GH: Modern OpenStaticAnalyzer Java (`GitHub15`, N=6)",
    "",
    summarize(df_gh).round(4).to_markdown(index=False),
    "",
    "### 2.3 Track B-JIT: Modern Raw-Churn Commit JIT (`ApacheJIT`, N=6)",
    "",
    summarize(df_jit).round(4).to_markdown(index=False),
    "",
    "## 3. Paired Statistical Audit: `Loop01_PureGW` vs External Baselines on Fresh Dev-24 (`audit_pairs_v2.py`)",
    "",
]

baselines_ext = [
    "ONE",
    "ManualDown",
    "Z-Sum",
    "Resid-Z-Sum",
    "CLAMI",
    "HDP-KS",
    "CCA+(LOC-align)",
    "Loop01_SafeGate-FUGW",
    "Loop01_FUGW_Unweighted",
]
aud = AP2.compare_methods(df_all, "Loop01_PureGW", baselines_ext, ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"])
aud.to_csv(BASE_DIR / "audit_pairs_fresh_dev24_puregw.csv", index=False)
lines.append(aud[["baseline", "metric", "n_units", "cand_mean", "base_mean", "gain_mean", "wins", "ties", "losses", "cliffs_delta", "p_raw", "p_holm"]].round(4).to_markdown(index=False))

out_md = BASE_DIR / "fresh_dev_24_summary.md"
out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Wrote:", out_md)
agg_all = summarize(df_all)
print("\n=== FRESH DEV-24 OVERALL (POST S1-CRITIC HYGIENE FIX) ===")
print(agg_all.round(4).to_string(index=False))
md_lrt = float(agg_all.loc[agg_all["method"] == "ManualDown", "SplineLRT"].iloc[0])
mu_lrt = float(agg_all.loc[agg_all["method"] == "ManualUp", "SplineLRT"].iloc[0])
print(f"\n[SANITY CHECK] ManualDown SplineLRT={md_lrt:.4f}, ManualUp SplineLRT={mu_lrt:.4f} (target: 0.0000)")
assert md_lrt == 0.0 and mu_lrt == 0.0, f"Leakage check failed! md={md_lrt}, mu={mu_lrt}"
print("\n=== KEY PAIRED AUDIT (PureGW vs Baselines, N=24) ===")
print(aud[aud["metric"].isin(["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier"])][["baseline", "metric", "gain_mean", "wins", "ties", "losses", "cliffs_delta", "p_raw", "p_holm"]].round(4).to_string(index=False))
