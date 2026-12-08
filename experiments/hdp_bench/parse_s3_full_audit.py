"""Parse audit_pairs_full_dev.json and diagnose per-unit winners/losers on 31-unit Full Dev."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

EXP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp\03_experiments\s3_full_dev")
d = json.loads((EXP_DIR / "audit_pairs_full_dev.json").read_text(encoding="utf-8"))

print(f"TOTAL COMPARISONS IN AUDIT: {len(d['comparisons'])}")
print("\n=== 1. KEY TRACK A PAIRED COMPARISONS (N=31 INDEPENDENT UNITS, EXACT/MC SIGN-FLIP p, 5000 BOOTSTRAP) ===")
targets = (
    "idea-07_PriorBridge_vs_",
    "idea-03_SafeGate(FUGW_v2)_vs_",
    "idea-03_SafeGate(SR-Match_v2)_vs_",
    "idea-01_FUGW_v2_vs_",
)
for c in d["comparisons"]:
    cid = c["comparison_id"]
    met = c["metric"]
    if met in ("MCC_SNM", "Caliper_LOC_AUC", "AUC", "Brier") and any(cid.startswith(t) for t in targets):
        if any(cid.endswith(b) for b in ("ManualDown", "Z-Sum", "CLAMI", "ONE", "HDP-KS", "KSETE", "EMKCA", "CCA+(LOC-align)", "PriorBridge")):
            ci = c["bootstrap_ci95_mean_unit_delta"]
            sig = "*" if c["sign_flip_p_two_sided"] < 0.05 else " "
            print(
                f"{sig} {cid:52s} | {met:15s} | n={c['wins']+c['ties']+c['losses']:2d} | d={c['mean_of_unit_deltas']:+.4f} "
                f"| W/T/L={c['wins']:2d}/{c['ties']:2d}/{c['losses']:2d} | CI=[{ci[0]:+.4f},{ci[1]:+.4f}] | p={c['sign_flip_p_two_sided']:.4f}"
            )

print("\n=== 2. KEY DECOUPLED PARETO-EA HEAD-TO-HEAD COMPARISONS (N=31 UNITS) ===")
for c in d["comparisons"]:
    cid = c["comparison_id"]
    met = c["metric"]
    if "ParetoEA(g=1.0)_idea-03_SafeGate(FUGW_v2)_vs_" in cid or "ParetoEA(g=1.0)_idea-07_PriorBridge_vs_" in cid:
        if any(cid.endswith(b) for b in ("EA-Z(ManualDown)", "EA-Z(Z-Sum)", "EA-Z(CLAMI)", "ManualUp")):
            ci = c["bootstrap_ci95_mean_unit_delta"]
            sig = "*" if c["sign_flip_p_two_sided"] < 0.05 else " "
            print(
                f"{sig} {cid:62s} | {met:15s} | d={c['mean_of_unit_deltas']:+.4f} "
                f"| W/T/L={c['wins']:2d}/{c['ties']:2d}/{c['losses']:2d} | CI=[{ci[0]:+.4f},{ci[1]:+.4f}] | p={c['sign_flip_p_two_sided']:.4f}"
            )

print("\n=== 3. WORST-CASE UNITS FOR TOP CANDIDATES (TRACE DIAGNOSTIC FOR S4) ===")
df_c = pd.read_csv(EXP_DIR / "full_dev_candidates_unit_metrics.csv")
df_b = pd.read_csv(EXP_DIR / "full_dev_baselines_unit_metrics.csv")
for m in ("idea-07_PriorBridge", "idea-03_SafeGate(FUGW_v2)", "idea-03_SafeGate(SR-Match_v2)"):
    sub = df_c[df_c["method"] == m].sort_values("MCC_SNM").head(5)
    print(f"\nBottom-5 MCC_SNM units for {m}:")
    print(sub[["corpus", "unit_id", "n", "MCC_SNM", "Caliper_LOC_AUC", "AUC", "Brier"]].round(4).to_string(index=False))
