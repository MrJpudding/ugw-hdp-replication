import pandas as pd
import numpy as np

s3 = pd.read_csv(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp\03_experiments\s3_subset\s3_subset_candidates.csv")
base = pd.read_csv(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp\03_experiments\baseline\fresh_dev_24_baselines.csv")
uids = sorted(s3["unit_id"].unique())
comb = pd.concat([base[base["unit_id"].isin(uids)], s3], ignore_index=True)

methods = [
    "ManualDown",
    "CLAMI",
    "Loop01_FUGW_Unweighted",
    "Loop01_PureGW_Unweighted",
    "L2I1_CA-UGW(NoJointLOC)",
    "L2I2_UGW-PolFuse(SignedZ)",
    "L2I3_Dual-UGW",
]
sub = comb[comb["method"].isin(methods)]
for m in ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC"]:
    print(f"\n=== S3-Subset Per-Project: {m} ===")
    print(sub.pivot(index="unit_id", columns="method", values=m)[methods].round(4).to_string())

# Also check EB-Density(q25) vs EA-Z(Loop01_PureGW) vs EA-Z(CLAMI) per project on Popt & eIFA
ea_m = ["EA-Z(CLAMI)", "EA-Z(Loop01_PureGW)", "L2I4_EBDensity(q25)_CA-UGW", "L2I4_EBDensity(q25)_PolFuse"]
sub_ea = comb[comb["method"].isin(ea_m)]
for m in ["Popt", "eIFA"]:
    print(f"\n=== S3-Subset EA Per-Project: {m} ===")
    print(sub_ea.pivot(index="unit_id", columns="method", values=m)[ea_m].round(4).to_string())
