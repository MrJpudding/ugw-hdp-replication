"""Create pre-G2 SHA-256 FREEZE_MANIFEST.json for loop-02-adaptive-gw-hybrid-hdp."""
import hashlib
import json
import time
from pathlib import Path

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp")
CODE_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\experiments\hdp_bench_v2")

FILES = [
    CODE_DIR / "ugw_solver.py",
    CODE_DIR / "candidates_v2.py",
    CODE_DIR / "run_s5_ablations_v2.py",
    CODE_DIR / "baselines_v2.py",
    CODE_DIR / "metrics_v2.py",
    CODE_DIR / "audit_pairs_v2.py",
    CODE_DIR / "data_loader_v2.py",
    LOOP_DIR / "LOCKED_MANIFEST.json",
]

entries = []
for p in FILES:
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    entries.append({"file": p.name, "path": str(p), "sha256": h, "bytes": p.stat().st_size})

manifest = {
    "loop_id": "loop-02-adaptive-gw-hybrid-hdp",
    "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
    "frozen_primary_method": "CA-UGW-MPoE(Full)",
    "frozen_ea_head": "EA_EBDensity(q05)_Full (with q10 reported alongside)",
    "pre_registered_ablations": [
        "Ab1_PureGW-Exact(a=1.0)",
        "Ab2_FixedAnchor(a=0.45)",
        "Ab3_NoPoE(WeightedLin)",
        "Ab3b_NoPoE(UnifLin)",
        "Ab4_NoGWPrec(UnifPoE)",
        "Ab4b_GWOnly(NoSqrtN)",
        "Ab5_NoJointLOC",
        "Ab6_DualSpace-MPoE",
    ],
    "hyperparameters_frozen": {
        "eps": 0.12,
        "rho_kl": 0.50,
        "c_T_low_puregw": 0.11,
        "c_T_high_anchor": 0.35,
        "alpha_range": [0.45, 0.85, 1.0],
        "top_k_frac": 0.35,
        "conf_thresh": 0.15,
        "l2_C": 0.20,
        "prec_cap_n": 1000,
        "eb_quantile_primary": 0.05,
        "eb_gamma": 1.0,
    },
    "locked_heldout_units": 28,
    "files": entries,
}

out = LOOP_DIR / "FREEZE_MANIFEST.json"
out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("Wrote FREEZE_MANIFEST.json with", len(entries), "SHA-256 hashes:")
for e in entries:
    print(f"  {e['file']:28s} {e['sha256'][:16]} ({e['bytes']} B)")
