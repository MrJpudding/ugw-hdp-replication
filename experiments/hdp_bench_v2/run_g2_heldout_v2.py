"""
Single-Shot Frozen G2 Held-Out Confirmatory Evaluation for Loop 02
(`loop-02-adaptive-gw-hybrid-hdp`).

STRICT RESEARCH INTEGRITY ENFORCEMENT:
  1. Verifies ALL 8 SHA-256 hashes in FREEZE_MANIFEST.json before loading any test file.
  2. Verifies ALL 28 locked CSV SHA-256 hashes in LOCKED_MANIFEST.json.
  3. Zero edits to any frozen code or hyperparameter; imports frozen predict_s5_ablation_suite
     and baselines_v2 verbatim.
  4. Reports ALL 28 locked Held-Out projects (12 DefectorsPy + 9 GitHub15 + 7 ApacheJIT),
     ALL 16 fast baselines / Loop-01 anchors, CA-UGW-MPoE(Full), ALL 8 pre-registered ablations,
     ALL 4 decoupled EA heads, and DefectorsPy SLOC > 5 stub-exclusion sensitivity transparently.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
V1_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\experiments\hdp_bench")
sys.path.insert(0, str(V1_DIR))

import audit_pairs_v2 as AP2
import baselines_v2 as B2
import candidates_v2 as C2
import data_loader_v2 as DL2
import metrics_v2 as M2
import run_s5_ablations_v2 as S5_V2
import run_s5_refined_audit as S5_1

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-02-adaptive-gw-hybrid-hdp")
EXT_L2 = Path(r"E:\Antigravity_Project\PhD_Thesis\data\ext_loop02")
OUT_DIR = LOOP_DIR / "03_experiments" / "g2_heldout_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_freeze_and_locked_manifests() -> Dict[str, object]:
    freeze_path = LOOP_DIR / "FREEZE_MANIFEST.json"
    locked_path = LOOP_DIR / "LOCKED_MANIFEST.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    locked = json.loads(locked_path.read_text(encoding="utf-8"))

    freeze_checks = []
    for entry in freeze["files"]:
        p = Path(entry["path"])
        if not p.exists():
            raise RuntimeError(f"Frozen file missing: {p}")
        actual = _sha256_file(p)
        ok = actual == entry["sha256"]
        freeze_checks.append({
            "file": entry["file"],
            "expected": entry["sha256"],
            "actual": actual,
            "match": ok,
        })
        if not ok:
            raise RuntimeError(f"SHA-256 MISMATCH for frozen file {entry['file']}: expected {entry['sha256']}, got {actual}")

    suite_dirs = {
        "defectors_py": EXT_L2 / "defectors_py_heldout_locked",
        "github15": EXT_L2 / "github15_heldout_locked",
        "apachejit": EXT_L2 / "apachejit_heldout_locked",
    }
    locked_checks = []
    for suite, folder in suite_dirs.items():
        for entry in locked[suite]:
            stem = entry["unit_id"].split("/")[-1]
            p = folder / f"{stem}.csv"
            if not p.exists():
                raise RuntimeError(f"Locked CSV missing: {p}")
            actual = _sha256_file(p)
            ok = actual == entry["sha256"]
            locked_checks.append({
                "suite": suite,
                "unit_id": entry["unit_id"],
                "expected": entry["sha256"],
                "actual": actual,
                "match": ok,
            })
            if not ok:
                raise RuntimeError(f"SHA-256 MISMATCH for locked CSV {entry['unit_id']}: expected {entry['sha256']}, got {actual}")

    report = {
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "freeze_files_total": len(freeze_checks),
        "freeze_files_passed": sum(1 for c in freeze_checks if c["match"]),
        "locked_csvs_total": len(locked_checks),
        "locked_csvs_passed": sum(1 for c in locked_checks if c["match"]),
        "freeze_checks": freeze_checks,
        "locked_checks": locked_checks,
    }
    (OUT_DIR / "sha256_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _worker_locked_target(item: Tuple[str, str]):
    suite, uid = item
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()

    src_pool = DL2.load_loop01_static_source_pool()
    if suite == "defectors_py":
        target = DL2.load_defectors_py_locked(allow_locked_g2=True)[uid]
    elif suite == "github15":
        target = DL2.load_github15_locked(allow_locked_g2=True)[uid]
    else:
        target = DL2.load_apachejit_locked(allow_locked_g2=True)[uid]

    srcs = DL2.filter_sources_for_target(target.name, target.corpus, src_pool)

    # 1. Unsupervised controls (9 methods)
    unsup_preds = B2.predict_unsupervised_suite(target.X, target.loc, seeds=[0, 1, 2, 3, 4])

    # 2. Loop 01 frozen anchors (5 methods)
    src_views_v1 = [(S5_1.RankGaussView(s.X, s.loc), s.y, s.name) for s in srcs]
    tv_v1 = S5_1.RankGaussView(target.X, target.loc)
    l1_preds = B2.predict_loop01_frozen_anchors(src_views_v1, tv_v1, target.loc)

    # 3. Fast published supervised HDP anchors (HDP-KS, CCA+)
    srcs_raw = [(s.X, s.y, s.loc, s.name) for s in srcs]
    sup_preds, sup_covs = B2.predict_supervised_hdp_anchors(
        srcs_raw, target.X, target.loc, include_heavy_kernels=False, seeds=[0, 1, 2, 3, 4]
    )

    # 4. Frozen Loop 02 Primary + 8 Pre-Registered Ablations + 4 Decoupled EA Heads
    t_ca0 = time.perf_counter()
    src_caches = [C2.SourceCache(C2.ViewV2(s.X, s.loc), s.y, s.name) for s in srcs]
    tv_v2 = C2.ViewV2(target.X, target.loc)
    l2_preds = S5_V2.predict_s5_ablation_suite(src_caches, tv_v2)
    ca_suite_s = time.perf_counter() - t_ca0

    all_preds: Dict[str, Tuple[np.ndarray, np.ndarray | None]] = {}
    all_preds.update(unsup_preds)
    all_preds.update(l1_preds)
    all_preds.update(sup_preds)
    all_preds.update(l2_preds)

    rows = []
    for m, (sc, pr) in all_preds.items():
        res = M2.evaluate_all(target.y, sc, target.loc, probs=pr)
        cov = float(sup_covs.get(m, 1.0))
        rows.append({
            "suite": suite,
            "method": m,
            "corpus": target.corpus,
            "unit_id": uid,
            "n": int(len(target.y)),
            "d": int(target.X.shape[1]),
            "pos_rate": float(np.mean(target.y)),
            "coverage": cov,
            **res,
        })

    # 5. DefectorsPy SLOC > 5 stub-exclusion sensitivity (frozen scoring, post-hoc mask only on target evaluation)
    stub_rows = []
    if suite == "defectors_py":
        mask = target.loc > 5.0
        y_m, loc_m = target.y[mask], target.loc[mask]
        if len(y_m) >= 10 and len(np.unique(y_m)) == 2:
            for m in [
                "CA-UGW-MPoE(Full)",
                "Ab5_NoJointLOC",
                "Loop01_PureGW",
                "Loop01_SafeGate-FUGW",
                "EA_EBDensity(q05)_Full",
                "EA_EBDensity(q10)_Full",
                "ManualDown",
                "ManualUp",
                "CLAMI",
                "EA-Z(CLAMI)",
                "EA-Z(Loop01_PureGW)",
            ]:
                sc, pr = all_preds[m]
                sc_m = sc[mask]
                pr_m = pr[mask] if pr is not None else None
                res_m = M2.evaluate_all(y_m, sc_m, loc_m, probs=pr_m)
                stub_rows.append({
                    "suite": "defectors_py_sloc_gt_5",
                    "method": m,
                    "corpus": target.corpus,
                    "unit_id": uid,
                    "n": int(len(y_m)),
                    "n_orig": int(len(target.y)),
                    "frac_kept": float(np.mean(mask)),
                    "pos_rate": float(np.mean(y_m)),
                    "coverage": 1.0,
                    **res_m,
                })

    meta = {
        "suite": suite,
        "corpus": target.corpus,
        "unit_id": uid,
        "n": int(len(target.y)),
        "d": int(target.X.shape[1]),
        "n_pos": int(np.sum(target.y)),
        "pos_rate": float(np.mean(target.y)),
        "effort_min": float(np.min(target.loc)),
        "effort_median": float(np.median(target.loc)),
        "c_T": float(tv_v2.c_T),
        "alpha_T": float(S5_V2.compute_alpha_T(tv_v2.c_T)),
        "n_sources": int(len(srcs)),
        "hdp_ks_cov": float(sup_covs.get("HDP-KS", 0.0)),
        "cca_cov": float(sup_covs.get("CCA+(LOC-align)", 0.0)),
        "ca_suite_s": float(ca_suite_s),
        "total_target_s": float(time.perf_counter() - t0),
    }
    return rows, stub_rows, meta


def _fmt_table(df: pd.DataFrame, methods: List[str], cols: List[str]) -> str:
    sub = df[df["method"].isin(methods)].groupby("method")[cols].mean().reindex(methods)
    if "MCC_SNM" in cols:
        worst = df[df["method"].isin(methods)].groupby("method")["MCC_SNM"].min().reindex(methods)
        sub["Worst_MCC"] = worst
    sub = sub.reset_index()
    for c in sub.columns:
        if c != "method":
            sub[c] = sub[c].round(4)
    return sub.to_markdown(index=False)


def main():
    t_start = time.perf_counter()
    print("[G2] Verifying FREEZE_MANIFEST.json (8 files) & LOCKED_MANIFEST.json (28 CSVs)...")
    ver = verify_freeze_and_locked_manifests()
    print(f"[G2] SHA-256 VERIFIED: freeze={ver['freeze_files_passed']}/{ver['freeze_files_total']}, locked={ver['locked_csvs_passed']}/{ver['locked_csvs_total']}")

    py_locked = DL2.load_defectors_py_locked(allow_locked_g2=True)
    gh_locked = DL2.load_github15_locked(allow_locked_g2=True)
    aj_locked = DL2.load_apachejit_locked(allow_locked_g2=True)
    items = (
        [("defectors_py", k) for k in sorted(py_locked)]
        + [("github15", k) for k in sorted(gh_locked)]
        + [("apachejit", k) for k in sorted(aj_locked)]
    )
    assert len(items) == 28, f"Expected 28 locked units, got {len(items)}"
    print(f"[G2] Running single-shot frozen evaluation across {len(items)} brand-new locked Held-Out projects...")

    all_rows, stub_rows, meta_rows = [], [], []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_worker_locked_target, it) for it in items]
        for fut in as_completed(futs):
            r, sr, m = fut.result()
            all_rows.extend(r)
            stub_rows.extend(sr)
            meta_rows.append(m)
            print(f"  done {m['unit_id']} (n={m['n']}, pos={m['pos_rate']:.3f}, c_T={m['c_T']:.3f}, a={m['alpha_T']:.2f}, {m['total_target_s']:.1f}s)")

    df_all = pd.DataFrame(all_rows)
    df_stub = pd.DataFrame(stub_rows)
    df_meta = pd.DataFrame(meta_rows).sort_values(["suite", "unit_id"]).reset_index(drop=True)

    df_all.to_csv(OUT_DIR / "g2_heldout_28_all.csv", index=False)
    df_stub.to_csv(OUT_DIR / "g2_defectors_py_stub_sensitivity.csv", index=False)
    df_meta.to_csv(OUT_DIR / "g2_heldout_28_meta.csv", index=False)

    # Hard Construct-Validity Check on Locked 28: ManualDown & ManualUp SplineLRT == 0.0000
    md_lrt = float(df_all[df_all["method"] == "ManualDown"]["Spline_LRT_sig"].mean())
    mu_lrt = float(df_all[df_all["method"] == "ManualUp"]["Spline_LRT_sig"].mean())
    print(f"[G2] Tie-Leakage Sanity Check: ManualDown SplineLRT={md_lrt:.4f}, ManualUp SplineLRT={mu_lrt:.4f}")

    # Paired Audits (exact pre-registered 9 baselines matching S5, plus all 11 fast baselines)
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

    aud_ext9 = AP2.audit_candidate_vs_baselines(
        df_all, "CA-UGW-MPoE(Full)", ext_9,
        metrics=["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"],
    )
    aud_ext11 = AP2.audit_candidate_vs_baselines(
        df_all, "CA-UGW-MPoE(Full)", ext_11,
        metrics=["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier", "eIFA"],
    )
    aud_ab = AP2.audit_candidate_vs_baselines(
        df_all, "CA-UGW-MPoE(Full)", ab_methods,
        metrics=["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Brier"],
    )
    aud_eb05 = AP2.audit_candidate_vs_baselines(
        df_all, "EA_EBDensity(q05)_Full", ea_ctrls,
        metrics=["Popt", "Recall20LOC", "eIFA", "Caliper_LOC_AUC"],
    )
    aud_eb10 = AP2.audit_candidate_vs_baselines(
        df_all, "EA_EBDensity(q10)_Full", ea_ctrls,
        metrics=["Popt", "Recall20LOC", "eIFA", "Caliper_LOC_AUC"],
    )

    aud_ext9.to_csv(OUT_DIR / "g2_audit_full_vs_ext9_28.csv", index=False)
    aud_ext11.to_csv(OUT_DIR / "g2_audit_full_vs_ext11_28.csv", index=False)
    aud_ab.to_csv(OUT_DIR / "g2_audit_full_vs_ablations_28.csv", index=False)
    aud_eb05.to_csv(OUT_DIR / "g2_audit_eb_q05_28.csv", index=False)
    aud_eb10.to_csv(OUT_DIR / "g2_audit_eb_q10_28.csv", index=False)

    elapsed = time.perf_counter() - t_start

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
    main_cols = ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "eIFA", "Brier", "ECE", "Spline_LRT_sig", "coverage"]
    suite_cols = ["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "eIFA", "Brier", "coverage"]
    ea_cols = ["Popt", "Recall20LOC", "eIFA", "Caliper_LOC_AUC", "MCC_SNM", "MCC_SSC"]

    lines = [
        f"# Loop 02 G2 Single-Shot Frozen Confirmatory Report (N=28 Brand-New Locked Projects, elapsed {elapsed:.1f}s)\n",
        f"- **Freeze Integrity**: `{ver['freeze_files_passed']}/{ver['freeze_files_total']}` frozen code/manifest SHA-256 verified; `{ver['locked_csvs_passed']}/{ver['locked_csvs_total']}` locked Held-Out CSV SHA-256 verified (`sha256_verification.json`).",
        f"- **Tie-Leakage Guard**: `ManualDown SplineLRT = {md_lrt:.4f}`, `ManualUp SplineLRT = {mu_lrt:.4f}`.\n",
        "## 1. Overall Held-Out Leaderboard (N=28: 12 Python DefectorsPy + 9 GitHub15 + 7 ApacheJIT)\n",
        _fmt_table(df_all, main_methods, main_cols),
        "\n## 2. Per-Suite Held-Out Breakdown\n",
    ]
    for suite_key, title in [
        ("defectors_py", "DefectorsPy Python Locked (N=12)"),
        ("github15", "GitHub-15 Modern Java Locked (N=9)"),
        ("apachejit", "ApacheJIT Raw-Churn Locked (N=7)"),
    ]:
        lines.append(f"### {title}\n")
        lines.append(_fmt_table(df_all[df_all["suite"] == suite_key], main_methods, suite_cols))
        lines.append("")

    lines.extend([
        "## 3. Decoupled Effort-Aware Head Leaderboard (N=28 Locked)\n",
        _fmt_table(df_all, ea_methods, ea_cols),
        "\n### Paired Audit: `EA_EBDensity(q05)_Full` vs EA Controls (N=28)\n",
        aud_eb05[["baseline", "metric", "cand_mean", "base_mean", "gain_mean", "wins", "ties", "losses", "cliffs_delta", "p_raw", "p_holm"]].round(4).to_markdown(index=False),
        "\n### Paired Audit: `EA_EBDensity(q10)_Full` vs EA Controls (N=28)\n",
        aud_eb10[["baseline", "metric", "cand_mean", "base_mean", "gain_mean", "wins", "ties", "losses", "cliffs_delta", "p_raw", "p_holm"]].round(4).to_markdown(index=False),
        "\n## 4. DefectorsPy Locked Stub-Exclusion Sensitivity (`SLOC > 5`, N=12 Python)\n",
        df_stub.groupby("method")[["MCC_SNM", "MCC_SSC", "Caliper_LOC_AUC", "AUC", "Popt", "eIFA", "Brier"]].mean().round(4).reset_index().to_markdown(index=False),
        "\n## 5. Paired Audit: `CA-UGW-MPoE(Full)` vs 9 Pre-Registered External/Loop-01 Baselines (N=28)\n",
        aud_ext9[["baseline", "metric", "cand_mean", "base_mean", "gain_mean", "wins", "ties", "losses", "cliffs_delta", "p_raw", "p_holm"]].round(4).to_markdown(index=False),
        "\n## 6. Paired Audit: `CA-UGW-MPoE(Full)` vs 8 Pre-Registered Component Ablations (N=28)\n",
        aud_ab[["baseline", "metric", "cand_mean", "base_mean", "gain_mean", "wins", "ties", "losses", "cliffs_delta", "p_raw", "p_holm"]].round(4).to_markdown(index=False),
        "\n## 7. Per-Project Locked Metadata & Adaptive Coupling Diagnostics (N=28)\n",
        df_meta[["suite", "unit_id", "n", "d", "pos_rate", "effort_median", "c_T", "alpha_T", "hdp_ks_cov", "cca_cov", "ca_suite_s"]].round(4).to_markdown(index=False),
    ])

    summary_path = OUT_DIR / "g2_heldout_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[G2] DONE in {elapsed:.1f}s -> {summary_path}")


if __name__ == "__main__":
    main()
