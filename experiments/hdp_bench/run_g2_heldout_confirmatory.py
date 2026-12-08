"""
G2 FROZEN CONFIRMATORY HELD-OUT TEST EVALUATION (Approved by User, 2026-12-07).

STRICT ONE-SHOT CONFIRMATORY PROTOCOL:
  - Zero code changes, zero hyperparameter tuning, zero model re-selection after seeing test results.
  - Records SHA-256 hashes of all frozen harness & model files into FREEZE_MANIFEST.json before loading test sets.
  - Evaluates:
      1. Track A Locked Held-Out Test Set (16 independent families, 5 seeds, 6 CPU workers):
           * 7 unseen 65-feature modern JIRA projects (cross-corpus sources = all 31 static Dev projects)
           * 8 held-out legacy families (LC, MC1, PC2, synapse-1.2, velocity-1.6, xerces-1.3, Safe, ar5)
           * 1 industrial proprietary representative (PROMISE/prop-5, 8,506 rows)
           * Sources strictly from 31-unit Dev pool with C_S != C_T (zero test-to-test or family leakage).
           * Audits separately via `audit_pairs.py` -> `ledger_test.csv` & `audit_pairs_test.json`
             (both All-16 Held-Out AND Unseen-7 JIRA sub-audit!).
      2. Track B Locked Held-Out JIT Test Set (2 massive projects: mozilla 89k, platform 56k; effort=la+ld):
           * Sources = all 31 static Dev projects (zero-shot cross-granularity!).
      3. Post-G2 Secondary Stress Tests (strictly separate from primary N=16 Wilcoxon test):
           * Industrial Proprietary Scale Series: prop-1..6 (660 to 22,993 rows)
           * Held-Out PROMISE Multi-Release Temporal Stability (13 releases across 4 held-out families:
             synapse, velocity, xerces, lucene — aggregated within-family first!).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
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

import baselines as B
import candidates as C
import data_loader as DL
import metrics as M
import run_full_dev_baselines as RFB
import run_s5_refined_audit as S5R

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp")
G2_DIR = LOOP_DIR / "03_experiments" / "g2_heldout_test"
G2_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]


def write_freeze_manifest() -> None:
    files = [
        "data_loader.py", "metrics.py", "baselines.py",
        "candidates.py", "run_s5_refined_audit.py", "run_g2_heldout_confirmatory.py",
    ]
    manifest = {
        "frozen_model": "S5_Refined_SafeGate-FUGW (+ decoupled Pareto-EA head)",
        "g2_approved_by": "User",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files_sha256": {},
    }
    for fn in files:
        p = THIS_DIR / fn
        manifest["files_sha256"][fn] = hashlib.sha256(p.read_bytes()).hexdigest()
    (G2_DIR / "FREEZE_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _eval_one_track_a_test(item: Tuple[str, str]) -> Tuple[str, float, List[Dict], List[Dict], Dict]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    corpus, t_name = item
    dev_pool = DL.load_dev_pool(subset_only=False)
    target = DL.load_project(corpus, t_name, allow_heldout_g2=True)
    # Strictly cross-corpus sources from the 31-unit Dev pool ONLY!
    sources = [ds for ds in dev_pool.values() if ds.corpus != target.corpus and ds.name != target.name]
    meta = {
        "corpus": corpus, "unit_id": t_name, "n_raw": target.n_raw, "n_valid": len(target.y),
        "d": target.X.shape[1], "pos": int(target.y.sum()), "pos_rate": round(float(target.y.mean()), 4),
        "n_sources": len(sources), "fingerprint": target.fingerprint,
    }

    rows: List[Dict] = []
    ea_rows: List[Dict] = []

    def _rec(method: str, scores: np.ndarray, probs: np.ndarray | None, cov: float = 1.0, dest=rows) -> None:
        res = M.evaluate_all(target.y, scores, target.loc, probs=probs)
        dest.append({
            "method": method, "corpus": corpus, "unit_id": t_name,
            "n": len(target.y), "d": target.X.shape[1],
            "fingerprint": target.fingerprint, "coverage": cov, **res,
        })

    # --- 1. Unsupervised / Generic Controls (9) ---
    s_one = B.predict_one(target.loc)
    s_md = B.predict_manual_down(target.loc)
    s_mu = B.predict_manual_up(target.loc)
    s_zs = B.predict_z_sum(target.X)
    s_rzs = B.predict_resid_z_sum(target.X, target.loc)
    p_clami = np.mean([B.predict_clami(target.X, seed=sd) for sd in SEEDS], axis=0)

    _rec("ONE", s_one, None)
    _rec("ManualDown", s_md, None)
    _rec("ManualUp", s_mu, None)
    _rec("Z-Sum", s_zs, None)
    _rec("Resid-Z-Sum", s_rzs, None)
    _rec("CLAMI", p_clami, p_clami)
    _rec("EA-Z(ManualDown)", B.apply_eaz(s_md, target.loc), None)
    _rec("EA-Z(Z-Sum)", B.apply_eaz(s_zs, target.loc), None)
    _rec("EA-Z(CLAMI)", B.apply_eaz(p_clami, target.loc), None)

    # --- 2. Supervised Cross-Schema HDP Baselines (5) ---
    ks_ps = []
    for s in sources:
        m = RFB._hdp_ks_match_once(s.X, s.y, target.X, tau=0.05)
        if m is not None:
            Xm_s, Xm_t = m
            ks_ps.append(np.mean([B._fit_lr_predict_proba(Xm_s, s.y, Xm_t, seed=sd) for sd in SEEDS], axis=0))
    cov_ks = len(ks_ps) / max(len(sources), 1)
    if ks_ps:
        p_ks = np.mean(ks_ps, axis=0)
        _rec("HDP-KS", p_ks, p_ks, cov=cov_ks)
    else:
        rows.append({"method": "HDP-KS", "corpus": corpus, "unit_id": t_name, "n": len(target.y), "d": target.X.shape[1], "fingerprint": target.fingerprint, "coverage": 0.0})

    cca_ps = []
    for s in sources:
        Zs, Zt = RFB._cca_transform_once(s.X, target.X, s.loc, target.loc)
        cca_ps.append(np.mean([B._fit_lr_predict_proba(Zs, s.y, Zt, seed=sd) for sd in SEEDS], axis=0))
    p_cca = np.mean(cca_ps, axis=0)
    _rec("CCA+(LOC-align)", p_cca, p_cca)

    p_ksete = np.mean([np.mean([B.predict_ksete_pair(s.X, s.y, target.X, K=5, seed=sd) for s in sources], axis=0) for sd in SEEDS], axis=0)
    _rec("KSETE", p_ksete, p_ksete)

    p_emkca = np.mean([np.mean([B.predict_emkca_pair(s.X, s.y, target.X, seed=sd) for s in sources], axis=0) for sd in SEEDS], axis=0)
    _rec("EMKCA", p_emkca, p_emkca)

    rng_f = np.random.RandomState(42)
    src_tuples = []
    for s in sources:
        if len(s.y) > 2000:
            idx = rng_f.choice(len(s.y), size=2000, replace=False)
            src_tuples.append((s.X[idx], s.y[idx], s.feature_names))
        else:
            src_tuples.append((s.X, s.y, s.feature_names))
    p_fed = np.mean([B.predict_fedcpdp_hash_multi(src_tuples, target.X, target.feature_names, seed=sd) for sd in SEEDS], axis=0)
    _rec("FedCPDP-Hash", p_fed, p_fed)

    # --- 3. Frozen Primary Method (`SafeGate-FUGW [Frozen]`) + Pre-Registered Confirmatory Ablations ---
    src_views = [(S5R.RankGaussView(s.X, s.loc), s.y, s.name) for s in sources]
    tv = S5R.RankGaussView(target.X, target.loc)
    p_full, alpha, ab_map = S5R.predict_s5_refined(src_views, tv)

    rename_map = {
        "S5_Refined_SafeGate-FUGW": "SafeGate-FUGW(Frozen)",
        "Ab1_NoFUGW(CalibratedLOC)": "Ab1_CalibratedLOC",
        "Ab2_NoAnchor(PureGW)": "Ab2_PureGW",
        "Ab3_NoSafeGate(Unweighted)": "Ab3_NoSafeGate",
        "Ab4_NoDiscShrink(AllCols)": "Ab4_NoDiscShrink",
        "Ab5_NoJointLOC_Cond": "Ab5_NoJointLOC",
    }
    for k_old, k_new in rename_map.items():
        _rec(k_new, ab_map[k_old], ab_map[k_old])

    # Decoupled Pareto-EA head (g=0.5, g=1.0)
    for g in (0.5, 1.0):
        sc_ea = C.apply_idea05_pareto_ea(p_full, target.loc, tv.loc_skewness, epistemic_disagreement=1.0 - alpha, gamma=g)
        _rec(f"ParetoEA(g={g})_SafeGate-FUGW(Frozen)", sc_ea, None, dest=ea_rows)

    return t_name, time.time() - t0, rows, ea_rows, meta


def run_track_b_jit_heldout(dev_pool: Dict[str, DL.ProjectDataset]) -> pd.DataFrame:
    print("\n=== TRACK B LOCKED HELD-OUT JIT TEST (mozilla 89k, platform 56k) ===", flush=True)
    src_list = list(dev_pool.values())
    src_views = [(S5R.RankGaussView(s.X, s.loc), s.y, s.name) for s in src_list]
    rows = []

    for corpus, t_name in DL.TRACK_B_JIT_HELDOUT_UNITS:
        t0 = time.time()
        target = DL.load_project(corpus, t_name, allow_heldout_g2=True)
        tv = S5R.RankGaussView(target.X, target.loc)

        s_one = B.predict_one(target.loc)
        s_md = B.predict_manual_down(target.loc)
        s_mu = B.predict_manual_up(target.loc)
        s_zs = B.predict_z_sum(target.X)
        s_rzs = B.predict_resid_z_sum(target.X, target.loc)
        p_clami = np.mean([B.predict_clami(target.X, seed=sd) for sd in SEEDS], axis=0)

        for mn, sc, pr in [
            ("ONE", s_one, None), ("ManualDown", s_md, None), ("ManualUp", s_mu, None),
            ("Z-Sum", s_zs, None), ("Resid-Z-Sum", s_rzs, None), ("CLAMI", p_clami, p_clami),
            ("EA-Z(ManualDown)", B.apply_eaz(s_md, target.loc), None),
            ("EA-Z(Z-Sum)", B.apply_eaz(s_zs, target.loc), None),
            ("EA-Z(CLAMI)", B.apply_eaz(p_clami, target.loc), None),
        ]:
            rows.append({"method": mn, "corpus": "JIT", "unit_id": t_name, "n": len(target.y), "coverage": 1.0, **M.evaluate_all(target.y, sc, target.loc, probs=pr)})

        ks_ps = [p for s in src_list if (p := B.predict_hdp_ks_pair(s.X, s.y, target.X, tau=0.05, seed=0)) is not None]
        if ks_ps:
            pk = np.mean(ks_ps, axis=0)
            rows.append({"method": "HDP-KS", "corpus": "JIT", "unit_id": t_name, "n": len(target.y), "coverage": len(ks_ps) / len(src_list), **M.evaluate_all(target.y, pk, target.loc, probs=pk)})
        else:
            rows.append({"method": "HDP-KS", "corpus": "JIT", "unit_id": t_name, "n": len(target.y), "coverage": 0.0})

        p_cca = np.mean([B.predict_cca_plus_pair(s.X, s.y, target.X, s.loc, target.loc, seed=0) for s in src_list], axis=0)
        rows.append({"method": "CCA+(LOC-align)", "corpus": "JIT", "unit_id": t_name, "n": len(target.y), "coverage": 1.0, **M.evaluate_all(target.y, p_cca, target.loc, probs=p_cca)})

        p_full, alpha, ab_map = S5R.predict_s5_refined(src_views, tv)
        for k_old, k_new in [
            ("S5_Refined_SafeGate-FUGW", "SafeGate-FUGW(Frozen)"),
            ("Ab1_NoFUGW(CalibratedLOC)", "Ab1_CalibratedLOC"),
            ("Ab2_NoAnchor(PureGW)", "Ab2_PureGW"),
        ]:
            rows.append({"method": k_new, "corpus": "JIT", "unit_id": t_name, "n": len(target.y), "coverage": 1.0, **M.evaluate_all(target.y, ab_map[k_old], target.loc, probs=ab_map[k_old])})

        for g in (0.5, 1.0):
            sc = C.apply_idea05_pareto_ea(p_full, target.loc, tv.loc_skewness, epistemic_disagreement=1.0 - alpha, gamma=g)
            rows.append({"method": f"ParetoEA(g={g})_SafeGate-FUGW(Frozen)", "corpus": "JIT", "unit_id": t_name, "n": len(target.y), "coverage": 1.0, **M.evaluate_all(target.y, sc, target.loc, probs=None)})

        print(f"  JIT/{t_name:10s} (n={len(target.y):5d}, pos={int(target.y.sum()):5d}) done in {time.time()-t0:.1f}s", flush=True)

    df_jit = pd.DataFrame(rows)
    df_jit.to_csv(G2_DIR / "g2_track_b_jit_test_metrics.csv", index=False)
    return df_jit


def run_post_g2_proprietary_and_multirelease(dev_pool: Dict[str, DL.ProjectDataset]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== POST-G2 STRESS TESTS: INDUSTRIAL PROPRIETARY (prop-1..6) & HELD-OUT PROMISE MULTI-RELEASE ===", flush=True)
    non_prom = [ds for ds in dev_pool.values() if ds.corpus != "PROMISE"]
    src_views = [(S5R.RankGaussView(s.X, s.loc), s.y, s.name) for s in non_prom]

    def _eval_promise_list(names: List[str], tag: str) -> pd.DataFrame:
        out = []
        for nm in names:
            ds = DL.load_project("PROMISE", nm, allow_heldout_g2=True)
            tv = S5R.RankGaussView(ds.X, ds.loc)
            p_full, alpha, ab_map = S5R.predict_s5_refined(src_views, tv)
            fam = "prop" if nm.startswith("prop-") else nm.split("-")[0]
            for mn, sc, pr in [
                ("ONE", B.predict_one(ds.loc), None),
                ("ManualDown", B.predict_manual_down(ds.loc), None),
                ("Z-Sum", B.predict_z_sum(ds.X), None),
                ("CLAMI", B.predict_clami(ds.X, seed=0), B.predict_clami(ds.X, seed=0)),
                ("SafeGate-FUGW(Frozen)", p_full, p_full),
                ("Ab1_CalibratedLOC", ab_map["Ab1_NoFUGW(CalibratedLOC)"], ab_map["Ab1_NoFUGW(CalibratedLOC)"]),
                ("Ab2_PureGW", ab_map["Ab2_NoAnchor(PureGW)"], ab_map["Ab2_NoAnchor(PureGW)"]),
                ("ParetoEA(g=1.0)_SafeGate-FUGW(Frozen)", C.apply_idea05_pareto_ea(p_full, ds.loc, tv.loc_skewness, epistemic_disagreement=1.0 - alpha, gamma=1.0), None),
            ]:
                out.append({"group": tag, "family": fam, "release": nm, "n": len(ds.y), "method": mn, **M.evaluate_all(ds.y, sc, ds.loc, probs=pr)})
        return pd.DataFrame(out)

    df_prop = _eval_promise_list([f"prop-{i}" for i in range(1, 7)], "industrial_prop")
    df_prop.to_csv(G2_DIR / "g2_industrial_prop_1to6_metrics.csv", index=False)

    ho_rels = [
        "synapse-1.0", "synapse-1.1", "synapse-1.2",
        "velocity-1.4", "velocity-1.5", "velocity-1.6",
        "xerces-init", "xerces-1.2", "xerces-1.3", "xerces-1.4",
        "lucene-2.0", "lucene-2.2", "lucene-2.4",
    ]
    df_homr = _eval_promise_list(ho_rels, "heldout_promise_mr")
    df_homr.to_csv(G2_DIR / "g2_heldout_promise_multirelease_metrics.csv", index=False)
    return df_prop, df_homr


def main() -> None:
    warnings.filterwarnings("ignore")
    t_all = time.time()
    write_freeze_manifest()

    print(f"Launching G2 Frozen Confirmatory Test on {len(DL.HELD_OUT_TEST_UNITS)} Track A Locked Units (6 workers, 5 seeds)...", flush=True)
    all_rows, all_ea, metas = [], [], []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_eval_one_track_a_test, item): item for item in DL.HELD_OUT_TEST_UNITS}
        done = 0
        for fut in as_completed(futs):
            tn, dt, r, ear, mt = fut.result()
            all_rows.extend(r)
            all_ea.extend(ear)
            metas.append(mt)
            done += 1
            print(f"  [{done:2d}/{len(DL.HELD_OUT_TEST_UNITS)}] {mt['corpus']:7s}/{tn:20s} (n={mt['n_valid']:5d}, d={mt['d']:2d}, pos={100*mt['pos_rate']:4.1f}%) done in {dt:5.1f}s", flush=True)

    df_test = pd.DataFrame(all_rows)
    df_ea = pd.DataFrame(all_ea)
    df_meta = pd.DataFrame(metas).sort_values(["corpus", "unit_id"])
    df_test.to_csv(G2_DIR / "g2_track_a_test_unit_metrics.csv", index=False)
    df_ea.to_csv(G2_DIR / "g2_track_a_test_pareto_ea_metrics.csv", index=False)
    df_meta.to_csv(G2_DIR / "g2_track_a_test_dataset_manifest.csv", index=False)

    # Separate Test Ledger (`ledger_test.csv`) + `audit_pairs.py` (Both All-16 AND Unseen-7 JIRA!)
    def _build_and_audit(sub_df: pd.DataFrame, sub_ea: pd.DataFrame, split_tag: str, out_csv: Path, out_json: Path) -> dict:
        cand_df = sub_df[sub_df["method"] == "SafeGate-FUGW(Frozen)"].set_index("unit_id")
        paired = []
        main_mets = (("MCC_SNM", "higher"), ("Caliper_LOC_AUC", "higher"), ("AUC", "higher"), ("MCC_SSC", "higher"), ("Brier", "lower"))
        for bm in ("ManualDown", "Z-Sum", "Resid-Z-Sum", "CLAMI", "ONE", "HDP-KS", "KSETE", "EMKCA", "CCA+(LOC-align)", "FedCPDP-Hash", "Ab1_CalibratedLOC", "Ab2_PureGW", "Ab3_NoSafeGate", "Ab4_NoDiscShrink", "Ab5_NoJointLOC"):
            sb = sub_df[sub_df["method"] == bm].set_index("unit_id")
            for uid in cand_df.index:
                if uid not in sb.index:
                    continue
                for met, dirc in main_mets:
                    bv, cv = float(sb.loc[uid, met]), float(cand_df.loc[uid, met])
                    if np.isnan(bv) or np.isnan(cv):
                        continue
                    for role, val in (("baseline", bv), ("candidate", cv)):
                        paired.append({
                            "comparison_id": f"Frozen_vs_{bm}", "split_id": split_tag, "unit_id": uid,
                            "seed": "mean_5seeds", "role": role, "metric": met, "direction": dirc,
                            "value": round(val, 6), "protocol_id": "g2_frozen_confirmatory_planB",
                            "evaluation_fingerprint": str(cand_df.loc[uid, "fingerprint"]),
                            "evidence": "03_experiments/g2_heldout_test/g2_track_a_test_unit_metrics.csv",
                        })
        se1 = sub_ea[sub_ea["method"] == "ParetoEA(g=1.0)_SafeGate-FUGW(Frozen)"].set_index("unit_id")
        for bm in ("EA-Z(ManualDown)", "EA-Z(Z-Sum)", "EA-Z(CLAMI)", "ManualUp"):
            sb = sub_df[sub_df["method"] == bm].set_index("unit_id")
            for uid in se1.index:
                for met, dirc in (("Popt", "higher"), ("Recall20LOC", "higher"), ("eIFA", "lower"), ("Caliper_LOC_AUC", "higher")):
                    for role, val in (("baseline", float(sb.loc[uid, met])), ("candidate", float(se1.loc[uid, met]))):
                        paired.append({
                            "comparison_id": f"ParetoEA1_Frozen_vs_{bm}", "split_id": split_tag, "unit_id": uid,
                            "seed": "mean_5seeds", "role": role, "metric": met, "direction": dirc,
                            "value": round(val, 6), "protocol_id": "g2_frozen_confirmatory_planB",
                            "evaluation_fingerprint": str(se1.loc[uid, "fingerprint"]),
                            "evidence": "03_experiments/g2_heldout_test/g2_track_a_test_pareto_ea_metrics.csv",
                        })
        pd.DataFrame(paired).to_csv(out_csv, index=False)
        audit_script = Path(r"e:\Antigravity_Project\PhD_Thesis\.agents\skills\scientisttwo-research-loop\scripts\audit_pairs.py")
        proc = subprocess.run([sys.executable, str(audit_script), str(out_csv), "--negative-tolerance", "0.02", "--bootstrap", "5000", "--random-seed", "0"], capture_output=True, text=True, check=True)
        out_json.write_text(proc.stdout, encoding="utf-8")
        return json.loads(proc.stdout)

    audit_all16 = _build_and_audit(df_test, df_ea, "heldout_test_16u_planB", G2_DIR / "ledger_test.csv", G2_DIR / "audit_pairs_test.json")
    audit_jira7 = _build_and_audit(
        df_test[df_test["corpus"] == "JIRA"], df_ea[df_ea["corpus"] == "JIRA"],
        "heldout_unseen_jira_7u", G2_DIR / "ledger_test_jira7.csv", G2_DIR / "audit_pairs_test_jira7.json"
    )

    # Track B Locked JIT + Post-G2 Prop & Held-Out Multi-Release
    dev_pool = DL.load_dev_pool(subset_only=False)
    df_jit = run_track_b_jit_heldout(dev_pool)
    df_prop, df_homr = run_post_g2_proprietary_and_multirelease(dev_pool)

    # Assemble Comprehensive Confirmatory Report
    cols = ["coverage", "MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier", "ECE"]
    def _summ(frame: pd.DataFrame) -> pd.DataFrame:
        s = frame.groupby("method", sort=False)[cols].mean()
        s["SplineLRT_SigPos"] = frame.assign(sig=(frame["SizeCtrl_Coef"] > 0) & (frame["SizeCtrl_Pval"] < 0.05)).groupby("method", sort=False)["sig"].mean()
        s["Worst_MCC_SNM"] = frame.groupby("method", sort=False)["MCC_SNM"].min()
        s["Med_ROI_SSC"] = frame.groupby("method", sort=False)["ROI_SSC"].median()
        return s

    summ16 = _summ(df_test)
    summ_jira7 = _summ(df_test[df_test["corpus"] == "JIRA"])
    summ_leg9 = _summ(df_test[df_test["corpus"] != "JIRA"])
    ea16 = df_ea.groupby("method", sort=False)[["MCC_SNM", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Caliper_LOC_AUC"]].mean()
    jit_summ = df_jit.groupby("method", sort=False)[["coverage", "MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier"]].mean()
    prop_summ = df_prop.groupby("method", sort=False)[["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier"]].mean()
    homr_summ = df_homr.groupby(["method", "family"], sort=False)[["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Brier"]].mean().groupby("method", sort=False).mean()

    def _fmt_stats(aud: dict) -> List[str]:
        out = []
        for c in aud["comparisons"]:
            if c["metric"] in ("MCC_SNM", "Caliper_LOC_AUC", "AUC", "Brier", "Popt", "Recall20LOC", "eIFA"):
                ci = c["bootstrap_ci95_mean_unit_delta"]
                sig = "*" if c["sign_flip_p_two_sided"] < 0.05 else " "
                out.append(f"{sig} {c['comparison_id']:42s} | {c['metric']:15s} | d={c['mean_of_unit_deltas']:+.4f} | W/T/L={c['wins']:2d}/{c['ties']:2d}/{c['losses']:2d} | CI=[{ci[0]:+.4f},{ci[1]:+.4f}] | p={c['sign_flip_p_two_sided']:.4f}")
        return out

    lines16 = _fmt_stats(audit_all16)
    lines7 = _fmt_stats(audit_jira7)

    md = [
        "# G2 Frozen Confirmatory Held-Out Test Report (Single-Shot, Zero Tuning)",
        "",
        f"- Total elapsed: `{time.time()-t_all:.1f}s` | Frozen primary method: `SafeGate-FUGW(Frozen)` (+ `Pareto-EA`).",
        "- Code freeze manifest: `FREEZE_MANIFEST.json`.",
        "",
        "## 1. Track A Locked Held-Out Test Set Manifest (16 Independent Families)",
        "",
        df_meta.to_markdown(index=False),
        "",
        "## 2. Track A ALL-16 Locked Held-Out Test Leaderboard (7 Unseen JIRA + 8 Legacy + Industrial prop-5)",
        "",
        summ16.round(4).to_markdown(),
        "",
        "## 3. Track A UNSEEN-SCHEMA JIRA Sub-Leaderboard (7 Modern 65-Feature Projects)",
        "",
        summ_jira7.round(4).to_markdown(),
        "",
        "## 4. Track A Legacy + Industrial Proprietary Sub-Leaderboard (9 Projects)",
        "",
        summ_leg9.round(4).to_markdown(),
        "",
        "## 5. Decoupled `Pareto-EA` Overlay on Track A All-16 Held-Out",
        "",
        ea16.round(4).to_markdown(),
        "",
        "## 6. Track B Locked Held-Out JIT Test (2 Massive Projects: mozilla 89k, platform 56k)",
        "",
        jit_summ.round(4).to_markdown(),
        "",
        "## 7. Post-G2 Industrial Proprietary Stress Test (`prop-1..6`, 660 to 22,993 rows)",
        "",
        prop_summ.round(4).to_markdown(),
        "",
        "## 8. Post-G2 Held-Out PROMISE Multi-Release Stability (13 Releases Aggregated Within 4 Families)",
        "",
        homr_summ.round(4).to_markdown(),
        "",
        "## 9. Paired Statistical Audit — ALL-16 Locked Held-Out (`audit_pairs.py`, `ledger_test.csv`)",
        "",
        "```",
        *lines16,
        "```",
        "",
        "## 10. Paired Statistical Audit — UNSEEN-7 JIRA (`audit_pairs.py`, `ledger_test_jira7.csv`)",
        "",
        "```",
        *lines7,
        "```",
        "",
    ]
    (G2_DIR / "g2_heldout_summary.md").write_text("\n".join(md), encoding="utf-8")

    print(f"\n=== G2 ALL-16 LOCKED HELD-OUT LEADERBOARD ({time.time()-t_all:.1f}s) ===")
    print(summ16.round(4).to_string())
    print("\n=== G2 UNSEEN-7 JIRA LEADERBOARD ===")
    print(summ_jira7.round(4).to_string())
    print("\n=== G2 TRACK B LOCKED JIT (mozilla + platform) ===")
    print(jit_summ.round(4).to_string())
    print("\n=== G2 INDUSTRIAL PROPRIETARY prop-1..6 ===")
    print(prop_summ.round(4).to_string())
    print("\n=== G2 KEY PAIRED STATS (ALL-16) ===")
    for ln in lines16:
        if any(k in ln for k in ("_vs_ManualDown", "_vs_Z-Sum", "_vs_CLAMI", "_vs_ONE", "_vs_HDP-KS", "_vs_KSETE", "_vs_EMKCA", "_vs_CCA+", "_vs_Ab1", "_vs_Ab3", "ParetoEA1")):
            print(ln)


if __name__ == "__main__":
    main()
