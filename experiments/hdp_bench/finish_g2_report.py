"""
Finish compiling G2 Held-Out Confirmatory Test report from the ALREADY SAVED single-shot CSVs/JSONs,
plus finish the 13 Held-Out PROMISE multi-release CSVs (read-only from E:\数据集\PROMISE).
Zero re-running of Track A / Track B / prop-1..6!
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import baselines as B
import candidates as C
import data_loader as DL
import metrics as M
import run_s5_refined_audit as S5R

G2_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp\03_experiments\g2_heldout_test")
EXT_PROM = Path(r"E:\数据集\PROMISE")


def load_ext_promise(name: str) -> DL.ProjectDataset:
    p = EXT_PROM / f"{name}.csv"
    df = pd.read_csv(p)
    y_raw = df[df.columns[-1]]
    y_num = (pd.to_numeric(y_raw, errors="coerce").fillna(0) > 0).astype(int).values
    loc_raw = pd.to_numeric(df["loc"], errors="coerce").fillna(0.0).values.astype(float)
    mask = np.isfinite(loc_raw) & (loc_raw > 0)
    fcols = [c for c in df.columns[:-1] if pd.api.types.is_numeric_dtype(pd.to_numeric(df[c], errors="coerce"))]
    X = df.loc[mask, fcols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(np.float64)
    return DL.ProjectDataset("PROMISE", name, X, y_num[mask], loc_raw[mask], tuple(fcols), "loc", str(p), len(df), int(np.sum(~mask)), "ext")


def main() -> None:
    warnings.filterwarnings("ignore")
    dev_pool = DL.load_dev_pool(subset_only=False)
    non_prom = [ds for ds in dev_pool.values() if ds.corpus != "PROMISE"]
    src_views = [(S5R.RankGaussView(s.X, s.loc), s.y, s.name) for s in non_prom]

    ho_rels = [
        "synapse-1.0", "synapse-1.1", "synapse-1.2",
        "velocity-1.4", "velocity-1.5", "velocity-1.6",
        "xerces-init", "xerces-1.2", "xerces-1.3", "xerces-1.4",
        "lucene-2.0", "lucene-2.2", "lucene-2.4",
    ]
    out = []
    for nm in ho_rels:
        ds = load_ext_promise(nm)
        tv = S5R.RankGaussView(ds.X, ds.loc)
        p_full, alpha, ab_map = S5R.predict_s5_refined(src_views, tv)
        fam = nm.split("-")[0]
        p_cl = B.predict_clami(ds.X, seed=0)
        for mn, sc, pr in [
            ("ONE", B.predict_one(ds.loc), None),
            ("ManualDown", B.predict_manual_down(ds.loc), None),
            ("Z-Sum", B.predict_z_sum(ds.X), None),
            ("CLAMI", p_cl, p_cl),
            ("SafeGate-FUGW(Frozen)", p_full, p_full),
            ("Ab1_CalibratedLOC", ab_map["Ab1_NoFUGW(CalibratedLOC)"], ab_map["Ab1_NoFUGW(CalibratedLOC)"]),
            ("Ab2_PureGW", ab_map["Ab2_NoAnchor(PureGW)"], ab_map["Ab2_NoAnchor(PureGW)"]),
            ("ParetoEA(g=1.0)_SafeGate-FUGW(Frozen)", C.apply_idea05_pareto_ea(p_full, ds.loc, tv.loc_skewness, epistemic_disagreement=1.0 - alpha, gamma=1.0), None),
        ]:
            out.append({"group": "heldout_promise_mr", "family": fam, "release": nm, "n": len(ds.y), "method": mn, **M.evaluate_all(ds.y, sc, ds.loc, probs=pr)})
    df_homr = pd.DataFrame(out)
    df_homr.to_csv(G2_DIR / "g2_heldout_promise_multirelease_metrics.csv", index=False)

    # Load all saved single-shot G2 confirmatory artifacts
    df_test = pd.read_csv(G2_DIR / "g2_track_a_test_unit_metrics.csv")
    df_ea = pd.read_csv(G2_DIR / "g2_track_a_test_pareto_ea_metrics.csv")
    df_meta = pd.read_csv(G2_DIR / "g2_track_a_test_dataset_manifest.csv")
    df_jit = pd.read_csv(G2_DIR / "g2_track_b_jit_test_metrics.csv")
    df_prop = pd.read_csv(G2_DIR / "g2_industrial_prop_1to6_metrics.csv")
    audit_all16 = json.loads((G2_DIR / "audit_pairs_test.json").read_text(encoding="utf-8"))
    audit_jira7 = json.loads((G2_DIR / "audit_pairs_test_jira7.json").read_text(encoding="utf-8"))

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
        lines = []
        for c in aud["comparisons"]:
            if c["metric"] in ("MCC_SNM", "Caliper_LOC_AUC", "AUC", "Brier", "Popt", "Recall20LOC", "eIFA"):
                ci = c["bootstrap_ci95_mean_unit_delta"]
                sig = "*" if c["sign_flip_p_two_sided"] < 0.05 else " "
                lines.append(f"{sig} {c['comparison_id']:42s} | {c['metric']:15s} | d={c['mean_of_unit_deltas']:+.4f} | W/T/L={c['wins']:2d}/{c['ties']:2d}/{c['losses']:2d} | CI=[{ci[0]:+.4f},{ci[1]:+.4f}] | p={c['sign_flip_p_two_sided']:.4f}")
        return lines

    lines16 = _fmt_stats(audit_all16)
    lines7 = _fmt_stats(audit_jira7)

    md = [
        "# G2 Frozen Confirmatory Held-Out Test Report (Single-Shot, Zero Tuning)",
        "",
        "- Frozen primary method: `SafeGate-FUGW(Frozen)` (+ decoupled `Pareto-EA`).",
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

    print("=== G2 ALL-16 LOCKED HELD-OUT LEADERBOARD ===")
    print(summ16.round(4).to_string())
    print("\n=== G2 UNSEEN-7 JIRA LEADERBOARD ===")
    print(summ_jira7.round(4).to_string())
    print("\n=== G2 PARETO-EA (ALL-16) ===")
    print(ea16.round(4).to_string())
    print("\n=== G2 TRACK B LOCKED JIT (mozilla 89k + platform 56k) ===")
    print(jit_summ.round(4).to_string())
    print("\n=== G2 INDUSTRIAL PROPRIETARY prop-1..6 ===")
    print(prop_summ.round(4).to_string())
    print("\n=== G2 HELD-OUT PROMISE MULTI-RELEASE (4 Families / 13 Releases) ===")
    print(homr_summ.round(4).to_string())
    print("\n=== G2 KEY PAIRED STATS (ALL-16) ===")
    for ln in lines16:
        if any(k in ln for k in ("_vs_ManualDown", "_vs_Z-Sum", "_vs_CLAMI", "_vs_ONE", "_vs_HDP-KS", "_vs_KSETE", "_vs_EMKCA", "_vs_CCA+", "_vs_FedCPDP", "_vs_Ab1", "_vs_Ab3", "ParetoEA1")):
            print(ln)
    print("\n=== G2 KEY PAIRED STATS (UNSEEN-7 JIRA) ===")
    for ln in lines7:
        if any(k in ln for k in ("_vs_ManualDown", "_vs_Z-Sum", "_vs_CLAMI", "_vs_ONE", "_vs_HDP-KS", "_vs_KSETE", "_vs_EMKCA", "_vs_CCA+", "_vs_Ab1", "ParetoEA1")):
            print(ln)


if __name__ == "__main__":
    main()
