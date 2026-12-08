"""
S3 Dev Subset Screening Runner (8 Independent Units, 5 Seeds, Strict Cross-Schema).

Runs:
  - idea-01: FUGW-HDP (LOC-Anchored Feature-Graph Unbalanced OT)
  - idea-02: SR-Match-HDP (Size-Residualized Scale-Invariant Matching + Polarity Lock + Gate)
  - idea-04: OrthoFP-HDP (Scale-Orthogonal Residual Fingerprinting)
  - idea-07: PriorBridge-HDP (3-Feature Polarity-Oriented Minimalist Probe)
  - idea-03: SafeGate(FUGW) & SafeGate(SR-Match) + alpha_T logging
  - idea-05: Decoupled Pareto-EA (gamma=0.5 & gamma=1.0) on BOTH candidates AND generic controls
             (ManualDown, Z-Sum, CLAMI, HDP-KS) for airtight head-to-head S5 fairness!

Also writes a paired ledger CSV strictly compatible with `scripts/audit_pairs.py`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import baselines as B
import candidates as C
import data_loader as DL
import metrics as M

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp")
EXP_DIR = LOOP_DIR / "03_experiments" / "s3_subset_candidates"
EXP_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]


def main() -> None:
    t0 = time.time()
    pool = DL.load_dev_pool(subset_only=True)
    # Precompute strictly single-project unsupervised deconfounded views
    views = {name: C.build_deconfounded_view(ds.X, ds.loc) for name, ds in pool.items()}
    print(f"Built unsupervised deconfounded views for {len(views)} Dev Subset units in {time.time()-t0:.2f}s")

    # Load baseline v2 metrics so we can print unified comparison & build paired ledger
    base_csv = LOOP_DIR / "03_experiments" / "baseline" / "dev_subset_unit_metrics.csv"
    df_base = pd.read_csv(base_csv)

    cand_rows: List[Dict] = []
    ea_rows: List[Dict] = []
    alpha_logs: List[Dict] = []
    paired_rows: List[Dict] = []

    def _add_paired(comp_id: str, unit_id: str, fp: str, metric: str, direction: str, base_val: float, cand_val: float, ev: str) -> None:
        for role, val in (("baseline", base_val), ("candidate", cand_val)):
            paired_rows.append(
                {
                    "comparison_id": comp_id,
                    "split_id": "dev_subset_8u",
                    "unit_id": unit_id,
                    "seed": "mean_5seeds",
                    "role": role,
                    "metric": metric,
                    "direction": direction,
                    "value": round(float(val), 6),
                    "protocol_id": "cross_corpus_0label_v2",
                    "evaluation_fingerprint": fp,
                    "evidence": ev,
                }
            )

    for t_name, target in pool.items():
        t_view = views[t_name]
        sources = DL.get_cross_corpus_sources(target, pool)
        src_views = [(views[s.name], s.y, s.name) for s in sources]

        # Run 5 seeds for each candidate
        p_i01_s, p_i02_s, p_i04_s, p_i07_s = [], [], [], []
        p_sg01_s, p_sg02_s = [], []
        a01_list, a02_list = [], []

        for sd in SEEDS:
            p07 = C.predict_idea07_priorbridge_multi(src_views, t_view, seed=sd)
            p04 = C.predict_idea04_orthofp_multi(src_views, t_view, seed=sd)
            p01, per01, _ = C.predict_idea01_fugw_multi(src_views, t_view, seed=sd, gate_sources=True)
            p02, per02, _ = C.predict_idea02_srmatch_multi(src_views, t_view, seed=sd, gate_sources=True)

            # idea-03 SafeGate over FUGW and SR-Match using calibrated PriorBridge base
            sg01, a01 = C.apply_idea03_safegate(per01, p07, tau0=0.20)
            sg02, a02 = C.apply_idea03_safegate(per02, p07, tau0=0.20)

            p_i01_s.append(p01)
            p_i02_s.append(p02)
            p_i04_s.append(p04)
            p_i07_s.append(p07)
            p_sg01_s.append(sg01)
            p_sg02_s.append(sg02)
            a01_list.append(a01)
            a02_list.append(a02)

        alpha_logs.append(
            {
                "unit_id": t_name,
                "corpus": target.corpus,
                "loc_skew": round(t_view.loc_skewness, 2),
                "SafeGate_FUGW_alpha": round(float(np.mean(a01_list)), 3),
                "SafeGate_SRMatch_alpha": round(float(np.mean(a02_list)), 3),
            }
        )

        # Average probabilities over 5 seeds
        probs_map = {
            "idea-01_FUGW": np.mean(p_i01_s, axis=0),
            "idea-02_SR-Match": np.mean(p_i02_s, axis=0),
            "idea-04_OrthoFP": np.mean(p_i04_s, axis=0),
            "idea-07_PriorBridge": np.mean(p_i07_s, axis=0),
            "idea-03_SafeGate(FUGW)": np.mean(p_sg01_s, axis=0),
            "idea-03_SafeGate(SR-Match)": np.mean(p_sg02_s, axis=0),
        }

        print(f"\n>>> {target.corpus}/{t_name} (n={len(target.y)}, skew={t_view.loc_skewness:.2f}, a01={np.mean(a01_list):.2f}, a02={np.mean(a02_list):.2f})")
        for m_name, pr in probs_map.items():
            res = M.evaluate_all(target.y, pr, target.loc, probs=pr)
            cand_rows.append(
                {
                    "method": m_name,
                    "corpus": target.corpus,
                    "unit_id": t_name,
                    "fingerprint": target.fingerprint,
                    "coverage": 1.0,
                    **res,
                }
            )
            print(
                f"  {m_name:26s} | MCC_SNM={res['MCC_SNM']:.3f} | Caliper={res['Caliper_LOC_AUC']:.3f} "
                f"| AUC={res['AUC']:.3f} | MCC_SSC={res['MCC_SSC']:.3f} | Popt={res['Popt']:.3f} "
                f"| eIFA={res['eIFA']:.3f} | Brier={res['Brier']:.3f}"
            )

            # Build paired rows vs key baselines (ManualDown, Z-Sum, ONE, HDP-KS, KSETE)
            for b_name in ("ManualDown", "Z-Sum", "ONE", "HDP-KS", "KSETE"):
                b_row = df_base[(df_base["method"] == b_name) & (df_base["unit_id"] == t_name)].iloc[0]
                for met, dirc in (
                    ("MCC_SNM", "higher"),
                    ("Caliper_LOC_AUC", "higher"),
                    ("AUC", "higher"),
                    ("MCC_SSC", "higher"),
                    ("eIFA", "lower"),
                ):
                    _add_paired(
                        f"{m_name}_vs_{b_name}",
                        t_name,
                        target.fingerprint,
                        met,
                        dirc,
                        float(b_row[met]),
                        float(res[met]),
                        "03_experiments/s3_subset_candidates/candidates_unit_metrics.csv",
                    )

        # --- Decoupled idea-05 Pareto-EA head-to-head overlay (BOTH candidates AND controls!) ---
        md_sc = B.predict_manual_down(target.loc)
        zsum_sc = B.predict_z_sum(target.X)
        clami_p = np.mean([B.predict_clami(target.X, seed=sd) for sd in SEEDS], axis=0)

        overlay_inputs = {
            "ManualDown": (md_sc, 0.0),
            "Z-Sum": (zsum_sc, 0.0),
            "CLAMI": (clami_p, 0.0),
            "idea-01_FUGW": (probs_map["idea-01_FUGW"], 1.0 - float(np.mean(a01_list))),
            "idea-02_SR-Match": (probs_map["idea-02_SR-Match"], 1.0 - float(np.mean(a02_list))),
            "idea-04_OrthoFP": (probs_map["idea-04_OrthoFP"], 0.2),
            "idea-07_PriorBridge": (probs_map["idea-07_PriorBridge"], 0.2),
            "idea-03_SafeGate(FUGW)": (probs_map["idea-03_SafeGate(FUGW)"], 1.0 - float(np.mean(a01_list))),
            "idea-03_SafeGate(SR-Match)": (probs_map["idea-03_SafeGate(SR-Match)"], 1.0 - float(np.mean(a02_list))),
        }
        for base_lbl, (inp_p, u_dis) in overlay_inputs.items():
            for gamma in (0.5, 1.0):
                ea_sc = C.apply_idea05_pareto_ea(
                    inp_p, target.loc, t_view.loc_skewness, epistemic_disagreement=u_dis, gamma=gamma
                )
                r_ea = M.evaluate_all(target.y, ea_sc, target.loc, probs=None)
                ea_rows.append(
                    {
                        "method": f"ParetoEA(g={gamma})_{base_lbl}",
                        "gamma": gamma,
                        "backbone": base_lbl,
                        "unit_id": t_name,
                        **r_ea,
                    }
                )

    df_c = pd.DataFrame(cand_rows)
    df_ea = pd.DataFrame(ea_rows)
    df_alpha = pd.DataFrame(alpha_logs)
    df_pair = pd.DataFrame(paired_rows)

    df_c.to_csv(EXP_DIR / "candidates_unit_metrics.csv", index=False)
    df_ea.to_csv(EXP_DIR / "pareto_ea_overlay_metrics.csv", index=False)
    df_alpha.to_csv(EXP_DIR / "safegate_alpha_log.csv", index=False)
    df_pair.to_csv(EXP_DIR / "ledger_dev_subset.csv", index=False)

    # Combined leaderboard (candidates + baselines)
    df_all = pd.concat([df_base[df_c.columns.intersection(df_base.columns)], df_c], ignore_index=True)
    cols_show = [
        "coverage", "MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC",
        "Popt", "Recall20LOC", "eIFA", "Brier", "ECE",
    ]
    summ = df_all.groupby("method", sort=False)[cols_show].mean()
    summ["SplineLRT_SigPos"] = (
        df_all.assign(sig=(df_all["SizeCtrl_Coef"] > 0) & (df_all["SizeCtrl_Pval"] < 0.05))
        .groupby("method", sort=False)["sig"]
        .mean()
    )
    summ["Worst_MCC_SNM"] = df_all.groupby("method", sort=False)["MCC_SNM"].min()
    summ["Med_ROI_SSC"] = df_all.groupby("method", sort=False)["ROI_SSC"].median()

    ea_cols = ["MCC_SNM", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "IFA", "Caliper_LOC_AUC"]
    ea_summ = df_ea.groupby("method", sort=False)[ea_cols].mean()
    ea_summ["Med_ROI_SSC"] = df_ea.groupby("method", sort=False)["ROI_SSC"].median()

    piv_mcc = df_c.pivot(index="unit_id", columns="method", values="MCC_SNM").round(3)
    piv_cal = df_c.pivot(index="unit_id", columns="method", values="Caliper_LOC_AUC").round(3)

    md = [
        "# S3-Subset Candidate Screening Report (8 Independent Units, 5 Seeds, Strict Cross-Schema)",
        "",
        f"- Elapsed: `{time.time()-t0:.1f}s` | Seeds: `{SEEDS}` | Locked G2 Held-Out: Untouched.",
        "",
        "## 1. Unified Leaderboard (13 Baselines + 6 Candidates)",
        "",
        summ.round(4).to_markdown(),
        "",
        "## 2. Per-Unit Breakdown of Candidates (`MCC@SNM(20%)`)",
        "",
        piv_mcc.to_markdown(),
        "",
        "## 3. Per-Unit Breakdown of Candidates (`Caliper_LOC_AUC`, |Δlog LOC|<=0.15)",
        "",
        piv_cal.to_markdown(),
        "",
        "## 4. SafeGate Epistemic Reliability Weights (`alpha_T`)",
        "",
        df_alpha.to_markdown(index=False),
        "",
        "## 5. Decoupled `idea-05` Pareto-EA Overlay (Head-to-Head vs Generic Controls)",
        "",
        ea_summ.round(4).to_markdown(),
        "",
    ]
    (EXP_DIR / "s3_subset_summary.md").write_text("\n".join(md), encoding="utf-8")

    print("\n=== CANDIDATES VS KEY BASELINES (Mean over 8 Dev Subset Units) ===")
    print(summ.round(4).to_string())
    print("\n=== DECOUPLED PARETO-EA HEAD-TO-HEAD ===")
    print(ea_summ.round(4).to_string())


if __name__ == "__main__":
    main()
