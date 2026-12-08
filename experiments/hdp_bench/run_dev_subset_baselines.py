"""
Reproduce all anchor baselines on the 8-unit Dev Subset (strictly cross-schema,
zero target labels, locked G2 held-out untouched).

Outputs saved to:
  research/loops/loop-01-deconfounded-ea-hdp/03_experiments/baseline/
    - dev_subset_unit_metrics.csv
    - dev_subset_pair_coverage.csv
    - dev_subset_summary.md
    - run_metadata.json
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
import data_loader as DL
import metrics as M

OUT_DIR = (
    Path(r"e:\Antigravity_Project\PhD_Thesis")
    / "research"
    / "loops"
    / "loop-01-deconfounded-ea-hdp"
    / "03_experiments"
    / "baseline"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]  # 5 fixed seeds matching S0 protocol


def main() -> None:
    t0 = time.time()
    pool = DL.load_dev_pool(subset_only=True)
    print(f"Loaded {len(pool)} Dev Subset projects across 5 heterogeneous schemas:")
    for name, ds in pool.items():
        rate = 100.0 * float(np.mean(ds.y))
        print(
            f"  {ds.corpus:8s}/{name:10s} | n={len(ds.y):4d} (dropped_0loc={ds.n_dropped_zero_loc}) "
            f"| d={ds.X.shape[1]:2d} | defect%={rate:5.1f}% | fp={ds.fingerprint}"
        )

    unit_rows: List[Dict] = []
    pair_rows: List[Dict] = []

    for t_name, target in pool.items():
        sources = DL.get_cross_corpus_sources(target, pool)
        print(f"\n>>> Target {target.corpus}/{t_name} (n={len(target.y)}, cross-corpus sources={len(sources)})")

        # --- 1. Deterministic Unsupervised / Size & Generic-Control Floor baselines ---
        md_sc = B.predict_manual_down(target.loc)
        clami_probs = np.mean([B.predict_clami(target.X, seed=sd) for sd in SEEDS], axis=0)
        for m_name, sc, pr in [
            ("ONE", B.predict_one(target.loc, exclude_pct=0.20), None),
            ("ManualDown", md_sc, None),
            ("ManualUp", B.predict_manual_up(target.loc), None),
            ("Z-Sum", B.predict_z_sum(target.X), None),
            ("Resid-Z-Sum", B.predict_resid_z_sum(target.X, target.loc), None),
            ("CLAMI", clami_probs, clami_probs),
            ("EA-Z(ManualDown)", B.apply_eaz(md_sc, target.loc, zeta=0.05), None),
            ("EA-Z(CLAMI)", B.apply_eaz(clami_probs, target.loc, zeta=0.05), None),
        ]:
            res = M.evaluate_all(target.y, sc, target.loc, probs=pr)
            unit_rows.append(
                {
                    "method": m_name,
                    "corpus": target.corpus,
                    "unit_id": t_name,
                    "fingerprint": target.fingerprint,
                    "n_samples": len(target.y),
                    "defect_rate": float(np.mean(target.y)),
                    "feasible_pairs": len(sources),
                    "total_pairs": len(sources),
                    "coverage": 1.0,
                    **res,
                }
            )

        # --- 3. Pairwise Supervised Cross-Schema HDP Anchors ---
        pair_methods = [
            ("HDP-KS", lambda s, sd: B.predict_hdp_ks_pair(s.X, s.y, target.X, tau=0.05, seed=sd)),
            ("KSETE", lambda s, sd: B.predict_ksete_pair(s.X, s.y, target.X, K=5, seed=sd)),
            ("CCA+(LOC-align)", lambda s, sd: B.predict_cca_plus_pair(s.X, s.y, target.X, s.loc, target.loc, seed=sd)),
            ("EMKCA", lambda s, sd: B.predict_emkca_pair(s.X, s.y, target.X, seed=sd)),
        ]

        for m_name, fn in pair_methods:
            feasible_probs = []
            pair_aucs = []
            pair_mccs = []
            pair_loc_aucs = []
            for src in sources:
                seed_probs = []
                infeasible = False
                for sd in SEEDS:
                    p = fn(src, sd)
                    if p is None:
                        infeasible = True
                        break
                    seed_probs.append(p)
                if infeasible:
                    pair_rows.append(
                        {
                            "method": m_name,
                            "source": f"{src.corpus}/{src.name}",
                            "target": f"{target.corpus}/{t_name}",
                            "feasible": 0,
                            "AUC": float("nan"),
                            "MCC_SNM": float("nan"),
                            "LOC_Strat_AUC": float("nan"),
                        }
                    )
                else:
                    p_avg = np.mean(seed_probs, axis=0)
                    feasible_probs.append(p_avg)
                    pr = M.evaluate_all(target.y, p_avg, target.loc, probs=p_avg)
                    pair_aucs.append(pr["AUC"])
                    pair_mccs.append(pr["MCC_SNM"])
                    pair_loc_aucs.append(pr["LOC_Strat_AUC"])
                    pair_rows.append(
                        {
                            "method": m_name,
                            "source": f"{src.corpus}/{src.name}",
                            "target": f"{target.corpus}/{t_name}",
                            "feasible": 1,
                            "AUC": pr["AUC"],
                            "MCC_SNM": pr["MCC_SNM"],
                            "LOC_Strat_AUC": pr["LOC_Strat_AUC"],
                        }
                    )

            cov = len(feasible_probs) / max(len(sources), 1)
            if feasible_probs:
                ens_p = np.mean(feasible_probs, axis=0)
                res = M.evaluate_all(target.y, ens_p, target.loc, probs=ens_p)
                # Also record mean single-pair AUC/MCC/LOC_Strat_AUC for honesty
                res["PairMean_AUC"] = float(np.nanmean(pair_aucs))
                res["PairMean_MCC_SNM"] = float(np.nanmean(pair_mccs))
                res["PairMean_LOC_Strat_AUC"] = float(np.nanmean(pair_loc_aucs))
            else:
                res = {
                    k: float("nan")
                    for k in [
                        "MCC_SNM", "MCC_SSC", "ROI_SNM", "ROI_SSC", "eIFA", "IFA",
                        "Recall20LOC", "AUC", "Popt", "LOC_Strat_AUC", "Caliper_LOC_AUC",
                        "SizeCtrl_Coef", "SizeCtrl_Pval", "Brier", "ECE",
                        "PairMean_AUC", "PairMean_MCC_SNM", "PairMean_LOC_Strat_AUC",
                    ]
                }
            unit_rows.append(
                {
                    "method": m_name,
                    "corpus": target.corpus,
                    "unit_id": t_name,
                    "fingerprint": target.fingerprint,
                    "n_samples": len(target.y),
                    "defect_rate": float(np.mean(target.y)),
                    "feasible_pairs": len(feasible_probs),
                    "total_pairs": len(sources),
                    "coverage": cov,
                    **res,
                }
            )
            print(
                f"  {m_name:12s} | cov={cov*100:5.1f}% | MCC_SNM={res['MCC_SNM']:.3f} "
                f"| LOC_AUC={res['LOC_Strat_AUC']:.3f} | AUC={res['AUC']:.3f} "
                f"| Popt={res['Popt']:.3f} | eIFA={res['eIFA']:.3f}"
            )

        # --- 4. Diagnostic: P21 FedCPDP Feature Hashing under strict Cross-Schema ---
        src_tuples = [(s.X, s.y, s.feature_names) for s in sources]
        fed_probs = np.mean(
            [B.predict_fedcpdp_hash_multi(src_tuples, target.X, target.feature_names, seed=sd) for sd in SEEDS],
            axis=0,
        )
        res_fed = M.evaluate_all(target.y, fed_probs, target.loc, probs=fed_probs)
        unit_rows.append(
            {
                "method": "FedCPDP-Hash",
                "corpus": target.corpus,
                "unit_id": t_name,
                "fingerprint": target.fingerprint,
                "n_samples": len(target.y),
                "defect_rate": float(np.mean(target.y)),
                "feasible_pairs": len(sources),
                "total_pairs": len(sources),
                "coverage": 1.0,
                **res_fed,
            }
        )
        print(
            f"  {'FedCPDP-Hash':12s} | cov=100.0% | MCC_SNM={res_fed['MCC_SNM']:.3f} "
            f"| LOC_AUC={res_fed['LOC_Strat_AUC']:.3f} | AUC={res_fed['AUC']:.3f} "
            f"| Popt={res_fed['Popt']:.3f} | eIFA={res_fed['eIFA']:.3f}"
        )

    df_u = pd.DataFrame(unit_rows)
    df_p = pd.DataFrame(pair_rows)
    df_u.to_csv(OUT_DIR / "dev_subset_unit_metrics.csv", index=False)
    df_p.to_csv(OUT_DIR / "dev_subset_pair_coverage.csv", index=False)

    # Build clean markdown summary
    cols_show = [
        "coverage", "MCC_SNM", "Caliper_LOC_AUC", "LOC_Strat_AUC", "AUC", "MCC_SSC",
        "Popt", "Recall20LOC", "eIFA", "Brier", "ECE",
    ]
    summary = df_u.groupby("method", sort=False)[cols_show].mean()
    sig_pos = (
        df_u.assign(sig_pos=(df_u["SizeCtrl_Coef"] > 0) & (df_u["SizeCtrl_Pval"] < 0.05))
        .groupby("method", sort=False)["sig_pos"]
        .mean()
    )
    summary["SplineLRT_SigPos"] = sig_pos
    summary["Worst_MCC_SNM"] = df_u.groupby("method", sort=False)["MCC_SNM"].min()
    summary["Med_ROI_SSC"] = df_u.groupby("method", sort=False)["ROI_SSC"].median()

    md_lines = [
        "# S3 Baseline Reproduction (v2 — Post S1-Critic Fixes, 5 Seeds, 8 Dev-Subset Units)",
        "",
        f"- Elapsed: `{time.time() - t0:.1f}s` | Seeds: `{SEEDS}` | Protocol: Strict Cross-Corpus (`C_S != C_T`), 0% Target Labels.",
        "- Fixes applied per fresh-context S1 Critic: added zero-leak `Caliper_LOC_AUC` (|Δlog LOC|<=0.15) & cubic-spline LRT; fixed `EMKCA` pre-alignment distance + spectral ordering; replaced random-row `CCA+` with LOC-quantile alignment; added 4 killer generic-control floors (`Z-Sum`, `Resid-Z-Sum`, `EA-Z(ManualDown)`, `EA-Z(CLAMI)`).",
        "",
        "## Mean Across 8 Independent Dev-Subset Target Units (plus Worst-Unit MCC & Median ROI_SSC)",
        "",
        summary.round(4).to_markdown(),
        "",
        "## Per-Unit Breakdown (`MCC_SNM` & `Caliper_LOC_AUC`)",
        "",
    ]
    piv_mcc = df_u.pivot(index="unit_id", columns="method", values="MCC_SNM").round(3)
    piv_cal = df_u.pivot(index="unit_id", columns="method", values="Caliper_LOC_AUC").round(3)
    md_lines.extend(["### MCC@SNM(20%)", "", piv_mcc.to_markdown(), "", "### Caliper-Matched LOC AUC (|Δlog LOC| <= 0.15; pure LOC ~ 0.500)", "", piv_cal.to_markdown(), ""])
    (OUT_DIR / "dev_subset_summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    meta = {
        "elapsed_sec": round(time.time() - t0, 2),
        "seeds": SEEDS,
        "dev_subset_units": [f"{c}/{n}" for c, n in DL.DEV_SUBSET_UNITS],
        "held_out_locked": True,
        "total_cross_corpus_pairs": int(len(df_p) // 4),
    }
    (OUT_DIR / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\n=== SUMMARY (Mean over 8 Dev Subset Units) ===")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
