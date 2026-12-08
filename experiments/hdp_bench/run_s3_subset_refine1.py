"""
S3-Subset Engineering Refine Round 1 (refine 1/2) for idea-01 (FUGW) & idea-02 (SR-Match) + idea-03 (SafeGate).

Targeted engineering fixes motivated by Round-1 traces (`s3_subset_summary.md`):
  1. Source-discriminative residual selection BEFORE barycentric projection (filter noisy zero-signal source features).
  2. Replace noisy high-dim RF on projected residuals with smooth L2-regularized LogisticRegression (C=0.25)
     with shrinkage proportional to transport confidence (eliminates tree-cut overfitting on ar1/CM1/camel-1.6).
  3. Orient interaction term strictly via LOC-anchored polarity (fixes unoriented interaction flip on Apache/CM1).
  4. Keep exact same 8 Dev Subset units, 5 seeds, zero target labels, and identical metrics.py.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr, wasserstein_distance
from sklearn.linear_model import LogisticRegression

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import baselines as B
import candidates as C
import data_loader as DL
import metrics as M

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp")
EXP_DIR = LOOP_DIR / "03_experiments" / "s3_subset_refine1"
EXP_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]


def _l2_lr_predict(Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, seed: int = 0, C_reg: float = 0.25) -> np.ndarray:
    if len(np.unique(ys)) < 2:
        return np.full(len(Xt), float(np.mean(ys)), dtype=float)
    clf = LogisticRegression(C=C_reg, max_iter=500, solver="lbfgs", random_state=seed)
    clf.fit(Xs, ys)
    return clf.predict_proba(Xt)[:, 1]


def _discriminative_source_cols(src_view: C.DeconfoundedView, ys: np.ndarray, top_frac: float = 0.35, min_k: int = 4, max_k: int = 10) -> np.ndarray:
    """Select top source residual features with strongest non-LOC univariate signal on source labels."""
    imp = C._residual_feature_importance(src_view.X_resid, ys)
    d = len(imp)
    k = max(min_k, min(max_k, int(round(top_frac * d)), d))
    return np.argsort(-imp)[:k]


def fugw_v2_per_source(
    src_view: C.DeconfoundedView, ys: np.ndarray, tgt_view: C.DeconfoundedView, seed: int = 0
) -> Tuple[np.ndarray, float]:
    """Refined FUGW-HDP (v2): FUGW over full graphs -> project ONLY top discriminative source cols -> calibrated L2-LR."""
    w_desc = np.array([3.0, 1.0, 0.5, 0.5])
    diff = src_view.node_desc[:, None, :] - tgt_view.node_desc[None, :, :]
    M = np.sum((diff ** 2) * w_desc[None, None, :], axis=2)
    opp_sign = (src_view.rho_loc[:, None] * tgt_view.rho_loc[None, :]) < -0.02
    M = M + opp_sign.astype(float) * 4.0

    Pi, fugw_loss = C._solve_fugw(
        src_view.corr_graph, tgt_view.corr_graph, M, alpha=0.45, eps=0.06, rho_kl=0.5
    )

    # Filter to top source-discriminative residual columns that ALSO received non-trivial OT mass
    top_s = _discriminative_source_cols(src_view, ys, top_frac=0.35, min_k=4, max_k=10)
    row_mass = Pi.sum(axis=1)
    max_m = max(float(np.max(row_mass)), 1e-12)
    conf = np.clip(row_mass[top_s] / max_m, 0.0, 1.0)
    keep_mask = conf >= 0.15
    if np.sum(keep_mask) < 2:
        keep_mask = np.ones(len(top_s), dtype=bool)
    sel_s = top_s[keep_mask]
    sel_conf = conf[keep_mask]

    Pi_k = Pi[sel_s]
    w_row = np.maximum(Pi_k.sum(axis=1, keepdims=True), 1e-12)
    # Barycentric projection shrunk by feature-level transport confidence (prevents noise amplification)
    Xt_proj = (tgt_view.X_resid @ Pi_k.T) / w_row.T
    Xt_proj = np.clip(C._safe_z(Xt_proj), -4.0, 4.0) * sel_conf[None, :]
    Xs_k = src_view.X_resid[:, sel_s] * sel_conf[None, :]

    # Polarity-oriented interaction term (uses verified ori_resid_mean!)
    Fs = np.column_stack([Xs_k, src_view.lloc_z, src_view.ori_resid_mean, src_view.ori_resid_mean * src_view.lloc_z])
    Ft = np.column_stack([Xt_proj, tgt_view.lloc_z, tgt_view.ori_resid_mean, tgt_view.ori_resid_mean * tgt_view.lloc_z])
    return _l2_lr_predict(Fs, ys, Ft, seed=seed, C_reg=0.20), fugw_loss


def srmatch_v2_per_source(
    src_view: C.DeconfoundedView, ys: np.ndarray, tgt_view: C.DeconfoundedView, seed: int = 0
) -> Tuple[np.ndarray, float]:
    """Refined SR-Match-HDP (v2): discriminative residual Wasserstein+polarity matching + calibrated L2-LR."""
    src_idx = _discriminative_source_cols(src_view, ys, top_frac=0.35, min_k=4, max_k=10)
    dt = tgt_view.X_resid.shape[1]

    cost = np.zeros((len(src_idx), dt), dtype=float)
    for i, si in enumerate(src_idx):
        s_col = src_view.X_resid[:, si]
        rs = src_view.rho_loc[si]
        r2s = src_view.r2_loc[si]
        for j in range(dt):
            w1 = float(wasserstein_distance(s_col, tgt_view.X_resid[:, j]))
            rt = tgt_view.rho_loc[j]
            r2t = tgt_view.r2_loc[j]
            pol_pen = 2.0 * abs(rs - rt) + 0.8 * abs(r2s - r2t) + (3.5 if (rs * rt < -0.02) else 0.0)
            cost[i, j] = w1 + pol_pen

    r_ind, c_ind = linear_sum_assignment(cost)
    pair_costs = cost[r_ind, c_ind]
    n_keep = max(3, min(len(pair_costs), int(np.ceil(0.60 * len(pair_costs)))))
    best_ord = np.argsort(pair_costs)[:n_keep]
    ms = src_idx[r_ind[best_ord]]
    mt = c_ind[best_ord]
    mean_cost = float(np.mean(pair_costs[best_ord]))

    # Confidence shrinkage per matched feature
    feat_conf = np.exp(-0.5 * pair_costs[best_ord])
    Xs_m = src_view.X_resid[:, ms] * feat_conf[None, :]
    Xt_m = tgt_view.X_resid[:, mt] * feat_conf[None, :]

    Fs = np.column_stack([Xs_m, src_view.lloc_z, src_view.ori_resid_mean, src_view.ori_resid_mean * src_view.lloc_z])
    Ft = np.column_stack([Xt_m, tgt_view.lloc_z, tgt_view.ori_resid_mean, tgt_view.ori_resid_mean * tgt_view.lloc_z])
    return _l2_lr_predict(Fs, ys, Ft, seed=seed, C_reg=0.20), mean_cost


def main() -> None:
    t0 = time.time()
    pool = DL.load_dev_pool(subset_only=True)
    views = {name: C.build_deconfounded_view(ds.X, ds.loc) for name, ds in pool.items()}
    df_base = pd.read_csv(LOOP_DIR / "03_experiments" / "baseline" / "dev_subset_unit_metrics.csv")
    df_r1 = pd.read_csv(LOOP_DIR / "03_experiments" / "s3_subset_candidates" / "candidates_unit_metrics.csv")

    rows: List[Dict] = []
    paired_rows: List[Dict] = []
    ea_rows: List[Dict] = []

    def _add_pair(cid: str, uid: str, fp: str, met: str, dirc: str, bv: float, cv: float) -> None:
        for role, val in (("baseline", bv), ("candidate", cv)):
            paired_rows.append(
                {
                    "comparison_id": cid, "split_id": "dev_subset_8u", "unit_id": uid,
                    "seed": "mean_5seeds", "role": role, "metric": met, "direction": dirc,
                    "value": round(float(val), 6), "protocol_id": "cross_corpus_0label_v2",
                    "evaluation_fingerprint": fp,
                    "evidence": "03_experiments/s3_subset_refine1/refine1_unit_metrics.csv",
                }
            )

    for t_name, target in pool.items():
        tv = views[t_name]
        sources = DL.get_cross_corpus_sources(target, pool)
        src_views = [(views[s.name], s.y, s.name) for s in sources]

        p_fg_s, p_sr_s, p_sg_fg_s, p_sg_sr_s, p_pb_s = [], [], [], [], []
        a_fg_l, a_sr_l = [], []
        for sd in SEEDS:
            p_pb = C.predict_idea07_priorbridge_multi(src_views, tv, seed=sd)
            per_fg, l_fg = zip(*[fugw_v2_per_source(sv, ys, tv, seed=sd) for sv, ys, _ in src_views])
            per_sr, l_sr = zip(*[srmatch_v2_per_source(sv, ys, tv, seed=sd) for sv, ys, _ in src_views])

            # Weighted multi-source aggregation
            lf = np.asarray(l_fg)
            wf = np.exp(-(lf - lf.min()) / max(float(lf.std()), 0.1))
            wf /= wf.sum()
            p_fg = np.sum(np.vstack(per_fg) * wf[:, None], axis=0)

            ls = np.asarray(l_sr)
            k_top = max(2, int(np.ceil(0.60 * len(ls))))
            idx_sr = np.argsort(ls)[:k_top]
            ws = np.exp(-(ls[idx_sr] - ls[idx_sr].min()) / max(float(ls[idx_sr].std()), 0.1))
            ws /= ws.sum()
            p_sr = np.sum(np.vstack([per_sr[i] for i in idx_sr]) * ws[:, None], axis=0)

            sg_fg, afg = C.apply_idea03_safegate(list(per_fg), p_pb, tau0=0.20)
            sg_sr, asr = C.apply_idea03_safegate(list(per_sr), p_pb, tau0=0.20)

            p_pb_s.append(p_pb)
            p_fg_s.append(p_fg)
            p_sr_s.append(p_sr)
            p_sg_fg_s.append(sg_fg)
            p_sg_sr_s.append(sg_sr)
            a_fg_l.append(afg)
            a_sr_l.append(asr)

        pmap = {
            "idea-01_FUGW_v2": np.mean(p_fg_s, axis=0),
            "idea-02_SR-Match_v2": np.mean(p_sr_s, axis=0),
            "idea-03_SafeGate(FUGW_v2)": np.mean(p_sg_fg_s, axis=0),
            "idea-03_SafeGate(SR-Match_v2)": np.mean(p_sg_sr_s, axis=0),
        }
        p_pb_mean = np.mean(p_pb_s, axis=0)
        r_pb = M.evaluate_all(target.y, p_pb_mean, target.loc, probs=p_pb_mean)

        for m_name, pr in pmap.items():
            res = M.evaluate_all(target.y, pr, target.loc, probs=pr)
            rows.append({"method": m_name, "corpus": target.corpus, "unit_id": t_name, "fingerprint": target.fingerprint, "coverage": 1.0, **res})
            for b_name in ("ManualDown", "Z-Sum", "ONE", "HDP-KS", "KSETE"):
                b_row = df_base[(df_base["method"] == b_name) & (df_base["unit_id"] == t_name)].iloc[0]
                for met, dirc in (("MCC_SNM", "higher"), ("Caliper_LOC_AUC", "higher"), ("AUC", "higher"), ("MCC_SSC", "higher"), ("eIFA", "lower")):
                    _add_pair(f"{m_name}_vs_{b_name}", t_name, target.fingerprint, met, dirc, float(b_row[met]), float(res[met]))
            # Direct comparison against minimalist idea-07_PriorBridge!
            for met, dirc in (("MCC_SNM", "higher"), ("Caliper_LOC_AUC", "higher"), ("AUC", "higher"), ("MCC_SSC", "higher"), ("eIFA", "lower")):
                _add_pair(f"{m_name}_vs_PriorBridge", t_name, target.fingerprint, met, dirc, float(r_pb[met]), float(res[met]))

            # Pareto-EA overlay at gamma=0.5 & 1.0
            u_dis = 1.0 - float(np.mean(a_fg_l if "FUGW" in m_name else a_sr_l))
            for g in (0.5, 1.0):
                sc_ea = C.apply_idea05_pareto_ea(pr, target.loc, tv.loc_skewness, epistemic_disagreement=u_dis, gamma=g)
                r_ea = M.evaluate_all(target.y, sc_ea, target.loc, probs=None)
                ea_rows.append({"method": f"ParetoEA(g={g})_{m_name}", "unit_id": t_name, **r_ea})

    df_v2 = pd.DataFrame(rows)
    df_ea = pd.DataFrame(ea_rows)
    df_pair = pd.DataFrame(paired_rows)
    df_v2.to_csv(EXP_DIR / "refine1_unit_metrics.csv", index=False)
    df_pair.to_csv(EXP_DIR / "ledger_refine1.csv", index=False)

    # Unified comparison with key baselines + idea-07
    keep_base = df_base[df_base["method"].isin(["ManualDown", "Z-Sum", "CLAMI", "ONE", "HDP-KS", "KSETE", "EMKCA", "CCA+(LOC-align)"])]
    keep_r1 = df_r1[df_r1["method"].isin(["idea-07_PriorBridge", "idea-03_SafeGate(FUGW)"])]
    common_cols = list(df_v2.columns.intersection(keep_base.columns))
    df_comb = pd.concat([keep_base[common_cols], keep_r1[common_cols], df_v2[common_cols]], ignore_index=True)

    cols_show = ["coverage", "MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier", "ECE"]
    summ = df_comb.groupby("method", sort=False)[cols_show].mean()
    summ["SplineLRT_SigPos"] = (
        df_comb.assign(sig=(df_comb["SizeCtrl_Coef"] > 0) & (df_comb["SizeCtrl_Pval"] < 0.05))
        .groupby("method", sort=False)["sig"].mean()
    )
    summ["Worst_MCC_SNM"] = df_comb.groupby("method", sort=False)["MCC_SNM"].min()
    summ["Med_ROI_SSC"] = df_comb.groupby("method", sort=False)["ROI_SSC"].median()

    piv_mcc = df_v2.pivot(index="unit_id", columns="method", values="MCC_SNM").round(3)
    piv_cal = df_v2.pivot(index="unit_id", columns="method", values="Caliper_LOC_AUC").round(3)
    ea_summ = df_ea.groupby("method", sort=False)[["MCC_SNM", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "IFA", "Caliper_LOC_AUC"]].mean()

    md = [
        "# S3-Subset Refine Round 1 Report (8 Independent Units, 5 Seeds)",
        "",
        f"- Elapsed: `{time.time()-t0:.1f}s` | Engineering round: `1/2`.",
        "",
        "## 1. Leaderboard (Baselines + Round-1 Winners + Refined v2)",
        "",
        summ.round(4).to_markdown(),
        "",
        "## 2. Per-Unit `MCC@SNM(20%)` (v2)",
        "",
        piv_mcc.to_markdown(),
        "",
        "## 3. Per-Unit `Caliper_LOC_AUC` (v2)",
        "",
        piv_cal.to_markdown(),
        "",
        "## 4. Pareto-EA Overlay on Refined v2",
        "",
        ea_summ.round(4).to_markdown(),
        "",
    ]
    (EXP_DIR / "refine1_summary.md").write_text("\n".join(md), encoding="utf-8")

    # Run audit_pairs.py and print compact statistical table
    audit_script = Path(r"e:\Antigravity_Project\PhD_Thesis\.agents\skills\scientisttwo-research-loop\scripts\audit_pairs.py")
    res_proc = subprocess.run(
        [sys.executable, str(audit_script), str(EXP_DIR / "ledger_refine1.csv"), "--negative-tolerance", "0.02", "--bootstrap", "5000", "--random-seed", "0"],
        capture_output=True, text=True, check=True,
    )
    audit_json = json.loads(res_proc.stdout)
    (EXP_DIR / "audit_pairs_refine1.json").write_text(res_proc.stdout, encoding="utf-8")

    print("=== LEADERBOARD (Refine 1) ===")
    print(summ.round(4).to_string())
    print("\n=== KEY PAIRED STATS (audit_pairs.py, exact sign-flip p, 5000 bootstrap) ===")
    for c in audit_json["comparisons"]:
        if c["metric"] in ("MCC_SNM", "Caliper_LOC_AUC", "AUC") and any(
            x in c["comparison_id"] for x in ("FUGW_v2_vs_", "SR-Match_v2_vs_")
        ):
            ci = c["bootstrap_ci95_mean_unit_delta"]
            print(
                f"{c['comparison_id']:44s} | {c['metric']:15s} | d={c['mean_of_unit_deltas']:+.4f} "
                f"| W/T/L={c['wins']}/{c['ties']}/{c['losses']} | CI=[{ci[0]:+.4f},{ci[1]:+.4f}] | p={c['sign_flip_p_two_sided']:.4f}"
            )


if __name__ == "__main__":
    main()
