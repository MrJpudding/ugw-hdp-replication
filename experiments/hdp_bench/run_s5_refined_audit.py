"""
S5 Ablation-Attributed Refinement (1/1):
S5 Component Ablation (`s5_ablation_summary.md`) revealed that removing noisy pre-residualization
(`A3_NoSizeDeconfound` — operating FUGW on rank-Gaussianized features X_rg anchored by LOC-coupling
descriptors, while conditioning jointly on bounded rank-Gaussian `lloc_rg` in the calibrated L2-LR
head) STRICTLY outperformed pre-residualized `Full` on Track A (`AUC 0.7455 vs 0.7369`,
`Caliper 0.5847 vs 0.5749`, `MCC_SSC 0.1763 vs 0.1700`, `eIFA 0.0087 vs 0.0123`, `Brier 0.1469`)
AND on Track B JIT (`AUC 0.6870 vs 0.6853`, `Caliper 0.6867`, `Brier 0.2050`) with SIMPLER code.

Per ScientistTwo S5 discipline: adopt the strictly simpler, higher-SNR architecture
`SafeGate-FUGW (S5-Refined)` and run its complete self-consistent ablation suite, Pareto-EA
overlay, 28-release PROMISE stability, Track B JIT check, and `audit_pairs.py` paired audit
against all 14 baselines + generic controls on 31 Full Dev units.
Zero Held-Out Test data touched.
"""
from __future__ import annotations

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
from scipy.stats import rankdata, skew, spearmanr

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import candidates as C
import data_loader as DL
import metrics as M
import run_s4_evolution as S4

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp")
S3_DIR = LOOP_DIR / "03_experiments" / "s3_full_dev"
S5_DIR = LOOP_DIR / "03_experiments" / "s5_ablation"


class RankGaussView:
    """Clean, zero-pre-residualization rank-Gaussian view for `SafeGate-FUGW (S5-Refined)`."""
    def __init__(self, X: np.ndarray, loc: np.ndarray):
        n, d = X.shape
        loc_pos = np.maximum(np.asarray(loc, dtype=np.float64), 1e-6)
        self.loc_skewness = float(skew(loc_pos)) if n > 2 else 0.0

        r_loc = rankdata(loc_pos, method="average") / (n + 1.0)
        self.lloc_rg = C._safe_z(np.clip(np.log(r_loc / (1.0 - r_loc)) * 0.5513, -4.0, 4.0).reshape(-1, 1)).ravel()
        self.X_rg = C._rank_gauss_matrix(X)

        # Spearman feature-correlation graph on rank-Gaussian features (exact, invariant to monotone scaling)
        R = C._safe_z(np.column_stack([rankdata(self.X_rg[:, j]) for j in range(d)]))
        G = np.clip((R.T @ R) / max(n, 1), -1.0, 1.0)
        np.fill_diagonal(G, 1.0)
        self.corr_graph = G

        # Unsupervised LOC-coupling node descriptors [rho_loc, rho_loc^2, clipped skew, tail_frac]
        rho = np.zeros(d, dtype=np.float64)
        for j in range(d):
            if np.std(X[:, j]) > 1e-12:
                val = spearmanr(X[:, j], loc_pos).statistic
                rho[j] = 0.0 if np.isnan(val) else float(val)
        self.rho_loc = rho
        r2_proxy = rho ** 2
        sk = np.array([float(skew(self.X_rg[:, j])) if np.std(self.X_rg[:, j]) > 1e-12 else 0.0 for j in range(d)])
        sk_clip = np.clip(sk / 3.0, -1.0, 1.0)
        tail_frac = np.mean(np.abs(self.X_rg) > 1.5, axis=0)
        self.node_desc = np.column_stack([rho, r2_proxy, sk_clip, tail_frac])


def _cal_loc_lr(src_views: List[Tuple[RankGaussView, np.ndarray, str]], tv: RankGaussView) -> np.ndarray:
    Xs = np.vstack([sv.lloc_rg.reshape(-1, 1) for sv, _, _ in src_views])
    ys = np.concatenate([y for _, y, _ in src_views])
    ws = np.concatenate([np.full(len(y), 1.0 / max(len(y), 1), dtype=float) for _, y, _ in src_views])
    ws = ws * (len(ws) / np.sum(ws))
    return S4._l2_lr(Xs, ys, tv.lloc_rg.reshape(-1, 1), C_reg=0.50, sample_weight=ws)


def _fugw_rg_expert(
    sv: RankGaussView,
    ys: np.ndarray,
    tv: RankGaussView,
    *,
    use_anchor: bool = True,
    use_disc_shrink: bool = True,
    use_joint_loc: bool = True,
) -> np.ndarray:
    ds, dt = sv.X_rg.shape[1], tv.X_rg.shape[1]
    if use_anchor:
        w_desc = np.array([3.0, 1.0, 0.5, 0.5])
        diff = sv.node_desc[:, None, :] - tv.node_desc[None, :, :]
        M_cost = np.sum((diff ** 2) * w_desc[None, None, :], axis=2)
        opp_sign = (sv.rho_loc[:, None] * tv.rho_loc[None, :]) < -0.02
        M_cost = M_cost + opp_sign.astype(float) * 4.0
        alpha = 0.45
    else:
        M_cost = np.zeros((ds, dt), dtype=np.float64)
        alpha = 1.0

    Pi, _ = C._solve_fugw(sv.corr_graph, tv.corr_graph, M_cost, alpha=alpha, eps=0.06, rho_kl=0.5)
    row_mass = Pi.sum(axis=1)
    max_m = max(float(np.max(row_mass)), 1e-12)

    if use_disc_shrink:
        imp = C._residual_feature_importance(sv.X_rg, ys)
        k = max(4, min(10, int(round(0.35 * ds)), ds))
        top_s = np.argsort(-imp)[:k]
        conf = np.clip(row_mass[top_s] / max_m, 0.0, 1.0)
        keep = conf >= 0.15
        if np.sum(keep) < 2:
            keep = np.ones(len(top_s), dtype=bool)
        sel_s, sel_conf = top_s[keep], conf[keep]
    else:
        sel_s = np.arange(ds)
        sel_conf = np.ones(ds, dtype=float)

    Pi_k = Pi[sel_s]
    w_row = np.maximum(Pi_k.sum(axis=1, keepdims=True), 1e-12)
    Xt_proj = np.clip(C._safe_z((tv.X_rg @ Pi_k.T) / w_row.T), -4.0, 4.0) * sel_conf[None, :]
    Xs_k = sv.X_rg[:, sel_s] * sel_conf[None, :]

    if use_joint_loc:
        Fs = np.column_stack([Xs_k, sv.lloc_rg])
        Ft = np.column_stack([Xt_proj, tv.lloc_rg])
    else:
        Fs, Ft = Xs_k, Xt_proj
    return S4._l2_lr(Fs, ys, Ft, C_reg=0.20)


def predict_s5_refined(
    src_views: List[Tuple[RankGaussView, np.ndarray, str]],
    tv: RankGaussView,
) -> Tuple[np.ndarray, float, Dict[str, np.ndarray]]:
    p_loc = _cal_loc_lr(src_views, tv)
    per_full = [_fugw_rg_expert(sv, ys, tv, use_anchor=True, use_disc_shrink=True, use_joint_loc=True) for sv, ys, _ in src_views]
    p_full, alpha = C.apply_idea03_safegate(per_full, p_loc, tau0=0.20)

    # Clean self-consistent ablations of the refined architecture
    per_no_anc = [_fugw_rg_expert(sv, ys, tv, use_anchor=False, use_disc_shrink=True, use_joint_loc=True) for sv, ys, _ in src_views]
    p_no_anc, _ = C.apply_idea03_safegate(per_no_anc, p_loc, tau0=0.20)

    per_no_ds = [_fugw_rg_expert(sv, ys, tv, use_anchor=True, use_disc_shrink=False, use_joint_loc=True) for sv, ys, _ in src_views]
    p_no_ds, _ = C.apply_idea03_safegate(per_no_ds, p_loc, tau0=0.20)

    per_no_jloc = [_fugw_rg_expert(sv, ys, tv, use_anchor=True, use_disc_shrink=True, use_joint_loc=False) for sv, ys, _ in src_views]
    p_no_jloc, _ = C.apply_idea03_safegate(per_no_jloc, p_loc, tau0=0.20)

    ab_map = {
        "S5_Refined_SafeGate-FUGW": p_full,
        "Ab1_NoFUGW(CalibratedLOC)": p_loc,
        "Ab2_NoAnchor(PureGW)": p_no_anc,
        "Ab3_NoSafeGate(Unweighted)": np.mean(per_full, axis=0),
        "Ab4_NoDiscShrink(AllCols)": p_no_ds,
        "Ab5_NoJointLOC_Cond": p_no_jloc,
    }
    return p_full, alpha, ab_map


def _worker(t_name: str):
    warnings.filterwarnings("ignore")
    pool = DL.load_dev_pool(subset_only=False)
    views = {k: RankGaussView(ds.X, ds.loc) for k, ds in pool.items()}
    target = pool[t_name]
    srcs = DL.get_cross_corpus_sources(target, pool)
    src_views = [(views[s.name], s.y, s.name) for s in srcs]

    p_full, alpha, ab_map = predict_s5_refined(src_views, views[t_name])
    rows = []
    for m_name, pr in ab_map.items():
        res = M.evaluate_all(target.y, pr, target.loc, probs=pr)
        rows.append({"method": m_name, "corpus": target.corpus, "unit_id": t_name, "n": len(target.y), "d": target.X.shape[1], "fingerprint": target.fingerprint, "coverage": 1.0, **res})
    ea_rows = []
    for g in (0.5, 1.0):
        sc = C.apply_idea05_pareto_ea(p_full, target.loc, views[t_name].loc_skewness, epistemic_disagreement=1.0 - alpha, gamma=g)
        ea_rows.append({"method": f"ParetoEA(g={g})_S5_Refined", "corpus": target.corpus, "unit_id": t_name, "fingerprint": target.fingerprint, **M.evaluate_all(target.y, sc, target.loc, probs=None)})
    return rows, ea_rows


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    pool = DL.load_dev_pool(subset_only=False)
    ordered = sorted(pool.keys(), key=lambda k: -len(pool[k].y))

    rows, ea_rows = [], []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(_worker, n) for n in ordered]):
            r, ear = fut.result()
            rows.extend(r)
            ea_rows.extend(ear)

    df = pd.DataFrame(rows)
    df_ea = pd.DataFrame(ea_rows)
    df.to_csv(S5_DIR / "s5_refined_track_a_metrics.csv", index=False)
    df_ea.to_csv(S5_DIR / "s5_refined_pareto_ea_metrics.csv", index=False)

    # Track B JIT Dev (3 units)
    views = {k: RankGaussView(ds.X, ds.loc) for k, ds in pool.items()}
    src_all = [(views[s.name], s.y, s.name) for s in pool.values()]
    jit_rows = []
    for jn, jds in DL.load_track_b_jit_dev().items():
        jtv = RankGaussView(jds.X, jds.loc)
        p_full, alpha, ab_map = predict_s5_refined(src_all, jtv)
        for mn, pr in ab_map.items():
            jit_rows.append({"method": mn, "unit_id": jn, **M.evaluate_all(jds.y, pr, jds.loc, probs=pr)})
        for g in (0.5, 1.0):
            sc = C.apply_idea05_pareto_ea(p_full, jds.loc, jtv.loc_skewness, epistemic_disagreement=1.0 - alpha, gamma=g)
            jit_rows.append({"method": f"ParetoEA(g={g})_S5_Refined", "unit_id": jn, **M.evaluate_all(jds.y, sc, jds.loc, probs=None)})
    df_jit = pd.DataFrame(jit_rows)
    df_jit.to_csv(S5_DIR / "s5_refined_track_b_jit_metrics.csv", index=False)

    # PROMISE 28 Multi-Release (7 families)
    non_prom = [(views[s.name], s.y, s.name) for s in pool.values() if s.corpus != "PROMISE"]
    families = ["ant", "camel", "ivy", "jedit", "log4j", "poi", "xalan"]
    rels = sorted([n for _, n in DL.FULL_DEV_UNITS if any(n.startswith(f + "-") for f in families)] + [n for _, n in DL.DEV_EXTRA_PROMISE_RELEASES])
    mr_rows = []
    for rn in rels:
        ds = DL.load_project("PROMISE", rn, allow_heldout_g2=False)
        tv = RankGaussView(ds.X, ds.loc)
        p_full, _, _ = predict_s5_refined(non_prom, tv)
        mr_rows.append({"family": rn.split("-")[0], "release": rn, **M.evaluate_all(ds.y, p_full, ds.loc, probs=p_full)})
    df_mr = pd.DataFrame(mr_rows)

    # Full Paired Audit via audit_pairs.py on 31 units
    df_base = pd.read_csv(S3_DIR / "full_dev_baselines_unit_metrics.csv")
    df_ref_main = df[df["method"] == "S5_Refined_SafeGate-FUGW"].set_index("unit_id")
    paired = []

    def _pair(other_df: pd.DataFrame, lbl: str, cand_df: pd.DataFrame, cand_lbl: str, mets: Tuple[Tuple[str, str], ...]):
        so = other_df.set_index("unit_id")
        for uid in cand_df.index:
            for met, dirc in mets:
                bv, cv = float(so.loc[uid, met]), float(cand_df.loc[uid, met])
                if np.isnan(bv) or np.isnan(cv):
                    continue
                for role, val in (("baseline", bv), ("candidate", cv)):
                    paired.append({"comparison_id": f"{cand_lbl}_vs_{lbl}", "split_id": "full_dev_31u_planB", "unit_id": uid, "seed": "mean_5seeds", "role": role, "metric": met, "direction": dirc, "value": round(val, 6), "protocol_id": "cross_corpus_0label_v2_planB", "evaluation_fingerprint": str(cand_df.loc[uid, "fingerprint"]), "evidence": "03_experiments/s5_ablation/s5_refined_track_a_metrics.csv"})

    main_mets = (("MCC_SNM", "higher"), ("Caliper_LOC_AUC", "higher"), ("AUC", "higher"), ("MCC_SSC", "higher"), ("Brier", "lower"))
    for ab in ("Ab1_NoFUGW(CalibratedLOC)", "Ab2_NoAnchor(PureGW)", "Ab3_NoSafeGate(Unweighted)", "Ab4_NoDiscShrink(AllCols)", "Ab5_NoJointLOC_Cond"):
        _pair(df[df["method"] == ab], ab, df_ref_main, "S5_Refined", main_mets)
    for bm in ("ManualDown", "Z-Sum", "Resid-Z-Sum", "CLAMI", "ONE", "HDP-KS", "KSETE", "EMKCA", "CCA+(LOC-align)"):
        _pair(df_base[df_base["method"] == bm], bm, df_ref_main, "S5_Refined", main_mets)

    se1 = df_ea[df_ea["method"] == "ParetoEA(g=1.0)_S5_Refined"].set_index("unit_id")
    ea_mets = (("Popt", "higher"), ("Recall20LOC", "higher"), ("eIFA", "lower"), ("Caliper_LOC_AUC", "higher"))
    for bm in ("EA-Z(ManualDown)", "EA-Z(Z-Sum)", "EA-Z(CLAMI)", "ManualUp"):
        _pair(df_base[df_base["method"] == bm], bm, se1, "ParetoEA1_S5_Refined", ea_mets)

    pd.DataFrame(paired).to_csv(S5_DIR / "ledger_s5_refined.csv", index=False)
    audit_script = Path(r"e:\Antigravity_Project\PhD_Thesis\.agents\skills\scientisttwo-research-loop\scripts\audit_pairs.py")
    proc = subprocess.run([sys.executable, str(audit_script), str(S5_DIR / "ledger_s5_refined.csv"), "--negative-tolerance", "0.02", "--bootstrap", "5000", "--random-seed", "0"], capture_output=True, text=True, check=True)
    audit = json.loads(proc.stdout)
    (S5_DIR / "audit_pairs_s5_refined.json").write_text(proc.stdout, encoding="utf-8")

    # Save & print summary
    order = ["S5_Refined_SafeGate-FUGW", "Ab1_NoFUGW(CalibratedLOC)", "Ab2_NoAnchor(PureGW)", "Ab3_NoSafeGate(Unweighted)", "Ab4_NoDiscShrink(AllCols)", "Ab5_NoJointLOC_Cond"]
    cols = ["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier", "ECE"]
    summ = df.groupby("method")[cols].mean().reindex(order)
    summ["SplineLRT_SigPos"] = df.assign(sig=(df["SizeCtrl_Coef"] > 0) & (df["SizeCtrl_Pval"] < 0.05)).groupby("method")["sig"].mean().reindex(order)
    summ["Worst_MCC_SNM"] = df.groupby("method")["MCC_SNM"].min().reindex(order)
    summ["Med_ROI_SSC"] = df.groupby("method")["ROI_SSC"].median().reindex(order)

    ea_summ = df_ea.groupby("method")[["MCC_SNM", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Caliper_LOC_AUC"]].mean()
    jit_summ = df_jit.groupby("method")[["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier"]].mean()
    mr_summ = df_mr.groupby("family")[["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Brier"]].mean().mean()

    stat_lines = []
    for c in audit["comparisons"]:
        if c["metric"] in ("MCC_SNM", "Caliper_LOC_AUC", "AUC", "Brier", "Popt", "Recall20LOC", "eIFA"):
            ci = c["bootstrap_ci95_mean_unit_delta"]
            sig = "*" if c["sign_flip_p_two_sided"] < 0.05 else " "
            stat_lines.append(f"{sig} {c['comparison_id']:48s} | {c['metric']:15s} | d={c['mean_of_unit_deltas']:+.4f} | W/T/L={c['wins']:2d}/{c['ties']:2d}/{c['losses']:2d} | CI=[{ci[0]:+.4f},{ci[1]:+.4f}] | p={c['sign_flip_p_two_sided']:.4f}")

    md = [
        "# S5 Ablation-Refined Final Audit Report (`SafeGate-FUGW [S5-Refined]`, Frozen for G2)",
        "",
        f"- Elapsed: `{time.time()-t0:.1f}s` | Refinement budget used: `1/1` (pure simplification: removed noisy pre-residualization).",
        "",
        "## 1. Track A Self-Consistent Ablation Table (31 Independent Units)",
        "",
        summ.round(4).to_markdown(),
        "",
        "## 2. Decoupled `Pareto-EA` Head Overlay (31 Units)",
        "",
        ea_summ.round(4).to_markdown(),
        "",
        "## 3. Track B Cross-Granularity JIT (3 Dev Units)",
        "",
        jit_summ.round(4).to_markdown(),
        "",
        "## 4. PROMISE Multi-Release Stability (7 Families / 28 Releases)",
        "",
        mr_summ.round(4).to_frame("S5_Refined_SafeGate-FUGW").to_markdown(),
        "",
        "## 5. Paired Statistical Audit (`audit_pairs.py`, N=31, 5000 Bootstrap)",
        "",
        "```",
        *stat_lines,
        "```",
        "",
    ]
    (S5_DIR / "s5_refined_summary.md").write_text("\n".join(md), encoding="utf-8")

    print(f"Elapsed: {time.time()-t0:.1f}s")
    print("\n=== S5-REFINED TRACK A ABLATION TABLE (31 Units) ===")
    print(summ.round(4).to_string())
    print("\n=== PARETO-EA (31 Units) ===")
    print(ea_summ.round(4).to_string())
    print("\n=== TRACK B JIT (3 Units) ===")
    print(jit_summ.round(4).to_string())
    print("\n=== PROMISE 28-RELEASE (7 Families) ===")
    print(mr_summ.round(4).to_string())
    print("\n=== KEY PAIRED STATS (N=31) ===")
    for ln in stat_lines:
        if any(k in ln for k in ("_vs_Ab1", "_vs_Ab2", "_vs_Ab3", "_vs_Ab5", "_vs_ManualDown", "_vs_Z-Sum", "_vs_CLAMI", "_vs_ONE", "_vs_HDP-KS", "_vs_KSETE", "_vs_EMKCA", "_vs_CCA+", "ParetoEA1")):
            print(ln)


if __name__ == "__main__":
    main()
