"""
S3-Full Dev Grid Candidate Runner (Plan B):
  1. Track A: 31 Independent Static Dev Units (6-core parallel, 5 seeds, strictly cross-corpus C_S != C_T).
  2. Track B: 3 Cross-Granularity Commit-Level JIT Dev Units (bugzilla, columba, postgres; effort = la + ld).
  3. Secondary Sensitivity: 28 Multi-Release Dev PROMISE versions across 7 families (aggregated within-family).
  4. Formal paired statistical audit via audit_pairs.py on the 31-unit Full Dev Grid.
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
from scipy.optimize import linear_sum_assignment
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LogisticRegression

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import baselines as B
import candidates as C
import data_loader as DL
import metrics as M

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp")
EXP_DIR = LOOP_DIR / "03_experiments" / "s3_full_dev"
EXP_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]


def _l2_lr(Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, seed: int = 0, C_reg: float = 0.20) -> np.ndarray:
    if len(np.unique(ys)) < 2:
        return np.full(len(Xt), float(np.mean(ys)), dtype=float)
    clf = LogisticRegression(C=C_reg, max_iter=500, solver="lbfgs", random_state=seed)
    clf.fit(Xs, ys)
    return clf.predict_proba(Xt)[:, 1]


def _disc_src_cols(sv: C.DeconfoundedView, ys: np.ndarray, top_frac: float = 0.35, min_k: int = 4, max_k: int = 10) -> np.ndarray:
    imp = C._residual_feature_importance(sv.X_resid, ys)
    d = len(imp)
    k = max(min_k, min(max_k, int(round(top_frac * d)), d))
    return np.argsort(-imp)[:k]


def _fugw_v2_pair(sv: C.DeconfoundedView, ys: np.ndarray, tv: C.DeconfoundedView) -> Tuple[np.ndarray, float]:
    w_desc = np.array([3.0, 1.0, 0.5, 0.5])
    diff = sv.node_desc[:, None, :] - tv.node_desc[None, :, :]
    M_cost = np.sum((diff ** 2) * w_desc[None, None, :], axis=2)
    opp_sign = (sv.rho_loc[:, None] * tv.rho_loc[None, :]) < -0.02
    M_cost = M_cost + opp_sign.astype(float) * 4.0

    Pi, fugw_loss = C._solve_fugw(sv.corr_graph, tv.corr_graph, M_cost, alpha=0.45, eps=0.06, rho_kl=0.5)

    top_s = _disc_src_cols(sv, ys, top_frac=0.35, min_k=4, max_k=10)
    row_mass = Pi.sum(axis=1)
    max_m = max(float(np.max(row_mass)), 1e-12)
    conf = np.clip(row_mass[top_s] / max_m, 0.0, 1.0)
    keep = conf >= 0.15
    if np.sum(keep) < 2:
        keep = np.ones(len(top_s), dtype=bool)
    sel_s = top_s[keep]
    sel_conf = conf[keep]

    Pi_k = Pi[sel_s]
    w_row = np.maximum(Pi_k.sum(axis=1, keepdims=True), 1e-12)
    Xt_proj = (tv.X_resid @ Pi_k.T) / w_row.T
    Xt_proj = np.clip(C._safe_z(Xt_proj), -4.0, 4.0) * sel_conf[None, :]
    Xs_k = sv.X_resid[:, sel_s] * sel_conf[None, :]

    Fs = np.column_stack([Xs_k, sv.lloc_z, sv.ori_resid_mean, sv.ori_resid_mean * sv.lloc_z])
    Ft = np.column_stack([Xt_proj, tv.lloc_z, tv.ori_resid_mean, tv.ori_resid_mean * tv.lloc_z])
    # L2-LR is strictly convex/deterministic; average across seeds for protocol uniformity
    p = np.mean([_l2_lr(Fs, ys, Ft, seed=sd, C_reg=0.20) for sd in SEEDS], axis=0)
    return p, fugw_loss


def _srmatch_v2_pair(sv: C.DeconfoundedView, ys: np.ndarray, tv: C.DeconfoundedView) -> Tuple[np.ndarray, float]:
    src_idx = _disc_src_cols(sv, ys, top_frac=0.35, min_k=4, max_k=10)
    dt = tv.X_resid.shape[1]
    cost = np.zeros((len(src_idx), dt), dtype=float)
    for i, si in enumerate(src_idx):
        s_col = sv.X_resid[:, si]
        rs, r2s = sv.rho_loc[si], sv.r2_loc[si]
        for j in range(dt):
            w1 = float(wasserstein_distance(s_col, tv.X_resid[:, j]))
            rt, r2t = tv.rho_loc[j], tv.r2_loc[j]
            pol_pen = 2.0 * abs(rs - rt) + 0.8 * abs(r2s - r2t) + (3.5 if (rs * rt < -0.02) else 0.0)
            cost[i, j] = w1 + pol_pen

    r_ind, c_ind = linear_sum_assignment(cost)
    pair_costs = cost[r_ind, c_ind]
    n_keep = max(3, min(len(pair_costs), int(np.ceil(0.60 * len(pair_costs)))))
    best_ord = np.argsort(pair_costs)[:n_keep]
    ms = src_idx[r_ind[best_ord]]
    mt = c_ind[best_ord]
    mean_cost = float(np.mean(pair_costs[best_ord]))

    feat_conf = np.exp(-0.5 * pair_costs[best_ord])
    Xs_m = sv.X_resid[:, ms] * feat_conf[None, :]
    Xt_m = tv.X_resid[:, mt] * feat_conf[None, :]

    Fs = np.column_stack([Xs_m, sv.lloc_z, sv.ori_resid_mean, sv.ori_resid_mean * sv.lloc_z])
    Ft = np.column_stack([Xt_m, tv.lloc_z, tv.ori_resid_mean, tv.ori_resid_mean * tv.lloc_z])
    p = np.mean([_l2_lr(Fs, ys, Ft, seed=sd, C_reg=0.20) for sd in SEEDS], axis=0)
    return p, mean_cost


def _fugw_v1_pair(sv: C.DeconfoundedView, ys: np.ndarray, tv: C.DeconfoundedView) -> Tuple[np.ndarray, float]:
    """Round-1 FUGW (LR+RF nonlinear ensemble) with deterministic OT computed once and RF averaged over 5 seeds."""
    w_desc = np.array([2.5, 1.0, 0.6, 0.6])
    diff = sv.node_desc[:, None, :] - tv.node_desc[None, :, :]
    M_cost = np.sum((diff ** 2) * w_desc[None, None, :], axis=2)
    opp_sign = (sv.rho_loc[:, None] * tv.rho_loc[None, :]) < -0.04
    M_cost = M_cost + opp_sign.astype(float) * 3.0

    Pi, fugw_loss = C._solve_fugw(sv.corr_graph, tv.corr_graph, M_cost, alpha=0.5, eps=0.08, rho_kl=0.5)
    row_mass = Pi.sum(axis=1)
    rel_mass = row_mass / max(float(np.max(row_mass)), 1e-12)
    keep = rel_mass >= 0.15
    if np.sum(keep) < 2:
        keep = np.argsort(-row_mass)[: max(2, min(5, sv.X_resid.shape[1]))]

    Pi_k = Pi[keep]
    w_row = np.maximum(Pi_k.sum(axis=1, keepdims=True), 1e-12)
    Xt_proj = np.clip(C._safe_z((tv.X_resid @ Pi_k.T) / w_row.T), -4.0, 4.0)
    Xs_k = sv.X_resid[:, keep]

    Fs = np.column_stack([Xs_k, sv.lloc_z, np.mean(Xs_k, axis=1) * sv.lloc_z])
    Ft = np.column_stack([Xt_proj, tv.lloc_z, np.mean(Xt_proj, axis=1) * tv.lloc_z])

    # Cap huge source (>2500 rows) cleanly for RF speed while keeping class balance intact
    if len(ys) > 2500:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(ys), size=2500, replace=False)
        Fs_fit, ys_fit = Fs[idx], ys[idx]
    else:
        Fs_fit, ys_fit = Fs, ys

    p = np.mean([C._calibrated_ensemble_predict(Fs_fit, ys_fit, Ft, seed=sd) for sd in SEEDS], axis=0)
    return p, fugw_loss


def _eval_candidates_for_target(
    target: DL.ProjectDataset,
    tv: C.DeconfoundedView,
    src_views: List[Tuple[C.DeconfoundedView, np.ndarray, str]],
    include_v1: bool = True,
) -> Tuple[List[Dict], List[Dict], Dict[str, float]]:
    # 1. idea-07 PriorBridge
    p_pb = np.mean([C.predict_idea07_priorbridge_multi(src_views, tv, seed=sd) for sd in SEEDS], axis=0)

    # 2. idea-01 FUGW_v2 & idea-02 SR-Match_v2
    per_fg2, l_fg2 = zip(*[_fugw_v2_pair(sv, ys, tv) for sv, ys, _ in src_views])
    per_sr2, l_sr2 = zip(*[_srmatch_v2_pair(sv, ys, tv) for sv, ys, _ in src_views])

    lf = np.asarray(l_fg2, dtype=float)
    wf = np.exp(-(lf - lf.min()) / max(float(lf.std()), 0.1))
    wf /= wf.sum()
    p_fg2 = np.sum(np.vstack(per_fg2) * wf[:, None], axis=0)

    ls = np.asarray(l_sr2, dtype=float)
    k_top = max(2, int(np.ceil(0.60 * len(ls))))
    idx_sr = np.argsort(ls)[:k_top]
    ws = np.exp(-(ls[idx_sr] - ls[idx_sr].min()) / max(float(ls[idx_sr].std()), 0.1))
    ws /= ws.sum()
    p_sr2 = np.sum(np.vstack([per_sr2[i] for i in idx_sr]) * ws[:, None], axis=0)

    # 3. idea-03 SafeGate
    p_sg_fg2, a_fg2 = C.apply_idea03_safegate(list(per_fg2), p_pb, tau0=0.20)
    p_sg_sr2, a_sr2 = C.apply_idea03_safegate(list(per_sr2), p_pb, tau0=0.20)

    pmap = {
        "idea-07_PriorBridge": p_pb,
        "idea-01_FUGW_v2": p_fg2,
        "idea-02_SR-Match_v2": p_sr2,
        "idea-03_SafeGate(FUGW_v2)": p_sg_fg2,
        "idea-03_SafeGate(SR-Match_v2)": p_sg_sr2,
    }
    alphas = {"alpha_fg2": a_fg2, "alpha_sr2": a_sr2}

    if include_v1:
        per_fg1, _ = zip(*[_fugw_v1_pair(sv, ys, tv) for sv, ys, _ in src_views])
        p_sg_fg1, a_fg1 = C.apply_idea03_safegate(list(per_fg1), p_pb, tau0=0.20)
        pmap["idea-03_SafeGate(FUGW_v1)"] = p_sg_fg1
        alphas["alpha_fg1"] = a_fg1

    rows: List[Dict] = []
    ea_rows: List[Dict] = []
    for m_name, pr in pmap.items():
        res = M.evaluate_all(target.y, pr, target.loc, probs=pr)
        rows.append(
            {
                "method": m_name,
                "corpus": target.corpus,
                "unit_id": target.name,
                "n": len(target.y),
                "d": target.X.shape[1],
                "fingerprint": target.fingerprint,
                "coverage": 1.0,
                **res,
            }
        )
        # Pareto-EA overlay (g=0.5 balanced, g=1.0 effort-optimal)
        if m_name in ("idea-07_PriorBridge", "idea-03_SafeGate(FUGW_v2)", "idea-03_SafeGate(SR-Match_v2)", "idea-03_SafeGate(FUGW_v1)"):
            u_dis = 0.0 if "PriorBridge" in m_name else (1.0 - alphas.get("alpha_fg1" if "v1" in m_name else ("alpha_fg2" if "FUGW" in m_name else "alpha_sr2"), 0.5))
            for g in (0.5, 1.0):
                sc_ea = C.apply_idea05_pareto_ea(pr, target.loc, tv.loc_skewness, epistemic_disagreement=u_dis, gamma=g)
                r_ea = M.evaluate_all(target.y, sc_ea, target.loc, probs=None)
                ea_rows.append(
                    {
                        "method": f"ParetoEA(g={g})_{m_name}",
                        "corpus": target.corpus,
                        "unit_id": target.name,
                        "fingerprint": target.fingerprint,
                        **r_ea,
                    }
                )
    return rows, ea_rows, alphas


def _worker_track_a(t_name: str) -> Tuple[str, float, List[Dict], List[Dict], Dict[str, float]]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    pool = DL.load_dev_pool(subset_only=False)
    views = {k: C.build_deconfounded_view(ds.X, ds.loc) for k, ds in pool.items()}
    target = pool[t_name]
    sources = DL.get_cross_corpus_sources(target, pool)
    src_views = [(views[s.name], s.y, s.name) for s in sources]
    rows, ea_rows, alphas = _eval_candidates_for_target(target, views[t_name], src_views, include_v1=True)
    return t_name, time.time() - t0, rows, ea_rows, alphas


def run_track_b_jit(static_pool: Dict[str, DL.ProjectDataset], static_views: Dict[str, C.DeconfoundedView]) -> pd.DataFrame:
    print("\n=== TRACK B: CROSS-GRANULARITY COMMIT-LEVEL JIT DEV STRESS TEST (3 units) ===", flush=True)
    jit_pool = DL.load_track_b_jit_dev()
    # Sources = ALL 31 static Dev projects (strictly disjoint 14-dim process schema!)
    src_views = [(static_views[s.name], s.y, s.name) for s in static_pool.values()]
    src_list = list(static_pool.values())

    rows: List[Dict] = []
    for t_name, target in jit_pool.items():
        t0 = time.time()
        tv = C.build_deconfounded_view(target.X, target.loc)
        # Unsupervised / Generic Controls on JIT churn=la+ld
        s_one = B.predict_one(target.loc)
        s_md = B.predict_manual_down(target.loc)
        s_mu = B.predict_manual_up(target.loc)
        s_zs = B.predict_z_sum(target.X)
        s_rzs = B.predict_resid_z_sum(target.X, target.loc)
        p_clami = np.mean([B.predict_clami(target.X, seed=sd) for sd in SEEDS], axis=0)
        for m_name, sc, pr in [
            ("ONE", s_one, None),
            ("ManualDown", s_md, None),
            ("ManualUp", s_mu, None),
            ("Z-Sum", s_zs, None),
            ("Resid-Z-Sum", s_rzs, None),
            ("CLAMI", p_clami, p_clami),
            ("EA-Z(ManualDown)", B.apply_eaz(s_md, target.loc), None),
            ("EA-Z(Z-Sum)", B.apply_eaz(s_zs, target.loc), None),
            ("EA-Z(CLAMI)", B.apply_eaz(p_clami, target.loc), None),
        ]:
            res = M.evaluate_all(target.y, sc, target.loc, probs=pr)
            rows.append({"method": m_name, "corpus": "JIT", "unit_id": t_name, "coverage": 1.0, **res})

        # Supervised HDP baselines (HDP-KS & CCA+(LOC-align)) on cross-granularity static -> JIT
        ks_ps = []
        for s in src_list:
            p = B.predict_hdp_ks_pair(s.X, s.y, target.X, tau=0.05, seed=0)
            if p is not None:
                ks_ps.append(p)
        if ks_ps:
            pk = np.mean(ks_ps, axis=0)
            rows.append({"method": "HDP-KS", "corpus": "JIT", "unit_id": t_name, "coverage": len(ks_ps) / len(src_list), **M.evaluate_all(target.y, pk, target.loc, probs=pk)})
        else:
            rows.append({"method": "HDP-KS", "corpus": "JIT", "unit_id": t_name, "coverage": 0.0})

        cca_ps = [B.predict_cca_plus_pair(s.X, s.y, target.X, s.loc, target.loc, seed=0) for s in src_list]
        pc = np.mean(cca_ps, axis=0)
        rows.append({"method": "CCA+(LOC-align)", "corpus": "JIT", "unit_id": t_name, "coverage": 1.0, **M.evaluate_all(target.y, pc, target.loc, probs=pc)})

        # Candidates (skip RF v1 on 19k postgres? No, v1 takes only ~2s, include_v1=False for clean v2 focus on JIT)
        c_rows, ea_rows, _ = _eval_candidates_for_target(target, tv, src_views, include_v1=False)
        rows.extend(c_rows)
        rows.extend(ea_rows)
        print(f"  JIT/{t_name:10s} (n={len(target.y):5d}) done in {time.time()-t0:.1f}s", flush=True)

    df_jit = pd.DataFrame(rows)
    df_jit.to_csv(EXP_DIR / "track_b_jit_dev_metrics.csv", index=False)
    return df_jit


def run_promise_multirelease_dev(static_pool: Dict[str, DL.ProjectDataset], static_views: Dict[str, C.DeconfoundedView]) -> pd.DataFrame:
    print("\n=== SECONDARY SENSITIVITY: DEV PROMISE MULTI-RELEASE STABILITY (28 releases / 7 families) ===", flush=True)
    # Cross-corpus sources = all 20 non-PROMISE Dev projects
    non_prom_views = [(static_views[s.name], s.y, s.name) for s in static_pool.values() if s.corpus != "PROMISE"]
    families = ["ant", "camel", "ivy", "jedit", "log4j", "poi", "xalan"]
    main_names = [n for _, n in DL.FULL_DEV_UNITS if any(n.startswith(f + "-") for f in families)]
    extra_names = [n for _, n in DL.DEV_EXTRA_PROMISE_RELEASES]
    all_rel = sorted(main_names + extra_names)

    rows: List[Dict] = []
    for rel in all_rel:
        fam = rel.split("-")[0]
        ds = DL.load_project("PROMISE", rel, allow_heldout_g2=False)
        tv = C.build_deconfounded_view(ds.X, ds.loc)

        # Baselines
        for m_name, sc, pr in [
            ("ManualDown", B.predict_manual_down(ds.loc), None),
            ("ONE", B.predict_one(ds.loc), None),
            ("Z-Sum", B.predict_z_sum(ds.X), None),
            ("CLAMI", B.predict_clami(ds.X, seed=0), None),
        ]:
            res = M.evaluate_all(ds.y, sc, ds.loc, probs=pr)
            rows.append({"family": fam, "release": rel, "method": m_name, **res})

        c_rows, _, _ = _eval_candidates_for_target(ds, tv, non_prom_views, include_v1=False)
        for r in c_rows:
            rows.append({"family": fam, "release": rel, "method": r["method"], **{k: r[k] for k in ("MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier", "SizeCtrl_Coef", "SizeCtrl_Pval")}})

    df_mr = pd.DataFrame(rows)
    df_mr.to_csv(EXP_DIR / "dev_promise_multirelease_metrics.csv", index=False)
    return df_mr


def main() -> None:
    warnings.filterwarnings("ignore")
    t_all = time.time()
    pool = DL.load_dev_pool(subset_only=False)
    ordered = sorted(pool.keys(), key=lambda k: -len(pool[k].y))
    print(f"Launching S3-Full Track A Candidates on {len(ordered)} units (6 workers, 5 seeds)...", flush=True)

    all_rows: List[Dict] = []
    all_ea: List[Dict] = []
    alpha_log: Dict[str, Dict[str, float]] = {}

    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_worker_track_a, name): name for name in ordered}
        done = 0
        for fut in as_completed(futs):
            t_name, dt, rows, ea_rows, alphas = fut.result()
            all_rows.extend(rows)
            all_ea.extend(ea_rows)
            alpha_log[t_name] = alphas
            done += 1
            print(f"  [{done:2d}/{len(ordered)}] {t_name:12s} done in {dt:5.1f}s (alpha_fg2={alphas['alpha_fg2']:.2f})", flush=True)

    df_cand = pd.DataFrame(all_rows)
    df_ea = pd.DataFrame(all_ea)
    df_cand.to_csv(EXP_DIR / "full_dev_candidates_unit_metrics.csv", index=False)
    df_ea.to_csv(EXP_DIR / "full_dev_pareto_ea_metrics.csv", index=False)
    (EXP_DIR / "safegate_alphas_full_dev.json").write_text(json.dumps(alpha_log, indent=2), encoding="utf-8")

    # Build paired ledger against full_dev_baselines_unit_metrics.csv and run audit_pairs.py
    base_csv = EXP_DIR / "full_dev_baselines_unit_metrics.csv"
    audit_json = None
    df_base = None
    if base_csv.exists():
        df_base = pd.read_csv(base_csv)
        paired_rows: List[Dict] = []

        def _add_pair(cid: str, uid: str, fp: str, met: str, dirc: str, bv: float, cv: float) -> None:
            if np.isnan(bv) or np.isnan(cv):
                return
            for role, val in (("baseline", bv), ("candidate", cv)):
                paired_rows.append(
                    {
                        "comparison_id": cid, "split_id": "full_dev_31u_planB", "unit_id": uid,
                        "seed": "mean_5seeds", "role": role, "metric": met, "direction": dirc,
                        "value": round(float(val), 6), "protocol_id": "cross_corpus_0label_v2_planB",
                        "evaluation_fingerprint": fp,
                        "evidence": "03_experiments/s3_full_dev/full_dev_candidates_unit_metrics.csv",
                    }
                )

        # Primary ranking/classification comparisons
        cand_methods = list(df_cand["method"].unique())
        base_anchors = ["ManualDown", "Z-Sum", "CLAMI", "ONE", "HDP-KS", "KSETE", "EMKCA", "CCA+(LOC-align)"]
        for cm in cand_methods:
            sub_c = df_cand[df_cand["method"] == cm].set_index("unit_id")
            for bm in base_anchors:
                sub_b = df_base[df_base["method"] == bm].set_index("unit_id")
                for uid in sub_c.index:
                    if uid not in sub_b.index:
                        continue
                    for met, dirc in (("MCC_SNM", "higher"), ("Caliper_LOC_AUC", "higher"), ("AUC", "higher"), ("MCC_SSC", "higher"), ("Brier", "lower")):
                        _add_pair(f"{cm}_vs_{bm}", uid, str(sub_c.loc[uid, "fingerprint"]), met, dirc, float(sub_b.loc[uid, met]), float(sub_c.loc[uid, met]))
            # Also vs minimalist idea-07_PriorBridge
            if cm != "idea-07_PriorBridge":
                sub_pb = df_cand[df_cand["method"] == "idea-07_PriorBridge"].set_index("unit_id")
                for uid in sub_c.index:
                    for met, dirc in (("MCC_SNM", "higher"), ("Caliper_LOC_AUC", "higher"), ("AUC", "higher"), ("MCC_SSC", "higher"), ("Brier", "lower")):
                        _add_pair(f"{cm}_vs_PriorBridge", uid, str(sub_c.loc[uid, "fingerprint"]), met, dirc, float(sub_pb.loc[uid, met]), float(sub_c.loc[uid, met]))

        # Decoupled Pareto-EA head-to-head comparisons against EA-Z(ManualDown/Z-Sum/CLAMI) & ONE & ManualUp
        for eam in df_ea["method"].unique():
            sub_e = df_ea[df_ea["method"] == eam].set_index("unit_id")
            for bm in ("EA-Z(ManualDown)", "EA-Z(Z-Sum)", "EA-Z(CLAMI)", "ONE", "ManualUp"):
                sub_b = df_base[df_base["method"] == bm].set_index("unit_id")
                for uid in sub_e.index:
                    for met, dirc in (("Popt", "higher"), ("Recall20LOC", "higher"), ("eIFA", "lower"), ("Caliper_LOC_AUC", "higher")):
                        _add_pair(f"{eam}_vs_{bm}", uid, str(sub_e.loc[uid, "fingerprint"]), met, dirc, float(sub_b.loc[uid, met]), float(sub_e.loc[uid, met]))

        df_pair = pd.DataFrame(paired_rows)
        df_pair.to_csv(EXP_DIR / "ledger_full_dev.csv", index=False)

        audit_script = Path(r"e:\Antigravity_Project\PhD_Thesis\.agents\skills\scientisttwo-research-loop\scripts\audit_pairs.py")
        res_proc = subprocess.run(
            [sys.executable, str(audit_script), str(EXP_DIR / "ledger_full_dev.csv"), "--negative-tolerance", "0.02", "--bootstrap", "5000", "--random-seed", "0"],
            capture_output=True, text=True, check=True,
        )
        audit_json = json.loads(res_proc.stdout)
        (EXP_DIR / "audit_pairs_full_dev.json").write_text(res_proc.stdout, encoding="utf-8")

    # Run Track B JIT + Dev Multi-Release PROMISE
    static_views = {k: C.build_deconfounded_view(ds.X, ds.loc) for k, ds in pool.items()}
    df_jit = run_track_b_jit(pool, static_views)
    df_mr = run_promise_multirelease_dev(pool, static_views)

    # Assemble Unified Markdown Summary
    cols_show = ["coverage", "MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier", "ECE"]
    if df_base is not None:
        common = list(df_cand.columns.intersection(df_base.columns))
        df_comb = pd.concat([df_base[common], df_cand[common]], ignore_index=True)
    else:
        df_comb = df_cand

    summ = df_comb.groupby("method", sort=False)[cols_show].mean()
    summ["SplineLRT_SigPos"] = (
        df_comb.assign(sig=(df_comb["SizeCtrl_Coef"] > 0) & (df_comb["SizeCtrl_Pval"] < 0.05))
        .groupby("method", sort=False)["sig"].mean()
    )
    summ["Worst_MCC_SNM"] = df_comb.groupby("method", sort=False)["MCC_SNM"].min()
    summ["Med_ROI_SSC"] = df_comb.groupby("method", sort=False)["ROI_SSC"].median()

    ea_summ = df_ea.groupby("method", sort=False)[["MCC_SNM", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "IFA", "Caliper_LOC_AUC"]].mean()
    jit_summ = df_jit.groupby("method", sort=False)[["coverage", "MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Popt", "Recall20LOC", "eIFA", "Brier"]].mean()

    # Family-aggregated multi-release summary (average within family first -> mean across 7 families!)
    mr_fam = df_mr.groupby(["method", "family"], sort=False)[["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Brier"]].mean().reset_index()
    mr_summ = mr_fam.groupby("method", sort=False)[["MCC_SNM", "Caliper_LOC_AUC", "AUC", "MCC_SSC", "Brier"]].mean()
    mr_std = df_mr.groupby(["method", "family"])["MCC_SNM"].std().groupby("method").mean()
    mr_summ["WithinFam_MCC_Std"] = mr_std

    # Per-corpus breakdown of top methods
    top_m = ["ManualDown", "Z-Sum", "CLAMI", "ONE", "HDP-KS", "KSETE", "EMKCA", "idea-07_PriorBridge", "idea-01_FUGW_v2", "idea-02_SR-Match_v2", "idea-03_SafeGate(FUGW_v2)", "idea-03_SafeGate(SR-Match_v2)", "idea-03_SafeGate(FUGW_v1)"]
    sub_top = df_comb[df_comb["method"].isin(top_m)]
    piv_corp_mcc = sub_top.pivot_table(index="method", columns="corpus", values="MCC_SNM", aggfunc="mean").reindex(top_m).round(4)
    piv_corp_cal = sub_top.pivot_table(index="method", columns="corpus", values="Caliper_LOC_AUC", aggfunc="mean").reindex(top_m).round(4)

    md = [
        "# S3-Full Dev Grid Report (Plan B: 31 Independent Static Units + Track B JIT + Multi-Release Stability)",
        "",
        f"- Total candidate+TrackB+MultiRelease elapsed: `{time.time()-t_all:.1f}s` | Seeds: `{SEEDS}` | Zero target labels.",
        "",
        "## 1. Track A Full Dev Leaderboard (31 Independent Units, 5 Corpora)",
        "",
        summ.round(4).to_markdown(),
        "",
        "## 2. Per-Corpus Breakdown: `MCC@SNM(20%)` (31 Units)",
        "",
        piv_corp_mcc.to_markdown(),
        "",
        "## 3. Per-Corpus Breakdown: `Caliper_LOC_AUC` (31 Units)",
        "",
        piv_corp_cal.to_markdown(),
        "",
        "## 4. Decoupled Effort-Aware Frontier (`Pareto-EA` Overlay on 31 Units)",
        "",
        ea_summ.round(4).to_markdown(),
        "",
        "## 5. Track B Cross-Granularity Stress Test: Static (31 Dev) -> Commit-Level JIT (3 Dev Units: bugzilla, columba, postgres)",
        "",
        jit_summ.round(4).to_markdown(),
        "",
        "## 6. Secondary Sensitivity: PROMISE Dev Multi-Release Stability (28 Releases Aggregated Within 7 Families First)",
        "",
        mr_summ.round(4).to_markdown(),
        "",
    ]
    (EXP_DIR / "s3_full_dev_summary.md").write_text("\n".join(md), encoding="utf-8")

    print(f"\n=== TRACK A LEADERBOARD (31 Units) ===")
    print(summ.round(4).to_string())
    print(f"\n=== TRACK B JIT SUMMARY (3 Units) ===")
    print(jit_summ.round(4).to_string())
    print(f"\n=== MULTI-RELEASE PROMISE STABILITY (7 Families / 28 Releases) ===")
    print(mr_summ.round(4).to_string())


if __name__ == "__main__":
    main()
