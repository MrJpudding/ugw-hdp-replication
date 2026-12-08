"""
S6 Rebuttal Diagnostics (Strictly Dev-Only & Post-Hoc Analysis of Frozen Outputs — ZERO Test Tuning!):
  Q2: Cliff's delta + Holm-Bonferroni adjusted p-values + complete MCC_SSC & Dev FedCPDP-Hash paired audit.
  Q4a: Dev-only ablation of `Pareto-EA(SafeGate-FUGW)` vs standard `EA-Z(SafeGate-FUGW, zeta=0.05)` vs `p_safe / LOC`.
  Q4b: Measured wall-clock runtime (ms/pair for FUGW & seconds/target across baselines on ar1, ant-1.7, PDE, PC5).
  Q4c: Dev-only sensitivity sweep of key FUGW/SafeGate hyperparameters (alpha, eps, rho_kl, tau0).
  Q4d: Dev-only Nystrom vs exact KHeMap fidelity check on CM1/PC3/JDT.
  Q5a: Exact quantile check of Track B Dev JIT `la+ld` vs `np.maximum(loc, 1.0)` clamping behavior!
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import baselines as B
import candidates as C
import data_loader as DL
import metrics as M
import run_s5_refined_audit as S5R

LOOP_DIR = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp")
S3_DIR = LOOP_DIR / "03_experiments" / "s3_full_dev"
S5_DIR = LOOP_DIR / "03_experiments" / "s5_ablation"
G2_DIR = LOOP_DIR / "03_experiments" / "g2_heldout_test"
REV_DIR = LOOP_DIR / "07_review"
REV_DIR.mkdir(parents=True, exist_ok=True)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Non-parametric Cliff's delta in [-1, 1]; positive means x > y."""
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / max(len(x) * len(y), 1))


def exact_sign_flip_p(deltas: np.ndarray, n_mc: int = 10000, seed: int = 0) -> float:
    """Two-sided paired sign-flip p-value (exact when n<=16, MC otherwise), never 0.0000."""
    n = len(deltas)
    obs = abs(float(np.mean(deltas)))
    if n <= 16:
        # Exact enumeration over 2^n sign flips
        signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        means = np.abs((signs @ deltas) / n)
        return float(np.mean(means >= obs - 1e-12))
    rng = np.random.RandomState(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_mc, n))
    means = np.abs((signs @ deltas) / n)
    return float((np.sum(means >= obs - 1e-12) + 1) / (n_mc + 1))


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, pvals[idx] * (m - rank)))
        prev = val
        adj[idx] = val
    return adj


def run_q2_effect_sizes_and_holm() -> str:
    lines = ["## Q2: Standardized Effect Sizes (Cliff's delta), Holm-Bonferroni, MCC_SSC & Dev FedCPDP-Hash", ""]
    df_s3b = pd.read_csv(S3_DIR / "full_dev_baselines_unit_metrics.csv")
    df_s5 = pd.read_csv(S5_DIR / "s5_refined_track_a_metrics.csv")
    df_g2 = pd.read_csv(G2_DIR / "g2_track_a_test_unit_metrics.csv")

    baselines_all = ["ManualDown", "Z-Sum", "CLAMI", "ONE", "HDP-KS", "KSETE", "EMKCA", "CCA+(LOC-align)", "FedCPDP-Hash"]
    for label, cand_df, base_df in [
        ("DEV-31", df_s5[df_s5["method"] == "S5_Refined_SafeGate-FUGW"], df_s3b),
        ("G2-ALL16", df_g2[df_g2["method"] == "SafeGate-FUGW(Frozen)"], df_g2),
        ("G2-JIRA7", df_g2[(df_g2["method"] == "SafeGate-FUGW(Frozen)") & (df_g2["corpus"] == "JIRA")], df_g2[df_g2["corpus"] == "JIRA"]),
    ]:
        lines.append(f"### {label} (m=9 external baselines per metric family)")
        cdf = cand_df.set_index("unit_id")
        rows = []
        for met, higher in [("AUC", True), ("Caliper_LOC_AUC", True), ("MCC_SNM", True), ("MCC_SSC", True), ("Brier", False)]:
            raw_ps = []
            tmp = []
            for bm in baselines_all:
                bdf = base_df[base_df["method"] == bm].set_index("unit_id")
                common = [u for u in cdf.index if u in bdf.index and pd.notna(cdf.loc[u, met]) and pd.notna(bdf.loc[u, met])]
                if not common:
                    continue
                cv = cdf.loc[common, met].values.astype(float)
                bv = bdf.loc[common, met].values.astype(float)
                deltas = (cv - bv) if higher else (bv - cv)
                cd = cliffs_delta(cv, bv) if higher else cliffs_delta(bv, cv)
                p = exact_sign_flip_p(deltas)
                raw_ps.append(p)
                tmp.append((bm, len(common), float(np.mean(deltas)), cd, p))
            adj_ps = holm_adjust(raw_ps)
            for (bm, n_u, d_m, cd, p), ph in zip(tmp, adj_ps):
                rows.append({"metric": met, "baseline": bm, "n": n_u, "delta": round(d_m, 4), "cliffs_d": round(cd, 3), "p_raw": round(p, 4), "p_holm": round(ph, 4)})
        lines.append(pd.DataFrame(rows).to_markdown(index=False))
        lines.append("")
    return "\n".join(lines)


def run_q4a_pareto_ea_dev_ablation(dev_pool, dev_views) -> str:
    lines = ["## Q4a: Dev-Only Ablation of Pareto-EA vs Standard EA-Z(SafeGate-FUGW) vs p/LOC (31 Units)", ""]
    recs = []
    for t_name, target in dev_pool.items():
        srcs = [(dev_views[s.name], s.y, s.name) for s in dev_pool.values() if s.corpus != target.corpus]
        tv = dev_views[t_name]
        p_full, alpha, _ = S5R.predict_s5_refined(srcs, tv)
        sc_pareto = C.apply_idea05_pareto_ea(p_full, target.loc, tv.loc_skewness, epistemic_disagreement=1.0 - alpha, gamma=1.0)
        sc_eaz05 = B.apply_eaz(p_full, target.loc, zeta=0.05)
        sc_ratio = p_full / np.maximum(target.loc, 1.0)
        for mn, sc in [
            ("ParetoEA(g=1.0,adaptive_zeta)", sc_pareto),
            ("EA-Z(SafeGate-FUGW,zeta=0.05)", sc_eaz05),
            ("RawRatio(p_safe/LOC)", sc_ratio),
        ]:
            r = M.evaluate_all(target.y, sc, target.loc, probs=None)
            recs.append({"method": mn, "unit_id": t_name, **r})
    df = pd.DataFrame(recs)
    summ = df.groupby("method", sort=False)[["Popt", "Recall20LOC", "eIFA", "IFA", "Caliper_LOC_AUC", "MCC_SNM"]].mean()
    lines.append(summ.round(4).to_markdown())
    # Paired p-values ParetoEA vs EA-Z(SafeGate-FUGW) & RawRatio
    p0 = df[df["method"] == "ParetoEA(g=1.0,adaptive_zeta)"].set_index("unit_id")
    for other in ("EA-Z(SafeGate-FUGW,zeta=0.05)", "RawRatio(p_safe/LOC)"):
        po = df[df["method"] == other].set_index("unit_id")
        for met, hi in [("Popt", True), ("Recall20LOC", True), ("eIFA", False), ("Caliper_LOC_AUC", True)]:
            d = (p0[met].values - po[met].values) if hi else (po[met].values - p0[met].values)
            lines.append(f"- `ParetoEA` vs `{other}` | `{met}`: delta={np.mean(d):+.4f}, p={exact_sign_flip_p(d):.4f}")
    lines.append("")
    return "\n".join(lines)


def run_q4b_runtime(dev_pool, dev_views) -> str:
    lines = ["## Q4b: Measured Wall-Clock Runtime Benchmark (Dev Targets: ar1, ant-1.7, PDE, PC5)", ""]
    # Direct FUGW OT timing per pair
    t_ot = []
    sample_t = dev_views["PDE"]
    for s_name, sv in list(dev_views.items())[:15]:
        if dev_pool[s_name].corpus == "AEEEM":
            continue
        t0 = time.perf_counter()
        w = np.array([3.0, 1.0, 0.5, 0.5])
        M_c = np.sum(((sv.node_desc[:, None, :] - sample_t.node_desc[None, :, :]) ** 2) * w[None, None, :], axis=2)
        M_c = M_c + ((sv.rho_loc[:, None] * sample_t.rho_loc[None, :]) < -0.02).astype(float) * 4.0
        C._solve_fugw(sv.corr_graph, sample_t.corr_graph, M_c, alpha=0.45, eps=0.06, rho_kl=0.5)
        t_ot.append((time.perf_counter() - t0) * 1000.0)
    lines.append(f"- Measured `_solve_fugw` OT solve time per cross-schema pair (d_s in 20..38, d_t=61): mean=`{np.mean(t_ot):.2f} ms`, median=`{np.median(t_ot):.2f} ms`, max=`{np.max(t_ot):.2f} ms`.")

    rows = []
    for tn in ("ar1", "ant-1.7", "PDE", "PC5"):
        target = dev_pool[tn]
        srcs = [s for s in dev_pool.values() if s.corpus != target.corpus]
        src_views = [(dev_views[s.name], s.y, s.name) for s in srcs]
        tv = dev_views[tn]

        t0 = time.perf_counter()
        S5R.predict_s5_refined(src_views, tv)
        dt_fg = time.perf_counter() - t0

        t0 = time.perf_counter()
        B.predict_clami(target.X, seed=0)
        dt_cl = time.perf_counter() - t0

        t0 = time.perf_counter()
        for s in srcs:
            B.predict_hdp_ks_pair(s.X, s.y, target.X, tau=0.05, seed=0)
        dt_ks = time.perf_counter() - t0

        t0 = time.perf_counter()
        for s in srcs:
            B.predict_ksete_pair(s.X, s.y, target.X, K=5, seed=0)
        dt_ksete = time.perf_counter() - t0

        t0 = time.perf_counter()
        for s in srcs:
            B.predict_emkca_pair(s.X, s.y, target.X, seed=0)
        dt_em = time.perf_counter() - t0

        rows.append({
            "target": tn, "n": len(target.y), "d": target.X.shape[1], "n_sources": len(srcs),
            "SafeGate-FUGW_s": round(dt_fg, 2), "CLAMI_1seed_s": round(dt_cl, 3),
            "HDP-KS_1seed_s": round(dt_ks, 2), "KSETE_1seed_s": round(dt_ksete, 2), "EMKCA_1seed_s": round(dt_em, 2),
        })
    lines.append(pd.DataFrame(rows).to_markdown(index=False))
    lines.append("")
    return "\n".join(lines)


def _eval_one_sens_config(args):
    warnings.filterwarnings("ignore")
    cname, al, ep, rk, t0_g = args
    dev_pool = DL.load_dev_pool(subset_only=False)
    dev_views = {k: S5R.RankGaussView(ds.X, ds.loc) for k, ds in dev_pool.items()}
    aucs, cals, mccs, briers = [], [], [], []
    for tn, target in dev_pool.items():
        tv = dev_views[tn]
        srcs = [(dev_views[s.name], s.y, s.name) for s in dev_pool.values() if s.corpus != target.corpus]
        p_loc = S5R._cal_loc_lr(srcs, tv)
        per = []
        for sv, ys, _ in srcs:
            w = np.array([3.0, 1.0, 0.5, 0.5])
            M_c = np.sum(((sv.node_desc[:, None, :] - tv.node_desc[None, :, :]) ** 2) * w[None, None, :], axis=2)
            M_c = M_c + ((sv.rho_loc[:, None] * tv.rho_loc[None, :]) < -0.02).astype(float) * 4.0
            Pi, _ = C._solve_fugw(sv.corr_graph, tv.corr_graph, M_c, alpha=al, eps=ep, rho_kl=rk)
            rm = Pi.sum(axis=1)
            imp = C._residual_feature_importance(sv.X_rg, ys)
            k = max(4, min(10, int(round(0.35 * len(imp))), len(imp)))
            top_s = np.argsort(-imp)[:k]
            conf = np.clip(rm[top_s] / max(float(np.max(rm)), 1e-12), 0.0, 1.0)
            keep = conf >= 0.15
            if np.sum(keep) < 2:
                keep = np.ones(len(top_s), dtype=bool)
            sel_s, sel_c = top_s[keep], conf[keep]
            Pi_k = Pi[sel_s]
            Xt_p = np.clip(C._safe_z((tv.X_rg @ Pi_k.T) / np.maximum(Pi_k.sum(axis=1, keepdims=True), 1e-12).T), -4.0, 4.0) * sel_c[None, :]
            Xs_k = sv.X_rg[:, sel_s] * sel_c[None, :]
            per.append(S5R.S4._l2_lr(np.column_stack([Xs_k, sv.lloc_rg]), ys, np.column_stack([Xt_p, tv.lloc_rg]), C_reg=0.20))
        p_f, _ = C.apply_idea03_safegate(per, p_loc, tau0=t0_g)
        r = M.evaluate_all(target.y, p_f, target.loc, probs=p_f)
        aucs.append(r["AUC"]); cals.append(r["Caliper_LOC_AUC"]); mccs.append(r["MCC_SNM"]); briers.append(r["Brier"])
    return {"config": cname, "MCC_SNM": round(float(np.mean(mccs)), 4), "Caliper": round(float(np.mean(cals)), 4), "AUC": round(float(np.mean(aucs)), 4), "Brier": round(float(np.mean(briers)), 4)}


def run_q4c_sensitivity(dev_pool, dev_views) -> str:
    from concurrent.futures import ProcessPoolExecutor
    lines = ["## Q4c: Dev-Only Hyperparameter Sensitivity Sweep (31 Units, 1-Factor-at-a-Time)", ""]
    configs = [
        ("Default(a=0.45,e=0.06,r=0.5,t0=0.20)", 0.45, 0.06, 0.5, 0.20),
        ("alpha=0.25", 0.25, 0.06, 0.5, 0.20),
        ("alpha=0.70", 0.70, 0.06, 0.5, 0.20),
        ("eps=0.03", 0.45, 0.03, 0.5, 0.20),
        ("eps=0.12", 0.45, 0.12, 0.5, 0.20),
        ("rho_kl=0.2", 0.45, 0.06, 0.2, 0.20),
        ("rho_kl=1.0", 0.45, 0.06, 1.0, 0.20),
        ("tau0=0.00", 0.45, 0.06, 0.5, 0.00),
        ("tau0=0.40", 0.45, 0.06, 0.5, 0.40),
    ]
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(_eval_one_sens_config, configs))
    lines.append(pd.DataFrame(rows).to_markdown(index=False))
    lines.append("")
    return "\n".join(lines)


def run_q4d_ksete_nystrom_fidelity(dev_pool) -> str:
    lines = ["## Q4d: Dev-Only Nystrom (max_n=800) vs Exact KHeMap Fidelity Check", ""]
    rows = []
    for tn, sn in [("JDT", "PC3"), ("PC3", "JDT"), ("KC1", "ant-1.7")]:
        t_ds, s_ds = dev_pool[tn], dev_pool[sn]
        Xs_z, Xt_z = B._zscore(s_ds.X), B._zscore(t_ds.X)
        rng1 = np.random.RandomState(0)
        rng2 = np.random.RandomState(0)
        Bs_ex, Bt_ex = B._khemap_linear_multikernel(Xs_z, Xt_z, rng1, max_n=2500)
        Bs_ny, Bt_ny = B._khemap_linear_multikernel(Xs_z, Xt_z, rng2, max_n=800)
        p_ex = B._fit_lr_predict_proba(Bs_ex, s_ds.y, Bt_ex, seed=0)
        p_ny = B._fit_lr_predict_proba(Bs_ny, s_ds.y, Bt_ny, seed=0)
        rho = abs(float(spearmanr(Bt_ex.ravel(), Bt_ny.ravel()).statistic))
        auc_ex = M.roc_auc_score(t_ds.y, p_ex)
        auc_ny = M.roc_auc_score(t_ds.y, p_ny)
        rows.append({"pair": f"{sn}->{tn}", "n_t": len(t_ds.y), "abs_spearman_Bt": round(rho, 4), "AUC_exact": round(auc_ex, 4), "AUC_nystrom800": round(auc_ny, 4), "diff": round(auc_ny - auc_ex, 4)})
    lines.append(pd.DataFrame(rows).to_markdown(index=False))
    lines.append("")
    return "\n".join(lines)


def run_q5a_jit_loc_audit() -> str:
    lines = ["## Q5a: Track B Dev JIT Effort Vector (`la+ld`) Distribution & Clamping Audit", ""]
    rows = []
    for jn, jds in DL.load_track_b_jit_dev().items():
        loc = jds.loc
        rows.append({
            "project": jn, "n": len(loc), "min": round(float(np.min(loc)), 4),
            "q25": round(float(np.quantile(loc, 0.25)), 4), "median": round(float(np.median(loc)), 4),
            "q75": round(float(np.quantile(loc, 0.75)), 4), "max": round(float(np.max(loc)), 2),
            "frac_lt_1": round(float(np.mean(loc < 1.0)), 4),
        })
    lines.append(pd.DataFrame(rows).to_markdown(index=False))
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    dev_pool = DL.load_dev_pool(subset_only=False)
    dev_views = {k: S5R.RankGaussView(ds.X, ds.loc) for k, ds in dev_pool.items()}

    print("Running Q2...", flush=True); p_q2 = run_q2_effect_sizes_and_holm()
    print("Running Q4a...", flush=True); p_q4a = run_q4a_pareto_ea_dev_ablation(dev_pool, dev_views)
    print("Running Q4b...", flush=True); p_q4b = run_q4b_runtime(dev_pool, dev_views)
    print("Running Q4c (6-core)...", flush=True); p_q4c = run_q4c_sensitivity(dev_pool, dev_views)
    print("Running Q4d...", flush=True); p_q4d = run_q4d_ksete_nystrom_fidelity(dev_pool)
    print("Running Q5a...", flush=True); p_q5a = run_q5a_jit_loc_audit()

    parts = [
        "# S6 Rebuttal Supplementary Diagnostics (Dev-Only & Frozen Output Re-Analysis)",
        "", p_q2, p_q4a, p_q4b, p_q4c, p_q4d, p_q5a,
    ]
    out_md = "\n".join(parts)
    (REV_DIR / "s6_rebuttal_diagnostics.md").write_text(out_md, encoding="utf-8")
    print(f"Done in {time.time()-t0:.1f}s -> saved s6_rebuttal_diagnostics.md", flush=True)


if __name__ == "__main__":
    main()
