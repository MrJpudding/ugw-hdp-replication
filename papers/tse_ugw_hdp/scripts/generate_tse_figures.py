"""
Generate all 6 publication-quality vector PDF figures (+ 300-DPI PNG previews)
for the unified IEEE TSE flagship manuscript (`papers/tse_ugw_hdp/`).

STRICT INTEGRITY RULE:
  100% of data plotted in Figures 2-6 is loaded directly from verified raw CSVs
  under `research/loops/loop-01-deconfounded-ea-hdp/` and
  `research/loops/loop-02-adaptive-gw-hybrid-hdp/`. Zero hand-typed result arrays!
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[3]
L1_EXP = ROOT / "research" / "loops" / "loop-01-deconfounded-ea-hdp" / "03_experiments"
L2_EXP = ROOT / "research" / "loops" / "loop-02-adaptive-gw-hybrid-hdp" / "03_experiments"
PAPER_DIR = ROOT / "papers" / "tse_ugw_hdp"
FIG_DIR = PAPER_DIR / "figures"
PREV_DIR = PAPER_DIR / "figures_preview"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)

# IEEE TSE publication typography & Okabe-Ito colorblind-safe palette
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_PURP = "#CC79A7"
C_SKY = "#56B4E9"
C_DARK = "#2B2B2B"
C_GRAY = "#7F7F7F"
C_LIGHT = "#ECEFF4"


def save_both(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = PREV_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=240)
    plt.close(fig)
    print(f"Saved {pdf_path.name} ({pdf_path.stat().st_size // 1024} KB)")


# ---------------------------------------------------------------------------
# Figure 1: Deterministic Vector Architecture & Two-Study Confirmatory Protocol
# ---------------------------------------------------------------------------
def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.45))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F7F9FC", ec=C_BLUE, lw=1.1, title_color=C_DARK, body_fs=6.1):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.1",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top",
                fontsize=7.3, fontweight="bold", color=title_color, zorder=3)
        if body:
            ax.text(x + w / 2, y + (h - 3.9) / 2 + 0.2, body, ha="center", va="center",
                    fontsize=body_fs, color="#2D2D2D", linespacing=1.24, zorder=3)

    def arrow(x1, y1, x2, y2, color=C_DARK, style="-|>", rad=0.0, ls="-"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=style, mutation_scale=9.0,
            color=color, linewidth=1.0, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}", zorder=4
        )
        ax.add_patch(arr)

    ax.text(0.8, 49.0, "(a) Zero-Target-Label Feature-Graph Optimal Transport & Decoupled Effort-Aware Pipeline",
            fontsize=8.0, fontweight="bold", color=C_DARK, ha="left", va="top")

    # Stage 1: Inputs
    box(0.8, 32.5, 17.6, 13.0, "Source Pool $\\mathcal{S}$",
        "47 Java/C++ families\n6 disjoint schemas\nScaled-logit $X_s^{\\mathrm{rg}}$\nSpearman graph $C_s$",
        fc="#EEF4FA", ec=C_BLUE)
    box(0.8, 17.5, 17.6, 12.6, "Unlabeled Target $T$",
        "Zero target labels\nScaled-logit $X_T^{\\mathrm{rg}}$\nSpearman graph $C_T$\nUnlabeled $c_T, \\tilde{\\ell}_T$",
        fc="#FFF5EE", ec=C_VERM)

    # Stage 2: Exact UGW
    box(21.8, 20.5, 25.4, 22.0, "Exact Quadratic-KL FUGW",
        "Symmetric biconvex BCD solver\n($\\varepsilon=0.12,\\;\\rho_{\\mathrm{KL}}=0.50$)\nPure-GW ($\\alpha=1, M=0$)\nor Adaptive $\\alpha(c_T)$ + 4D $M$\nStrict monotone descent\n$O(d^3)$ feature-graph space",
        fc="#F2FBF7", ec=C_GREEN, lw=1.25, title_color="#006B4E")

    # Stage 3: Projection + Calibrated L2-LR
    box(50.6, 21.5, 21.8, 20.0, "Barycentric Alignment",
        "Top-$k$ source features\nConf-filtered $\\Pi_k$ ($\\geq 0.15$)\nTarget proj. $X_{T,\\mathrm{proj}}$\nCalibrated L2-LR ($C=0.20$)\nPer-source probs $p_s(T)$",
        fc="#F7F9FC", ec=C_BLUE)

    # Stage 4: Pooling + Decoupled Heads
    box(75.8, 32.5, 23.4, 13.0, "Risk Head (MCC@SNM)",
        "Uniform Linear (parsimonious)\nor MPoE Newton Intercept\nCalibrated risk $\\hat{p}(x)$",
        fc="#EEF4FA", ec=C_BLUE, lw=1.2)
    box(75.8, 17.5, 23.4, 12.6, "Decoupled EA Head (eIFA)",
        "EB-Density: $\\hat{p}/(\\tilde{\\ell}+Q_{0.05})$\nZero-label stub shrinkage\nLow-eIFA inspection rank",
        fc="#FDF3F8", ec=C_PURP, lw=1.2, title_color="#8B2E62")

    arrow(18.4, 39.0, 21.8, 35.5, C_BLUE)
    arrow(18.4, 23.8, 21.8, 27.5, C_VERM)
    arrow(47.2, 31.5, 50.6, 31.5, C_GREEN)
    arrow(72.4, 35.5, 75.8, 38.2, C_BLUE)
    arrow(87.5, 32.5, 87.5, 30.1, C_PURP)

    # Bottom section: Two-Study Cryptographic Confirmatory Protocol
    ax.plot([0.8, 99.2], [15.4, 15.4], color="#CCCCCC", lw=0.8, ls="--")
    ax.text(0.8, 14.4, "(b) Two-Study Cryptographically Sealed Confirmatory Protocol (9 Metric Schemas, 104 Units / 99 Unique Families)",
            fontsize=8.0, fontweight="bold", color=C_DARK, ha="left", va="top")

    box(0.8, 0.8, 30.8, 11.2, "Study I: Classical Java/C++ & JIT",
        "Dev-31 + Locked All-16 (7 unseen JIRA)\nprop-1..6 (69k) + 41 PROMISE + 145k JIT\nDiagnoses FWL trap & wrapper overfitting",
        fc="#F8F9FA", ec=C_GRAY, body_fs=5.9)
    box(34.6, 0.8, 30.8, 11.2, "Cryptographic Pre-Unlock Lock",
        "sha256 row shuffle (ManualDown LRT=0)\n8/8 frozen code & 28/28 CSV SHA-256\nZero label inspection prior to G2 unlock",
        fc="#FFF9EB", ec=C_AMBER, title_color="#8A5A00", body_fs=5.9)
    box(68.4, 0.8, 30.8, 11.2, "Study II: Brand-New Cross-Language",
        "12 Python DefectorsPy + 9 GitHub-15\n+ 6 ApacheJIT (hadoop n_pos=0 disclosed)\nSingle-shot test + 8 pre-registered ablations",
        fc="#F2FBF7", ec=C_GREEN, title_color="#006B4E", body_fs=5.9)

    arrow(31.6, 6.4, 34.6, 6.4, C_GRAY)
    arrow(65.4, 6.4, 68.4, 6.4, C_AMBER)

    save_both(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Study I Classical Java/C++ Diagnostics (Dev-31 Scatter + JIRA-7)
# ---------------------------------------------------------------------------
def make_fig2_study1_diagnostics() -> None:
    df_dev_b = pd.read_csv(L1_EXP / "s3_full_dev" / "full_dev_baselines_unit_metrics.csv")
    df_dev_s5 = pd.read_csv(L1_EXP / "s5_ablation" / "s5_refined_track_a_metrics.csv")
    df_g2 = pd.read_csv(L1_EXP / "g2_heldout_test" / "g2_track_a_test_unit_metrics.csv")

    # Aggregate Dev-31 means
    b_keep = ["ONE", "ManualDown", "Z-Sum", "CLAMI", "HDP-KS", "CCA+(LOC-align)", "KSETE", "EMKCA", "FedCPDP-Hash"]
    dev_b = df_dev_b[df_dev_b["method"].isin(b_keep)].groupby("method")[["AUC", "Caliper_LOC_AUC", "MCC_SNM"]].mean()
    s5_fg = df_dev_s5[df_dev_s5["method"] == "S5_Refined_SafeGate-FUGW"][["AUC", "Caliper_LOC_AUC", "MCC_SNM"]].mean()
    dev_b.loc["SafeGate-FUGW"] = s5_fg

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.85), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Dev-31 AUC vs Caliper_LOC_AUC scatter
    ax1.axhline(0.50, color="#BBBBBB", ls=":", lw=0.9, zorder=1)
    ax1.axvline(0.50, color="#BBBBBB", ls=":", lw=0.9, zorder=1)
    ax1.axhline(dev_b.loc["ManualDown", "Caliper_LOC_AUC"], color=C_GRAY, ls="--", lw=0.85, alpha=0.8, zorder=1)

    style_map = {
        "SafeGate-FUGW": (C_GREEN, "*", 135, (6, -3)),
        "Z-Sum": (C_SKY, "s", 48, (-36, 4)),
        "HDP-KS": (C_BLUE, "^", 52, (-44, -10)),
        "CLAMI": (C_AMBER, "D", 44, (5, -8)),
        "ManualDown": (C_DARK, "o", 48, (5, 3)),
        "ONE": (C_GRAY, "o", 42, (5, -2)),
        "CCA+(LOC-align)": (C_VERM, "v", 46, (5, -7)),
        "KSETE": (C_VERM, "X", 55, (5, -8)),
        "EMKCA": (C_PURP, "P", 52, (-38, 4)),
        "FedCPDP-Hash": ("#999999", "d", 46, (5, 3)),
    }
    short_lbl = {
        "CCA+(LOC-align)": "CCA+",
        "FedCPDP-Hash": "FedCPDP-Hash",
        "SafeGate-FUGW": "SafeGate-FUGW\n(Ours)",
    }
    for m, (col, mk, sz, offs) in style_map.items():
        x = dev_b.loc[m, "AUC"]
        y = dev_b.loc[m, "Caliper_LOC_AUC"]
        ax1.scatter(x, y, c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.5, zorder=4)
        ax1.annotate(
            short_lbl.get(m, m), (x, y), xytext=offs, textcoords="offset points",
            fontsize=6.8, fontweight=("bold" if m == "SafeGate-FUGW" else "normal"),
            color=(C_GREEN if m == "SafeGate-FUGW" else "#222222"), zorder=5
        )
    ax1.set_xlim(0.47, 0.785)
    ax1.set_ylim(0.488, 0.606)
    ax1.set_xlabel("ROC-AUC (Dev-31 Mean)")
    ax1.set_ylabel("Zero-Leak Caliper_LOC_AUC")
    ax1.set_title("(a) Study I Dev-31: Size-Controlled vs. Global Discrimination")
    ax1.text(0.476, 0.5255, "ManualDown Caliper floor (0.5234)", fontsize=6.4, color=C_GRAY)

    # Panel B: Unseen 65-feature JIRA-7 Held-Out grouped bars
    df_j7 = df_g2[df_g2["corpus"] == "JIRA"]
    j_methods = [
        ("SafeGate-FUGW(Frozen)", "SafeGate-FUGW"),
        ("Ab2_PureGW", "PureGW"),
        ("ManualDown", "ManualDown"),
        ("CLAMI", "CLAMI"),
        ("HDP-KS", "HDP-KS"),
        ("CCA+(LOC-align)", "CCA+"),
        ("KSETE", "KSETE"),
        ("EMKCA", "EMKCA"),
    ]
    j_means = df_j7.groupby("method")[["MCC_SNM", "Caliper_LOC_AUC", "AUC"]].mean()
    x_pos = np.arange(len(j_methods))
    w = 0.26
    vals_mcc = [j_means.loc[k, "MCC_SNM"] for k, _ in j_methods]
    vals_cal = [j_means.loc[k, "Caliper_LOC_AUC"] for k, _ in j_methods]
    vals_auc = [j_means.loc[k, "AUC"] for k, _ in j_methods]

    ax2.bar(x_pos - w, vals_mcc, width=w, color=C_BLUE, label="MCC@SNM")
    ax2.bar(x_pos, vals_cal, width=w, color=C_GREEN, label="Caliper_LOC_AUC")
    ax2.bar(x_pos + w, vals_auc, width=w, color=C_AMBER, label="ROC-AUC")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl for _, lbl in j_methods], rotation=28, ha="right", fontsize=7.0)
    ax2.set_ylim(0.20, 0.88)
    ax2.set_ylabel("Mean Score (Unseen JIRA-7)")
    ax2.set_title("(b) Study I Held-Out: Unseen 65-Feature JIRA (N=7)")
    ax2.legend(frameon=False, ncol=3, loc="upper right", fontsize=6.9, columnspacing=0.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout(w_pad=1.6)
    save_both(fig, "fig2_study1_diagnostics")


# ---------------------------------------------------------------------------
# Figure 3: Study II Held-Out-27 Forest Plot (95% CIs) + Per-Suite MCC_SNM
# ---------------------------------------------------------------------------
def make_fig3_study2_forest_suites() -> None:
    aud27 = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_audit_full_vs_ext11_27.csv")
    aud21 = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_audit_static21_unified_m11.csv")
    df_raw = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_heldout_28_all.csv")
    df_meta = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_heldout_28_meta.csv")
    degen = set(df_meta[df_meta["n_pos"] == 0]["unit_id"])
    df27 = df_raw[~df_raw["unit_id"].isin(degen)].copy()

    # Build forest-plot rows: 7 fast external (N=27) + 2 heavy kernel (Static-21 unified m=11)
    rows = []
    fast_ext = ["ManualDown", "CLAMI", "HDP-KS", "CCA+(LOC-align)", "Z-Sum", "ONE", "Resid-Z-Sum"]
    for b in fast_ext:
        for met in ("MCC_SNM", "Caliper_LOC_AUC"):
            r = aud27[(aud27["baseline"] == b) & (aud27["metric"] == met)].iloc[0]
            rows.append({
                "label": "CCA+" if b == "CCA+(LOC-align)" else b,
                "metric": met, "gain": r["gain_mean"], "lo": r["ci95_lo"], "hi": r["ci95_hi"], "p_holm": r["p_holm"]
            })
    for b in ("KSETE", "EMKCA"):
        for met in ("MCC_SNM", "Caliper_LOC_AUC"):
            r = aud21[(aud21["baseline"] == b) & (aud21["metric"] == met)].iloc[0]
            rows.append({
                "label": f"{b} (S21)",
                "metric": met, "gain": r["gain_mean"], "lo": r["ci95_lo"], "hi": r["ci95_hi"], "p_holm": r["p_holm"]
            })
    df_f = pd.DataFrame(rows)
    order = ["ManualDown", "CLAMI", "HDP-KS", "CCA+", "Z-Sum", "ONE", "Resid-Z-Sum", "KSETE (S21)", "EMKCA (S21)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.35), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Forest plot
    y_base = np.arange(len(order))[::-1]
    ax1.axvline(0.0, color=C_DARK, lw=0.9, ls="--", zorder=1)
    for idx, lbl in enumerate(order):
        yb = y_base[idx]
        for met, dy, col, mk in [
            ("MCC_SNM", 0.16, C_BLUE, "o"),
            ("Caliper_LOC_AUC", -0.16, C_GREEN, "s"),
        ]:
            r = df_f[(df_f["label"] == lbl) & (df_f["metric"] == met)].iloc[0]
            ax1.errorbar(
                r["gain"], yb + dy,
                xerr=[[r["gain"] - r["lo"]], [r["hi"] - r["gain"]]],
                fmt=mk, color=col, ecolor=col, elinewidth=1.15, capsize=2.3, markersize=4.3,
                label=(("MCC@SNM Gain" if met == "MCC_SNM" else "Caliper_LOC_AUC Gain") if idx == 0 else None),
                zorder=4
            )
            sig = "**" if r["p_holm"] < 0.01 else ("*" if r["p_holm"] < 0.05 else "")
            if sig:
                ax1.text(r["hi"] + 0.004, yb + dy, sig, va="center", ha="left",
                         fontsize=7.2, fontweight="bold", color=col)

    ax1.axhline(1.5, color="#CCCCCC", lw=0.8, ls=":")
    ax1.set_yticks(y_base)
    ax1.set_yticklabels(order, fontsize=7.5)
    ax1.set_xlim(-0.01, 0.228)
    ax1.set_ylim(-0.6, 8.75)
    ax1.set_xlabel("Paired Gain of CA-UGW-MPoE(Full) with 95% CI")
    ax1.set_title("(a) Study II Paired Gains vs. All External Baselines")
    ax1.legend(frameon=False, loc="upper right", fontsize=6.8)
    ax1.text(0.165, 5.45, "N=27\n(m=11 Holm)", fontsize=6.4, color=C_GRAY, ha="left")
    ax1.text(0.168, 0.45, "Static-21\n(m=11 Holm)", fontsize=6.4, color=C_GRAY, ha="left")
    ax1.text(0.165, 3.85, "* $p_H < 0.05$\n** $p_H < 0.01$", fontsize=6.4, color=C_GRAY, ha="left")

    # Panel B: Per-suite MCC_SNM across DefectorsPy (12), GitHub-15 (9), ApacheJIT (6)
    suites = [("defectors_py", "DefectorsPy\nPython (N=12)"), ("github15", "GitHub-15\nJava (N=9)"), ("apachejit", "ApacheJIT\nChurn (N=6)")]
    m_list = [
        ("Ab1_PureGW-Exact(a=1.0)", "PureGW-Exact", C_GREEN),
        ("CA-UGW-MPoE(Full)", "CA-UGW-MPoE", C_BLUE),
        ("CLAMI", "CLAMI", C_AMBER),
        ("HDP-KS", "HDP-KS", C_PURP),
        ("ManualDown", "ManualDown", C_GRAY),
    ]
    xs = np.arange(len(suites))
    w = 0.155
    for mi, (mkey, mlbl, col) in enumerate(m_list):
        vals = [df27[(df27["suite"] == sk) & (df27["method"] == mkey)]["MCC_SNM"].mean() for sk, _ in suites]
        ax2.bar(xs + (mi - 2.0) * w, vals, width=w, color=col, label=mlbl, edgecolor="white", linewidth=0.35)

    ax2.set_xticks(xs)
    ax2.set_xticklabels([sl for _, sl in suites], fontsize=7.5)
    ax2.set_ylim(0.0, 0.43)
    ax2.set_ylabel("Mean MCC@SNM")
    ax2.set_title("(b) Cross-Suite Replication on Locked Held-Out-27")
    ax2.legend(frameon=False, loc="upper left", fontsize=6.7, ncol=2, columnspacing=0.7)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout(w_pad=1.4)
    save_both(fig, "fig3_study2_forest_suites")


# ---------------------------------------------------------------------------
# Figure 4: Matched 1-Core Runtime (Log-Scale) + HDP-KS Mechanistic Paradox
# ---------------------------------------------------------------------------
def make_fig4_runtime_and_hdpks() -> None:
    df_rt = pd.read_csv(L2_EXP / "s6_dev_diagnostics" / "dev24_matched_runtime_1core.csv")
    df_hk = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_hdpks_recall20_diagnostic.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.75), gridspec_kw={"width_ratios": [1.1, 1.05]})

    # Panel A: Matched 1-core log-scale runtime
    cats = ["CA-UGW\nPre-Cached", "CA-UGW\nCold-Start", "EMKCA\n1-Seed", "EMKCA\n5-Seed", "KSETE\n1-Seed", "KSETE\n5-Seed"]
    cols_rt = ["ca_ugw_precached_s", "ca_ugw_cold_start_s", "emkca_1seed_s", "emkca_5seed_s", "ksete_1seed_s", "ksete_5seed_s"]
    r_core = df_rt[df_rt["target"] == "DefectorsPy/core"].iloc[0]
    r_neo = df_rt[df_rt["target"] == "GitHub15/neo4j"].iloc[0]
    v_core = [r_core[c] for c in cols_rt]
    v_neo = [r_neo[c] for c in cols_rt]

    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w / 2, v_core, width=w, color=C_BLUE, label="DefectorsPy/core (n=5,100)")
    b2 = ax1.bar(x + w / 2, v_neo, width=w, color=C_VERM, label="GitHub15/neo4j (n=6,705)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.2, 1400)
    for bar in list(b1) + list(b2):
        val = bar.get_height()
        txt = f"{val:.2f}s" if val < 10 else f"{val:.0f}s"
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.12, txt,
                 ha="center", va="bottom", fontsize=6.0, rotation=0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=6.8)
    ax1.set_ylabel("Wall-Clock Time (s, Log Scale)")
    ax1.set_title("(a) Matched 1-Core Uncontended Runtime (47 Sources)")
    ax1.legend(frameon=False, loc="upper left", fontsize=6.8)
    ax1.grid(axis="y", which="major", linestyle=":", alpha=0.45)

    # Panel B: HDP-KS Mechanistic Recall20LOC vs MCC_SNM paradox across all 3 suites
    suite_map = {"defectors_py": "Py", "github15": "GH15", "apachejit": "JIT"}
    m_style = {
        "CA-UGW-MPoE(Full)": (C_BLUE, "o", "CA-UGW-MPoE (100% cov)"),
        "HDP-KS": (C_VERM, "^", "HDP-KS (26%-80% cov)"),
        "ManualDown": (C_GRAY, "s", "ManualDown (100% cov)"),
    }
    for m, (col, mk, lbl) in m_style.items():
        sub = df_hk[df_hk["method"] == m]
        ax2.scatter(sub["Recall20LOC"], sub["MCC_SNM"], c=col, marker=mk, s=58,
                    edgecolors="white", linewidths=0.5, label=lbl, zorder=4)
        for _, row in sub.iterrows():
            st = suite_map[row["suite"]]
            cov_tag = f" ({int(round(row['coverage']*100))}%)" if m == "HDP-KS" else ""
            dx, dy = (5, 3) if not (m == "HDP-KS" and st == "JIT") else (-46, -12)
            if m == "ManualDown" and st == "Py":
                dx, dy = (5, -8)
            elif m == "CA-UGW-MPoE(Full)" and st == "JIT":
                dx, dy = (5, -2)
            ax2.annotate(f"{st}{cov_tag}", (row["Recall20LOC"], row["MCC_SNM"]),
                         xytext=(dx, dy), textcoords="offset points", fontsize=6.5, color=col)
    # Connect same-suite HDP-KS -> CA-UGW arrows to highlight the trade-off
    for sk in ("defectors_py", "github15", "apachejit"):
        r_h = df_hk[(df_hk["suite"] == sk) & (df_hk["method"] == "HDP-KS")].iloc[0]
        r_c = df_hk[(df_hk["suite"] == sk) & (df_hk["method"] == "CA-UGW-MPoE(Full)")].iloc[0]
        ax2.plot([r_h["Recall20LOC"], r_c["Recall20LOC"]], [r_h["MCC_SNM"], r_c["MCC_SNM"]],
                 color="#AAAAAA", lw=0.8, ls="--", zorder=2)

    ax2.set_xlim(0.015, 0.21)
    ax2.set_ylim(0.08, 0.405)
    ax2.set_xlabel("Recall@20%LOC (Effort-Cutoff Alignment)")
    ax2.set_ylabel("MCC@SNM (20% Module Budget)")
    ax2.set_title("(b) HDP-KS Paradox: Higher Rec20/MCC_SSC vs. Coverage & MCC_SNM")
    ax2.legend(frameon=False, loc="lower right", fontsize=6.5)
    ax2.grid(linestyle=":", alpha=0.45)

    fig.tight_layout(w_pad=1.4)
    save_both(fig, "fig4_runtime_and_hdpks")


# ---------------------------------------------------------------------------
# Figure 5: The Parsimony Discovery (Dev-24 vs Held-Out-27 Ablations)
# ---------------------------------------------------------------------------
def make_fig5_parsimony_ablation() -> None:
    df_dev = pd.read_csv(L2_EXP / "s5_ablation" / "s5_ablation_fresh24.csv")
    df_base_dev = pd.read_csv(L2_EXP / "baseline" / "fresh_dev_24_baselines.csv")
    df_raw = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_heldout_28_all.csv")
    df_meta = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_heldout_28_meta.csv")
    degen = set(df_meta[df_meta["n_pos"] == 0]["unit_id"])
    df_g2 = df_raw[~df_raw["unit_id"].isin(degen)].copy()

    # Combine Dev-24 s5 + baseline anchors
    df_dev_all = pd.concat([df_dev, df_base_dev[df_base_dev["method"].isin(["Loop01_PureGW_Unweighted", "Loop01_SafeGate-FUGW"])]], ignore_index=True)

    ab_list = [
        ("CA-UGW-MPoE(Full)", "Full\n(Adapt+MPoE)"),
        ("Ab1_PureGW-Exact(a=1.0)", "Ab1: PureGW\n(Exact, a=1)"),
        ("Ab3b_NoPoE(UnifLin)", "Ab3b: UnifLin\n(No PoE)"),
        ("Ab5_NoJointLOC", "Ab5: No\nJointLOC"),
        ("Loop01_PureGW_Unweighted", "Prior PureGW\n(Unwt)"),
        ("Loop01_SafeGate-FUGW", "Prior SafeGate\n-FUGW"),
    ]
    dev_m = df_dev_all.groupby("method")[["MCC_SNM", "Caliper_LOC_AUC", "Brier"]].mean()
    g2_m = df_g2.groupby("method")[["MCC_SNM", "Caliper_LOC_AUC", "Brier"]].mean()

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.55))
    specs = [
        ("MCC_SNM", "MCC@SNM (Higher Better)", (0.175, 0.262), False),
        ("Caliper_LOC_AUC", "Caliper_LOC_AUC (Higher Better)", (0.525, 0.612), False),
        ("Brier", "Brier Score (Lower Better)", (0.274, 0.296), True),
    ]
    x = np.arange(len(ab_list))
    w = 0.36
    for ax, (met, title, ylim, is_lower) in zip(axes, specs):
        vd = [dev_m.loc[k, met] for k, _ in ab_list]
        vg = [g2_m.loc[k, met] for k, _ in ab_list]
        ax.bar(x - w / 2, vd, width=w, color=C_SKY, edgecolor="white", label="Fresh Dev-24")
        bars_g = ax.bar(x + w / 2, vg, width=w, color=C_BLUE, edgecolor="white", label="Locked Held-Out-27")
        # Highlight winner on Locked Held-Out-27 in green
        best_i = int(np.argmin(vg) if is_lower else np.argmax(vg))
        bars_g[best_i].set_color(C_GREEN)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in ab_list], rotation=35, ha="right", fontsize=6.5)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=8.0)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        # Annotate Held-Out winner
        ax.text(x[best_i] + w / 2, vg[best_i] + (ylim[1] - ylim[0]) * 0.025,
                f"{vg[best_i]:.4f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_GREEN)

    handles = [
        mpatches.Patch(color=C_SKY, label="Fresh Dev-24"),
        mpatches.Patch(color=C_BLUE, label="Locked Held-Out-27"),
        mpatches.Patch(color=C_GREEN, label="Held-Out-27 Best (#1)"),
    ]
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.995), fontsize=7.5, columnspacing=1.5)
    fig.tight_layout(rect=[0, 0, 1, 0.91], w_pad=0.9)
    save_both(fig, "fig5_parsimony_ablation")


# ---------------------------------------------------------------------------
# Figure 6: Decoupled EB-Density eIFA-Popt Pareto Frontier (Dev-24 + Held-Out-27)
# ---------------------------------------------------------------------------
def make_fig6_eb_pareto() -> None:
    df_par = pd.read_csv(L2_EXP / "s6_dev_diagnostics" / "dev24_eb_density_pareto_sweep.csv")
    df_raw = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_heldout_28_all.csv")
    df_meta = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_heldout_28_meta.csv")
    degen = set(df_meta[df_meta["n_pos"] == 0]["unit_id"])
    df27 = df_raw[~df_raw["unit_id"].isin(degen)].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.75), gridspec_kw={"width_ratios": [1.0, 1.1]})

    # Panel A: Dev-24 (gamma, q) Pareto curve
    p_agg = df_par.groupby(["gamma", "q"])[["eIFA", "Popt"]].mean().reset_index()
    g1 = p_agg[p_agg["gamma"] == 1.0].sort_values("q")
    g05 = p_agg[p_agg["gamma"] == 0.5].sort_values("q")

    ax1.plot(g1["eIFA"], g1["Popt"], "-o", color=C_BLUE, lw=1.4, markersize=4.5, label=r"$\gamma = 1.0$ (Linear Density)")
    ax1.plot(g05["eIFA"], g05["Popt"], "--s", color=C_GRAY, lw=1.1, markersize=3.8, label=r"$\gamma = 0.5$ (Square-Root)")
    # Highlight frozen q=0.05 elbow
    r05 = g1[g1["q"] == 0.05].iloc[0]
    ax1.scatter([r05["eIFA"]], [r05["Popt"]], c=C_VERM, marker="*", s=130, zorder=5, label="Frozen Elbow (q=0.05)")
    for _, row in g1.iterrows():
        q = row["q"]
        if q in (0.0, 0.01, 0.05, 0.10, 0.15, 0.25):
            dx, dy = {0.0: (-12, 5), 0.01: (4, 3), 0.05: (6, -2), 0.10: (5, -6), 0.15: (5, -4), 0.25: (4, -9)}[q]
            ax1.annotate(f"q={q:g}", (row["eIFA"], row["Popt"]), xytext=(dx, dy),
                         textcoords="offset points", fontsize=6.5,
                         fontweight=("bold" if q == 0.05 else "normal"),
                         color=(C_VERM if q == 0.05 else C_BLUE))
    ax1.set_xlim(0.004, 0.041)
    ax1.set_ylim(0.39, 0.75)
    ax1.set_xlabel("Dev-24 Mean eIFA (Lower Better)")
    ax1.set_ylabel("Dev-24 Mean Popt (Higher Better)")
    ax1.set_title("(a) Dev-24 EB-Density Pareto Sweep")
    ax1.legend(frameon=False, loc="lower right", fontsize=6.8)
    ax1.grid(linestyle=":", alpha=0.45)

    # Panel B: Held-Out-27 EA methods scatter (eIFA vs Popt) with zero label overlap
    ea_methods = [
        ("EA_EBDensity(q05)_Full", "EB-Density(q05) [Frozen]", C_GREEN, "*", 135, (0.0046, 0.764)),
        ("EA_EBDensity(q10)_Full", "EB-Density(q10)", C_GREEN, "P", 52, (0.0046, 0.746)),
        ("EA_RawRatio(p/LOC)_Full", "RawRatio (p/LOC)", C_SKY, "D", 45, (0.0094, 0.7855)),
        ("EA_EAZ(0.05)_Full", "EA-Z(CA-UGW)", C_BLUE, "o", 48, (0.0102, 0.806)),
        ("EA-Z(Loop01_PureGW)", "EA-Z(PureGW)", C_BLUE, "^", 48, (0.0105, 0.8365)),
        ("EA-Z(CLAMI)", "EA-Z(CLAMI)", C_AMBER, "s", 46, (0.0140, 0.751)),
        ("EA-Z(Z-Sum)", "EA-Z(Z-Sum)", C_PURP, "v", 46, (0.0185, 0.808)),
        ("ManualUp", "ManualUp", C_GRAY, "X", 50, (0.0222, 0.8365)),
        ("EA-Z(ManualDown)", "EA-Z(ManDown)", C_VERM, "d", 48, (0.0218, 0.8165)),
    ]
    g2_ea = df27.groupby("method")[["eIFA", "Popt", "Caliper_LOC_AUC"]].mean()
    need_arrow = {"EA_EAZ(0.05)_Full", "EA-Z(Loop01_PureGW)", "EA-Z(Z-Sum)", "ManualUp", "EA-Z(ManualDown)"}
    for mkey, mlbl, col, mk, sz, (tx, ty) in ea_methods:
        x = g2_ea.loc[mkey, "eIFA"]
        y = g2_ea.loc[mkey, "Popt"]
        ax2.scatter(x, y, c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.5, zorder=4)
        ap = dict(arrowstyle="-", color="#999999", lw=0.6) if mkey in need_arrow else None
        ax2.annotate(mlbl, xy=(x, y), xytext=(tx, ty), fontsize=6.3,
                     fontweight=("bold" if "q05" in mkey else "normal"),
                     color=(C_GREEN if "q05" in mkey else "#222222"),
                     arrowprops=ap, va="center", zorder=5)

    ax2.annotate("Better\n(Low eIFA, High Popt)", xy=(0.0020, 0.822), xytext=(0.0020, 0.806),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0),
                 fontsize=6.3, color=C_GREEN, ha="left", va="top")
    ax2.set_xlim(0.0005, 0.0308)
    ax2.set_ylim(0.736, 0.846)
    ax2.set_xlabel("Held-Out-27 Mean eIFA (Lower Better)")
    ax2.set_ylabel("Held-Out-27 Mean Popt (Higher Better)")
    ax2.set_title("(b) Held-Out-27 Effort-Aware Trade-Off (N=27)")
    ax2.grid(linestyle=":", alpha=0.45)

    fig.tight_layout(w_pad=1.4)
    save_both(fig, "fig6_eb_pareto")


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_study1_diagnostics()
    make_fig3_study2_forest_suites()
    make_fig4_runtime_and_hdpks()
    make_fig5_parsimony_ablation()
    make_fig6_eb_pareto()
    print("ALL 6 IEEE TSE VECTOR FIGURES GENERATED SUCCESSFULLY.")
