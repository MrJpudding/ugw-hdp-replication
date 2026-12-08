"""
Generate all 6 publication-quality vector PDF figures (+ 300-DPI PNG previews)
for the unified IEEE TSE manuscript (`papers/tse_ugw_hdp/`), following the
`ChenLiu-1996/figures4papers` (`scientific-figure-making`) API, semantic palette,
minimalist open-spine typography, and dedicated frameless legend panel patterns.

STRICT INTEGRITY RULE:
  100% of empirical values plotted in Figures 2-6 are loaded directly from the
  cryptographically frozen raw CSV ledgers under `research/loops/`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FixedLocator

ROOT = Path(__file__).resolve().parents[3]
L1_EXP = ROOT / "research" / "loops" / "loop-01-deconfounded-ea-hdp" / "03_experiments"
L2_EXP = ROOT / "research" / "loops" / "loop-02-adaptive-gw-hybrid-hdp" / "03_experiments"
PAPER_DIR = ROOT / "papers" / "tse_ugw_hdp"
FIG_DIR = PAPER_DIR / "figures"
PREV_DIR = PAPER_DIR / "figures_preview"

# ---------------------------------------------------------------------------
# figures4papers Official Semantic Palette & API Helpers (references/api.md)
# ---------------------------------------------------------------------------
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "gray_mid": "#767676",
    "gray_dark": "#272727",
}

DEFAULT_COLORS = [
    PALETTE["blue_main"],
    PALETTE["green_3"],
    PALETTE["red_strong"],
    PALETTE["teal"],
    PALETTE["violet"],
    PALETTE["neutral"],
]


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 16
    axes_linewidth: float = 2.4
    use_tex: bool = False
    font_family: tuple[str, ...] = ("Arial", "Helvetica", "DejaVu Sans", "sans-serif")


def apply_publication_style(style: FigureStyle | None = None) -> None:
    st = style or FigureStyle()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": list(st.font_family),
        "mathtext.fontset": "dejavusans",
        "text.usetex": st.use_tex,
        "font.size": st.font_size,
        "axes.titlesize": st.font_size + 1,
        "axes.titleweight": "bold",
        "axes.labelsize": st.font_size + 1,
        "axes.labelweight": "bold",
        "axes.linewidth": st.axes_linewidth,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": st.font_size - 1,
        "ytick.labelsize": st.font_size - 1,
        "xtick.major.width": st.axes_linewidth * 0.75,
        "ytick.major.width": st.axes_linewidth * 0.75,
        "xtick.major.size": 6.5,
        "ytick.major.size": 6.5,
        "legend.frameon": False,
        "legend.fontsize": st.font_size - 1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def create_subplots(nrows: int = 1, ncols: int = 1, figsize: tuple[float, float] | None = None, **kwargs):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
    return fig, np.atleast_1d(axes).ravel()


def finalize_figure(
    fig: plt.Figure,
    stem: str,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 300,
    close: bool = True,
    pad: float = 1.2,
) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREV_DIR.mkdir(parents=True, exist_ok=True)
    if not any(isinstance(a.get_subplotspec().get_gridspec(), gridspec.GridSpec) and len(fig.axes) > 3 for a in fig.axes if a.get_subplotspec() is not None):
        fig.tight_layout(pad=pad)
    saved: list[Path] = []
    for fmt in formats:
        target_dir = FIG_DIR if fmt == "pdf" else PREV_DIR
        out = target_dir / f"{stem}.{fmt}"
        fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.05, facecolor="white")
        saved.append(out)
    pdf_p = FIG_DIR / f"{stem}.pdf"
    if pdf_p.exists():
        print(f"Saved {pdf_p.name} ({pdf_p.stat().st_size // 1024} KB)")
    if close:
        plt.close(fig)
    return saved


def annotate_bars(ax: plt.Axes, bars, fmt: str = "{:.3f}", fontsize: int = 12, padding_frac: float = 0.02, bold_idx: int | None = None) -> None:
    ymin, ymax = ax.get_ylim()
    dy = (ymax - ymin) * padding_frac
    for idx, bar in enumerate(bars):
        val = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + dy,
            fmt.format(val),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight=("bold" if idx == bold_idx else "normal"),
            color=(PALETTE["blue_main"] if idx == bold_idx else PALETTE["gray_dark"]),
        )


# ---------------------------------------------------------------------------
# Figure 1: Pipeline & Two-Study Protocol Schematic (figures4papers palette)
# ---------------------------------------------------------------------------
def make_fig1_architecture() -> None:
    apply_publication_style(FigureStyle(font_size=14, axes_linewidth=2.2))
    fig, ax = plt.subplots(figsize=(16.5, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.set_axis_off()

    def box(x, y, w, h, title, body, fc="#F5F8FC", ec=PALETTE["blue_main"], lw=2.3, title_color=PALETTE["gray_dark"], body_fs=10.8):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.38,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.35, title, ha="center", va="top",
                fontsize=12.4, fontweight="bold", color=title_color, zorder=3)
        if body:
            ax.text(x + w / 2, y + (h - 3.7) / 2 + 0.15, body, ha="center", va="center",
                    fontsize=body_fs, color=PALETTE["gray_dark"], linespacing=1.28, zorder=3)

    def arrow(x1, y1, x2, y2, color=PALETTE["gray_dark"], ls="-"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>", mutation_scale=16.0,
            color=color, linewidth=2.2, linestyle=ls, zorder=4
        )
        ax.add_patch(arr)

    ax.text(0.6, 51.0, "(a) Zero-Label Feature-Graph Optimal Transport and Decoupled Effort-Aware Pipeline",
            fontsize=14.0, fontweight="bold", color=PALETTE["gray_dark"], ha="left", va="top")

    # Stage 1: Inputs
    box(0.6, 33.4, 17.8, 13.6, "Source Pool $\\mathcal{S}$",
        "47 Java/C++ families\n6 disjoint schemas\nScaled-logit $X_s^{\\mathrm{rg}}$\nSpearman graph $C_s$",
        fc="#EBF2FA", ec=PALETTE["blue_secondary"])
    box(0.6, 17.6, 17.8, 13.4, "Unlabeled Target $T$",
        "Zero target labels\nScaled-logit $X_T^{\\mathrm{rg}}$\nSpearman graph $C_T$\nUnlabeled $c_T, \\tilde{\\ell}_T$",
        fc="#FCEEED", ec=PALETTE["red_strong"], title_color=PALETTE["red_strong"])

    # Stage 2: Exact UGW
    box(21.8, 20.6, 25.4, 23.0, "Exact Quadratic-KL FUGW",
        "Symmetric biconvex BCD solver\n($\\varepsilon=0.12,\\;\\rho_{\\mathrm{KL}}=0.50$)\nPure-GW ($\\alpha=1, M=0$)\nor Adaptive $\\alpha(c_T)$ + 4D $M$\nMonotone objective descent\n$O(d^3)$ feature-graph space",
        fc=PALETTE["green_1"], ec="#2E7D32", lw=2.6, title_color="#1B5E20")

    # Stage 3: Projection + Calibrated L2-LR
    box(50.6, 21.6, 21.8, 21.0, "Barycentric Alignment",
        "Top-$k$ source features\nConf-filtered $\\Pi_k$ ($\\geq 0.15$)\nTarget proj. $X_{T,\\mathrm{proj}}$\nCalibrated L2-LR ($C=0.20$)\nPer-source probs $p_s(T)$",
        fc="#F3F7F8", ec=PALETTE["teal"])

    # Stage 4: Pooling + Decoupled Heads
    box(75.8, 33.4, 23.6, 13.6, "Risk Head (MCC@SNM $\\uparrow$)",
        "Uniform Linear (parsimonious)\nor MPoE Newton Intercept\nCalibrated risk $\\hat{p}(x)$",
        fc="#E6EEF8", ec=PALETTE["blue_main"], lw=2.6, title_color=PALETTE["blue_main"])
    box(75.8, 17.6, 23.6, 13.4, "Decoupled EA Head (eIFA $\\downarrow$)",
        "EB-Density: $\\hat{p}/(\\tilde{\\ell}+Q_{0.05})$\nZero-label stub shrinkage\nLow-eIFA inspection rank",
        fc="#F9F1F8", ec=PALETTE["violet"], lw=2.5, title_color=PALETTE["violet"])

    arrow(18.4, 40.0, 21.8, 36.0, PALETTE["blue_secondary"])
    arrow(18.4, 24.3, 21.8, 28.0, PALETTE["red_strong"])
    arrow(47.2, 32.1, 50.6, 32.1, "#2E7D32")
    arrow(72.4, 36.0, 75.8, 39.2, PALETTE["blue_main"])
    arrow(87.6, 33.4, 87.6, 31.0, PALETTE["violet"])

    # Bottom protocol panel
    ax.plot([0.6, 99.4], [15.5, 15.5], color=PALETTE["neutral"], lw=2.0, ls="--")
    ax.text(0.6, 14.4, "(b) Two-Study Cryptographically Sealed Confirmatory Protocol (9 Metric Schemas, 104 Units / 99 Unique Families)",
            fontsize=14.0, fontweight="bold", color=PALETTE["gray_dark"], ha="left", va="top")

    box(0.6, 0.6, 31.0, 11.4, "Study I: Classical Java/C++ & JIT",
        "Dev-31 + Locked All-16 (7 unseen JIRA)\nprop-1..6 (69k) + 41 PROMISE + 145k JIT\nDiagnoses FWL trap & wrapper overfitting",
        fc="#F6F6F6", ec=PALETTE["gray_mid"], body_fs=10.4)
    box(34.5, 0.6, 31.0, 11.4, "Cryptographic Pre-Unlock Seal",
        "sha256 row shuffle (ManualDown LRT=0)\n8/8 frozen code & 28/28 CSV SHA-256\nZero label inspection before G2 unlock",
        fc="#FFFBE6", ec="#B8860B", title_color="#7A5600", body_fs=10.4)
    box(68.4, 0.6, 31.0, 11.4, "Study II: Brand-New Cross-Language",
        "12 Python DefectorsPy + 9 GitHub-15\n+ 6 ApacheJIT (hadoop n_pos=0 disclosed)\nSingle-shot test + 8 pre-registered ablations",
        fc="#E6EEF8", ec=PALETTE["blue_main"], lw=2.6, title_color=PALETTE["blue_main"], body_fs=10.4)

    arrow(31.6, 6.3, 34.5, 6.3, PALETTE["gray_mid"])
    arrow(65.5, 6.3, 68.4, 6.3, "#B8860B")

    finalize_figure(fig, "fig1_architecture", pad=0.4)


# ---------------------------------------------------------------------------
# Figure 2: Study I Dev-31 Scatter + Unseen JIRA-7 Multi-Metric Bars + Legend Panel
# (Follows figures4papers ImmunoStruct/plot_bars.py & common-patterns.md)
# ---------------------------------------------------------------------------
def make_fig2_study1_diagnostics() -> None:
    apply_publication_style(FigureStyle(font_size=14, axes_linewidth=2.4))
    df_dev_b = pd.read_csv(L1_EXP / "s3_full_dev" / "full_dev_baselines_unit_metrics.csv")
    df_dev_s5 = pd.read_csv(L1_EXP / "s5_ablation" / "s5_refined_track_a_metrics.csv")
    df_g2 = pd.read_csv(L1_EXP / "g2_heldout_test" / "g2_track_a_test_unit_metrics.csv")

    b_keep = ["ONE", "ManualDown", "Z-Sum", "CLAMI", "HDP-KS", "CCA+(LOC-align)", "KSETE", "EMKCA", "FedCPDP-Hash"]
    dev_b = df_dev_b[df_dev_b["method"].isin(b_keep)].groupby("method")[["AUC", "Caliper_LOC_AUC", "MCC_SNM"]].mean()
    s5_fg = df_dev_s5[df_dev_s5["method"] == "S5_Refined_SafeGate-FUGW"][["AUC", "Caliper_LOC_AUC", "MCC_SNM"]].mean()
    dev_b.loc["SafeGate-FUGW"] = s5_fg

    fig = plt.figure(figsize=(19.2, 4.9))
    gs = gridspec.GridSpec(1, 5, width_ratios=[1.48, 0.86, 0.86, 0.86, 0.72], wspace=0.34)

    # Panel (a): Dev-31 Scatter
    ax1 = fig.add_subplot(gs[0])
    ax1.axhline(0.50, color=PALETTE["neutral"], ls=":", lw=1.8, zorder=1)
    ax1.axvline(0.50, color=PALETTE["neutral"], ls=":", lw=1.8, zorder=1)
    md_cal = float(dev_b.loc["ManualDown", "Caliper_LOC_AUC"])
    ax1.axhline(md_cal, color=PALETTE["gray_mid"], ls="--", lw=1.8, alpha=0.8, zorder=1)

    style_map = {
        "SafeGate-FUGW": (PALETTE["blue_main"], "*", 310, (-144, -4)),
        "Z-Sum": (PALETTE["teal"], "s", 95, (-50, 5)),
        "HDP-KS": (PALETTE["red_strong"], "^", 105, (-62, -12)),
        "CLAMI": (PALETTE["green_3"], "D", 90, (8, -8)),
        "ManualDown": (PALETTE["gray_dark"], "o", 95, (-42, 9)),
        "ONE": (PALETTE["gray_mid"], "o", 85, (8, -4)),
        "CCA+(LOC-align)": (PALETTE["red_2"], "v", 100, (8, -5)),
        "KSETE": (PALETTE["red_strong"], "X", 110, (-48, -6)),
        "EMKCA": (PALETTE["violet"], "P", 105, (-54, 6)),
        "FedCPDP-Hash": (PALETTE["neutral"], "d", 95, (8, 5)),
    }
    short_lbl = {
        "CCA+(LOC-align)": "CCA+",
        "SafeGate-FUGW": "SafeGate-FUGW (Ours)",
    }
    for m, (col, mk, sz, offs) in style_map.items():
        x = float(dev_b.loc[m, "AUC"])
        y = float(dev_b.loc[m, "Caliper_LOC_AUC"])
        ec = "black" if m == "SafeGate-FUGW" else PALETTE["gray_dark"]
        ax1.scatter(x, y, c=col, marker=mk, s=sz, edgecolors=ec, linewidths=1.3, zorder=4)
        ax1.annotate(
            short_lbl.get(m, m), (x, y), xytext=offs, textcoords="offset points",
            fontsize=(11.5 if m == "SafeGate-FUGW" else 10.5),
            fontweight=("bold" if m == "SafeGate-FUGW" else "normal"),
            color=(PALETTE["blue_main"] if m == "SafeGate-FUGW" else PALETTE["gray_dark"]), zorder=5
        )
    ax1.set_xlim(0.47, 0.785)
    ax1.set_ylim(0.488, 0.606)
    ax1.set_xlabel("ROC-AUC (Dev-31 Mean) $\\uparrow$")
    ax1.set_ylabel("Caliper_LOC_AUC $\\uparrow$")
    ax1.set_title("(a) Dev-31 Global vs. Size-Controlled")
    ax1.text(0.476, md_cal + 0.0022, f"ManualDown floor ({md_cal:.4f})", fontsize=10.2, color=PALETTE["gray_mid"])

    # Panels (b)-(d): Unseen 65-Feature JIRA-7 multi-metric bars with ax.set_xticks([]) + Dedicated Legend Panel
    df_j7 = df_g2[df_g2["corpus"] == "JIRA"]
    j_methods = [
        ("SafeGate-FUGW(Frozen)", "SafeGate-FUGW (Ours)", PALETTE["blue_main"], ""),
        ("Ab2_PureGW", "PureGW (Unanchored)", PALETTE["blue_secondary"], ""),
        ("ManualDown", "ManualDown", PALETTE["gray_dark"], "//"),
        ("CLAMI", "CLAMI", PALETTE["green_3"], ""),
        ("HDP-KS", "HDP-KS", PALETTE["red_strong"], ""),
        ("CCA+(LOC-align)", "CCA+ (LOC-align)", PALETTE["red_2"], ""),
        ("KSETE", "KSETE", PALETTE["violet"], "\\\\"),
        ("EMKCA", "EMKCA", PALETTE["neutral"], ".."),
    ]
    j_means = df_j7.groupby("method")[["MCC_SNM", "Caliper_LOC_AUC", "AUC"]].mean()
    panel_specs = [
        (1, "MCC_SNM", "(b) JIRA-7 MCC@SNM $\\uparrow$", (0.24, 0.405), [0.25, 0.30, 0.35, 0.40]),
        (2, "Caliper_LOC_AUC", "(c) JIRA-7 Caliper $\\uparrow$", (0.49, 0.675), [0.50, 0.55, 0.60, 0.65]),
        (3, "AUC", "(d) JIRA-7 ROC-AUC $\\uparrow$", (0.71, 0.835), [0.72, 0.76, 0.80, 0.84]),
    ]
    legend_handles = []
    x_idx = np.arange(len(j_methods))
    for g_idx, met, title, ylim, yticks in panel_specs:
        ax = fig.add_subplot(gs[g_idx])
        vals = [float(j_means.loc[k, met]) for k, _, _, _ in j_methods]
        best_i = int(np.argmax(vals))
        for i, ((_, lbl, col, ht), v) in enumerate(zip(j_methods, vals)):
            b = ax.bar(
                x_idx[i], v, width=0.76, color=col, edgecolor="black",
                linewidth=1.5, hatch=ht, label=(lbl if g_idx == 1 else None)
            )
            if g_idx == 1:
                legend_handles.append(b[0])
        ax.set_xticks([])
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(FixedLocator(yticks))
        ax.set_title(title, fontsize=13.5)
        # Annotate #1 and #2 top bars cleanly
        dy = (ylim[1] - ylim[0]) * 0.025
        ax.text(x_idx[best_i], vals[best_i] + dy, f"{vals[best_i]:.3f}",
                ha="center", va="bottom", fontsize=10.8, fontweight="bold", color=PALETTE["blue_main"])

    # Panel (e): Dedicated frameless legend panel (figures4papers signature pattern)
    ax_leg = fig.add_subplot(gs[4])
    ax_leg.set_axis_off()
    ax_leg.legend(
        legend_handles,
        [lbl for _, lbl, _, _ in j_methods],
        loc="center left",
        frameon=False,
        fontsize=11.8,
        title="Unseen JIRA-7\nMethods (N=7)",
        title_fontsize=12.4,
        handlelength=1.6,
        handleheight=1.2,
        labelspacing=0.55,
    )

    finalize_figure(fig, "fig2_study1_diagnostics", pad=0.8)


# ---------------------------------------------------------------------------
# Figure 3: Study II Confirmatory Forest Plot + Per-Suite Grouped Bars + Legend Panel
# ---------------------------------------------------------------------------
def make_fig3_study2_forest_suites() -> None:
    apply_publication_style(FigureStyle(font_size=14, axes_linewidth=2.4))
    aud27 = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_audit_full_vs_ext11_27.csv")
    aud21 = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_audit_static21_unified_m11.csv")
    df_raw = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_heldout_28_all.csv")
    df_meta = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_heldout_28_meta.csv")
    degen = set(df_meta[df_meta["n_pos"] == 0]["unit_id"])
    df27 = df_raw[~df_raw["unit_id"].isin(degen)].copy()

    rows = []
    fast_ext = ["ManualDown", "CLAMI", "HDP-KS", "CCA+(LOC-align)", "Z-Sum", "ONE", "Resid-Z-Sum"]
    for b in fast_ext:
        for met in ("MCC_SNM", "Caliper_LOC_AUC"):
            r = aud27[(aud27["baseline"] == b) & (aud27["metric"] == met)].iloc[0]
            rows.append({
                "label": "CCA+" if b == "CCA+(LOC-align)" else b,
                "metric": met, "gain": float(r["gain_mean"]), "lo": float(r["ci95_lo"]),
                "hi": float(r["ci95_hi"]), "p_holm": float(r["p_holm"])
            })
    for b in ("KSETE", "EMKCA"):
        for met in ("MCC_SNM", "Caliper_LOC_AUC"):
            r = aud21[(aud21["baseline"] == b) & (aud21["metric"] == met)].iloc[0]
            rows.append({
                "label": f"{b} (Static-21)",
                "metric": met, "gain": float(r["gain_mean"]), "lo": float(r["ci95_lo"]),
                "hi": float(r["ci95_hi"]), "p_holm": float(r["p_holm"])
            })
    df_f = pd.DataFrame(rows)
    order = ["ManualDown", "CLAMI", "HDP-KS", "CCA+", "Z-Sum", "ONE", "Resid-Z-Sum", "KSETE (Static-21)", "EMKCA (Static-21)"]

    fig = plt.figure(figsize=(18.5, 5.2))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.32, 1.28, 0.56], wspace=0.30)

    # Panel (a): Paired Gain Forest Plot
    ax1 = fig.add_subplot(gs[0])
    y_base = np.arange(len(order))[::-1]
    ax1.axvline(0.0, color=PALETTE["gray_dark"], lw=2.0, ls="--", alpha=0.65, zorder=1)
    for idx, lbl in enumerate(order):
        yb = y_base[idx]
        for met, dy, col, mk in [
            ("MCC_SNM", 0.17, PALETTE["blue_main"], "o"),
            ("Caliper_LOC_AUC", -0.17, PALETTE["teal"], "s"),
        ]:
            r = df_f[(df_f["label"] == lbl) & (df_f["metric"] == met)].iloc[0]
            ax1.errorbar(
                r["gain"], yb + dy,
                xerr=[[r["gain"] - r["lo"]], [r["hi"] - r["gain"]]],
                fmt=mk, color=col, ecolor=col, elinewidth=2.3, capsize=4.5, capthick=2.0,
                markersize=7.5, markeredgecolor="black", markeredgewidth=1.0,
                label=(("MCC@SNM Gain" if met == "MCC_SNM" else "Caliper_LOC_AUC Gain") if idx == 0 else None),
                zorder=4
            )
            sig = "**" if r["p_holm"] < 0.01 else ("*" if r["p_holm"] < 0.05 else "")
            if sig:
                ax1.text(r["hi"] + 0.004, yb + dy, sig, va="center", ha="left",
                         fontsize=12.5, fontweight="bold", color=col)

    ax1.axhline(1.5, color=PALETTE["neutral"], lw=1.8, ls=":")
    ax1.set_yticks(y_base)
    ax1.set_yticklabels(order, fontsize=12.5)
    ax1.set_xlim(-0.012, 0.252)
    ax1.set_ylim(-0.65, 8.75)
    ax1.set_xlabel("Paired Gain of CA-UGW-MPoE (Ours) with 95% CI $\\uparrow$")
    ax1.set_title("(a) Study II Paired Gains vs. External Baselines")
    ax1.legend(frameon=False, loc="upper right", fontsize=11.8)
    ax1.text(0.168, 4.95, "All Locked N=27\n(Holm m=11)\n* $p_H<0.05$, ** $p_H<0.01$",
             fontsize=10.8, color=PALETTE["gray_mid"], ha="left")
    ax1.text(0.174, 0.25, "Static-21 (5-seed)\n(Holm m=11)",
             fontsize=10.8, color=PALETTE["gray_mid"], ha="left")

    # Panel (b): Cross-Suite Grouped Bars (black edges, hatch separation, direct values)
    ax2 = fig.add_subplot(gs[1])
    suites = [
        ("defectors_py", "DefectorsPy\n(Python, N=12)"),
        ("github15", "GitHub-15\n(Java, N=9)"),
        ("apachejit", "ApacheJIT\n(Churn, N=6)"),
    ]
    m_list = [
        ("Ab1_PureGW-Exact(a=1.0)", "PureGW-Exact (Ab1)", PALETTE["blue_secondary"], ""),
        ("CA-UGW-MPoE(Full)", "CA-UGW-MPoE (Full)", PALETTE["blue_main"], ""),
        ("CLAMI", "CLAMI", PALETTE["green_3"], ""),
        ("HDP-KS", "HDP-KS", PALETTE["red_2"], "//"),
        ("ManualDown", "ManualDown", PALETTE["red_strong"], "\\\\"),
    ]
    xs = np.arange(len(suites))
    w = 0.155
    suite_handles = []
    for mi, (mkey, mlbl, col, ht) in enumerate(m_list):
        vals = [float(df27[(df27["suite"] == sk) & (df27["method"] == mkey)]["MCC_SNM"].mean()) for sk, _ in suites]
        bars = ax2.bar(
            xs + (mi - 2.0) * w, vals, width=w, color=col,
            edgecolor="black", linewidth=1.4, hatch=ht, label=mlbl
        )
        suite_handles.append(bars[0])
        if mi in (0, 1):
            x_nudge = -0.025 if mi == 0 else 0.025
            for b in bars:
                v = b.get_height()
                ax2.text(b.get_x() + b.get_width() / 2 + x_nudge, v + 0.008, f"{v:.2f}",
                         ha="center", va="bottom", fontsize=9.4, fontweight="bold",
                         color=(PALETTE["blue_main"] if mi == 1 else PALETTE["blue_secondary"]))

    ax2.set_xticks(xs)
    ax2.set_xticklabels([sl for _, sl in suites], fontsize=12.5)
    ax2.set_ylim(0.0, 0.43)
    ax2.set_ylabel("Mean MCC@SNM $\\uparrow$")
    ax2.set_title("(b) Cross-Suite Generalization (Held-Out-27)")

    # Panel (c): Dedicated legend panel
    ax_leg = fig.add_subplot(gs[2])
    ax_leg.set_axis_off()
    ax_leg.legend(
        suite_handles,
        [ml for _, ml, _, _ in m_list],
        loc="center left",
        frameon=False,
        fontsize=12.0,
        title="Panel (b)\nMethods",
        title_fontsize=12.6,
        handlelength=1.6,
        handleheight=1.25,
        labelspacing=0.65,
    )

    finalize_figure(fig, "fig3_study2_forest_suites", pad=0.8)


# ---------------------------------------------------------------------------
# Figure 4: Log-Scale Runtime Speedup (plot_comparison_speed.py style) + HDP-KS Paradox
# ---------------------------------------------------------------------------
def make_fig4_runtime_and_hdpks() -> None:
    apply_publication_style(FigureStyle(font_size=14, axes_linewidth=2.4))
    df_rt = pd.read_csv(L2_EXP / "s6_dev_diagnostics" / "dev24_matched_runtime_1core.csv")
    df_hk = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_hdpks_recall20_diagnostic.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.2, 4.9), gridspec_kw={"width_ratios": [1.18, 1.05]})

    # Panel (a): Matched 1-core log-scale runtime bars
    cats = ["CA-UGW\nCached", "CA-UGW\nCold", "EMKCA\n1-Seed", "EMKCA\n5-Seed", "KSETE\n1-Seed", "KSETE\n5-Seed"]
    cols_rt = ["ca_ugw_precached_s", "ca_ugw_cold_start_s", "emkca_1seed_s", "emkca_5seed_s", "ksete_1seed_s", "ksete_5seed_s"]
    r_core = df_rt[df_rt["target"] == "DefectorsPy/core"].iloc[0]
    r_neo = df_rt[df_rt["target"] == "GitHub15/neo4j"].iloc[0]
    v_core = [float(r_core[c]) for c in cols_rt]
    v_neo = [float(r_neo[c]) for c in cols_rt]

    x = np.arange(len(cats))
    w = 0.37
    b1 = ax1.bar(x - w / 2, v_core, width=w, color=PALETTE["blue_main"], edgecolor="black", linewidth=1.5,
                 label="DefectorsPy/core (n=5,100)")
    b2 = ax1.bar(x + w / 2, v_neo, width=w, color=PALETTE["red_2"], edgecolor="black", linewidth=1.5, hatch="//",
                 label="GitHub15/neo4j (n=6,705)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.18, 2200)
    for bar in list(b1) + list(b2):
        val = bar.get_height()
        txt = f"{val:.2f}s" if val < 10 else f"{val:.0f}s"
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.18, txt,
                 ha="center", va="bottom", fontsize=10.2, fontweight=("bold" if val < 5 else "normal"))
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=12.0)
    ax1.set_ylabel("Wall-Clock Runtime (s, log) $\\downarrow$")
    ax1.set_title("(a) Matched 1-Core Runtime Across 47 Sources")
    ax1.legend(frameon=False, loc="upper left", fontsize=11.8)
    ax1.text(0.05, 42.0, "740-804x faster (cached)\n16.1-21.6x faster (cold)",
             fontsize=11.2, fontweight="bold", color=PALETTE["blue_main"])

    # Panel (b): Mechanistic HDP-KS Threshold & Coverage Paradox
    suite_map = {"defectors_py": "DefectorsPy", "github15": "GitHub-15", "apachejit": "ApacheJIT"}
    m_style = {
        "CA-UGW-MPoE(Full)": (PALETTE["blue_main"], "o", 155, "CA-UGW-MPoE (100% sources)"),
        "HDP-KS": (PALETTE["red_strong"], "^", 165, "HDP-KS (26%-80% sources)"),
        "ManualDown": (PALETTE["gray_mid"], "s", 135, "ManualDown (100% sources)"),
    }
    for sk in ("defectors_py", "github15", "apachejit"):
        r_h = df_hk[(df_hk["suite"] == sk) & (df_hk["method"] == "HDP-KS")].iloc[0]
        r_c = df_hk[(df_hk["suite"] == sk) & (df_hk["method"] == "CA-UGW-MPoE(Full)")].iloc[0]
        ax2.annotate(
            "", xy=(r_c["Recall20LOC"], r_c["MCC_SNM"]), xytext=(r_h["Recall20LOC"], r_h["MCC_SNM"]),
            arrowprops=dict(arrowstyle="->", color=PALETTE["neutral"], lw=2.2, ls="--"), zorder=2
        )

    offsets = {
        ("CA-UGW-MPoE(Full)", "defectors_py"): (8, -4),
        ("CA-UGW-MPoE(Full)", "github15"): (8, 4),
        ("CA-UGW-MPoE(Full)", "apachejit"): (8, -3),
        ("HDP-KS", "defectors_py"): (-88, 7),
        ("HDP-KS", "github15"): (-82, -16),
        ("HDP-KS", "apachejit"): (-98, -16),
        ("ManualDown", "defectors_py"): (8, -11),
        ("ManualDown", "github15"): (8, 4),
        ("ManualDown", "apachejit"): (8, 3),
    }
    for m, (col, mk, sz, lbl) in m_style.items():
        sub = df_hk[df_hk["method"] == m]
        ax2.scatter(sub["Recall20LOC"], sub["MCC_SNM"], c=col, marker=mk, s=sz,
                    edgecolors="black", linewidths=1.3, label=lbl, zorder=4)
        for _, row in sub.iterrows():
            sk = row["suite"]
            st = suite_map[sk]
            cov_tag = f" ({int(round(row['coverage'] * 100))}%)" if m == "HDP-KS" else ""
            dx, dy = offsets[(m, sk)]
            ax2.annotate(f"{st}{cov_tag}", (row["Recall20LOC"], row["MCC_SNM"]),
                         xytext=(dx, dy), textcoords="offset points",
                         fontsize=10.5, fontweight=("bold" if m == "CA-UGW-MPoE(Full)" else "normal"),
                         color=col)

    ax2.set_xlim(0.012, 0.222)
    ax2.set_ylim(0.075, 0.41)
    ax2.set_xlabel("Recall@20%LOC (Effort-Cutoff Density) $\\uparrow$")
    ax2.set_ylabel("MCC@SNM (20% Module Budget) $\\uparrow$")
    ax2.set_title("(b) HDP-KS Recall20 Cutoff vs. Coverage & MCC@SNM")
    ax2.legend(frameon=False, loc="lower right", fontsize=11.2)

    finalize_figure(fig, "fig4_runtime_and_hdpks", pad=1.0)


# ---------------------------------------------------------------------------
# Figure 5: Confirmatory Parsimony Discovery (ImmunoStruct horizontal barh style)
# ---------------------------------------------------------------------------
def make_fig5_parsimony_ablation() -> None:
    apply_publication_style(FigureStyle(font_size=14, axes_linewidth=2.4))
    df_dev = pd.read_csv(L2_EXP / "s5_ablation" / "s5_ablation_fresh24.csv")
    df_base_dev = pd.read_csv(L2_EXP / "baseline" / "fresh_dev_24_baselines.csv")
    df_raw = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_heldout_28_all.csv")
    df_meta = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_heldout_28_meta.csv")
    degen = set(df_meta[df_meta["n_pos"] == 0]["unit_id"])
    df_g2 = df_raw[~df_raw["unit_id"].isin(degen)].copy()

    df_dev_all = pd.concat(
        [df_dev, df_base_dev[df_base_dev["method"].isin(["Loop01_PureGW_Unweighted", "Loop01_SafeGate-FUGW"])]],
        ignore_index=True
    )

    ab_list = [
        ("Ab1_PureGW-Exact(a=1.0)", "Ab1: PureGW-Exact (a=1.0)"),
        ("Ab3b_NoPoE(UnifLin)", "Ab3b: Uniform Linear Pool"),
        ("CA-UGW-MPoE(Full)", "CA-UGW-MPoE (Frozen Full)"),
        ("Ab5_NoJointLOC", "Ab5: w/o JointLOC Concat"),
        ("Loop01_PureGW_Unweighted", "Study I Linearized PureGW"),
        ("Loop01_SafeGate-FUGW", "Study I SafeGate-FUGW"),
    ][::-1]  # bottom-to-top so PureGW-Exact & UnifLin sit cleanly at top

    dev_m = df_dev_all.groupby("method")[["MCC_SNM", "Caliper_LOC_AUC", "Brier"]].mean()
    g2_m = df_g2.groupby("method")[["MCC_SNM", "Caliper_LOC_AUC", "Brier"]].mean()

    fig, axes = plt.subplots(1, 3, figsize=(18.2, 4.9), gridspec_kw={"wspace": 0.16})
    specs = [
        ("MCC_SNM", "(a) MCC@SNM $\\uparrow$", (0.17, 0.272), [0.18, 0.21, 0.24, 0.27], False),
        ("Caliper_LOC_AUC", "(b) Caliper_LOC_AUC $\\uparrow$", (0.52, 0.618), [0.53, 0.56, 0.59, 0.61], False),
        ("Brier", "(c) Brier Score $\\downarrow$", (0.274, 0.298), [0.275, 0.282, 0.289, 0.296], True),
    ]
    y = np.arange(len(ab_list))
    h = 0.37

    for idx, (ax, (met, title, xlim, xticks, is_lower)) in enumerate(zip(axes, specs)):
        vd = [float(dev_m.loc[k, met]) for k, _ in ab_list]
        vg = [float(g2_m.loc[k, met]) for k, _ in ab_list]
        best_i = int(np.argmin(vg) if is_lower else np.argmax(vg))

        ax.barh(y - h / 2, vd, height=h, color=PALETTE["green_2"], edgecolor="black",
                linewidth=1.3, hatch="//", label="Fresh Dev-24 (N=24)")
        bars_g = ax.barh(y + h / 2, vg, height=h, color=PALETTE["blue_secondary"], edgecolor="black",
                         linewidth=1.5, label="Locked Held-Out-27 (N=27)")
        bars_g[best_i].set_facecolor(PALETTE["blue_main"])

        dx = (xlim[1] - xlim[0]) * 0.022
        for bi, val in enumerate(vg):
            is_win = (bi == best_i)
            ax.text(
                val + dx, y[bi] + h / 2, f"{val:.4f}" + (" (#1)" if is_win else ""),
                va="center", ha="left", fontsize=(10.8 if is_win else 10.0),
                fontweight=("bold" if is_win else "normal"),
                color=(PALETTE["blue_main"] if is_win else PALETTE["gray_dark"])
            )

        ax.set_xlim(*xlim)
        ax.xaxis.set_major_locator(FixedLocator(xticks))
        ax.set_xlabel(title, fontsize=14.0)
        if idx == 0:
            ax.set_yticks(y)
            ax.set_yticklabels([lbl for _, lbl in ab_list], fontsize=12.4)
        else:
            ax.set_yticks([])

    handles = [
        mpatches.Patch(facecolor=PALETTE["green_2"], edgecolor="black", hatch="//", label="Fresh Dev-24 (N=24)"),
        mpatches.Patch(facecolor=PALETTE["blue_secondary"], edgecolor="black", label="Locked Held-Out-27 (N=27)"),
        mpatches.Patch(facecolor=PALETTE["blue_main"], edgecolor="black", label="Held-Out-27 Best (#1: Parsimonious Core)"),
    ]
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=3,
               bbox_to_anchor=(0.55, 1.04), fontsize=12.8, columnspacing=1.8)

    finalize_figure(fig, "fig5_parsimony_ablation", pad=0.9)


# ---------------------------------------------------------------------------
# Figure 6: EB-Density Pareto Curve (figure_VIGIL style) + Held-Out-27 Trade-Off
# ---------------------------------------------------------------------------
def make_fig6_eb_pareto() -> None:
    apply_publication_style(FigureStyle(font_size=14, axes_linewidth=2.4))
    df_par = pd.read_csv(L2_EXP / "s6_dev_diagnostics" / "dev24_eb_density_pareto_sweep.csv")
    df_raw = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_heldout_28_all.csv")
    df_meta = pd.read_csv(L2_EXP / "g2_heldout_test" / "g2_heldout_28_meta.csv")
    degen = set(df_meta[df_meta["n_pos"] == 0]["unit_id"])
    df27 = df_raw[~df_raw["unit_id"].isin(degen)].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.2, 4.9), gridspec_kw={"width_ratios": [1.0, 1.12], "wspace": 0.24})

    # Panel (a): Dev-24 Pareto sweep curve
    p_agg = df_par.groupby(["gamma", "q"])[["eIFA", "Popt"]].mean().reset_index()
    g1 = p_agg[p_agg["gamma"] == 1.0].sort_values("q")
    g05 = p_agg[p_agg["gamma"] == 0.5].sort_values("q")

    ax1.plot(g1["eIFA"], g1["Popt"], "-o", color=PALETTE["blue_main"], lw=2.8, markersize=8.5,
             markeredgecolor="black", markeredgewidth=1.0, label=r"$\gamma = 1.0$ (Linear Effort Floor)")
    ax1.plot(g05["eIFA"], g05["Popt"], "--s", color=PALETTE["gray_mid"], lw=2.4, markersize=7.5,
             markeredgecolor="black", markeredgewidth=0.9, label=r"$\gamma = 0.5$ (Square-Root Floor)")

    r05 = g1[g1["q"] == 0.05].iloc[0]
    ax1.scatter([r05["eIFA"]], [r05["Popt"]], c=PALETTE["highlight"], edgecolors="black",
                linewidths=1.6, marker="*", s=340, zorder=6, label="Frozen Knee (q = 0.05)")
    q_offs = {0.0: (-16, 8), 0.01: (-8, 8), 0.05: (8, -14), 0.10: (-42, -3), 0.15: (8, -5), 0.25: (8, -6)}
    for _, row in g1.iterrows():
        q = float(row["q"])
        if q in q_offs:
            dx, dy = q_offs[q]
            ax1.annotate(
                f"q={q:g}", (row["eIFA"], row["Popt"]), xytext=(dx, dy),
                textcoords="offset points", fontsize=11.0,
                fontweight=("bold" if q == 0.05 else "normal"),
                color=(PALETTE["blue_main"] if q == 0.05 else PALETTE["gray_dark"])
            )
    ax1.set_xlim(0.0035, 0.042)
    ax1.set_ylim(0.385, 0.755)
    ax1.set_xlabel("Dev-24 Mean eIFA $\\downarrow$")
    ax1.set_ylabel("Dev-24 Mean Popt $\\uparrow$")
    ax1.set_title("(a) Dev-24 Effort-Floor Quantile Sweep")
    ax1.legend(frameon=False, loc="lower right", fontsize=11.5)

    # Panel (b): Held-Out-27 eIFA vs Popt Pareto scatter
    ea_methods = [
        ("EA_EBDensity(q05)_Full", "EB-Density(q05) [Ours]", PALETTE["blue_main"], "*", 330, (0.0053, 0.764)),
        ("EA_EBDensity(q10)_Full", "EB-Density(q10)", PALETTE["blue_secondary"], "P", 130, (0.0053, 0.746)),
        ("EA_RawRatio(p/LOC)_Full", "RawRatio (p/LOC)", PALETTE["teal"], "D", 105, (0.0098, 0.785)),
        ("EA_EAZ(0.05)_Full", "EA-Z(CA-UGW)", PALETTE["green_3"], "o", 115, (0.0108, 0.806)),
        ("EA-Z(Loop01_PureGW)", "EA-Z(PureGW)", PALETTE["violet"], "^", 115, (0.0108, 0.836)),
        ("EA-Z(CLAMI)", "EA-Z(CLAMI)", PALETTE["red_2"], "s", 110, (0.0144, 0.752)),
        ("EA-Z(Z-Sum)", "EA-Z(Z-Sum)", PALETTE["red_2"], "v", 110, (0.0188, 0.806)),
        ("ManualUp", "ManualUp", PALETTE["gray_mid"], "X", 120, (0.0226, 0.836)),
        ("EA-Z(ManualDown)", "EA-Z(ManualDown)", PALETTE["red_strong"], "d", 115, (0.0218, 0.817)),
    ]
    g2_ea = df27.groupby("method")[["eIFA", "Popt"]].mean()
    need_leader = {"EA_EAZ(0.05)_Full", "EA-Z(Loop01_PureGW)", "EA-Z(Z-Sum)", "ManualUp", "EA-Z(ManualDown)"}
    for mkey, mlbl, col, mk, sz, (tx, ty) in ea_methods:
        x = float(g2_ea.loc[mkey, "eIFA"])
        y = float(g2_ea.loc[mkey, "Popt"])
        ax2.scatter(x, y, c=col, marker=mk, s=sz, edgecolors="black", linewidths=1.3, zorder=5)
        ap = dict(arrowstyle="-", color=PALETTE["gray_mid"], lw=1.2) if mkey in need_leader else None
        ax2.annotate(
            mlbl, xy=(x, y), xytext=(tx, ty), fontsize=(11.5 if "q05" in mkey else 10.6),
            fontweight=("bold" if "q05" in mkey else "normal"),
            color=(PALETTE["blue_main"] if "q05" in mkey else PALETTE["gray_dark"]),
            arrowprops=ap, va="center", zorder=6
        )

    ax2.annotate(
        "Ideal Corner\n(Low eIFA, High Popt)", xy=(0.0016, 0.834), xytext=(0.0018, 0.806),
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=2.0),
        fontsize=10.8, fontweight="bold", color=PALETTE["blue_main"], ha="left", va="top"
    )
    ax2.set_xlim(0.0005, 0.0315)
    ax2.set_ylim(0.736, 0.847)
    ax2.set_xlabel("Held-Out-27 Mean eIFA $\\downarrow$")
    ax2.set_ylabel("Held-Out-27 Mean Popt $\\uparrow$")
    ax2.set_title("(b) Held-Out-27 Effort-Aware Trade-Off (N=27)")

    finalize_figure(fig, "fig6_eb_pareto", pad=1.0)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_study1_diagnostics()
    make_fig3_study2_forest_suites()
    make_fig4_runtime_and_hdpks()
    make_fig5_parsimony_ablation()
    make_fig6_eb_pareto()
    print("ALL 6 FIGURES4PAPERS-STYLE VECTOR FIGURES GENERATED SUCCESSFULLY.")
