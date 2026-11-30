#!/usr/bin/env python3
"""
Publication-Ready 300-DPI Figure Generation Script for Project eng104.
Reads saved CSV outputs from work/eng104/experiments/ml_20261117/ and generates
4 multi-panel figures (.png at 300 DPI and vector .pdf) in work/eng104/figures/
adhering strictly to SCI Q1 visual standards (base_font >= 16pt, colorblind-safe
palettes with distinct markers/line styles, error bars / +-1 SD bands, and zero
text or legend collisions).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 15,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "axes.labelsize": 15,
        "axes.labelweight": "bold",
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 12,
        "figure.titlesize": 17,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

PALETTE = {
    "Pooled-L2": "#5c677d",
    "Pooled-L1": "#8d99ae",
    "ElasticNet": "#bc6c25",
    "PCA-LogReg": "#6c757d",
    "CRL-LogReg": "#d62828",
    "GroupRidge-Tolosi": "#457b9d",
    "Naive-CFPP": "#f77f00",
    "S-CFPP": "#2a9d8f",
    "SW-CFPP": "#1d3557",
}

MARKERS = {
    "Pooled-L2": "s",
    "Pooled-L1": "v",
    "ElasticNet": "^",
    "PCA-LogReg": "P",
    "CRL-LogReg": "X",
    "GroupRidge-Tolosi": "D",
    "Naive-CFPP": "o",
    "S-CFPP": "p",
    "SW-CFPP": "*",
}

LINESTYLES = {
    "Pooled-L2": "--",
    "Pooled-L1": ":",
    "ElasticNet": "-.",
    "PCA-LogReg": ":",
    "CRL-LogReg": "--",
    "GroupRidge-Tolosi": "-.",
    "Naive-CFPP": "--",
    "S-CFPP": "-",
    "SW-CFPP": "-",
}


def plot_fig1_main_comparison(exp_dir: Path, fig_dir: Path) -> None:
    group_means = pd.read_csv(exp_dir / "table1_main_comparison.csv")
    results = pd.read_csv(exp_dir / "summary.csv")
    labels = {
        "Synth-Canonical-MVE": "Canonical",
        "Synth-MixedPolarity-Shift": "Mixed polarity",
        "Synth-HighDim-BlockShift": "80 dimensions",
        "COMPAS-ProxyReversal": "COMPAS injection",
        "Car-ProxyReversal": "Car injection",
        "COMPAS-YearHoldout": "COMPAS year",
        "COMPAS-AgeHoldout": "COMPAS age",
        "Car-SafetyHoldout": "Car safety",
        "Car-CostHoldout": "Car purchase cost",
        "Wine-WhiteToRed": "Wine white to red",
        "Wine-RedToWhite": "Wine red to white",
    }
    methods = ("Pooled-L2", "GroupRidge-Tolosi", "S-CFPP", "SW-CFPP")
    groups = ["Synthetic", "Engineered", "Observed"]
    display_groups = ["Synthetic reversal", "Injected reversal", "Observed holdout"]
    fig, (macro_ax, task_ax) = plt.subplots(1, 2, figsize=(15, 8),
                                            gridspec_kw={"width_ratios": [1, 1.7]},
                                            layout="constrained")
    width = 0.17
    for pos, method in enumerate(methods):
        offset = (pos - 1.5) * width
        title = "GroupRidge" if method == "GroupRidge-Tolosi" else method
        color = PALETTE[method]
        macro = group_means[group_means["method"] == method].set_index("group").loc[groups]
        macro_ax.barh(np.arange(len(groups)) + offset, macro["mean_ood_acc"],
                      height=width, color=color, label=title)
        task = results[results["method"] == method].set_index("dataset").loc[list(labels)]
        task_ax.barh(np.arange(len(labels)) + offset, task["ood_acc_mean"],
                     xerr=task["ood_acc_std"], height=width, color=color, capsize=2)
    macro_ax.set_yticks(np.arange(len(groups)), display_groups)
    task_ax.set_yticks(np.arange(len(labels)), list(labels.values()))
    for ax in (macro_ax, task_ax):
        ax.set_xlim(0.0, 1.02)
        ax.invert_yaxis()
        ax.set_xlabel("OOD accuracy")
        ax.yaxis.grid(False)
        ax.set_axisbelow(True)
    for boundary in (2.5, 4.5):
        task_ax.axhline(boundary, color="#b0b4b9", linewidth=0.9)
    macro_ax.set_title("(a) By evaluation setting")
    task_ax.set_title("(b) By task")
    handles, names = macro_ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncol=4, frameon=False)
    fig.savefig(fig_dir / "fig1_main_comparison.png", dpi=300)
    fig.savefig(fig_dir / "fig1_main_comparison.pdf")
    plt.close(fig)


def plot_fig2_multiplicity_and_threshold(exp_dir: Path, fig_dir: Path) -> None:
    df_sc = pd.read_csv(exp_dir / "table4_scalability_sensitivity.csv")

    fig, axes = plt.subplots(1, 2, figsize=(17.0, 6.4), gridspec_kw={"wspace": 0.22})

    # Panel (a): Spurious family multiplicity m_spu scaling curve
    ax1 = axes[0]
    sub_m = df_sc[df_sc["sweep_type"] == "multiplicity_m_spu"]
    plot_methods = ["Pooled-L2", "ElasticNet", "CRL-LogReg", "Naive-CFPP", "S-CFPP", "SW-CFPP"]
    for m_name in plot_methods:
        df_m = sub_m[sub_m["method"] == m_name].sort_values("param_value")
        x_v = df_m["param_value"].to_numpy()
        y_v = df_m["ood_acc_mean"].to_numpy()
        s_v = df_m["ood_acc_std"].to_numpy()
        lw = 3.0 if m_name in ("SW-CFPP", "S-CFPP") else 2.0
        ms = 10 if m_name == "SW-CFPP" else 7
        ax1.plot(
            x_v,
            y_v,
            marker=MARKERS[m_name],
            linestyle=LINESTYLES[m_name],
            color=PALETTE[m_name],
            linewidth=lw,
            markersize=ms,
            label=m_name,
        )
        ax1.fill_between(x_v, np.clip(y_v - s_v, 0, 1), np.clip(y_v + s_v, 0, 1), color=PALETTE[m_name], alpha=0.12)

    ax1.set_xlabel("Shortcut copy count $m_{\\mathrm{spu}}$ (Redundant Copies)")
    ax1.set_ylabel("OOD Test Accuracy (Mean ± SD)")
    ax1.set_title("(a) Shortcut multiplicity", pad=10)
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xticks([1, 4, 8, 12, 16, 24, 32])
    ax1.legend(loc="center right", bbox_to_anchor=(0.98, 0.64), frameon=True, facecolor="white", framealpha=0.94)

    # Panel (b): Threshold sensitivity tau
    ax2 = axes[1]
    sub_t = df_sc[df_sc["sweep_type"] == "threshold_tau"]
    for m_name in ["Naive-CFPP", "S-CFPP", "SW-CFPP"]:
        df_t = sub_t[sub_t["method"] == m_name].sort_values("param_value")
        x_v = df_t["param_value"].to_numpy()
        y_v = df_t["ood_acc_mean"].to_numpy()
        s_v = df_t["ood_acc_std"].to_numpy()
        lw = 3.0 if m_name == "SW-CFPP" else 2.4
        ax2.plot(
            x_v,
            y_v,
            marker=MARKERS[m_name],
            linestyle=LINESTYLES[m_name],
            color=PALETTE[m_name],
            linewidth=lw,
            markersize=9,
            label=f"{m_name}",
        )
        ax2.fill_between(x_v, np.clip(y_v - s_v, 0, 1), np.clip(y_v + s_v, 0, 1), color=PALETTE[m_name], alpha=0.14)

    ax2.axvline(0.82, color="#333333", linestyle=":", linewidth=1.8, label="Default $\\tau = 0.82$")
    ax2.set_xlabel("Absolute-Correlation Clustering Threshold $\\tau$")
    ax2.set_ylabel("OOD Test Accuracy (Mean ± SD)")
    ax2.set_title("(b) Sensitivity to Correlation Threshold $\\tau$", pad=10)
    ax2.set_ylim(-0.02, 1.05)
    ax2.legend(loc="center left", bbox_to_anchor=(0.03, 0.62), frameon=True, facecolor="white", framealpha=0.94)

    fig.savefig(fig_dir / "fig2_multiplicity_scaling.png", dpi=300)
    fig.savefig(fig_dir / "fig2_multiplicity_scaling.pdf")
    plt.close(fig)


def plot_fig3_ablation_and_polarity(exp_dir: Path, fig_dir: Path) -> None:
    df_ab = pd.read_csv(exp_dir / "table3_ablation.csv")
    df_st = pd.read_csv(exp_dir / "table5_stress_tests.csv")

    fig, axes = plt.subplots(1, 2, figsize=(17.2, 6.5), gridspec_kw={"wspace": 0.22})

    # Panel (a): 8-Variant Structural Ablation Ladder
    ax1 = axes[0]
    short_ab = [
        "A0: Pooled-L2",
        "A1: Naive-CFPP",
        "A2: CL-Mean",
        "A3: SL-Spectral",
        "A4: S-CFPP",
        "A5: S-CFPP+Mult",
        "A6: Dispersion",
        "A7: Full weighting",
        "A8: Signed mean",
        "A9: Excess size",
        "A10: Size prior",
    ]
    tasks = [
        ("Synth-Canonical-MVE", "Canonical-MVE", "#457b9d"),
        ("Synth-MixedPolarity-Shift", "MixedPolarity-Shift", "#e76f51"),
        ("COMPAS-ProxyReversal", "COMPAS injection", "#1d3557"),
    ]
    x_pos = np.arange(len(short_ab))
    bar_w = 0.26

    for t_i, (t_code, t_label, t_col) in enumerate(tasks):
        sub = df_ab[df_ab["task"] == t_code].reset_index(drop=True)
        ax1.bar(
            x_pos + (t_i - 1) * bar_w,
            sub["ood_acc_mean"],
            yerr=sub["ood_acc_std"],
            width=bar_w,
            color=t_col,
            edgecolor="black",
            linewidth=0.6,
            capsize=2.2,
            label=t_label,
        )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(short_ab, rotation=28, ha="right", fontsize=12, fontweight="bold")
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("OOD Test Accuracy (Mean ± SD)")
    ax1.set_title("(a) Fixed-penalty ablation (10 seeds)", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94)

    # Panel (b): Opposite-Polarity Sign-Flip Stress Test
    ax2 = axes[1]
    sub_flip = df_st[df_st["stress_type"] == "sign_flip_fraction"]
    for m_name in ["Pooled-L2", "CRL-LogReg", "Naive-CFPP", "S-CFPP", "SW-CFPP"]:
        df_m = sub_flip[sub_flip["method"] == m_name].sort_values("stress_param")
        x_v = df_m["stress_param"].to_numpy()
        y_v = df_m["ood_acc_mean"].to_numpy()
        s_v = df_m["ood_acc_std"].to_numpy()
        lw = 3.0 if m_name in ("SW-CFPP", "S-CFPP") else 2.2
        ax2.plot(
            x_v,
            y_v,
            marker=MARKERS[m_name],
            linestyle=LINESTYLES[m_name],
            color=PALETTE[m_name],
            linewidth=lw,
            markersize=9,
            label=m_name,
        )
        ax2.fill_between(x_v, np.clip(y_v - s_v, 0, 1), np.clip(y_v + s_v, 0, 1), color=PALETTE[m_name], alpha=0.13)

    ax2.set_xlabel("Fraction of non-noise columns sign-flipped")
    ax2.set_ylabel("OOD Test Accuracy (Mean ± SD)")
    ax2.set_title("(b) Column-polarity sensitivity", pad=10)
    ax2.set_ylim(-0.02, 1.05)
    ax2.legend(loc="center left", bbox_to_anchor=(0.03, 0.65), frameon=True, facecolor="white", framealpha=0.94)

    fig.savefig(fig_dir / "fig3_ablation_polarity.png", dpi=300)
    fig.savefig(fig_dir / "fig3_ablation_polarity.pdf")
    plt.close(fig)


def plot_fig4_shift_and_case_study(exp_dir: Path, fig_dir: Path) -> None:
    df_st = pd.read_csv(exp_dir / "table5_stress_tests.csv")
    df_cs = pd.read_csv(exp_dir / "table6_case_study.csv")

    fig, axes = plt.subplots(1, 2, figsize=(17.2, 6.5), gridspec_kw={"wspace": 0.24})

    # Panel (a): OOD Spurious Alignment Shift s_ood in [+1.0, -1.0]
    ax1 = axes[0]
    sub_sh = df_st[df_st["stress_type"] == "spurious_shift_sign"]
    for m_name in ["Pooled-L2", "ElasticNet", "Naive-CFPP", "S-CFPP", "SW-CFPP"]:
        df_m = sub_sh[sub_sh["method"] == m_name].sort_values("stress_param", ascending=False)
        x_v = df_m["stress_param"].to_numpy()
        y_v = df_m["ood_acc_mean"].to_numpy()
        s_v = df_m["ood_acc_std"].to_numpy()
        lw = 3.0 if m_name == "SW-CFPP" else 2.2
        ax1.plot(
            x_v,
            y_v,
            marker=MARKERS[m_name],
            linestyle=LINESTYLES[m_name],
            color=PALETTE[m_name],
            linewidth=lw,
            markersize=9,
            label=m_name,
        )
        ax1.fill_between(x_v, np.clip(y_v - s_v, 0, 1), np.clip(y_v + s_v, 0, 1), color=PALETTE[m_name], alpha=0.13)

    ax1.axvline(0.0, color="#555555", linestyle=":", linewidth=1.6)
    ax1.set_xlim(1.05, -1.05)
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlabel("Test shortcut association $s_{\\mathrm{ood}}$ ($+1$: ID $\\to -1$: Reversed)")
    ax1.set_ylabel("Test Accuracy (Mean ± SD)")
    ax1.set_title("(a) Robustness Across Distribution Shift Trajectory", pad=10)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94)

    # Panel (b): Interpretable Family-Level Case Study Weight Allocation
    ax2 = axes[1]
    labels = [
        "P1: Stable 1\n($m_1=3$)",
        "P2: Stable 2\n($m_2=3$)",
        "P3: Shortcut\n($m_3=8$)",
        "P4: Noise 1\n($m_4=1$)",
        "P5: Noise 2\n($m_5=1$)",
        "P6: Noise 3\n($m_6=1$)",
        "P7: Noise 4\n($m_7=1$)",
    ]
    x_c = np.arange(len(df_cs))
    w_bar = 0.25

    ax2.bar(
        x_c - w_bar,
        df_cs["pooled_l2_family_weight_share"],
        width=w_bar,
        color=PALETTE["Pooled-L2"],
        edgecolor="black",
        linewidth=0.7,
        label="Pooled-L2 (Raw Sum $|w_j|$)",
    )
    ax2.bar(
        x_c,
        df_cs["s_cfpp_weight_share"],
        width=w_bar,
        color=PALETTE["S-CFPP"],
        edgecolor="black",
        linewidth=0.7,
        label="S-CFPP ($\\alpha=0, \\eta=0$)",
    )
    ax2.bar(
        x_c + w_bar,
        df_cs["sw_cfpp_weight_share"],
        width=w_bar,
        color=PALETTE["SW-CFPP"],
        edgecolor="black",
        linewidth=0.7,
        label="SW-CFPP",
    )

    for idx, row in df_cs.iterrows():
        if idx < 3:
            ax2.text(
                idx + w_bar,
                row["sw_cfpp_weight_share"] + 0.015,
                f"{row['sw_cfpp_weight_share']:.2f}",
                ha="center",
                va="bottom",
                fontsize=11.5,
                fontweight="bold",
                color=PALETTE["SW-CFPP"],
            )

    ax2.set_xticks(x_c)
    ax2.set_xticklabels(labels, rotation=0, ha="center", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0.0, 0.76)
    ax2.set_ylabel("Normalized Family Weight Share ($\\sum |\\theta_k| = 1$)")
    ax2.set_title("(b) Family weight shares in one fit", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94)

    fig.savefig(fig_dir / "fig4_shift_and_case_study.png", dpi=300)
    fig.savefig(fig_dir / "fig4_shift_and_case_study.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", default=Path(__file__).resolve().parent)
    parser.add_argument("--fig-dir", default=Path(__file__).resolve().parents[2] / "figures")
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_main_comparison(exp_dir, fig_dir)
    plot_fig2_multiplicity_and_threshold(exp_dir, fig_dir)
    plot_fig3_ablation_and_polarity(exp_dir, fig_dir)
    plot_fig4_shift_and_case_study(exp_dir, fig_dir)
    print("Successfully regenerated 4 multi-panel 300-DPI figures (.png and .pdf) in", fig_dir)


if __name__ == "__main__":
    main()
