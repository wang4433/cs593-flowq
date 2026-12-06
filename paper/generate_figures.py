#!/usr/bin/env python3
"""Generate publication-quality figures for the paper from final_results/tables CSVs."""

import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
CSV_RES = REPO_ROOT / "final_results/tables/results.csv"
CSV_PAIR = REPO_ROOT / "final_results/tables/paired_comparisons.csv"
OUT_DIR = PAPER_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BC = "#7F8C8D"
C_DSRL = "#2E86AB"
C_DUAL = "#D1495B"
C_CORR = "#EDAE49"
C_EARLY = "#6C5B7B"


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def get_val(rows, section, domain, task, method, col="success"):
    for r in rows:
        if (r["section"] == section and r["domain"] == domain
                and r["task"] == task and r["method"] == method):
            return float(r[col])
    raise KeyError((section, domain, task, method, col))


def get_pair(rows, section, domain, task, comp):
    for r in rows:
        if (r["section"] == section and r["domain"] == domain
                and r["task"] == task and r["comparison"] == comp):
            return r
    raise KeyError((section, domain, task, comp))


def make_fig_main(res_rows, pair_rows):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.8, 2.75), gridspec_kw={"width_ratios": [1.28, 1.0]}
    )

    tasks = [
        ("Robomimic (state)", "Can (β = 3)", "State\nCan"),
        ("Robomimic (state)", "Lift (β = 3)", "State\nLift"),
        ("Robomimic (state)", "Square (β = 3)", "State\nSquare"),
        ("Robomimic (image)", "Can (β = 0.1)", "Image\nCan"),
        ("Robomimic (image)", "Lift (β = 0.1)", "Image\nLift"),
        ("Robomimic (image)", "Square (β = 0.1)", "Image\nSquare"),
        ("Light (PushT, D4RL)", "PointMaze medium", "Maze\nMed."),
    ]

    x = np.arange(len(tasks))
    w = 0.20

    bc_vals = [get_val(res_rows, "main", d, t, "BC") * 100 for d, t, _ in tasks]
    dsrl_vals = [get_val(res_rows, "main", d, t, "DSRL") * 100 for d, t, _ in tasks]
    dual_vals = [get_val(res_rows, "main", d, t, "Dual") * 100 for d, t, _ in tasks]
    corr_vals = [get_val(res_rows, "main", d, t, "Dual, correction only") * 100 for d, t, _ in tasks]

    ax1.bar(x - 1.5 * w, bc_vals, w, label="BC (frozen)", color=C_BC, edgecolor="white", linewidth=0.4)
    ax1.bar(x - 0.5 * w, dsrl_vals, w, label="DSRL", color=C_DSRL, edgecolor="white", linewidth=0.4)
    ax1.bar(x + 0.5 * w, dual_vals, w, label="Dual RL (ours)", color=C_DUAL, edgecolor="white", linewidth=0.4)
    ax1.bar(x + 1.5 * w, corr_vals, w, label="Dual (corr. only)", color=C_CORR, edgecolor="white", linewidth=0.4, alpha=0.9)

    ax1.axvline(2.5, color="#CCCCCC", linestyle="--", linewidth=0.7)
    ax1.axvline(5.5, color="#CCCCCC", linestyle="--", linewidth=0.7)

    for idx, star in [(3, "*"), (6, "**")]:
        y_top = max(dsrl_vals[idx], dual_vals[idx]) + 2.0
        ax1.text(x[idx] + 0.5 * w, y_top, star, ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color=C_DUAL)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in tasks])
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_ylim(0, 108)
    ax1.yaxis.grid(True, linestyle=":", alpha=0.5)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Held-Out Success Rate (Paired Starts)", fontweight="bold", pad=6)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9, edgecolor="#DDDDDD", handlelength=1.2)

    speed_tasks = [
        ("Robomimic (state)", "Can (β = 3)", "State Can"),
        ("Robomimic (state)", "Lift (β = 3)", "State Lift"),
        ("Robomimic (state)", "Square (β = 3)", "State Square"),
        ("Robomimic (image)", "Can (β = 3)", "Img Can (β=3)"),
        ("Robomimic (image)", "Can (β = 0.1)", "Img Can (β=0.1)"),
        ("Robomimic (image)", "Square (β = 3)", "Img Sq (β=3)"),
        ("Robomimic (image)", "Square (β = 0.1)", "Img Sq (β=0.1)"),
        ("Robomimic (image)", "Lift (β = 0.1)", "Img Lift (β=0.1)"),
    ]

    y = np.arange(len(speed_tasks))[::-1]
    h = 0.36
    d_vs_dsrl, se_vs_dsrl, d_vs_bc, se_vs_bc = [], [], [], []
    for d, t, _ in speed_tasks:
        r1 = get_pair(pair_rows, "main", d, t, "Dual vs DSRL")
        r2 = get_pair(pair_rows, "main", d, t, "Dual vs BC")
        d_vs_dsrl.append(float(r1["steps_diff"]))
        se_vs_dsrl.append(float(r1["steps_se"]))
        d_vs_bc.append(float(r2["steps_diff"]))
        se_vs_bc.append(float(r2["steps_se"]))

    ax2.barh(y + h / 2, d_vs_dsrl, h, xerr=se_vs_dsrl, label="Dual − DSRL",
             color=C_DUAL, edgecolor="white", linewidth=0.4,
             error_kw=dict(ecolor="#333333", lw=0.7, capsize=1.5))
    ax2.barh(y - h / 2, d_vs_bc, h, xerr=se_vs_bc, label="Dual − BC",
             color="#4A4E69", edgecolor="white", linewidth=0.4, alpha=0.85,
             error_kw=dict(ecolor="#333333", lw=0.7, capsize=1.5))

    ax2.axvline(0, color="#222222", linewidth=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, _, lbl in speed_tasks])
    ax2.set_xlabel("Paired Δ Steps to Success (← faster)")
    ax2.set_xlim(-36, 2)
    ax2.xaxis.grid(True, linestyle=":", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Execution Speedup (Mutually Solved)", fontweight="bold", pad=6)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="#DDDDDD", handlelength=1.2)

    plt.tight_layout(w_pad=1.4)
    fig.savefig(OUT_DIR / "fig_main_results.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_diagnostics(res_rows):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.8, 2.55), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    dims = ["dx", "dy", "dz", "rot_x", "rot_y", "rot_z", "grip"]
    bc_spread = [0.0288, 0.0283, 0.0323, 0.0058, 0.0054, 0.0071, 0.0228]
    dsrl_shift = [0.0001, 0.0001, 0.0001, 0.0000, 0.0000, 0.0000, 0.0002]
    dual_shift = [0.0195, 0.0177, 0.0236, 0.0044, 0.0037, 0.0043, 0.0129]

    x = np.arange(len(dims))
    w = 0.26
    ax1.bar(x - w, bc_spread, w, label="BC noise spread", color=C_BC, edgecolor="white", linewidth=0.4)
    ax1.bar(x, dsrl_shift, w, label="DSRL vs. BC (β=3)", color=C_DSRL, edgecolor="white", linewidth=0.4)
    ax1.bar(x + w, dual_shift, w, label="Dual vs. BC (β=3)", color=C_DUAL, edgecolor="white", linewidth=0.4)

    ax1.annotate("DSRL ≈ 0.0001\n(pinned at prior)", xy=(2, 0.0006), xytext=(3.15, 0.0165),
                 fontsize=7.3, color=C_DSRL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_DSRL, lw=0.8))

    ax1.set_xticks(x)
    ax1.set_xticklabels(dims)
    ax1.set_ylabel("Mean |Δ Action| (norm. [-1, 1])")
    ax1.set_ylim(0, 0.038)
    ax1.yaxis.grid(True, linestyle=":", alpha=0.5)
    ax1.set_axisbelow(True)
    ax1.set_title(r"(a) Image Can Action Sensitivity ($\beta=3$)", fontweight="bold", pad=6)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="#DDDDDD", handlelength=1.2)

    abl_tasks = [
        ("Robomimic (state)", "Can (β = 3)", "State\nCan"),
        ("Robomimic (state)", "Lift (β = 3)", "State\nLift"),
        ("Robomimic (state)", "Square (β = 3)", "State\nSquare"),
        ("Light (PushT, D4RL)", "PointMaze medium", "Maze\nMed."),
    ]

    x2 = np.arange(len(abl_tasks))
    w2 = 0.25
    dsrl_a = [get_val(res_rows, "appendix A", d, t, "DSRL") * 100 for d, t, _ in abl_tasks]
    early_a = [get_val(res_rows, "appendix A", d, t, "Earlier dual") * 100 for d, t, _ in abl_tasks]
    dual_a = [get_val(res_rows, "appendix A", d, t, "Dual") * 100 for d, t, _ in abl_tasks]

    ax2.bar(x2 - w2, dsrl_a, w2, label="DSRL", color=C_DSRL, edgecolor="white", linewidth=0.4)
    ax2.bar(x2, early_a, w2, label="Earlier Dual (prior z)", color=C_EARLY, edgecolor="white", linewidth=0.4)
    ax2.bar(x2 + w2, dual_a, w2, label="Dual (actor z, ours)", color=C_DUAL, edgecolor="white", linewidth=0.4)

    ax2.text(x2[1] + w2, dual_a[1] + 1.8, "***", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_DUAL)
    ax2.text(x2[3] + w2, dual_a[3] + 1.8, "***", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_DUAL)
    ax2.text(x2[0], early_a[0] + 1.8, "**", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_EARLY)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, _, lbl in abl_tasks])
    ax2.set_ylabel("Success Rate (%)")
    ax2.set_ylim(0, 96)
    ax2.yaxis.grid(True, linestyle=":", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.set_title(r"(b) Candidate Noise ($z \sim \pi_\omega$ vs. $\mathcal{N}(0,I)$)", fontweight="bold", pad=6)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="#DDDDDD", handlelength=1.2)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    res_rows = load_csv(CSV_RES)
    pair_rows = load_csv(CSV_PAIR)
    make_fig_main(res_rows, pair_rows)
    make_fig_diagnostics(res_rows)
    print("Generated figures in", OUT_DIR)
