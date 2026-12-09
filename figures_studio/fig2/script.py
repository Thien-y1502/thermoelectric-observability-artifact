"""Standalone V2 figure script for 37_J47_Thermoelectric_Observability/fig2."""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[2]
STUDIO_DIR = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

import q1_figure_kit as qk

EXP_DIR = PAPER_DIR / "experiments" / "results"
FIG_DIR = PAPER_DIR / "figures_studio"
OVERLEAF_DIR = PAPER_DIR / "overleaf_package"

ASYM_CSV = EXP_DIR / "frozen_asym_ratios.csv"
OOD_CSV = EXP_DIR / "frozen_te_ood_summary.csv"
REAL_CSV = EXP_DIR / "frozen_te_real_holdout.csv"
GRID_CSV = EXP_DIR / "frozen_te_grid_25.csv"
TRUTH_CSV = EXP_DIR / "frozen_te_ood_by_truth.csv"


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_fig2(asym_rows: List[Dict[str, str]]) -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=9.0)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.15), gridspec_kw={"wspace": 0.28})

    j2_vals = [float(r["j2"]) for r in asym_rows]
    ratios = [float(r["det_ratio"]) for r in asym_rows]
    ax_a.semilogx(j2_vals, ratios, color=qk.OI["blue"], marker="o", markersize=6.2, linewidth=1.8, label="Numerical / leading ratio")
    ax_a.axhline(1.0, color=qk.OI["green"], linestyle="--", linewidth=1.25, label="Asymptotic limit (1.0)")

    lbl_offsets = [(0.0, -0.022), (0.0, -0.024), (0.0, -0.024), (-0.0052, -0.005)]
    for j2, rat, (dx, dy) in zip(j2_vals, ratios, lbl_offsets):
        ax_a.text(j2 + dx, rat + dy, f"{rat:.4f}", ha="center", va="center", fontsize=8.6, color=qk.OI["blue"], fontweight="bold")

    ax_a.set_xticks(j2_vals)
    ax_a.set_xticklabels([f"{v:.3f}" for v in j2_vals], fontsize=8.8)
    ax_a.minorticks_off()
    ax_a.set_xlabel(r"Larger imposed current $J_2$ (dimensionless)", fontsize=9.5)
    ax_a.set_ylabel(r"$\det S_{\mathrm{num}} / \det S_{\mathrm{lead}}$", fontsize=9.5)
    ax_a.set_xlim(1.6e-3, 2.5e-2)
    ax_a.set_ylim(0.79, 1.03)
    ax_a.set_title("(a) Small-Current Determinant Convergence", fontsize=10.0, pad=7)
    qk.style_axes(ax_a, grid="major")

    # Panel (b): Worst recorded sigma_min over 25-point nonlinear grid
    pairs = ["Fixed pair\n(0.25, 1.00)", "Guided pair\n(0.10, 1.25)"]
    smins = [0.0023834, 0.0051480]
    cols = [qk.OI["orange"], qk.OI["blue"]]
    xb = np.arange(len(pairs), dtype=float)
    bars = ax_b.bar(xb, smins, width=0.46, color=cols, edgecolor="white", linewidth=0.9)
    for rect, col in zip(bars, cols):
        h = rect.get_height()
        ax_b.text(rect.get_x() + rect.get_width() / 2, h + 0.00018, f"{h:.6f}", ha="center", va="bottom", fontsize=8.8, color=col, fontweight="bold")

    qk.add_clean_lateral_callout(
        ax_b,
        xy=(0.77, 0.00510),
        xytext=(-0.34, 0.00545),
        text=r"$2.16\times$ local conditioning gain" + "\n" + r"(both rank $2$; 1-V rank $\leq 1$)",
        color=qk.OI["blue"],
        side="right",
        shrinkB=6.0,
        fontsize=8.5,
        bold=False,
    )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(pairs, fontsize=9.0)
    ax_b.set_xlim(-0.48, 1.48)
    ax_b.set_ylabel(r"Minimum $\sigma_{\min}(S_{2V})$ (25-point grid)", fontsize=9.5)
    ax_b.set_ylim(0, 0.0065)
    ax_b.set_title("(b) Nonlinear Two-Voltage Conditioning Floor", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="")
    ax_b.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)

    fig.set_size_inches(preset["width_2col"], 3.35)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.80, bottom=0.18)
    qk.place_top_legend(fig, ncol=2, y=0.895, fontsize=9.0, top_margin=0.80)
    qk.export_figure(
        fig,
        FIG_DIR / "fig2",
        "fig2",
        overleaf_pdf=OVERLEAF_DIR / "fig2.pdf",
        source_csvs=[ASYM_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Small-current determinant ratio convergence and 25-point nonlinear grid conditioning floor.",
    )
    plt.close(fig)

if __name__ == "__main__":
    build_fig2(load_csv(ASYM_CSV))
