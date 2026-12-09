"""Standalone V2 figure script for 37_J47_Thermoelectric_Observability/fig4."""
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


def build_fig4(real_rows: List[Dict[str, str]]) -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=9.0)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.20), gridspec_kw={"wspace": 0.28})

    props = [r"Seebeck $\alpha(T)$", r"Resistivity $\rho(T)$", r"Conductivity $\kappa(T)$"]
    deg1_mean = [float(r["deg1_mean"]) for r in real_rows]
    deg3_mean = [float(r["deg3_mean"]) for r in real_rows]
    deg1_med = [float(r["deg1_median"]) for r in real_rows]
    deg3_med = [float(r["deg3_median"]) for r in real_rows]

    x = np.arange(len(props), dtype=float)
    w = 0.34
    b1 = ax_a.bar(x - w / 2, deg1_mean, width=w, color=qk.OI["blue"], edgecolor="white", linewidth=0.8, label="Degree 1 (linear)")
    b2 = ax_a.bar(x + w / 2, deg3_mean, width=w, color=qk.OI["orange"], edgecolor="white", linewidth=0.8, label="Degree 3 (cubic)")
    ax_a.set_yscale("log")
    for rect, col in list(zip(b1, [qk.OI["blue"]] * 3)) + list(zip(b2, [qk.OI["orange"]] * 3)):
        h = rect.get_height()
        ax_a.text(rect.get_x() + rect.get_width() / 2, h * 1.15, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, color=col, fontweight="bold")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(props, fontsize=8.9)
    ax_a.set_ylabel("Mean relative RMSE (log scale)", fontsize=9.5)
    ax_a.set_ylim(0.08, 22.0)
    ax_a.set_title("(a) Mean Constitutive Holdout Error (Tail Failures)", fontsize=10.0, pad=7)
    qk.style_axes(ax_a, grid="")
    ax_a.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
    ax_a.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=9.0)

    # Panel (b): Median relative RMSE
    m1 = ax_b.bar(x - w / 2, deg1_med, width=w, color=qk.OI["blue"], edgecolor="white", linewidth=0.8, label="Degree 1 (linear)")
    m2 = ax_b.bar(x + w / 2, deg3_med, width=w, color=qk.OI["orange"], edgecolor="white", linewidth=0.8, label="Degree 3 (cubic)")
    for rect, col in list(zip(m1, [qk.OI["blue"]] * 3)) + list(zip(m2, [qk.OI["orange"]] * 3)):
        h = rect.get_height()
        ax_b.text(rect.get_x() + rect.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, color=col, fontweight="bold")

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(props, fontsize=8.9)
    ax_b.set_ylabel("Median relative RMSE", fontsize=9.5)
    ax_b.set_ylim(0, 0.21)
    ax_b.set_title("(b) Median Holdout Error (Typical Material Fit)", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="")
    ax_b.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=9.0)

    fig.subplots_adjust(left=0.08, right=0.985, top=0.88, bottom=0.17)
    qk.export_figure(
        fig,
        FIG_DIR / "fig4",
        "fig4",
        overleaf_pdf=OVERLEAF_DIR / "fig4.pdf",
        source_csvs=[REAL_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Mean vs median relative extrapolation RMSE across 177 digitized teMatDb material records (70% fit / 30% holdout).",
    )
    plt.close(fig)


if __name__ == "__main__":
    build_fig4(load_csv(REAL_CSV))
