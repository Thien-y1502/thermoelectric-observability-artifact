"""Standalone V2 figure script for 37_J47_Thermoelectric_Observability/fig5."""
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


def build_fig5(grid_rows: List[Dict[str, str]]) -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=9.0)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.25), gridspec_kw={"wspace": 0.14})

    k0_vals = sorted({float(r["k0"]) for r in grid_rows})
    a_vals = sorted({float(r["a"]) for r in grid_rows})
    mat_fix = np.zeros((len(a_vals), len(k0_vals)), dtype=float)
    mat_gui = np.zeros((len(a_vals), len(k0_vals)), dtype=float)
    by_coord = {(float(r["k0"]), float(r["a"])): r for r in grid_rows}
    for iy, av in enumerate(a_vals):
        for ix, kv in enumerate(k0_vals):
            mat_fix[iy, ix] = float(by_coord[(kv, av)]["smin_fixed"]) * 1e3
            mat_gui[iy, ix] = float(by_coord[(kv, av)]["smin_guided"]) * 1e3

    vmin, vmax = 2.0, 22.0
    for ax, mat, title in [
        (ax_a, mat_fix, r"(a) Fixed Current Pair $(0.25, 1.00)$"),
        (ax_b, mat_gui, r"(b) Guided Current Pair $(0.10, 1.25)$"),
    ]:
        im = ax.imshow(mat, origin="lower", cmap="viridis", aspect="auto", vmin=vmin, vmax=vmax)
        for iy in range(len(a_vals)):
            for ix in range(len(k0_vals)):
                val = mat[iy, ix]
                txt_col = "white" if val < 13.5 else qk.OI["black"]
                ax.text(ix, iy, f"{val:.1f}", ha="center", va="center", fontsize=8.5, color=txt_col, fontweight="bold")
        ax.set_xticks(range(len(k0_vals)))
        ax.set_xticklabels([f"{v:.2f}" if round(v, 3) not in (0.875, 1.125) else f"{v:.3f}" for v in k0_vals], fontsize=8.6)
        ax.set_yticks(range(len(a_vals)))
        ax.set_yticklabels([f"{v:.2f}" for v in a_vals], fontsize=8.6)
        ax.set_xlabel(r"Thermal conductivity $k_0$", fontsize=9.5)
        ax.set_title(title, fontsize=10.0, pad=7)

    ax_a.set_ylabel(r"Seebeck slope $a$", fontsize=9.5)
    ax_b.set_yticklabels([])
    cbar = fig.colorbar(im, ax=[ax_a, ax_b], pad=0.025, fraction=0.032)
    cbar.set_label(r"$\sigma_{\min}(S_{2V}) \times 10^3$ (all cells rank 2)", fontsize=9.0)
    cbar.ax.tick_params(labelsize=8.5)

    fig.subplots_adjust(left=0.08, right=0.87, top=0.88, bottom=0.18)
    qk.export_figure(
        fig,
        FIG_DIR / "fig5",
        "fig5",
        overleaf_pdf=OVERLEAF_DIR / "fig5.pdf",
        source_csvs=[GRID_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Complete 25-point nonlinear sensitivity singular values comparing fixed and guided two-current pairs.",
    )
    plt.close(fig)


if __name__ == "__main__":
    build_fig5(load_csv(GRID_CSV))
