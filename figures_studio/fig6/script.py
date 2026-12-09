"""Standalone V2 figure script for 37_J47_Thermoelectric_Observability/fig6."""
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


def build_fig6(truth_rows: List[Dict[str, str]]) -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=9.0)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.25), gridspec_kw={"wspace": 0.28})

    settings = [0, 1, 2, 3]
    by_ts = {(int(r["truth_setting"]), r["strategy"]): r for r in truth_rows}

    strats_a = [
        ("One-current V-T", "One-current V, T", qk.OI["green"], "D"),
        ("Guided two voltage", "Guided 2-V", qk.OI["blue"], "o"),
        ("Fixed two voltage", "Fixed 2-V", qk.OI["orange"], "s"),
    ]
    xa = np.arange(len(settings), dtype=float)
    w = 0.27
    for idx, (s_key, label, col, _mkr) in enumerate(strats_a):
        vals = [1e3 * float(by_ts[(s, s_key)]["pooled_rmse"]) for s in settings]
        off = (idx - 1) * w
        bars = ax_a.bar(xa + off, vals, width=w, color=col, edgecolor="white", linewidth=0.8, label=label)
        for j_s, rect in enumerate(bars):
            h = rect.get_height()
            ax_a.text(rect.get_x() + rect.get_width() / 2, h + 0.65, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, color=col, fontweight="bold")

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([f"Setting {s}\n(n = 10)" for s in settings], fontsize=8.8)
    ax_a.set_ylabel(r"Pooled parameter RMSE ($\times 10^3$)", fontsize=9.5)
    ax_a.set_ylim(0, 39.0)
    ax_a.set_title("(a) Pooled RMSE by Truth Setting (Rank-2 Methods)", fontsize=10.0, pad=7)
    qk.style_axes(ax_a, grid="")
    ax_a.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
    ax_a.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=9.0)

    # Panel (b): Log-scale k0 RMSE including underdetermined voltage ridge
    strats_b = [
        ("One-current V-T", "One-current V, T", qk.OI["green"], "D", "-"),
        ("Guided two voltage", "Guided 2-V", qk.OI["blue"], "o", "--"),
        ("Fixed two voltage", "Fixed 2-V", qk.OI["orange"], "s", "-."),
        ("Voltage-only ridge", r"Voltage ridge (rank $\leq$ 1)", qk.OI["purple"], "^", ":"),
    ]
    for s_key, label, col, mkr, ls in strats_b:
        vals = [float(by_ts[(s, s_key)]["rmse_k0"]) for s in settings]
        ax_b.semilogy(xa, vals, color=col, linestyle=ls, marker=mkr, markersize=5.8, linewidth=1.6, label=label)

    ax_b.set_xticks(xa)
    ax_b.set_xticklabels([f"Setting {s}" for s in settings], fontsize=9.0)
    ax_b.set_ylabel(r"Conductivity $\mathrm{RMSE}(k_0)$ (log scale)", fontsize=9.5)
    ax_b.set_ylim(0.0015, 4.2)
    ax_b.set_title(r"(b) Conductivity $k_0$ Recovery Across Settings", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="major")
    ax_b.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=8.6, columnspacing=0.9, handlelength=1.8, handletextpad=0.45)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.19)
    qk.export_figure(
        fig,
        FIG_DIR / "fig6",
        "fig6",
        overleaf_pdf=OVERLEAF_DIR / "fig6.pdf",
        source_csvs=[TRUTH_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Disaggregated OOD parameter errors across 4 held-out truth settings (10 seeds per setting).",
    )
    plt.close(fig)


if __name__ == "__main__":
    build_fig6(load_csv(TRUTH_CSV))
