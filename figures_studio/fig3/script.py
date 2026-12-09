"""Standalone V2 figure script for 37_J47_Thermoelectric_Observability/fig3."""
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


def build_fig3(ood_rows: List[Dict[str, str]]) -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=9.0)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.25), gridspec_kw={"wspace": 0.28})

    names_a = ["One-current\nV, T", "Guided\n2-V", "Fixed\n2-V", "Voltage\nridge"]
    pooled = [
        float(ood_rows[2]["pooled_rmse"]),
        float(ood_rows[1]["pooled_rmse"]),
        float(ood_rows[0]["pooled_rmse"]),
        float(ood_rows[3]["pooled_rmse"]),
    ]
    cols_a = [qk.OI["green"], qk.OI["blue"], qk.OI["orange"], qk.OI["purple"]]
    leg_names_a = ["One-current V, T", "Guided 2-V", "Fixed 2-V", "Voltage ridge"]
    xa = np.arange(len(names_a), dtype=float)
    bars_a = ax_a.bar(xa, pooled, width=0.52, color=cols_a, edgecolor="white", linewidth=0.9)
    for rect, lnm in zip(bars_a, leg_names_a):
        rect.set_label(lnm)
    ax_a.set_yscale("log")
    for rect, col in zip(bars_a, cols_a):
        h = rect.get_height()
        ax_a.text(rect.get_x() + rect.get_width() / 2, h * 1.18, f"{h:.4f}", ha="center", va="bottom", fontsize=8.6, color=col, fontweight="bold")

    qk.add_clean_lateral_callout(
        ax_a,
        xy=(0.0, 0.0115),
        xytext=(0.45, 0.175),
        text="Thermal channel leads\n2-V schemes in OOD RMSE",
        color=qk.OI["green"],
        side="right",
        shrinkB=6.0,
        fontsize=8.5,
        bold=False,
    )

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(names_a, fontsize=8.8)
    ax_a.set_ylabel("OOD parameter RMSE (log scale)", fontsize=9.5)
    ax_a.set_ylim(0.003, 0.55)
    ax_a.set_title("(a) Pooled OOD Error (40 Truth/Seed Cases)", fontsize=10.0, pad=7)
    qk.style_axes(ax_a, grid="")
    ax_a.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)

    # Panel (b): Coordinatewise decomposition (all 4 methods matching Panel a; Guided 2-V pooled from TRUTH_CSV)
    truth_rows = load_csv(TRUTH_CSV)
    guided_k0 = float(np.sqrt(np.mean([float(r["rmse_k0"]) ** 2 for r in truth_rows if r["strategy"] == "Guided two voltage"])))
    guided_a = float(np.sqrt(np.mean([float(r["rmse_a"]) ** 2 for r in truth_rows if r["strategy"] == "Guided two voltage"])))
    coord_vals = [
        (float(ood_rows[2]["k0_rmse"]), float(ood_rows[2]["a_rmse"])),
        (guided_k0, guided_a),
        (float(ood_rows[0]["k0_rmse"]), float(ood_rows[0]["a_rmse"])),
        (float(ood_rows[3]["k0_rmse"]), float(ood_rows[3]["a_rmse"])),
    ]
    labels_b = ["One-current V, T", "Guided 2-V", "Fixed 2-V", "Voltage ridge"]
    cols_b = [qk.OI["green"], qk.OI["blue"], qk.OI["orange"], qk.OI["purple"]]
    xb = np.arange(2, dtype=float)
    w = 0.195
    for idx, (vals, lbl, col) in enumerate(zip(coord_vals, labels_b, cols_b)):
        off = (idx - 1.5) * w
        bars = ax_b.bar(xb + off, vals, width=w, color=col, edgecolor="white", linewidth=0.75, label=lbl)
        for rect in bars:
            h = rect.get_height()
            y_mult = 1.52 if idx in (1, 3) else 1.15
            ax_b.text(rect.get_x() + rect.get_width() / 2, h * y_mult, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5, color=col, fontweight="bold")

    ax_b.set_yscale("log")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([r"Conductivity $\mathrm{RMSE}(k_0)$", r"Seebeck slope $\mathrm{RMSE}(a)$"], fontsize=9.0)
    ax_b.set_ylabel("Coordinatewise OOD RMSE (log scale)", fontsize=9.5)
    ax_b.set_ylim(0.0005, 0.95)
    ax_b.set_title(r"(b) $k_0$ Error Drives the Modality Gap", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="")
    ax_b.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)

    handles_a, labels_a = ax_a.get_legend_handles_labels()
    fig.set_size_inches(preset["width_2col"], 3.40)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.18)
    qk.place_top_legend(fig, handles=handles_a, labels=labels_a, ncol=4, y=0.895, fontsize=9.0, top_margin=0.80)
    qk.export_figure(
        fig,
        FIG_DIR / "fig3",
        "fig3",
        overleaf_pdf=OVERLEAF_DIR / "fig3.pdf",
        source_csvs=[OOD_CSV, TRUTH_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Pooled and coordinatewise out-of-distribution RMSE across 40 truth/seed cases comparing T/V, 2-V, and ridge.",
    )
    plt.close(fig)

if __name__ == "__main__":
    build_fig3(load_csv(OOD_CSV))
