from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
STUDIO_DIR = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

import q1_figure_kit as qk  # noqa: E402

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

    qk.ortho_callout(
        ax_b,
        "2.16x local conditioning gain\n" + r"(both rank 2; 1-V rank $\leq$ 1)",
        xy=(0.95, 0.0044),
        xytext=(0.14, 0.0046),
        color=qk.OI["blue"],
        mode="hv",
        fontsize=8.5,
        bold=False,
    )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(pairs, fontsize=9.0)
    ax_b.set_ylabel(r"Minimum $\sigma_{\min}(S_{2V})$ (25-point grid)", fontsize=9.5)
    ax_b.set_ylim(0, 0.0063)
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


def build_fig3(ood_rows: List[Dict[str, str]]) -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=9.0)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.25), gridspec_kw={"wspace": 0.28})

    names_a = ["One-current\nV, T", "Guided\n2-V", "Fixed\n2-V", "One-V\nridge"]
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

    qk.ortho_callout(
        ax_a,
        "Thermal channel leads\n2-V schemes in OOD RMSE",
        xy=(0.0, 0.0132),
        xytext=(1.15, 0.14),
        color=qk.OI["green"],
        mode="hv",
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

    # Panel (b): Coordinatewise decomposition (Fixed 2-V, One-current V-T, Voltage ridge)
    coord_rows = [ood_rows[2], ood_rows[0], ood_rows[3]]
    labels_b = ["One-current V, T", "Fixed 2-V", "Voltage ridge"]
    cols_b = [qk.OI["green"], qk.OI["orange"], qk.OI["purple"]]
    xb = np.arange(2, dtype=float)
    w = 0.25
    for idx, (row, lbl, col) in enumerate(zip(coord_rows, labels_b, cols_b)):
        vals = [float(row["k0_rmse"]), float(row["a_rmse"])]
        off = (idx - 1) * w
        bars = ax_b.bar(xb + off, vals, width=w, color=col, edgecolor="white", linewidth=0.8, label=lbl)
        for rect in bars:
            h = rect.get_height()
            ax_b.text(rect.get_x() + rect.get_width() / 2, h * 1.18, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5, color=col, fontweight="bold")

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
        source_csvs=[OOD_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Pooled and coordinatewise out-of-distribution RMSE across 40 truth/seed cases comparing T/V, 2-V, and ridge.",
    )
    plt.close(fig)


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

    fig.set_size_inches(preset["width_2col"], 3.35)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.80, bottom=0.17)
    qk.place_top_legend(fig, ncol=2, y=0.895, fontsize=9.0, top_margin=0.80)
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

    handles_b, labels_b = ax_b.get_legend_handles_labels()
    fig.set_size_inches(preset["width_2col"], 3.45)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.77, bottom=0.18)
    qk.place_top_legend(fig, handles=handles_b, labels=labels_b, ncol=2, y=0.875, fontsize=9.0, top_margin=0.77)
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


def main() -> None:
    build_fig2(load_csv(ASYM_CSV))
    build_fig3(load_csv(OOD_CSV))
    build_fig4(load_csv(REAL_CSV))
    build_fig5(load_csv(GRID_CSV))
    build_fig6(load_csv(TRUTH_CSV))
    print("Generated fig2..fig6 for 37_J47 cleanly.")


if __name__ == "__main__":
    main()
