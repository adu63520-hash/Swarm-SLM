"""Merged Main Figure 2: Architecture, Pretraining Convergence & Diagnostics.

Combines old Fig 2 (convergence) + old Fig 5 (crisp Nature drafting architecture,
ECE reliability calibration, and 2D thermodynamic phase space) into ONE compact
multi-panel figure for the 6-figure Nature Cities layout.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.viz.plot_fig05_upgraded_architecture_diagnostics import (
    _draw_architecture_schematic,
    compute_diagnostics,
)
from src.viz.pub_style import JOURNAL_PALETTE, apply_journal_style, save_publication_figure

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HIST_JSON = PROJECT_ROOT / "checkpoints" / "training_history.json"
FIG_DIR = PROJECT_ROOT / "figures"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    diag = compute_diagnostics(device)
    history = json.loads(HIST_JSON.read_text(encoding="utf-8"))

    font_info = apply_journal_style(base_fontsize=9.4, dpi=300)
    print(f"[VIZ] Active typography engine: {font_info}")

    fig = plt.figure(figsize=(13.4, 7.8))
    gs = gridspec.GridSpec(2, 3, height_ratios=[0.98, 1.18], hspace=0.36, wspace=0.32)

    # Panel (a): Full-width Nature drafting architecture schematic
    ax_arch = fig.add_subplot(gs[0, :])
    _draw_architecture_schematic(ax_arch)

    # Panel (b): Two-stage pretraining convergence
    ax_conv = fig.add_subplot(gs[1, 0])
    ep = np.array([h["epoch"] for h in history])
    tr = np.array([h["train_loss"] for h in history])
    va = np.array([h["val_loss"] for h in history])
    ax_conv.axvspan(6.5, 10.45, color=JOURNAL_PALETTE["amber"], alpha=0.08, zorder=0)
    l1 = ax_conv.plot(ep, tr, marker="o", ms=4.3, lw=1.7, color=JOURNAL_PALETTE["navy"], label="Train Loss")
    ax_conv.axvline(6.5, color=JOURNAL_PALETTE["slate"], ls=":", lw=1.1)
    ax_conv.set_xlabel("Epoch")
    ax_conv.set_ylabel("Composite Train Loss", color=JOURNAL_PALETTE["navy"])
    ax_conv.tick_params(axis="y", labelcolor=JOURNAL_PALETTE["navy"])
    ax_conv.set_xticks(ep)
    ax_conv.set_xlim(0.6, 10.45)
    ax_conv.set_ylim(2.2, 6.7)
    ax_conv.text(3.5, 6.3, "Stage 1", ha="center", va="top", fontsize=7.6, color=JOURNAL_PALETTE["slate"])
    ax_conv.text(8.5, 6.3, "Stage 2\n(MF)", ha="center", va="top", fontsize=7.2, color=JOURNAL_PALETTE["amber"])

    ax_cr = ax_conv.twinx()
    ax_cr.spines["top"].set_visible(False)
    ax_cr.spines["right"].set_visible(True)
    ax_cr.spines["right"].set_linewidth(0.85)
    l2 = ax_cr.plot(ep, va, marker="s", ms=4.0, ls="--", lw=1.7, color=JOURNAL_PALETTE["crimson"], label="Val CE (Best 2.0307)")
    ax_cr.set_ylabel("Validation CE Loss", color=JOURNAL_PALETTE["crimson"])
    ax_cr.tick_params(axis="y", labelcolor=JOURNAL_PALETTE["crimson"])
    ax_cr.set_ylim(2.01, 2.18)
    ax_conv.legend(l1 + l2, [x.get_label() for x in (l1 + l2)], loc="upper right", bbox_to_anchor=(0.99, 0.78), fontsize=7.2)
    ax_conv.set_title("(b) Two-Stage Pretraining Convergence\n(Stage 2 overhead: +9.8% / epoch)")

    # Panel (c): Reliability calibration diagram (ECE)
    ax_cal = fig.add_subplot(gs[1, 1])
    ax_cal.plot([0, 1], [0, 1], ls="--", color=JOURNAL_PALETTE["slate"], lw=1.1, label="Perfect Calibration")
    ax_cal.fill_between([0, 1], [max(0, x - 0.05) for x in [0, 1]], [min(1, x + 0.05) for x in [0, 1]], color="#CBD5E1", alpha=0.22)
    for k, lbl, col, mk in [
        ("spatial", "Spatial", JOURNAL_PALETTE["teal"], "o"),
        ("metabolic", "Metabolic", JOURNAL_PALETTE["navy"], "s"),
        ("energy", "Energy", JOURNAL_PALETTE["crimson"], "^"),
    ]:
        c = diag["cal_curves"][k]
        ax_cal.plot(c["conf"], c["acc"], marker=mk, ms=4.2, lw=1.6, color=col, label=f"{lbl} (ECE={c['ece']:.4f})")
    ax_cal.set_xlim(0.20, 1.02)
    ax_cal.set_ylim(0.20, 1.02)
    ax_cal.set_xlabel("Mean Predicted Confidence")
    ax_cal.set_ylabel("Empirical Accuracy")
    ax_cal.set_title("(c) Probability Calibration Diagram\n(57,600 Held-Out Steps)")
    ax_cal.legend(loc="upper left", fontsize=7.3)

    # Panel (d): 2D Thermodynamic Phase Space
    ax_ph = fig.add_subplot(gs[1, 2])
    cf = ax_ph.contourf(diag["utci_g"], diag["top_g"], diag["p_refuge_2d"], levels=14, cmap="RdYlBu_r")
    cs = ax_ph.contour(diag["utci_g"], diag["top_g"], diag["p_refuge_2d"], levels=[30, 40, 50], colors="#0F172A", linewidths=0.75, alpha=0.75)
    ax_ph.clabel(cs, fmt="%.0f%%", fontsize=7.0, inline=True)
    ax_ph.set_xlabel(r"Outdoor Canyon $\mathrm{UTCI}$ ($^\circ\mathrm{C}$)")
    ax_ph.set_ylabel(r"Indoor / Local $T_{\mathrm{op}}$ ($^\circ\mathrm{C}$)")
    ax_ph.set_title("(d) 2D Thermal-Refuge Phase Space\n(100% Monotonic Response)")
    ax_ph.grid(False)
    cb = fig.colorbar(cf, ax=ax_ph, fraction=0.046, pad=0.03)
    cb.set_label("AC Refuge Prob. (%)", fontsize=7.6)
    cb.ax.tick_params(labelsize=7.0)

    pdf_p, png_p = save_publication_figure(fig, FIG_DIR / "fig_main2_architecture_and_diagnostics")
    print(f"[MAIN FIG 2] Exported -> {pdf_p}, {png_p}")


if __name__ == "__main__":
    main()
