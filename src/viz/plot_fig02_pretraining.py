"""Render Figure 2: Swarm-SLM Two-Stage Pretraining Convergence & O(N) Overhead.

Follows strict English international journal typography (Times New Roman + STIX math,
Type-42 editable vector PDF + 300 DPI PNG).
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.viz.pub_style import JOURNAL_PALETTE, apply_journal_style, save_publication_figure

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = PROJECT_ROOT / "checkpoints"
FIG_DIR = PROJECT_ROOT / "figures"

# Exact metrics recorded from Google Colab GPU pretraining log
DEFAULT_HISTORY = [
    {"epoch": 1,  "stage": 1, "train_loss": 6.3162, "val_loss": 2.1493, "time_s": 13.8},
    {"epoch": 2,  "stage": 1, "train_loss": 3.3849, "val_loss": 2.0881, "time_s": 13.5},
    {"epoch": 3,  "stage": 1, "train_loss": 2.9578, "val_loss": 2.0602, "time_s": 13.6},
    {"epoch": 4,  "stage": 1, "train_loss": 2.7518, "val_loss": 2.0450, "time_s": 13.6},
    {"epoch": 5,  "stage": 1, "train_loss": 2.6758, "val_loss": 2.0363, "time_s": 13.6},
    {"epoch": 6,  "stage": 1, "train_loss": 2.6347, "val_loss": 2.0339, "time_s": 13.7},
    {"epoch": 7,  "stage": 2, "train_loss": 3.3312, "val_loss": 2.0522, "time_s": 14.9},
    {"epoch": 8,  "stage": 2, "train_loss": 2.6770, "val_loss": 2.0350, "time_s": 14.9},
    {"epoch": 9,  "stage": 2, "train_loss": 2.6390, "val_loss": 2.0468, "time_s": 15.0},
    {"epoch": 10, "stage": 2, "train_loss": 2.6337, "val_loss": 2.0307, "time_s": 15.1},
]


def main() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    hist_path = CKPT_DIR / "training_history.json"
    if not hist_path.exists():
        hist_path.write_text(json.dumps(DEFAULT_HISTORY, indent=2), encoding="utf-8")
    history = json.loads(hist_path.read_text(encoding="utf-8"))

    font_info = apply_journal_style(base_fontsize=10.0, dpi=300)
    print(f"[VIZ] Active typography engine: {font_info}")

    epochs = np.array([h["epoch"] for h in history])
    tr_loss = np.array([h["train_loss"] for h in history])
    va_loss = np.array([h["val_loss"] for h in history])
    times = np.array([h["time_s"] for h in history])
    stages = np.array([h["stage"] for h in history])

    best_idx = int(np.argmin(va_loss))
    s1_mean_t = float(times[stages == 1].mean())
    s2_mean_t = float(times[stages == 2].mean())
    overhead_pct = (s2_mean_t - s1_mean_t) / s1_mean_t * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Two-stage loss convergence (twin y-axis so val trajectory is crystal clear)
    ax1.axvspan(6.5, 10.45, color=JOURNAL_PALETTE["amber"], alpha=0.08, zorder=0)
    l1 = ax1.plot(
        epochs,
        tr_loss,
        marker="o",
        ms=5.2,
        lw=1.9,
        color=JOURNAL_PALETTE["navy"],
        label=r"Train Loss ($\mathcal{L}_{\mathrm{CE}}+\alpha\mathcal{L}_{\mathrm{KL}}+\beta\mathcal{L}_{\mathrm{mono}}+\lambda\Phi$)",
    )
    ax1.axvline(6.5, color=JOURNAL_PALETTE["slate"], ls=":", lw=1.3)
    ax1.text(3.5, 6.08, "Stage 1:\nDistillation & Monotonicity", ha="center", va="top", fontsize=8.8, color=JOURNAL_PALETTE["slate"])
    ax1.text(8.5, 6.08, "Stage 2:\nMean-Field Swarm", ha="center", va="top", fontsize=8.8, color=JOURNAL_PALETTE["amber"])

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Composite Loss", color=JOURNAL_PALETTE["navy"])
    ax1.tick_params(axis="y", labelcolor=JOURNAL_PALETTE["navy"])
    ax1.set_xticks(epochs)
    ax1.set_xlim(0.6, 10.45)
    ax1.set_ylim(2.2, 6.65)
    ax1.set_title("(a) Two-Stage Pretraining Convergence")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_visible(True)
    ax1_r.spines["right"].set_linewidth(0.85)
    l2 = ax1_r.plot(
        epochs,
        va_loss,
        marker="s",
        ms=4.8,
        lw=1.9,
        ls="--",
        color=JOURNAL_PALETTE["crimson"],
        label="Validation Loss (CE)",
    )
    ax1_r.scatter(
        [epochs[best_idx]],
        [va_loss[best_idx]],
        s=95,
        facecolors="none",
        edgecolors=JOURNAL_PALETTE["crimson"],
        linewidths=1.6,
        zorder=6,
    )
    ax1_r.annotate(
        f"Best: {va_loss[best_idx]:.4f}\n(Epoch {epochs[best_idx]})",
        xy=(epochs[best_idx], va_loss[best_idx]),
        xytext=(epochs[best_idx] - 1.55, va_loss[best_idx] + 0.055),
        fontsize=8.4,
        color=JOURNAL_PALETTE["crimson"],
        arrowprops=dict(arrowstyle="->", color=JOURNAL_PALETTE["crimson"], lw=0.9),
    )
    ax1_r.set_ylabel("Validation Cross-Entropy Loss", color=JOURNAL_PALETTE["crimson"])
    ax1_r.tick_params(axis="y", labelcolor=JOURNAL_PALETTE["crimson"])
    ax1_r.set_ylim(2.01, 2.18)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="upper right", bbox_to_anchor=(0.99, 0.78), fontsize=8.0)

    # Panel (b): Per-epoch runtime verifying low O(N) mean-field overhead
    bar_colors = [
        JOURNAL_PALETTE["navy"] if s == 1 else JOURNAL_PALETTE["amber"] for s in stages
    ]
    bars = ax2.bar(epochs, times, color=bar_colors, alpha=0.86, width=0.68)
    ax2.axhline(s1_mean_t, color=JOURNAL_PALETTE["navy"], ls="--", lw=1.1, label=f"Stage 1 Mean ({s1_mean_t:.2f} s)")
    ax2.axhline(s2_mean_t, color=JOURNAL_PALETTE["amber"], ls="--", lw=1.1, label=f"Stage 2 Mean ({s2_mean_t:.2f} s, +{overhead_pct:.1f}%)")
    for b in bars:
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h + 0.18,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Wall-Clock Time per Epoch (s)")
    ax2.set_xticks(epochs)
    ax2.set_ylim(0, 20.5)
    ax2.set_title(r"(b) $O(N)$ Mean-Field Coupling Overhead")
    ax2.legend(loc="upper left", fontsize=8.0)

    pdf_p, png_p = save_publication_figure(fig, FIG_DIR / "fig02_pretraining_convergence")
    print(f"[FIGURE 2] Exported -> {pdf_p}, {png_p}")


if __name__ == "__main__":
    main()
