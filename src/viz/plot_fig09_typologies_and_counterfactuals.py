"""Figure 9: Real Closed-Loop Counterfactuals, 6 Urban Typologies & 5 Interventions.

100% powered by REAL closed-loop GPU rollouts (`checkpoints/swarm_slm_best.pt`,
AMD Radeon 8060S, N = 5,000 agents x 96 steps per scenario).
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.viz.pub_style import JOURNAL_PALETTE, apply_journal_style, save_publication_figure

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXP_JSON = PROJECT_ROOT / "data" / "processed" / "nature_cities_experiments.json"
FIG_DIR = PROJECT_ROOT / "figures"


def main() -> None:
    d = json.loads(EXP_JSON.read_text(encoding="utf-8"))
    cf = d["counterfactual_s0_to_s4"]
    typs = d["typologies_and_interventions"]["typologies"]
    intv = d["typologies_and_interventions"]["interventions"]

    font_info = apply_journal_style(base_fontsize=9.6, dpi=300)
    print(f"[VIZ] Active typography engine: {font_info}")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.55), gridspec_kw={"width_ratios": [1.05, 1.15, 1.08]})
    fig.subplots_adjust(wspace=0.32)

    # Panel (a): Stratified S0 -> S4 Counterfactual Daily Cooling Load (N=10,000)
    x = np.arange(len(cf))
    vals = [r["daily_mwh"] for r in cf]
    cols = [JOURNAL_PALETTE["slate"], "#4A7C9B", JOURNAL_PALETTE["amber"], JOURNAL_PALETTE["teal"], JOURNAL_PALETTE["crimson"]]
    bars = ax1.bar(x, vals, color=cols, alpha=0.88, width=0.62, edgecolor="#1E293B", linewidth=0.6)
    for i, (b, r) in enumerate(zip(bars, cf)):
        h = b.get_height()
        pct = (h / vals[0] - 1.0) * 100.0
        lbl = f"{h:.1f}\n(base)" if i == 0 else f"{h:.1f}\n({pct:+.1f}%)"
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold" if i == 4 else "normal")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["S0\nStatic", "S1\n+Dyn.", "S2\n+Heat\n(No MF)", "S3\n+Crowd\nEq.", "S4\n+Waste\nHeat"], fontsize=7.8)
    ax1.set_ylabel("Daily District Cooling Energy (MWh)")
    ax1.set_ylim(0, max(vals) * 1.24)
    ax1.set_title("(a) Counterfactual Attribution (S0–S4)")

    # Panel (b): 6 Urban Spatial Typologies — REAL Closed-Loop Peak vs Daily Cooling (N=5,000)
    pk = [t["peak_mw"] for t in typs]
    en = [t["daily_mwh"] for t in typs]
    sz = [170 + 260 * min(t["refuge_crowding"], 1.5) for t in typs]
    tcols = [JOURNAL_PALETTE["amber"], JOURNAL_PALETTE["teal"], JOURNAL_PALETTE["crimson"], "#7C2D12", "#2E6F40", JOURNAL_PALETTE["navy"]]
    ax2.scatter(pk, en, s=sz, c=tcols, alpha=0.86, edgecolors="#0F172A", linewidths=1.0, zorder=4)
    offsets = {
        "Type A": (16, 2),
        "Type B": (-18, 6),
        "Type C": (-12, 13),
        "Type D": (-8, 13),
        "Type E": (-16, -15),
        "Type F": (-14, -15),
    }
    for t in typs:
        dx, dy = offsets.get(t["code"], (10, 8))
        ha = "left" if t["code"] == "Type A" else "right"
        ax2.annotate(
            f"{t['code']}: {t['name'].replace(chr(10), ' ')}",
            xy=(t["peak_mw"], t["daily_mwh"]),
            xytext=(dx, dy), textcoords="offset points",
            ha=ha, va="center", fontsize=6.6, fontweight="bold" if t["code"] in ("Type D", "Type E") else "normal",
            color="#0F172A",
        )
    ax2.set_xlabel("Peak Cooling Load (MW, Closed-Loop)")
    ax2.set_ylabel("Daily Cooling Energy (MWh, N=5,000)")
    ax2.set_xlim(2.58, 4.02)
    ax2.set_ylim(36.0, 58.2)
    ax2.set_title("(b) Real Closed-Loop Typologies (Type A–F)")

    # Panel (c): 5 Planning Interventions — REAL Closed-Loop Energy & Peak Reduction
    sub_int = intv[1:]  # exclude baseline zero
    y = np.arange(len(sub_int))
    de = [r["delta_energy_pct"] for r in sub_int]
    dp = [r["delta_peak_pct"] for r in sub_int]
    h_bar = 0.34
    ax3.barh(y - h_bar / 2, de, height=h_bar, color=JOURNAL_PALETTE["crimson"], alpha=0.86, label=r"$\Delta$ Daily Cooling Energy (%)")
    ax3.barh(y + h_bar / 2, dp, height=h_bar, color=JOURNAL_PALETTE["navy"], alpha=0.86, label=r"$\Delta$ Peak Cooling Load (%)")
    ax3.axvline(0.0, color="#0F172A", lw=1.0)
    for i, (ve, vp) in enumerate(zip(de, dp)):
        ax3.text(ve + (0.35 if ve >= 0 else -0.35), i - h_bar / 2, f"{ve:+.1f}%", va="center", ha="left" if ve >= 0 else "right", fontsize=6.6, color=JOURNAL_PALETTE["crimson"])
        ax3.text(vp + (0.35 if vp >= 0 else -0.35), i + h_bar / 2, f"{vp:+.1f}%", va="center", ha="left" if vp >= 0 else "right", fontsize=6.6, color=JOURNAL_PALETTE["navy"])
    ax3.set_yticks(y)
    ax3.set_yticklabels([r["name"] for r in sub_int], fontsize=7.6)
    ax3.invert_yaxis()
    ax3.set_xlabel("Relative Change vs. Type F Baseline (%)")
    ax3.set_xlim(-13.8, 9.5)
    ax3.set_title("(c) Real Closed-Loop Interventions")
    ax3.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)

    pdf_p, png_p = save_publication_figure(fig, FIG_DIR / "fig09_typologies_and_counterfactuals")
    print(f"[FIGURE 9] Exported -> {pdf_p}, {png_p}")


if __name__ == "__main__":
    main()
