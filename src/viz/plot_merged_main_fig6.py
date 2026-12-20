"""Merged Main Figure 6: Counterfactuals, Closed-Loop Typologies, Interventions & Tornado.

Replaces old Fig 7/8/9 with ONE ultra-clean 2x2 Nature Cities discovery figure,
and FIXES the Type C / Type F bubble overlap in Panel (b) using crisp leader arrows,
distinct marker shapes, and clear white callout pills!
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.viz.pub_style import JOURNAL_PALETTE, apply_journal_style, save_publication_figure

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXP_JSON = PROJECT_ROOT / "data" / "processed" / "nature_cities_experiments.json"
TOR_JSON = PROJECT_ROOT / "data" / "processed" / "tornado_sensitivity.json"
FIG_DIR = PROJECT_ROOT / "figures"


def main() -> None:
    d = json.loads(EXP_JSON.read_text(encoding="utf-8"))
    tor = json.loads(TOR_JSON.read_text(encoding="utf-8"))

    cf = d["counterfactual_s0_to_s4"]
    typs = d["typologies_and_interventions"]["typologies"]
    intv = d["typologies_and_interventions"]["interventions"]
    tornado_rows = tor["rows"]
    base_peak = float(tor["baseline_peak_mw"])

    font_info = apply_journal_style(base_fontsize=9.6, dpi=300)
    print(f"[VIZ] Active typography engine: {font_info}")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))
    fig.subplots_adjust(hspace=0.35, wspace=0.46)

    # Panel (a): Stratified S0 -> S4 Counterfactual Attribution
    ax = axes[0, 0]
    x = np.arange(len(cf))
    vals = [r["daily_mwh"] for r in cf]
    cols = [JOURNAL_PALETTE["slate"], "#4A7C9B", JOURNAL_PALETTE["amber"], JOURNAL_PALETTE["teal"], JOURNAL_PALETTE["crimson"]]
    bars = ax.bar(x, vals, color=cols, alpha=0.88, width=0.60, edgecolor="#1E293B", lw=0.65)
    for i, b in enumerate(bars):
        h = b.get_height()
        pct = (h / vals[0] - 1.0) * 100.0
        lbl = f"{h:.1f}\n(base)" if i == 0 else f"{h:.1f}\n({pct:+.1f}%)"
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, lbl, ha="center", va="bottom", fontsize=7.4, fontweight="bold" if i == 4 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(["S0\nStatic", "S1\n+Dyn.", "S2\n+Heat\n(No MF)", "S3\n+Crowd\nEq.", "S4\n+Waste\nHeat"], fontsize=8.1)
    ax.set_ylabel("Daily District Cooling Energy (MWh)")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_title("(a) Counterfactual Attribution (S0–S4, N=10,000)")

    # Panel (b): 6 Real Closed-Loop Urban Typologies (Type A-F) — WITH ZOOM INSET!
    ax = axes[0, 1]
    t_style = {
        "Type A": (JOURNAL_PALETTE["amber"], "o", (2.82, 41.3), "left"),
        "Type B": (JOURNAL_PALETTE["teal"], "s", (3.24, 48.6), "right"),
        "Type C": (JOURNAL_PALETTE["crimson"], "^", (3.18, 53.0), "right"),
        "Type D": ("#7C2D12", "D", (3.26, 55.8), "right"),
        "Type E": ("#2E6F40", "P", (3.24, 45.2), "right"),
        "Type F": (JOURNAL_PALETTE["navy"], "o", (3.20, 50.6), "right"),
    }
    for t in typs:
        col, mk, (tx, ty), ha = t_style[t["code"]]
        sz = 140 if t["code"] != "Type F" else 170
        ax.scatter(
            [t["peak_mw"]], [t["daily_mwh"]],
            s=sz, c=col, marker=mk, alpha=0.92,
            edgecolors="#0F172A", linewidths=1.0, zorder=5 if t["code"] == "Type C" else 4,
        )
        # Skip main-axis callouts for Type C & F (they are magnified cleanly inside the inset!)
        if t["code"] in ("Type C", "Type F"):
            continue
        short = t["name"].replace("\n", " ")
        ax.annotate(
            f"{t['code']}: {short}\n({t['peak_mw']:.2f} MW, {t['daily_mwh']:.1f} MWh)",
            xy=(t["peak_mw"], t["daily_mwh"]),
            xytext=(tx, ty),
            ha=ha, va="center", fontsize=6.6,
            fontweight="bold" if t["code"] in ("Type D", "Type E") else "normal",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#CBD5E1", lw=0.5, alpha=0.94),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.9, shrinkA=2, shrinkB=5),
            zorder=6,
        )

    # Magnified inset placed cleanly in empty lower-right corner — single vertical connector down empty right margin!
    from matplotlib.patches import ConnectionPatch, Rectangle
    zoom_box = Rectangle((3.725, 51.90), 0.085, 0.65, facecolor="none", edgecolor="#475569", lw=0.85, ls="--", zorder=3)
    ax.add_patch(zoom_box)

    ax_in = ax.inset_axes([0.56, 0.06, 0.41, 0.28])
    ax_in.set_facecolor("#F8FAFC")
    for t in typs:
        if t["code"] in ("Type C", "Type F"):
            col, mk, _, _ = t_style[t["code"]]
            ax_in.scatter([t["peak_mw"]], [t["daily_mwh"]], s=130, c=col, marker=mk, edgecolors="#0F172A", lw=1.0, zorder=5)
            if t["code"] == "Type C":
                ax_in.text(t["peak_mw"] + 0.004, t["daily_mwh"] + 0.032, "Type C: Mall\n(3.76, 52.26)", fontsize=5.8, fontweight="bold", color=JOURNAL_PALETTE["crimson"], ha="left", va="bottom")
            else:
                ax_in.text(t["peak_mw"] - 0.004, t["daily_mwh"] - 0.038, "Type F: Baseline\n(3.78, 52.17)", fontsize=5.8, fontweight="bold", color=JOURNAL_PALETTE["navy"], ha="right", va="top")
    ax_in.set_xlim(3.735, 3.805)
    ax_in.set_ylim(51.98, 52.43)
    ax_in.set_xticks([3.74, 3.77, 3.80])
    ax_in.set_yticks([52.05, 52.20, 52.35])
    ax_in.tick_params(labelsize=5.7)
    ax_in.set_title("Zoom: Type C vs. Type F", fontsize=6.2, fontweight="bold", pad=2)
    for sp in ax_in.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.8)
        sp.set_edgecolor("#475569")

    # Single clean vertical connector down empty right edge (x = 3.81) — NEVER crosses Type E!
    con = ConnectionPatch(
        xyA=(3.79, 51.90), coordsA=ax.transData,
        xyB=(0.68, 1.00), coordsB=ax_in.transAxes,
        arrowstyle="-|>", mutation_scale=7, lw=0.85, ls="--", color="#64748B",
    )
    ax.add_artist(con)

    ax.set_xlabel("Peak Cooling Load (MW, Real Closed-Loop)")
    ax.set_ylabel("Daily Cooling Energy (MWh, N=5,000)")
    ax.set_xlim(2.58, 3.96)
    ax.set_ylim(36.8, 57.6)
    ax.set_title("(b) Real Closed-Loop Urban Typologies (Type A–F)")

    # Panel (c): 5 Real Closed-Loop Planning Interventions
    ax = axes[1, 0]
    sub_int = intv[1:]
    y = np.arange(len(sub_int))
    de = [r["delta_energy_pct"] for r in sub_int]
    dp = [r["delta_peak_pct"] for r in sub_int]
    h_bar = 0.34
    ax.barh(y - h_bar / 2, de, height=h_bar, color=JOURNAL_PALETTE["crimson"], alpha=0.86, label=r"$\Delta$ Daily Cooling Energy (%)")
    ax.barh(y + h_bar / 2, dp, height=h_bar, color=JOURNAL_PALETTE["navy"], alpha=0.86, label=r"$\Delta$ Peak Cooling Load (%)")
    ax.axvline(0.0, color="#0F172A", lw=1.0)
    for i, (ve, vp) in enumerate(zip(de, dp)):
        ax.text(ve + (0.35 if ve >= 0 else -0.35), i - h_bar / 2, f"{ve:+.1f}%", va="center", ha="left" if ve >= 0 else "right", fontsize=7.0, color=JOURNAL_PALETTE["crimson"])
        ax.text(vp + (0.35 if vp >= 0 else -0.35), i + h_bar / 2, f"{vp:+.1f}%", va="center", ha="left" if vp >= 0 else "right", fontsize=7.0, color=JOURNAL_PALETTE["navy"])
    ax.set_yticks(y)
    ax.set_yticklabels([r["name"] for r in sub_int], fontsize=8.1)
    ax.invert_yaxis()
    ax.set_xlabel("Relative Change vs. Type F Baseline (%)")
    ax.set_xlim(-13.8, 9.6)
    ax.set_title("(c) Real Closed-Loop Planning Interventions")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)

    # Panel (d): Global Sensitivity Tornado Analysis
    ax = axes[1, 1]
    yt = np.arange(len(tornado_rows))
    lows = [r["delta_low_mw"] for r in tornado_rows]
    highs = [r["delta_high_mw"] for r in tornado_rows]
    ax.barh(yt, lows, height=0.56, color=JOURNAL_PALETTE["teal"], alpha=0.86, label="Lower Bound Perturbation")
    ax.barh(yt, highs, height=0.56, color=JOURNAL_PALETTE["crimson"], alpha=0.86, label="Upper Bound Perturbation")
    ax.axvline(0.0, color="#0F172A", lw=1.1)
    for i, r in enumerate(tornado_rows):
        ax.text(r["delta_low_mw"] - 0.02, i, f"{r['delta_low_mw']:+.2f}", ha="right", va="center", fontsize=7.3, color=JOURNAL_PALETTE["teal"], fontweight="bold")
        ax.text(r["delta_high_mw"] + 0.02, i, f"{r['delta_high_mw']:+.2f}", ha="left", va="center", fontsize=7.3, color=JOURNAL_PALETTE["crimson"], fontweight="bold")
    ax.set_yticks(yt)
    ax.set_yticklabels([r["parameter"] for r in tornado_rows], fontsize=7.9)
    ax.invert_yaxis()
    ax.set_xlabel(rf"Change in Peak Cooling $\Delta Q_{{\mathrm{{cool}}}}$ (MW, Base = {base_peak:.2f} MW)")
    ax.set_xlim(min(lows) * 1.40, max(highs) * 1.40)
    ax.set_title("(d) Global Sensitivity Tornado Analysis")
    ax.legend(loc="lower right", fontsize=7.3)

    pdf_p, png_p = save_publication_figure(fig, FIG_DIR / "fig_main6_counterfactuals_and_typologies")
    print(f"[MAIN FIG 6] Exported -> {pdf_p}, {png_p}")


if __name__ == "__main__":
    main()
