"""Merged Main Figure 6: Counterfactuals, E_heat vs. Cooling Trade-off, Interventions & Tornado.

100% mathematically consistent paired 3-seed closed-loop GPU runs (N=4,000, seeds=[101,202,303]).
  (a) Stratified S0 -> S4 Counterfactual Attribution (N=10,000);
  (b) REAL Urban Typology Trade-off: Cumulative Pedestrian Heat Exposure E_heat
      (UTCI deg-h/person) vs. Daily Cooling Energy (MWh), bubble size = Peak MW;
  (c) Planning Intervention Effects (Delta Energy %, Delta Peak %, Delta E_heat %);
  (d) Global Sensitivity Tornado Analysis.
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

    font_info = apply_journal_style(base_fontsize=9.5, dpi=300)
    print(f"[VIZ] Active typography engine: {font_info}")

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.7))
    fig.subplots_adjust(hspace=0.36, wspace=0.44)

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
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, lbl, ha="center", va="bottom", fontsize=7.3, fontweight="bold" if i == 4 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(["S0\nStatic", "S1\n+Dyn.", "S2\n+Heat\n(No MF)", "S3\n+Crowd\nEq.", "S4\n+Waste\nHeat"], fontsize=8.0)
    ax.set_ylabel("Daily District Cooling Energy (MWh)")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_title("(a) Counterfactual Attribution (S0–S4, N=10,000)")

    # Panel (b): REAL E_heat (deg-h/person) vs. Daily Cooling Energy (MWh), bubble size = Peak MW
    ax = axes[0, 1]
    base_f = next(t for t in typs if t["code"] == "Type F")
    t_colors = {
        "Type A": JOURNAL_PALETTE["amber"],
        "Type B": JOURNAL_PALETTE["teal"],
        "Type C": JOURNAL_PALETTE["crimson"],
        "Type D": "#7C2D12",
        "Type E": "#2E6F40",
        "Type F": JOURNAL_PALETTE["navy"],
    }
    t_markers = {"Type A": "o", "Type B": "s", "Type C": "^", "Type D": "D", "Type E": "P", "Type F": "o"}

    xs = [t["heat_exposure_deg_h"] for t in typs]
    ys = [t["daily_mwh"] for t in typs]
    x_lo, x_hi = min(xs) - 10.0, max(xs) + 12.0
    y_lo, y_hi = min(ys) - 4.0, max(ys) + 4.5

    # Shaded win-win quadrant (lower E_heat AND lower cooling energy than Type F)
    ax.axvspan(x_lo, base_f["heat_exposure_deg_h"], ymin=0.0, ymax=(base_f["daily_mwh"] - y_lo) / (y_hi - y_lo),
               color="#D1FAE5", alpha=0.45, zorder=0)
    ax.axvline(base_f["heat_exposure_deg_h"], color=JOURNAL_PALETTE["slate"], ls=":", lw=0.95, zorder=1)
    ax.axhline(base_f["daily_mwh"], color=JOURNAL_PALETTE["slate"], ls=":", lw=0.95, zorder=1)
    ax.text(x_lo + 1.5, y_lo + 0.9, "Win–Win Zone\n(Cooler + Less Energy)", fontsize=6.8, color="#166534", fontweight="bold", zorder=2)

    for t in typs:
        sz = 58 + 38 * (t["peak_mw"] - 2.5)
        ax.scatter(
            [t["heat_exposure_deg_h"]], [t["daily_mwh"]],
            s=sz, c=t_colors[t["code"]], marker=t_markers[t["code"]],
            edgecolors="#0F172A", lw=0.9, alpha=0.95, zorder=5 if t["code"] == "Type C" else 4,
        )
        ax.errorbar(
            [t["heat_exposure_deg_h"]], [t["daily_mwh"]],
            xerr=[t.get("heat_exposure_sd", 0.0)], yerr=[t.get("daily_sd", 0.0)],
            fmt="none", ecolor="#334155", lw=0.85, capsize=2.0, zorder=3,
        )

    span_x, span_y = x_hi - x_lo, y_hi - y_lo
    label_offsets = {
        "Type A": (-0.16 * span_x, +0.10 * span_y, "center"),
        "Type B": (+0.04 * span_x, -0.14 * span_y, "left"),
        "Type D": (+0.09 * span_x, +0.06 * span_y, "left"),
        "Type E": (+0.00 * span_x, -0.15 * span_y, "center"),
    }
    for t in typs:
        if t["code"] in ("Type C", "Type F"):
            continue
        dx, dy, ha = label_offsets[t["code"]]
        ax.annotate(
            f"{t['code']}: {t['name']}\n({t['peak_mw']:.2f} MW)",
            xy=(t["heat_exposure_deg_h"], t["daily_mwh"]),
            xytext=(t["heat_exposure_deg_h"] + dx, t["daily_mwh"] + dy),
            ha=ha, va="center", fontsize=6.4,
            fontweight="bold" if t["code"] == "Type E" else "normal",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", lw=0.5, alpha=0.94),
            arrowprops=dict(arrowstyle="->", color=t_colors[t["code"]], lw=0.85, shrinkA=1, shrinkB=4),
            zorder=6,
        )

    # Clean Zoom Inset in wide-open upper-right space separating Type C & Type F cleanly!
    from matplotlib.patches import ConnectionPatch, Rectangle
    ax.add_patch(Rectangle((32.8, 46.25), 3.6, 1.35, facecolor="none", edgecolor="#475569", lw=0.8, ls="--", zorder=3))
    ax_in = ax.inset_axes([0.58, 0.56, 0.39, 0.34])
    ax_in.set_facecolor("#F8FAFC")
    for t in typs:
        if t["code"] in ("Type C", "Type F"):
            ax_in.scatter([t["heat_exposure_deg_h"]], [t["daily_mwh"]], s=105, c=t_colors[t["code"]], marker=t_markers[t["code"]], edgecolors="#0F172A", lw=0.95, zorder=5)
            ax_in.errorbar([t["heat_exposure_deg_h"]], [t["daily_mwh"]], xerr=[t.get("heat_exposure_sd", 0.0)], yerr=[t.get("daily_sd", 0.0)], fmt="none", ecolor="#334155", lw=0.85, capsize=2.0, zorder=4)
            if t["code"] == "Type C":
                ax_in.text(t["heat_exposure_deg_h"] - 0.12, t["daily_mwh"] + 0.12, "Type C: Mall\n(35.2, 47.1 MWh)", fontsize=5.6, fontweight="bold", color=JOURNAL_PALETTE["crimson"], ha="right", va="bottom")
            else:
                ax_in.text(t["heat_exposure_deg_h"] + 0.12, t["daily_mwh"] - 0.12, "Type F: Baseline\n(34.0, 46.9 MWh)", fontsize=5.6, fontweight="bold", color=JOURNAL_PALETTE["navy"], ha="left", va="top")
    ax_in.set_xlim(33.1, 36.1)
    ax_in.set_ylim(46.40, 47.55)
    ax_in.set_xticks([33.5, 34.5, 35.5])
    ax_in.set_yticks([46.6, 47.0, 47.4])
    ax_in.tick_params(labelsize=5.5)
    ax_in.set_title("Zoom: Type C vs. Type F", fontsize=6.1, fontweight="bold", pad=2)
    for sp in ax_in.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.8)
        sp.set_edgecolor("#475569")
    ax.add_artist(ConnectionPatch(
        xyA=(36.4, 46.92), coordsA=ax.transData,
        xyB=(0.0, 0.50), coordsB=ax_in.transAxes,
        arrowstyle="-|>", mutation_scale=7, lw=0.85, ls="--", color="#64748B",
    ))

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel(r"Heat-Exposure Proxy $E_{\mathrm{heat}}$ ($^\circ$C$\cdot$h / person)")
    ax.set_ylabel("Daily Cooling Energy (MWh, 3-Seed Mean)")
    ax.set_title("(b) Heat Exposure vs. Cooling Trade-off (Type A–F)")

    # Panel (c): 5 Real Paired Interventions (Delta Energy %, Delta Peak %, Delta E_heat %)
    ax = axes[1, 0]
    y = np.arange(len(intv))
    de = [r["delta_energy_pct"] for r in intv]
    dp = [r["delta_peak_pct"] for r in intv]
    dx = [r["delta_exposure_pct"] for r in intv]
    hb = 0.25
    ax.barh(y - hb, de, height=hb, color=JOURNAL_PALETTE["crimson"], alpha=0.88, label=r"$\Delta$ Daily Energy (%)")
    ax.barh(y,      dp, height=hb, color=JOURNAL_PALETTE["navy"],    alpha=0.88, label=r"$\Delta$ Peak Load (%)")
    ax.barh(y + hb, dx, height=hb, color=JOURNAL_PALETTE["teal"],    alpha=0.88, label=r"$\Delta E_{\mathrm{heat}}$ (%)")
    ax.axvline(0.0, color="#0F172A", lw=1.0)
    for i, (ve, vp, vx) in enumerate(zip(de, dp, dx)):
        for offset, val, col in [(-hb, ve, JOURNAL_PALETTE["crimson"]), (0, vp, JOURNAL_PALETTE["navy"]), (hb, vx, JOURNAL_PALETTE["teal"])]:
            ax.text(val + (0.45 if val >= 0 else -0.45), i + offset, f"{val:+.1f}%", va="center", ha="left" if val >= 0 else "right", fontsize=6.1, color=col)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [
            "Underground expansion\npackage" if r["name"] == "Higher UG Connectivity" else r["name"]
            for r in intv
        ],
        fontsize=7.9,
    )
    ax.invert_yaxis()
    ax.set_xlabel("Paired Change vs. Type F Baseline (%)")
    lim_l = min(min(de), min(dp), min(dx)) - 6.5
    lim_r = max(max(de), max(dp), max(dx)) + 7.5
    ax.set_xlim(lim_l, lim_r)
    ax.set_title("(c) Paired Planning Interventions (3-Seed Mean)")
    ax.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)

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
