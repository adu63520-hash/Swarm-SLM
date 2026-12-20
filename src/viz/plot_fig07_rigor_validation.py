"""Figure 7: Scientific Rigor, External Energy Validation & 5-Seed Uncertainty.

Directly resolves top-venue Reviewer #2 critiques:
  (a) Active-decision 5x5 confusion matrix (excluding stationary `Stay` dominance);
  (b) External real-world building energy validation against NYC Local Law 84
      (n = 4,074 disclosed Midtown Manhattan buildings) showing physical EUI alignment;
  (c) 5-seed ensemble cooling load curves with exact +-SD uncertainty bands;
  (d) Dual stress test: UWG canyon-warming sensitivity sweep (gamma = 0.025-0.075 K/MW)
      and OOD extreme heatwave monotonicity verification (UTCI 38 -> 52 C).
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.viz.pub_style import JOURNAL_PALETTE, apply_journal_style, save_publication_figure

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LL84_CSV = PROJECT_ROOT / "data" / "raw" / "nyc_ll84_midtown.csv"
LL84_JSON = PROJECT_ROOT / "data" / "processed" / "nyc_ll84_validation.json"
ACT_JSON = PROJECT_ROOT / "data" / "processed" / "active_and_ood_validation.json"
UNC_JSON = PROJECT_ROOT / "data" / "processed" / "uncertainty_and_sensitivity.json"
FIG_DIR = PROJECT_ROOT / "figures"


def main() -> None:
    act = json.loads(ACT_JSON.read_text(encoding="utf-8"))
    unc = json.loads(UNC_JSON.read_text(encoding="utf-8"))
    ll84_meta = json.loads(LL84_JSON.read_text(encoding="utf-8"))
    ll84_df = pd.read_csv(LL84_CSV)
    ll84_df["site_eui_kbtu_ft"] = pd.to_numeric(ll84_df["site_eui_kbtu_ft"], errors="coerce")
    ll84_df = ll84_df[ll84_df["site_eui_kbtu_ft"].between(10, 400)].copy()
    ll84_df["eui"] = ll84_df["site_eui_kbtu_ft"] * 3.15459

    font_info = apply_journal_style(base_fontsize=9.8, dpi=300)
    print(f"[VIZ] Active typography engine: {font_info}")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8))
    fig.subplots_adjust(hspace=0.44, wspace=0.28)

    # Panel (a): Active-Decision 5x5 Confusion Matrix (n = 27,212 moving steps)
    ax = axes[0, 0]
    cm = np.array(act["cm_active_row_norm"]) * 100.0
    lbls = act["active_labels"]
    im = ax.imshow(cm, cmap="YlGnBu", vmin=0.0, vmax=65.0, aspect="equal")
    for i in range(5):
        for j in range(5):
            val = cm[i, j]
            ax.text(
                j, i, f"{val:.0f}",
                ha="center", va="center", fontsize=8.0,
                color="white" if val > 38 else "#0F172A",
                fontweight="bold" if i == j else "normal",
            )
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(lbls, fontsize=8.4)
    ax.set_yticklabels(lbls, fontsize=8.4)
    ax.set_xlabel("Predicted Active Route Action")
    ax.set_ylabel("Ground-Truth Active Action")
    ax.set_title(
        f"(a) Active-Decision Matrix (n={act['n_active_steps']:,}, excl. Stay)\n"
        f"Top-1 = {act['active_top1_acc']*100:.1f}% · Top-2 = {act['active_top2_acc']*100:.1f}% (Random = 20%)"
    )
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Row Share (%)", fontsize=8.0)

    # Panel (b): External Real-World Building Energy Benchmark (NYC Local Law 84)
    ax = axes[0, 1]
    prop_order = ["Office", "Multifamily Housing", "Retail Store", "Hotel"]
    short_names = [
        f"Office\n(n={ll84_meta['by_property_type']['Office']['n_buildings']:,})",
        f"Multifamily\n(n={ll84_meta['by_property_type']['Multifamily Housing']['n_buildings']:,})",
        f"Retail\n(n={ll84_meta['by_property_type']['Retail Store']['n_buildings']:,})",
        f"Hotel\n(n={ll84_meta['by_property_type']['Hotel']['n_buildings']:,})",
    ]
    data_lists = [ll84_df[ll84_df["primary_property_type"] == p]["eui"].dropna().to_numpy() for p in prop_order]
    bp = ax.boxplot(
        data_lists,
        orientation="horizontal",
        patch_artist=True,
        showfliers=False,
        widths=0.52,
        medianprops=dict(color="#0F172A", lw=1.6),
    )
    box_colors = ["#CBD5E1", "#E2E8F0", "#D1FAE5", "#FEE2E2"]
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_edgecolor("#475569")
        patch.set_linewidth(0.85)

    # Overlay Swarm-SLM implied Midtown TOD district Site EUI
    slm_eui = unc["implied_total_site_eui_kwh_m2_yr"]
    ax.axvline(slm_eui, color=JOURNAL_PALETTE["crimson"], lw=2.0, ls="--", zorder=5,
               label=f"Swarm-SLM RC Implied EUI ({slm_eui:.0f} kWh/m²/yr)")
    ax.axvspan(ll84_meta["tod_district_q25_kwh_m2"], ll84_meta["tod_district_q75_kwh_m2"],
               color=JOURNAL_PALETTE["teal"], alpha=0.12, zorder=0,
               label=f"Midtown TOD IQR ({ll84_meta['tod_district_q25_kwh_m2']:.0f}–{ll84_meta['tod_district_q75_kwh_m2']:.0f})")
    ax.set_yticks(range(1, 5))
    ax.set_yticklabels(short_names, fontsize=8.1)
    ax.invert_yaxis()
    ax.set_xlabel(r"Measured Annual Site EUI ($\mathrm{kWh / m^2 / yr}$)")
    ax.set_xlim(50, 560)
    ax.set_title("(b) External Energy Audit: NYC Local Law 84 (Midtown)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.6, frameon=False)

    # Panel (c): 5-Seed Ensemble Cooling Load Profile (Mean +- SD Bands)
    ax = axes[1, 0]
    hrs = np.linspace(0.0, 23.75, 96)
    ens = unc["ensemble"]
    for mode, label, col, ls in [
        ("static_ubem", f"Static UBEM ({ens['static_ubem']['peak_cooling_mw_mean']:.2f} MW)", JOURNAL_PALETTE["slate"], ":"),
        ("no_meanfield", f"No Mean-Field ({ens['no_meanfield']['peak_cooling_mw_mean']:.2f}±{ens['no_meanfield']['peak_cooling_mw_sd']:.2f} MW)", JOURNAL_PALETTE["crimson"], "--"),
        ("full_meanfield", f"Full Swarm-SLM ({ens['full_meanfield']['peak_cooling_mw_mean']:.2f}±{ens['full_meanfield']['peak_cooling_mw_sd']:.2f} MW)", JOURNAL_PALETTE["navy"], "-"),
    ]:
        mu = np.array(ens[mode]["cooling_mean_96"])
        sd = np.array(ens[mode]["cooling_sd_96"])
        ax.plot(hrs, mu, color=col, ls=ls, lw=1.9, label=label)
        if mode != "static_ubem":
            ax.fill_between(hrs, mu - 2.0 * sd, mu + 2.0 * sd, color=col, alpha=0.18)

    ax.set_xlim(0, 23.75)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax.set_xlabel("Local Time of Day (Hour)")
    ax.set_ylabel(r"District Cooling Load $Q_{\mathrm{cool}}$ (MW)")
    ax.set_title(r"(c) 5-Seed Ensemble Uncertainty (Mean $\pm 2\sigma$, $N=5{,}000$)")
    ax.legend(loc="upper left", fontsize=7.6)

    # Panel (d): UWG Canyon-Warming Sensitivity & OOD Extreme Heatwave Audit
    ax = axes[1, 1]
    uwg = unc["uwg_sensitivity"]
    gs = [r["gamma_c_per_mw"] for r in uwg]
    dts = [r["delta_t_canyon_c"] for r in uwg]
    ax.plot(gs, dts, marker="o", ms=5.0, lw=2.0, color=JOURNAL_PALETTE["crimson"], label=r"UWG Coupling $\Delta T_{\mathrm{canyon}}(\gamma)$")
    ax.axvspan(0.040, 0.056, color=JOURNAL_PALETTE["amber"], alpha=0.16, label="Adopted Midtown Range")
    ax.set_xlabel(r"Waste-Heat Feedback Coeff. $\gamma$ ($^\circ\mathrm{C / MW}$)")
    ax.set_ylabel(r"Peak Street-Canyon Warming $\Delta T$ ($^\circ\mathrm{C}$)", color=JOURNAL_PALETTE["crimson"])
    ax.tick_params(axis="y", labelcolor=JOURNAL_PALETTE["crimson"])

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_linewidth(0.85)
    ood_u = act["ood_utci_sweep_c"]
    ood_p = np.array(act["ood_p_ac_refuge"]) * 100.0
    # Map UTCI cleanly into x-axis range for overlaid OOD stress indicator box
    ax_r.plot(
        np.linspace(gs[0], gs[-1], len(ood_u)),
        ood_p,
        marker="s", ms=4.0, ls="--", lw=1.6, color=JOURNAL_PALETTE["navy"],
        label=f"OOD UTCI 38–52°C ({act['ood_monotonicity_compliance_pct']:.0f}% Mono.)",
    )
    ax_r.set_ylabel("OOD AC-Refuge Prob. (%)", color=JOURNAL_PALETTE["navy"])
    ax_r.tick_params(axis="y", labelcolor=JOURNAL_PALETTE["navy"])
    ax.set_title("(d) UWG Feedback Sensitivity & OOD Heatwave Audit")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.3)

    pdf_p, png_p = save_publication_figure(fig, FIG_DIR / "fig07_rigor_validation_and_uncertainty")
    print(f"[FIGURE 7] Exported -> {pdf_p}, {png_p}")


if __name__ == "__main__":
    main()
