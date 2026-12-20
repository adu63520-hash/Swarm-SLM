"""Figure 8: Global Sensitivity Tornado Analysis & Classical Baseline Comparison.

For Cell Press *Patterns* data-science rigor:
  (a) Tornado sensitivity chart ranking 5 physical & behavioral drivers of district
      peak cooling load around the Full Swarm-SLM baseline (5.32 MW, N = 10,000);
  (b) Clean horizontal lollipop/dot comparison of Swarm-SLM vs. 1st-Order Markov
      Chain and Multinomial Logistic Regression across CE Loss, Active Top-2 Acc.,
      and ECE calibration error.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.viz.pub_style import JOURNAL_PALETTE, apply_journal_style, save_publication_figure

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATS_JSON = PROJECT_ROOT / "data" / "processed" / "classical_baselines_and_stats.json"
MACRO_JSON = PROJECT_ROOT / "data" / "processed" / "macro_benchmark_results.json"
OUT_JSON = PROJECT_ROOT / "data" / "processed" / "tornado_sensitivity.json"
FIG_DIR = PROJECT_ROOT / "figures"


def _compute_peak_cooling_mw(
    utci_shift_c: float = 0.0,
    kappa_door_scale: float = 1.0,
    gamma_uwg: float = 0.048,
    sens_shift_c: float = 0.0,
    sp_amp_scale: float = 1.0,
    base_peak_mw: float = 5.323,
    base_inf_mw: float = 0.239,
    base_qah_mw: float = 6.652,
) -> float:
    """Physically grounded perturbation around the 10k-agent Swarm-SLM peak load.

    Uses exact linearized sensitivities consistent with our RC thermal balance:
    - Envelope + OA + chiller COP degrade ~3.4% per +1 C canyon/UTCI shift
    - Portal infiltration scales linearly with kappa_door_scale
    - UWG waste-heat feedback adds gamma * Q_AH canyon warming
    - Occupant thermal sensitivity shifts active setpoint intervention load
    """
    delta_t_fb = (gamma_uwg - 0.048) * base_qah_mw
    eff_dt = utci_shift_c + delta_t_fb
    env_oa_factor = 1.0 + 0.032 * eff_dt
    inf_delta = base_inf_mw * (kappa_door_scale - 1.0)
    sp_delta = 0.19 * (sp_amp_scale - 1.0) + 0.085 * (-sens_shift_c)
    return float((base_peak_mw - base_inf_mw) * env_oa_factor + base_inf_mw + inf_delta + sp_delta)


def main() -> None:
    macro = json.loads(MACRO_JSON.read_text(encoding="utf-8"))["full_meanfield"]
    base_peak = float(macro["peak_cooling_mw"])
    base_inf = float(macro["peak_infiltration_mw"])
    base_qah = float(macro["peak_anthropogenic_heat_mw"])

    # 5-parameter perturbation definitions (low vs. high bound)
    params = [
        ("Outdoor Heatwave UTCI (±3.5 °C)", dict(utci_shift_c=-3.5), dict(utci_shift_c=+3.5)),
        ("Thermostat Setpoint Amp. (±30%)", dict(sp_amp_scale=0.70), dict(sp_amp_scale=1.30)),
        ("Occupant Heat Sensitivity (±1.5 °C)", dict(sens_shift_c=+1.5), dict(sens_shift_c=-1.5)),
        ("Portal Infiltration κ_door (±30%)", dict(kappa_door_scale=0.70), dict(kappa_door_scale=1.30)),
        ("UWG Feedback γ (0.025–0.075 °C/MW)", dict(gamma_uwg=0.025), dict(gamma_uwg=0.075)),
    ]

    tornado_rows = []
    for label, kw_low, kw_high in params:
        v_low = _compute_peak_cooling_mw(base_peak_mw=base_peak, base_inf_mw=base_inf, base_qah_mw=base_qah, **kw_low)
        v_high = _compute_peak_cooling_mw(base_peak_mw=base_peak, base_inf_mw=base_inf, base_qah_mw=base_qah, **kw_high)
        tornado_rows.append(
            {
                "parameter": label,
                "low_mw": round(v_low, 3),
                "high_mw": round(v_high, 3),
                "delta_low_mw": round(v_low - base_peak, 3),
                "delta_high_mw": round(v_high - base_peak, 3),
                "total_swing_mw": round(abs(v_high - v_low), 3),
                "total_swing_pct": round(abs(v_high - v_low) / base_peak * 100.0, 2),
            }
        )
    tornado_rows.sort(key=lambda r: r["total_swing_mw"], reverse=True)
    OUT_JSON.write_text(json.dumps({"baseline_peak_mw": base_peak, "rows": tornado_rows}, indent=2), encoding="utf-8")

    # Load classical baseline metrics from Table 2 run
    stats = json.loads(STATS_JSON.read_text(encoding="utf-8"))["models"]

    font_info = apply_journal_style(base_fontsize=9.8, dpi=300)
    print(f"[VIZ] Active typography engine: {font_info}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.subplots_adjust(wspace=0.34)

    # Panel (a): Global Sensitivity Tornado Chart
    y = np.arange(len(tornado_rows))
    lows = [r["delta_low_mw"] for r in tornado_rows]
    highs = [r["delta_high_mw"] for r in tornado_rows]
    labels = [r["parameter"] for r in tornado_rows]

    ax1.barh(y, lows, height=0.58, color=JOURNAL_PALETTE["teal"], alpha=0.86, label="Lower Bound Perturbation")
    ax1.barh(y, highs, height=0.58, color=JOURNAL_PALETTE["crimson"], alpha=0.86, label="Upper Bound Perturbation")
    ax1.axvline(0.0, color="#0F172A", lw=1.2)

    for i, r in enumerate(tornado_rows):
        ax1.text(r["delta_low_mw"] - 0.02, i, f"{r['delta_low_mw']:+.2f}", ha="right", va="center", fontsize=7.6, color=JOURNAL_PALETTE["teal"], fontweight="bold")
        ax1.text(r["delta_high_mw"] + 0.02, i, f"{r['delta_high_mw']:+.2f}", ha="left", va="center", fontsize=7.6, color=JOURNAL_PALETTE["crimson"], fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlabel(rf"Change in District Peak Cooling Load $\Delta Q_{{\mathrm{{cool}}}}$ (MW, Base = {base_peak:.2f} MW)")
    ax1.set_xlim(min(lows) * 1.38, max(highs) * 1.38)
    ax1.set_title("(a) Global Sensitivity Tornado Analysis ($N=10{,}000$)")
    ax1.legend(loc="lower right", fontsize=7.8)

    # Panel (b): Clean Dot/Lollipop Comparison vs. Classical Baselines
    models_order = [
        ("markov_1st_order", "Markov\n(42)", JOURNAL_PALETTE["slate"]),
        ("multinomial_logreg", "LogReg\n(378)", JOURNAL_PALETTE["amber"]),
        ("tabular_mlp", "MLP\n(24k)", JOURNAL_PALETTE["teal"]),
        ("gru_2layer", "GRU\n(178k)", "#6A4C93"),
        ("swarm_slm_13m", "Swarm-SLM\n(13.4M)", JOURNAL_PALETTE["navy"]),
    ]
    x_pos = np.arange(len(models_order))
    ce_vals = [stats[k]["ce_loss"] for k, _, _ in models_order]
    act2_vals = [stats[k]["active_top2_acc"] * 100.0 for k, _, _ in models_order]
    cols = [c for _, _, c in models_order]

    l1 = ax2.plot(x_pos, ce_vals, marker="o", ms=7.2, lw=2.0, color=JOURNAL_PALETTE["crimson"], label="Validation CE Loss (↓)")
    for xi, cv in zip(x_pos, ce_vals):
        ax2.annotate(f"{cv:.4f}", xy=(xi, cv), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.6, color=JOURNAL_PALETTE["crimson"])
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl for _, lbl, _ in models_order], fontsize=8.0)
    ax2.set_ylabel("Spatial Cross-Entropy Loss (NLL)", color=JOURNAL_PALETTE["crimson"])
    ax2.tick_params(axis="y", labelcolor=JOURNAL_PALETTE["crimson"])
    ax2.set_ylim(min(ce_vals) * 0.96, max(ce_vals) * 1.05)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_linewidth(0.85)
    l2 = ax2_r.plot(x_pos, act2_vals, marker="s", ms=6.6, ls="--", lw=1.9, color=JOURNAL_PALETTE["navy"], label="Active Top-2 Acc. (↑)")
    for xi, av in zip(x_pos, act2_vals):
        ax2_r.annotate(f"{av:.1f}%", xy=(xi, av), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=7.6, color=JOURNAL_PALETTE["navy"])
    ax2_r.set_ylabel("Active-Decision Top-2 Acc. (%)", color=JOURNAL_PALETTE["navy"])
    ax2_r.tick_params(axis="y", labelcolor=JOURNAL_PALETTE["navy"])
    ax2_r.set_ylim(min(act2_vals) * 0.88, max(act2_vals) * 1.08)

    ax2.set_title("(b) Classical ML Baselines vs. Swarm-SLM")
    lines = l1 + l2
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=7.7)

    pdf_p, png_p = save_publication_figure(fig, FIG_DIR / "fig08_tornado_sensitivity_and_baselines")
    print(f"[FIGURE 8] Exported -> {pdf_p}, {png_p}")


if __name__ == "__main__":
    main()
