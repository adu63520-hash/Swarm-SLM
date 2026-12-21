"""Controlled Spatial-Configuration Experiment (C0/C1/C2) & H_crit Sensitivity.

Strictly isolates the effect of spatial refuge DISTRIBUTION with ZERO confounders:
- Total refuge capacity (C_UG + C_Mall = 11,700 scaled to N=4,000) IDENTICAL across C0/C1/C2
- Thermostat setpoint IDENTICAL (+0.0 C)
- Solar exposure / shading IDENTICAL (1.0x)
- Portal buffer factor IDENTICAL (1.0x)
- Weather & population (N=4,000, paired seeds [101, 202, 303]) IDENTICAL

Also evaluates cumulative heat exposure E_heat across THREE thresholds:
  H_crit = 26.0 C (moderate heat stress), 28.0 C (elevated), 32.0 C (strong heat stress).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import numpy as np
import torch
import yaml

from src.sim.tod_macro_benchmark import (
    GRAPH_PATH,
    PRIORS_PATH,
    SCHEMA_PATH,
    VOCAB_PATH,
    load_pretrained_model,
    run_24h_coupled_simulation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = PROJECT_ROOT / "data" / "processed" / "controlled_spatial_and_thresholds.json"


def eval_controlled_config(
    model,
    device: torch.device,
    schema: dict,
    priors: dict,
    base_graph: dict,
    vocab: dict,
    ug_share: float,
    seeds: list[int],
    n_agents: int = 4000,
) -> dict:
    """Vary ONLY the split between underground link (zone 2) and mall atrium (zone 3)."""
    g = copy.deepcopy(base_graph)
    total_refuge_cap = 3200 + 8500  # exact sum = 11,700 from tod_spatial_graph_en.json
    cap_ug = int(round(total_refuge_cap * ug_share))
    cap_mall = total_refuge_cap - cap_ug
    for n in g["nodes"]:
        if n["zone_id"] == 2:
            n["capacity"] = cap_ug
        elif n["zone_id"] == 3:
            n["capacity"] = cap_mall

    dailies, peaks, crowds = [], [], []
    e_heat_by_thr = {26.0: [], 28.0: [], 32.0: []}

    for s in seeds:
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
        res = run_24h_coupled_simulation(
            model, device, schema, priors, g, vocab,
            n_agents=n_agents, mode="full_meanfield", seed=s,
        )
        dailies.append(float(res["daily_cooling_mwh"]))
        peaks.append(float(res["peak_cooling_mw"]))
        crowds.append(float(res["peak_refuge_crowd_ratio"]))

        utci_96 = np.array(res["utci_street_96"], dtype=float)
        t_canyon_96 = np.array(res["t_canyon_96"], dtype=float)
        surf_share = np.array(res["surface_ratio_96"], dtype=float)
        arcade_utci = t_canyon_96 + 0.35 * np.maximum(0.0, utci_96 - t_canyon_96) - 1.0
        eff_arcade = np.clip(0.22 * (1.0 - surf_share) * 0.9, 0.0, 0.35)
        for thr in (26.0, 28.0, 32.0):
            eh = float(
                np.sum(
                    surf_share * np.maximum(0.0, utci_96 - thr)
                    + eff_arcade * np.maximum(0.0, arcade_utci - thr)
                ) * 0.25
            )
            e_heat_by_thr[thr].append(eh)

    return {
        "ug_share": ug_share,
        "cap_ug": cap_ug,
        "cap_mall": cap_mall,
        "daily_mwh_mean": round(float(np.mean(dailies)), 2),
        "daily_mwh_sd": round(float(np.std(dailies, ddof=1)), 2),
        "peak_mw_mean": round(float(np.mean(peaks)), 2),
        "peak_mw_sd": round(float(np.std(peaks, ddof=1)), 2),
        "refuge_crowding_mean": round(float(np.mean(crowds)), 3),
        "e_heat_26c": round(float(np.mean(e_heat_by_thr[26.0])), 2),
        "e_heat_28c": round(float(np.mean(e_heat_by_thr[28.0])), 2),
        "e_heat_32c": round(float(np.mean(e_heat_by_thr[32.0])), 2),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [101, 202, 303]
    print(f"[CONTROLLED C0/C1/C2] Running strictly zero-confounder test on {device} (seeds={seeds})")

    schema = yaml.safe_load(SCHEMA_PATH.read_text(encoding="utf-8"))
    priors = json.loads(PRIORS_PATH.read_text(encoding="utf-8"))
    base_graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    model, _ = load_pretrained_model(device)

    configs = [
        ("C0", "Centralized (20% UG / 80% Mall)", 0.20),
        ("C1", "Distributed (50% UG / 50% Mall)", 0.50),
        ("C2", "UG-Dominant (80% UG / 20% Mall)", 0.80),
    ]
    rows = []
    for cid, label, ug_s in configs:
        r = eval_controlled_config(model, device, schema, priors, base_graph, vocab, ug_share=ug_s, seeds=seeds)
        r["id"] = cid
        r["label"] = label
        rows.append(r)
        print(
            f"  [{cid}] {label:32s} | Daily={r['daily_mwh_mean']:.2f}±{r['daily_mwh_sd']:.2f} MWh | "
            f"Peak={r['peak_mw_mean']:.2f}±{r['peak_mw_sd']:.2f} MW | "
            f"E26={r['e_heat_26c']:.2f}, E28={r['e_heat_28c']:.2f}, E32={r['e_heat_32c']:.2f}"
        )

    payload = {
        "design": "Strictly fixed total refuge capacity (11,700), setpoint (+0.0 C), shading (1.0x), portal buffer (1.0x), weather, N=4,000, paired seeds [101,202,303].",
        "configs": rows,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[SAVED] -> {OUT_JSON}")


if __name__ == "__main__":
    main()
