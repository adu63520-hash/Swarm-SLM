"""Step 1c: Build empirically calibrated English pretraining corpus & Figure 1.

Transforms the extracted empirical priors (ASHRAE DB-II, BUDS District Occupancy-Cooling,
BDG2 Meteorology/Archetypes, NYC Manhattan TOD Transit Pulses) + optional local Ollama
Teacher-LLM situational priors into structured 96-step (24-hour, 15-min interval)
English behavioral-spatial-thermal pretraining trajectories for Swarm-SLM.

Outputs:
- data/processed/tod_spatial_graph_en.json
- data/corpus/vocab_en.json
- data/corpus/swarm_slm_pretrain_train.jsonl
- data/corpus/swarm_slm_pretrain_val.jsonl
- data/corpus/corpus_readable_preview_en.jsonl
- data/corpus/calibration_report_en.json
- figures/fig01_empirical_priors_and_corpus_calibration.{pdf,png} (Times New Roman)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import requests
import yaml

from src.viz.pub_style import JOURNAL_PALETTE, apply_journal_style, save_publication_figure

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = PROJECT_ROOT / "configs" / "swarm_slm_schema.yaml"
PRIORS_PATH = PROJECT_ROOT / "data" / "processed" / "empirical_priors_en.json"
GRAPH_OUT = PROJECT_ROOT / "data" / "processed" / "tod_spatial_graph_en.json"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
FIG_DIR = PROJECT_ROOT / "figures"


def build_3d_tod_spatial_graph() -> dict:
    """Construct canonical 7-zone 3D high-density TOD architectural-urban graph."""
    nodes = [
        {
            "zone_id": 0,
            "code": "SPACE_STREET_EXPOSED",
            "level": "Ground (0F)",
            "area_m2": 18000.0,
            "capacity": 4500,
            "is_conditioned": False,
            "solar_exposure": 1.0,
            "base_setpoint_c": None,
        },
        {
            "zone_id": 1,
            "code": "SPACE_ARCADE_SHADED",
            "level": "Ground / Skybridge (+2F)",
            "area_m2": 8500.0,
            "capacity": 2400,
            "is_conditioned": False,
            "solar_exposure": 0.28,
            "base_setpoint_c": None,
        },
        {
            "zone_id": 2,
            "code": "SPACE_UNDERGROUND_LINK",
            "level": "Basement (-1F)",
            "area_m2": 9200.0,
            "capacity": 3200,
            "is_conditioned": True,
            "solar_exposure": 0.0,
            "base_setpoint_c": 24.5,
        },
        {
            "zone_id": 3,
            "code": "SPACE_TOD_MALL_ATRIUM",
            "level": "Podium (-1F to +5F)",
            "area_m2": 42000.0,
            "capacity": 8500,
            "is_conditioned": True,
            "solar_exposure": 0.12,
            "base_setpoint_c": 23.8,
        },
        {
            "zone_id": 4,
            "code": "SPACE_METRO_CONCOURSE",
            "level": "Basement (-2F)",
            "area_m2": 14000.0,
            "capacity": 6000,
            "is_conditioned": True,
            "solar_exposure": 0.0,
            "base_setpoint_c": 25.0,
        },
        {
            "zone_id": 5,
            "code": "SPACE_OFFICE_ZONE",
            "level": "Towers (+6F to +38F)",
            "area_m2": 95000.0,
            "capacity": 12000,
            "is_conditioned": True,
            "solar_exposure": 0.18,
            "base_setpoint_c": 24.0,
        },
        {
            "zone_id": 6,
            "code": "SPACE_RESIDENTIAL_UNIT",
            "level": "Perimeter Blocks (+3F to +30F)",
            "area_m2": 130000.0,
            "capacity": 15000,
            "is_conditioned": True,
            "solar_exposure": 0.15,
            "base_setpoint_c": 25.5,
        },
    ]

    # Symmetric 3D architectural adjacency list (prevents non-physical teleportation)
    adjacency = {
        0: [0, 1, 2, 3, 4, 5, 6],  # Surface street connects to portals of all buildings/stairs
        1: [1, 0, 3, 5, 6],        # Shaded arcade/skybridge links street, mall podium, towers
        2: [2, 0, 3, 4, 5],        # Underground AC link connects metro, mall basement, office core
        3: [3, 0, 1, 2, 4, 5],     # TOD Mall atrium acts as central 3D indoor hub
        4: [4, 0, 2, 3],           # Metro concourse connects directly to underground link & mall
        5: [5, 0, 1, 2, 3],        # Office towers connect via lobby/underground link/skybridge
        6: [6, 0, 1],              # Residential blocks connect via surface street & shaded arcade
    }
    return {"nodes": nodes, "adjacency": {str(k): v for k, v in adjacency.items()}}


def build_english_vocabulary(schema: dict) -> dict:
    """Create bijective English token-to-ID mapping across all 5 state/action dimensions."""
    tokens = ["<PAD>", "<BOS>", "<EOS>"]
    tokens.extend(schema["persona_tokens"]["archetypes"])
    tokens.extend(schema["persona_tokens"]["thermal_sensitivity"])
    tokens.extend(schema["persona_tokens"]["social_group"])
    tokens.extend([n["code"] for n in schema["spatial_node_types"]])
    tokens.extend([b["token"] for b in schema["environmental_tokens"]["outdoor_utci_bins"]])
    tokens.extend([b["token"] for b in schema["environmental_tokens"]["indoor_top_bins"]])
    tokens.extend(schema["environmental_tokens"]["thermal_shock_bins"])
    tokens.extend([b["token"] for b in schema["swarm_tokens"]["crowding_bins"]])
    tokens.extend(schema["swarm_tokens"]["neighbor_inflow_trend"])
    tokens.extend(schema["action_tokens"]["spatial_transition"])
    tokens.extend([m["token"] for m in schema["action_tokens"]["metabolic_activity"]])
    tokens.extend([e["token"] for e in schema["action_tokens"]["energy_interaction"]])

    # Deduplicate while preserving deterministic order
    seen: set[str] = set()
    ordered = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            ordered.append(t)

    token_to_id = {tok: idx for idx, tok in enumerate(ordered)}
    return {
        "language": "en",
        "vocab_size": len(ordered),
        "num_tod_zones": len(schema["spatial_node_types"]),
        "token_to_id": token_to_id,
        "id_to_token": {str(idx): tok for tok, idx in token_to_id.items()},
        "spatial_actions": schema["action_tokens"]["spatial_transition"],
        "metabolic_actions": [m["token"] for m in schema["action_tokens"]["metabolic_activity"]],
        "energy_actions": [e["token"] for e in schema["action_tokens"]["energy_interaction"]],
    }


def query_ollama_teacher_situational_priors(model_name: str) -> dict[str, list[float]] | None:
    """Query local Ollama text Teacher LLM for situational TOD refuge soft-priors."""
    prompt = (
        "You are an expert in urban human mobility, outdoor thermal comfort, and building energy.\n"
        "Scenario: Extreme summer urban heatwave in a 3D Transit-Oriented Development (TOD) district.\n"
        "Outdoor sun-exposed street UTCI = 40 C (very strong heat stress). "
        "Indoor TOD mall atrium and underground AC pedestrian link = 24 C.\n\n"
        "Estimate the probability distribution over these 6 next-step actions (must sum to 1.0):\n"
        "0. MOVE_STAY_CURRENT: remain in current space\n"
        "1. MOVE_SHORTEST_SURFACE: walk on sun-exposed ground street\n"
        "2. MOVE_SHADED_ARCADE: detour via shaded colonnade/skybridge\n"
        "3. MOVE_UNDERGROUND_AC_LINK: reroute through air-conditioned underground link\n"
        "4. MOVE_ENTER_THERMAL_REFUGE: enter air-conditioned TOD mall atrium to cool down\n"
        "5. MOVE_SCHEDULED_DESTINATION: proceed directly toward primary destination\n\n"
        "Provide realistic probabilities for two archetypes:\n"
        "- 'commuter_urgent': office/transit commuter with tight schedule\n"
        "- 'shopper_flexible': retail shopper or local resident with flexible schedule\n"
        "Return ONLY JSON matching the schema."
    )
    json_schema = {
        "type": "object",
        "properties": {
            "commuter_urgent": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 6,
                "maxItems": 6,
            },
            "shopper_flexible": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 6,
                "maxItems": 6,
            },
        },
        "required": ["commuter_urgent", "shopper_flexible"],
    }
    try:
        resp = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "format": json_schema,
                "options": {"temperature": 0.0},
            },
            timeout=60,
        )
        resp.raise_for_status()
        raw_text = resp.json().get("response", "{}")
        parsed = json.loads(raw_text)
        result = {}
        for k in ("commuter_urgent", "shopper_flexible"):
            arr = np.array(parsed.get(k, []), dtype=float)
            if arr.shape == (6,) and np.all(arr >= 0) and arr.sum() > 0:
                result[k] = [round(float(p), 5) for p in (arr / arr.sum())]
        return result if len(result) == 2 else None
    except Exception as exc:
        print(f"[INFO] Ollama teacher query skipped ({exc}); using analytical ASHRAE+TOD distillation.")
        return None


def _logistic_val(x: float, params: dict) -> float:
    return float(
        params["floor"]
        + (params["ceil"] - params["floor"])
        / (1.0 + np.exp(-params["k"] * (x - params["x0_c"])))
    )


def _bin_lookup(val: float, bins: list[dict], low_key: str, high_key: str) -> str:
    for b in bins:
        if b[low_key] <= val < b[high_key]:
            return str(b["token"])
    return str(bins[-1]["token"] if val >= bins[-1][low_key] else bins[0]["token"])


def synthesize_calibrated_trajectories(
    schema: dict,
    priors: dict,
    vocab: dict,
    tod_graph: dict,
    num_trajectories: int,
    seed: int = 42,
    ollama_priors: dict[str, list[float]] | None = None,
) -> tuple[list[dict], dict]:
    """Generate & empirically calibrate 96-step English behavioral-thermal trajectories."""
    rng = np.random.default_rng(seed)
    tok2id = vocab["token_to_id"]

    ash_cool_params = priors["ashrae_thermal_comfort"]["logistic_want_cooler"]
    ash_disc_params = priors["ashrae_thermal_comfort"]["logistic_warm_discomfort"]

    # Interpolate 24-hour meteorological & occupancy curves to 96 steps (15-min intervals)
    hours_24 = np.arange(24, dtype=float)
    hours_96 = np.linspace(0.0, 23.75, 96)

    t_temp_96 = np.interp(
        hours_96, hours_24, priors["bdg2_weather_and_archetypes"]["temperate_outdoor_tair_24h_c"]
    )
    t_heat_96 = np.interp(
        hours_96, hours_24, priors["bdg2_weather_and_archetypes"]["heatwave_outdoor_tair_24h_c"]
    )
    # Solar radiation bump converting canyon air temperature into outdoor UTCI
    solar_utci_bump = 6.8 * np.clip(np.sin(np.pi * (hours_96 - 6.5) / 12.5), 0.0, 1.0) ** 1.3

    tod_pulse_96 = np.interp(
        hours_96, hours_24, priors["nyc_tod_transit_pulse"]["weekday_hourly_pulse_prob"]
    )
    tod_pulse_96 = tod_pulse_96 / max(tod_pulse_96.max(), 1e-6)

    buds_occ_96 = np.interp(
        hours_96, hours_24, priors["buds_district_occupancy_cooling"]["weekday_hourly_occupancy_ratio"]
    )

    archetypes = schema["persona_tokens"]["archetypes"]
    archetype_probs = np.array([0.36, 0.24, 0.20, 0.12, 0.08])
    sens_levels = schema["persona_tokens"]["thermal_sensitivity"]
    sens_offsets_c = {"SENS_LOW": -1.6, "SENS_NEUTRAL": 0.0, "SENS_HIGH": +1.8}
    groups = schema["persona_tokens"]["social_group"]

    utci_bins = schema["environmental_tokens"]["outdoor_utci_bins"]
    top_bins = schema["environmental_tokens"]["indoor_top_bins"]
    crowd_bins = schema["swarm_tokens"]["crowding_bins"]
    nodes = tod_graph["nodes"]

    accepted_records: list[dict] = []
    # Track empirical calibration statistics
    top_samples: list[float] = []
    cooler_triggers: list[int] = []
    diurnal_indoor_counts = np.zeros(96, dtype=float)
    surface_share_temperate: list[float] = []
    surface_share_heatwave: list[float] = []
    refuge_share_temperate: list[float] = []
    refuge_share_heatwave: list[float] = []

    attempt = 0
    while len(accepted_records) < num_trajectories and attempt < num_trajectories * 3:
        attempt += 1
        is_heatwave = bool(rng.random() < 0.50)
        weather_blend = rng.uniform(0.85, 1.08) if is_heatwave else rng.uniform(0.90, 1.10)
        t_out_curve = (t_heat_96 if is_heatwave else t_temp_96) * weather_blend
        utci_street_curve = t_out_curve + (solar_utci_bump if is_heatwave else 0.55 * solar_utci_bump)

        role = str(rng.choice(archetypes, p=archetype_probs))
        sens = (
            "SENS_HIGH"
            if role == "ROLE_VULNERABLE_SENIOR" and rng.random() < 0.75
            else str(rng.choice(sens_levels, p=[0.22, 0.53, 0.25]))
        )
        grp = str(
            rng.choice(
                groups,
                p=[0.65, 0.25, 0.10] if role == "ROLE_OFFICE_COMMUTER" else [0.38, 0.37, 0.25],
            )
        )

        # Initial morning zone (residential or metro transit arrival)
        curr_zone = 6 if role != "ROLE_TRANSIT_PASSENGER" else 4
        prev_temp_exp = 25.0

        state_token_ids: list[list[int]] = []
        state_tokens_en: list[list[str]] = []
        continuous_env: list[list[float]] = []
        zone_ids: list[int] = []
        target_spatial: list[int] = []
        target_metabolic: list[int] = []
        target_energy: list[int] = []
        teacher_spatial_probs: list[list[float]] = []

        midday_surface_steps = 0
        midday_refuge_steps = 0
        midday_transit_total = 0

        for t in range(96):
            hr = hours_96[t]
            utci_out = float(utci_street_curve[t])
            node_info = nodes[curr_zone]

            # Background crowd density driven by NYC TOD transit pulse & BUDS occupancy rhythm
            if curr_zone in (2, 4):
                crowd_ratio = float(
                    np.clip(0.22 + 0.72 * tod_pulse_96[t] + rng.normal(0, 0.06), 0.05, 1.25)
                )
            elif curr_zone in (3, 5):
                crowd_ratio = float(
                    np.clip(0.15 + 0.85 * buds_occ_96[t] + rng.normal(0, 0.06), 0.04, 1.18)
                )
            else:
                crowd_ratio = float(
                    np.clip(0.18 + 0.45 * tod_pulse_96[t] + rng.normal(0, 0.05), 0.03, 1.05)
                )

            if is_heatwave and curr_zone in (2, 3) and 11.0 <= hr <= 17.5:
                crowd_ratio = min(1.30, crowd_ratio + 0.22)

            # Zone operative temperature T_op
            if curr_zone == 0:
                t_op = utci_out
            elif curr_zone == 1:
                t_op = float(t_out_curve[t] + 0.25 * solar_utci_bump[t] - 1.2)
            else:
                base_sp = float(node_info["base_setpoint_c"])
                internal_drift = 1.8 * max(0.0, crowd_ratio - 0.45) + (
                    0.8 if is_heatwave and 12.0 <= hr <= 17.0 else 0.0
                )
                t_op = float(base_sp + internal_drift + rng.normal(0, 0.55))

            delta_shock = t_op - prev_temp_exp
            prev_temp_exp = t_op
            if delta_shock <= -5.5:
                shock_tok = "SHOCK_COOLING_RELIEF"
            elif delta_shock >= 5.5:
                shock_tok = "SHOCK_HEAT_EXPOSURE"
            else:
                shock_tok = "SHOCK_MILD"

            utci_tok = _bin_lookup(utci_out, utci_bins, "min_c", "max_c")
            top_tok = _bin_lookup(t_op, top_bins, "min_c", "max_c")
            crowd_tok = _bin_lookup(crowd_ratio, crowd_bins, "min_ratio", "max_ratio")
            flow_tok = (
                "FLOW_SURGING"
                if (t + 1 < 96 and tod_pulse_96[t + 1] - tod_pulse_96[t] > 0.05)
                else ("FLOW_EASING" if (t + 1 < 96 and tod_pulse_96[t + 1] - tod_pulse_96[t] < -0.05) else "FLOW_STEADY")
            )

            # ASHRAE empirical thermal discomfort & cooling preference probabilities
            eff_temp_felt = t_op + sens_offsets_c[sens]
            p_want_cool = _logistic_val(eff_temp_felt, ash_cool_params)
            p_heat_stress_out = _logistic_val(utci_out + sens_offsets_c[sens], ash_disc_params)

            # Construct teacher soft probability distribution over 6 spatial transition actions:
            # [0: STAY, 1: SURFACE, 2: ARCADE, 3: UNDERGROUND_AC, 4: MALL_REFUGE, 5: SCHEDULED_DEST]
            logits = np.array([1.8, -0.4, -0.3, -0.4, -0.6, -0.2], dtype=float)

            # Schedule anchor transitions anchored by NYC TOD & BUDS diurnal curves
            in_morning_commute = 7.25 <= hr <= 9.5
            in_lunch_window = 11.75 <= hr <= 13.75
            in_evening_peak = 17.25 <= hr <= 19.75
            in_daytime_active = 9.5 < hr < 20.5

            is_moving_window = False
            if role == "ROLE_OFFICE_COMMUTER":
                if (in_morning_commute and curr_zone != 5) or (in_evening_peak and curr_zone != 6):
                    is_moving_window = True
                    logits[5] += 1.6
                    logits[0] -= 2.0
                elif in_lunch_window and curr_zone == 5 and rng.random() < 0.35:
                    is_moving_window = True
                    logits[0] -= 1.4
                elif curr_zone in (5, 6) and not in_lunch_window:
                    logits[0] += 2.2
            elif role in ("ROLE_RETAIL_SHOPPER", "ROLE_LOCAL_RESIDENT", "ROLE_VULNERABLE_SENIOR"):
                if 10.0 <= hr <= 19.5 and (curr_zone in (0, 1, 2, 4) or rng.random() < 0.25):
                    is_moving_window = True
                    logits[0] -= 1.1
            elif role == "ROLE_TRANSIT_PASSENGER":
                if in_morning_commute or in_evening_peak or in_lunch_window:
                    is_moving_window = True
                    logits[5] += 1.3
                    logits[0] -= 1.5

            # Microclimate thermal-refuge routing vs. surface street exposure
            if is_moving_window or curr_zone in (0, 1):
                logits[1] += 1.5 - 3.4 * p_heat_stress_out  # Surface street penalized under high UTCI
                logits[2] += 1.0 + 0.7 * p_heat_stress_out  # Shaded arcade moderate buffer
                logits[3] += 0.6 + 2.6 * p_heat_stress_out  # Underground AC link strongly favored
                logits[4] += 0.3 + 2.9 * p_heat_stress_out * (
                    0.55 if role == "ROLE_OFFICE_COMMUTER" else 1.25
                )

                # Blend optional Ollama teacher prior when under strong heat stress
                if ollama_priors is not None and utci_out >= 36.0:
                    key = (
                        "commuter_urgent"
                        if role in ("ROLE_OFFICE_COMMUTER", "ROLE_TRANSIT_PASSENGER")
                        else "shopper_flexible"
                    )
                    teacher_prior = np.log(np.clip(ollama_priors[key], 1e-4, 1.0))
                    logits = 0.75 * logits + 0.25 * teacher_prior

            # Swarm congestion game feedback: deter herding into over-capacity corridors/atriums
            if crowd_ratio > 0.82 and curr_zone in (2, 3):
                logits[3 if curr_zone == 2 else 4] -= 1.6 * (crowd_ratio - 0.82)
                logits[2] += 0.8

            probs_spatial = np.exp(logits - logits.max())
            probs_spatial = probs_spatial / probs_spatial.sum()
            act_sp = int(rng.choice(6, p=probs_spatial))

            # Execute topological transition across the 3D TOD graph
            prev_zone = curr_zone
            if act_sp == 0:
                next_zone = curr_zone
            elif act_sp == 1:
                next_zone = 0
            elif act_sp == 2:
                next_zone = 1
            elif act_sp == 3:
                next_zone = 2 if 2 in tod_graph["adjacency"][str(curr_zone)] else 0
            elif act_sp == 4:
                next_zone = 3 if 3 in tod_graph["adjacency"][str(curr_zone)] else 2
            else:
                if role == "ROLE_OFFICE_COMMUTER":
                    next_zone = 5 if hr < 16.5 else 6
                elif role == "ROLE_TRANSIT_PASSENGER":
                    next_zone = 4 if hr < 17.0 else 3
                else:
                    next_zone = 3 if (in_daytime_active and hr < 18.0) else 6
                if next_zone not in tod_graph["adjacency"][str(curr_zone)]:
                    next_zone = 2 if 2 in tod_graph["adjacency"][str(curr_zone)] else 0

            # Metabolic activity head: [0: SEATED_REST, 1: OFFICE_WORK, 2: RETAIL_BROWSE, 3: BRISK_WALK]
            if next_zone != prev_zone or curr_zone in (0, 1, 2, 4):
                act_met = 3 if act_sp in (1, 2, 3, 5) and next_zone != prev_zone else 2
            elif curr_zone == 5:
                act_met = 1
            elif curr_zone == 3:
                act_met = 2 if rng.random() < 0.65 else 0
            else:
                act_met = 0

            # Building energy interaction head:
            # [0: NONE, 1: PORTAL_CROSSING, 2: WORKSTATION_ON, 3: COOL_1C, 4: COOL_2C, 5: ECO_UP, 6: AC_OFF]
            crossed_envelope = (
                nodes[prev_zone]["is_conditioned"] != nodes[next_zone]["is_conditioned"]
            )
            if crossed_envelope:
                act_eng = 1  # Portal crossing infiltration cooling load trigger!
            elif curr_zone in (5, 6) and nodes[curr_zone]["is_conditioned"]:
                # Calibrated directly to ASHRAE `p_want_cool` empirical probability!
                if 20.0 <= t_op <= 34.0:
                    top_samples.append(eff_temp_felt)
                u = rng.random()
                if u < p_want_cool:
                    if 20.0 <= t_op <= 34.0:
                        cooler_triggers.append(1)
                    act_eng = 4 if (eff_temp_felt >= 28.0 and rng.random() < 0.45) else 3
                else:
                    if 20.0 <= t_op <= 34.0:
                        cooler_triggers.append(0)
                    if curr_zone == 5 and 9.0 <= hr <= 17.5:
                        act_eng = 2  # Office workstation plug load active
                    elif eff_temp_felt < 21.8 and rng.random() < 0.30:
                        act_eng = 5  # Eco setback upward
                    else:
                        act_eng = 0
            else:
                act_eng = 0

            if nodes[next_zone]["is_conditioned"] and next_zone in (3, 5):
                diurnal_indoor_counts[t] += 1.0

            if 11.5 <= hr <= 16.5 and act_sp in (1, 2, 3, 4):
                midday_transit_total += 1
                if act_sp == 1:
                    midday_surface_steps += 1
                elif act_sp in (3, 4):
                    midday_refuge_steps += 1

            toks_step = [
                role,
                sens,
                grp,
                nodes[curr_zone]["code"],
                utci_tok,
                top_tok,
                shock_tok,
                crowd_tok,
                flow_tok,
            ]
            state_tokens_en.append(toks_step)
            state_token_ids.append([tok2id[x] for x in toks_step])
            continuous_env.append(
                [
                    round((utci_out - 25.0) / 15.0, 4),
                    round((t_op - 24.0) / 8.0, 4),
                    round(crowd_ratio, 4),
                    round(hr / 24.0, 4),
                ]
            )
            zone_ids.append(curr_zone)
            target_spatial.append(act_sp)
            target_metabolic.append(act_met)
            target_energy.append(act_eng)
            teacher_spatial_probs.append([round(float(p), 5) for p in probs_spatial])

            curr_zone = next_zone

        # Rejection sampling check: ensure realistic daily activity entropy (non-degenerate chain)
        unique_zones_visited = len(set(zone_ids))
        if unique_zones_visited < 2:
            continue

        if midday_transit_total > 0:
            s_ratio = midday_surface_steps / midday_transit_total
            r_ratio = midday_refuge_steps / midday_transit_total
            if is_heatwave:
                surface_share_heatwave.append(s_ratio)
                refuge_share_heatwave.append(r_ratio)
            else:
                surface_share_temperate.append(s_ratio)
                refuge_share_temperate.append(r_ratio)

        accepted_records.append(
            {
                "trajectory_id": f"traj_{len(accepted_records):06d}",
                "climate_regime": "EXTREME_HEATWAVE" if is_heatwave else "TEMPERATE_SUMMER",
                "persona": role,
                "sensitivity": sens,
                "social_group": grp,
                "state_token_ids": state_token_ids,
                "continuous_env": continuous_env,
                "zone_ids": zone_ids,
                "target_spatial": target_spatial,
                "target_metabolic": target_metabolic,
                "target_energy": target_energy,
                "teacher_spatial_probs": teacher_spatial_probs,
                "preview_tokens_en": state_tokens_en if len(accepted_records) < 25 else None,
            }
        )

    # Compute quantitative empirical calibration metrics against ASHRAE DB-II
    top_arr = np.array(top_samples)
    cool_arr = np.array(cooler_triggers)
    cal_curve = []
    kl_terms = []
    sq_errs = []
    for item in priors["ashrae_thermal_comfort"]["binned_curve"]:
        tc = item["t_op_c"]
        if 20.0 <= tc <= 33.0:
            mask = np.abs(top_arr - tc) <= 0.65
            if mask.sum() >= 25:
                p_sim = float(np.clip(cool_arr[mask].mean(), 1e-4, 1.0 - 1e-4))
                p_emp = float(np.clip(item["p_want_cooler"], 1e-4, 1.0 - 1e-4))
                kl = p_emp * np.log(p_emp / p_sim) + (1 - p_emp) * np.log((1 - p_emp) / (1 - p_sim))
                kl_terms.append(float(kl))
                sq_errs.append((p_sim - p_emp) ** 2)
                cal_curve.append(
                    {"t_op_c": tc, "p_ashrae_emp": round(p_emp, 4), "p_corpus_cal": round(p_sim, 4)}
                )

    norm_diurnal_sim = diurnal_indoor_counts / max(float(diurnal_indoor_counts.max()), 1.0)
    norm_buds_ref = buds_occ_96 / max(float(buds_occ_96.max()), 1.0)
    diurnal_corr = float(np.corrcoef(norm_diurnal_sim, norm_buds_ref)[0, 1])

    report = {
        "num_accepted_trajectories": len(accepted_records),
        "total_decision_token_steps": len(accepted_records) * 96,
        "ashrae_cooling_preference_kl_divergence": round(float(np.mean(kl_terms)), 5),
        "ashrae_cooling_preference_rmse": round(float(np.sqrt(np.mean(sq_errs))), 4),
        "diurnal_occupancy_pearson_r_vs_buds": round(diurnal_corr, 4),
        "midday_surface_street_share_temperate": round(float(np.mean(surface_share_temperate)), 4),
        "midday_surface_street_share_heatwave": round(float(np.mean(surface_share_heatwave)), 4),
        "midday_ac_refuge_share_temperate": round(float(np.mean(refuge_share_temperate)), 4),
        "midday_ac_refuge_share_heatwave": round(float(np.mean(refuge_share_heatwave)), 4),
        "calibrated_thermal_curve": cal_curve,
        "corpus_normalized_diurnal_96": [round(float(v), 4) for v in norm_diurnal_sim],
    }
    return accepted_records, report


def render_figure1_empirical_calibration(priors: dict, report: dict) -> tuple[Path, Path]:
    """Render Figure 1 in strict Times New Roman + STIX math typography."""
    font_info = apply_journal_style(base_fontsize=10.0, dpi=300)
    print(f"[VIZ] Active typography engine: {font_info}")

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    fig.subplots_adjust(hspace=0.34, wspace=0.26)

    # Panel (a): ASHRAE DB-II Cooling Preference & Discomfort vs. Calibrated Corpus
    ax = axes[0, 0]
    ash_bins = priors["ashrae_thermal_comfort"]["binned_curve"]
    tx = [b["t_op_c"] for b in ash_bins]
    y_cool = [b["p_want_cooler"] for b in ash_bins]
    y_disc = [b["p_warm_discomfort"] for b in ash_bins]

    t_grid = np.linspace(17.5, 34.0, 200)
    p_fit = [
        _logistic_val(v, priors["ashrae_thermal_comfort"]["logistic_want_cooler"]) for v in t_grid
    ]
    cal_pts = report["calibrated_thermal_curve"]

    n_pref = priors["ashrae_thermal_comfort"]["preference_valid_records"]
    ax.scatter(
        tx,
        y_cool,
        color=JOURNAL_PALETTE["navy"],
        s=28,
        zorder=4,
        label=f"ASHRAE DB-II Empirical ($n = {n_pref:,}$)".replace(",", "{,}"),
    )
    ax.plot(
        t_grid,
        p_fit,
        color=JOURNAL_PALETTE["navy"],
        lw=1.8,
         label="Fitted Logistic Thermal Prior",
    )
    ax.plot(
        [c["t_op_c"] for c in cal_pts],
        [c["p_corpus_cal"] for c in cal_pts],
        marker="^",
        ms=5.5,
        ls="--",
        lw=1.5,
        color=JOURNAL_PALETTE["crimson"],
        zorder=5,
        label=f"Swarm-SLM Corpus (KL = {report['ashrae_cooling_preference_kl_divergence']:.4f})",
    )
    ax.plot(
        tx,
        y_disc,
        marker="s",
        ms=3.8,
        lw=1.2,
        ls=":",
        color=JOURNAL_PALETTE["amber"],
        label=r"Warm Discomfort ($\mathrm{TSV} \geq +1.5$)",
    )
    ax.set_title("(a) Micro Thermal Preference & Corpus Calibration")
    ax.set_xlabel(r"Operative Temperature $T_{\mathrm{op}}$ ($^\circ\mathrm{C}$)")
    ax.set_ylabel("Trigger Probability")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(loc="upper left")

    # Panel (b): Diurnal TOD Transit Pulse (NYC) & District Occupancy (BUDS vs. Corpus)
    ax = axes[0, 1]
    hrs_24 = np.arange(24)
    hrs_96 = np.linspace(0, 23.75, 96)

    nyc_wk = np.array(priors["nyc_tod_transit_pulse"]["weekday_hourly_pulse_prob"])
    nyc_wk = nyc_wk / max(nyc_wk.max(), 1e-6)
    buds_wk = np.array(
        priors["buds_district_occupancy_cooling"]["weekday_hourly_occupancy_ratio"]
    )
    buds_wk = buds_wk / max(buds_wk.max(), 1e-6)

    ax.fill_between(
        hrs_24,
        0,
        nyc_wk,
        color=JOURNAL_PALETTE["amber"],
        alpha=0.20,
        label="Manhattan TOD Transit Pulse (Empirical)",
    )
    ax.plot(hrs_24, nyc_wk, color=JOURNAL_PALETTE["amber"], lw=1.4, ls="-.")
    ax.plot(
        hrs_24,
        buds_wk,
        color=JOURNAL_PALETTE["teal"],
        marker="o",
        ms=4.0,
        lw=1.8,
        label="BUDS District Wi-Fi Occupancy (Empirical)",
    )
    ax.plot(
        hrs_96,
        report["corpus_normalized_diurnal_96"],
        color=JOURNAL_PALETTE["navy"],
        lw=1.8,
        ls="--",
        label=f"Swarm-SLM Corpus ($r = {report['diurnal_occupancy_pearson_r_vs_buds']:.3f}$)",
    )
    ax.set_title("(b) Diurnal TOD Mobility Pulse & Indoor Occupancy")
    ax.set_xlabel("Local Time of Day (Hour)")
    ax.set_ylabel("Normalized Activity Intensity")
    ax.set_xlim(0, 23.75)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax.set_ylim(0, 1.36)
    ax.legend(loc="upper left")

    # Panel (c): BUDS Co-Measured Indoor Crowd Occupancy -> Chilled-Water Cooling Load
    ax = axes[1, 0]
    pts = np.array(priors["buds_district_occupancy_cooling"]["scatter_subsample"])
    bins_oc = priors["buds_district_occupancy_cooling"]["binned_occupancy_to_cooling"]
    if len(pts) > 0:
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=14,
            alpha=0.25,
            color=JOURNAL_PALETTE["slate"],
            edgecolors="none",
            label="Hourly Building Observations",
        )
    if bins_oc:
        bx = [b["occ_ratio_mid"] for b in bins_oc]
        by = [b["cooling_ratio_mean"] for b in bins_oc]
        bs = [0.5 * b["cooling_ratio_std"] for b in bins_oc]
        ax.errorbar(
            bx,
            by,
            yerr=bs,
            fmt="o-",
            color=JOURNAL_PALETTE["crimson"],
            lw=2.0,
            ms=5.2,
            capsize=3,
            label=(
                f"Empirical Mean $\\pm 0.5\\sigma$ "
                f"(Slope = {priors['buds_district_occupancy_cooling']['mean_occupancy_cooling_elasticity']:.2f})"
            ),
        )
    ax.set_title("(c) Empirical Crowd-to-Cooling Load Coupling (BUDS)")
    ax.set_xlabel(r"Normalized Indoor Wi-Fi Occupancy Ratio $\rho_{\mathrm{occ}}$")
    ax.set_ylabel(r"Normalized Chilled-Water Load $Q_{\mathrm{cool}} / Q_{98}$")
    ax.set_xlim(0.0, 1.15)
    ax.set_ylim(0.0, 1.18)
    ax.legend(loc="upper left")

    # Panel (d): 3D TOD Microclimate-Driven Thermal Refuge Migration in Corpus
    ax = axes[1, 1]
    categories = [
        "Sun-Exposed\nSurface Street",
        "Underground AC Link\n& TOD Mall Refuge",
    ]
    temp_vals = [
        report["midday_surface_street_share_temperate"] * 100.0,
        report["midday_ac_refuge_share_temperate"] * 100.0,
    ]
    heat_vals = [
        report["midday_surface_street_share_heatwave"] * 100.0,
        report["midday_ac_refuge_share_heatwave"] * 100.0,
    ]

    x_pos = np.arange(len(categories))
    width = 0.32
    bars1 = ax.bar(
        x_pos - width / 2,
        temp_vals,
        width,
        color=JOURNAL_PALETTE["teal"],
        alpha=0.88,
        label=r"Temperate Summer ($T_{\max} \approx 26^\circ\mathrm{C}$)",
    )
    bars2 = ax.bar(
        x_pos + width / 2,
        heat_vals,
        width,
        color=JOURNAL_PALETTE["crimson"],
        alpha=0.88,
        label=r"Extreme Heatwave ($\mathrm{UTCI}_{\max} > 41^\circ\mathrm{C}$)",
    )
    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.8,
            )

    ax.set_title("(d) Midday (11:30–16:30) 3D TOD Route & Refuge Shift")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(categories)
    ax.set_ylabel("Share of Midday Pedestrian Movement (%)")
    ax.set_ylim(0, max(max(temp_vals), max(heat_vals)) * 1.24)
    ax.legend(loc="upper left")

    return save_publication_figure(
        fig, FIG_DIR / "fig01_empirical_priors_and_corpus_calibration"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build empirically calibrated English pretraining corpus for Swarm-SLM."
    )
    parser.add_argument("--num-train", type=int, default=3000, help="Training 24h trajectories.")
    parser.add_argument("--num-val", type=int, default=600, help="Validation 24h trajectories.")
    parser.add_argument(
        "--ollama-teacher",
        type=str,
        default="gemma3:4b",
        help="Local Ollama text model tag (e.g. 'gemma3:4b') for teacher prior blending.",
    )
    args = parser.parse_args()

    schema = yaml.safe_load(SCHEMA_PATH.read_text(encoding="utf-8"))
    priors = json.loads(PRIORS_PATH.read_text(encoding="utf-8"))

    tod_graph = build_3d_tod_spatial_graph()
    GRAPH_OUT.write_text(json.dumps(tod_graph, indent=2), encoding="utf-8")

    vocab = build_english_vocabulary(schema)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    (CORPUS_DIR / "vocab_en.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    print(f"[VOCAB] Built 100% English domain vocabulary ({vocab['vocab_size']} structured tokens)")

    ollama_priors = None
    if args.ollama_teacher:
        print(f"[TEACHER] Querying local Ollama model '{args.ollama_teacher}' ...")
        ollama_priors = query_ollama_teacher_situational_priors(args.ollama_teacher)
        if ollama_priors is not None:
            teacher_out = CORPUS_DIR / "teacher_priors_en.json"
            teacher_out.write_text(
                json.dumps(
                    {
                        "teacher_model": args.ollama_teacher,
                        "actions": vocab["spatial_actions"],
                        "situational_priors": ollama_priors,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[TEACHER] Saved '{args.ollama_teacher}' situational priors -> {teacher_out.name}")
        else:
            print(f"[TEACHER] WARNING: '{args.ollama_teacher}' did not return valid JSON priors.")

    total_needed = args.num_train + args.num_val
    print(f"[CORPUS] Generating & calibrating {total_needed:,} full-day (96-step) trajectories ...")
    records, report = synthesize_calibrated_trajectories(
        schema=schema,
        priors=priors,
        vocab=vocab,
        tod_graph=tod_graph,
        num_trajectories=total_needed,
        seed=2026,
        ollama_priors=ollama_priors,
    )

    train_recs = records[: args.num_train]
    val_recs = records[args.num_train :]

    preview_path = CORPUS_DIR / "corpus_readable_preview_en.jsonl"
    with preview_path.open("w", encoding="utf-8") as f_prev:
        for r in train_recs[:15]:
            if r.get("preview_tokens_en") is not None:
                preview_obj = {
                    "trajectory_id": r["trajectory_id"],
                    "climate_regime": r["climate_regime"],
                    "persona": r["persona"],
                    "sensitivity": r["sensitivity"],
                    "social_group": r["social_group"],
                    "sample_steps_08h_13h_18h": [
                        {
                            "step": s,
                            "local_hour": round(s * 0.25, 2),
                            "state_tokens_en": r["preview_tokens_en"][s],
                            "spatial_action": vocab["spatial_actions"][r["target_spatial"][s]],
                            "metabolic_action": vocab["metabolic_actions"][r["target_metabolic"][s]],
                            "energy_trigger": vocab["energy_actions"][r["target_energy"][s]],
                        }
                        for s in (32, 52, 72)
                    ],
                }
                f_prev.write(json.dumps(preview_obj) + "\n")

    for r in records:
        r.pop("preview_tokens_en", None)

    train_path = CORPUS_DIR / "swarm_slm_pretrain_train.jsonl"
    val_path = CORPUS_DIR / "swarm_slm_pretrain_val.jsonl"
    with train_path.open("w", encoding="utf-8") as f_tr:
        for r in train_recs:
            f_tr.write(json.dumps(r) + "\n")
    with val_path.open("w", encoding="utf-8") as f_va:
        for r in val_recs:
            f_va.write(json.dumps(r) + "\n")

    report["teacher_model"] = args.ollama_teacher if args.ollama_teacher else None
    report["teacher_priors_applied"] = ollama_priors is not None
    (CORPUS_DIR / "calibration_report_en.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        f"[CALIBRATION] ASHRAE KL = {report['ashrae_cooling_preference_kl_divergence']:.5f} | "
        f"RMSE = {report['ashrae_cooling_preference_rmse']:.4f} | "
        f"Diurnal Pearson r = {report['diurnal_occupancy_pearson_r_vs_buds']:.4f}"
    )

    pdf_p, png_p = render_figure1_empirical_calibration(priors, report)
    print(f"[FIGURE 1] Exported publication plots -> {pdf_p.name}, {png_p.name}")


if __name__ == "__main__":
    main()
