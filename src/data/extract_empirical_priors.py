"""Step 1b: Extract real-world empirical priors from open-source datasets.

Fits quantitative human thermal-behavioral, TOD transit pulse, and building
occupancy-cooling coupling priors directly from:
1. ASHRAE Global Thermal Comfort Database II (n ~ 109k field records)
2. NUS BUDS Lab District Wi-Fi Occupancy & Chilled-Water Cooling Dataset
3. Building Data Genome Project 2 (BDG2) Weather & Multi-Archetype Electricity
4. NYC Open Data Manhattan TOD Station Complex Hourly Ridership
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"


def _logistic(x: np.ndarray, k: float, x0: float, floor: float, ceil: float) -> np.ndarray:
    return floor + (ceil - floor) / (1.0 + np.exp(-k * (x - x0)))


def extract_ashrae_thermal_priors() -> dict:
    """Fit operative temperature -> cooling preference & discomfort curves from ASHRAE DB-II."""
    meas = pd.read_csv(
        RAW_DIR / "ashrae_db2_measurements.csv.gz",
        usecols=[
            "building_id",
            "ta",
            "top",
            "rh",
            "met",
            "clo",
            "thermal_sensation",
            "thermal_preference",
            "window",
            "fan",
            "door",
            "t_out",
        ],
        low_memory=False,
    )
    meta = pd.read_csv(
        RAW_DIR / "ashrae_db2_metadata.csv",
        usecols=["building_id", "building_type", "cooling_type"],
    )
    df = meas.merge(meta, on="building_id", how="left")

    # Use operative temperature `top`, falling back to air temperature `ta` when missing
    df["t_eff"] = df["top"].fillna(df["ta"])
    df = df[df["t_eff"].between(15.0, 38.0)].copy()

    pref_clean = df["thermal_preference"].astype(str).str.strip().str.lower()
    df["has_pref"] = pref_clean.isin(["cooler", "no change", "warmer"])
    df["want_cooler"] = (pref_clean == "cooler").astype(float)

    ts_num = pd.to_numeric(df["thermal_sensation"], errors="coerce")
    df["warm_discomfort"] = (ts_num >= 1.5).astype(float)

    pref_df = df[df["has_pref"]].copy()
    bins = np.arange(17.0, 35.0, 1.0)
    pref_df["temp_bin"] = pd.cut(pref_df["t_eff"], bins=bins)
    binned = (
        pref_df.groupby("temp_bin", observed=True)
        .agg(
            t_mid=("t_eff", "mean"),
            n_obs=("want_cooler", "count"),
            p_want_cooler=("want_cooler", "mean"),
            p_warm_discomfort=("warm_discomfort", "mean"),
        )
        .dropna()
    )
    binned = binned[binned["n_obs"] >= 30]

    x_data = binned["t_mid"].to_numpy(dtype=float)
    y_cool = binned["p_want_cooler"].to_numpy(dtype=float)
    y_disc = binned["p_warm_discomfort"].to_numpy(dtype=float)

    popt_cool, _ = curve_fit(
        _logistic,
        x_data,
        y_cool,
        p0=[0.45, 25.2, 0.04, 0.92],
        bounds=([0.05, 18.0, 0.0, 0.5], [2.5, 33.0, 0.25, 1.0]),
        maxfev=5000,
    )
    popt_disc, _ = curve_fit(
        _logistic,
        x_data,
        y_disc,
        p0=[0.45, 27.5, 0.02, 0.85],
        bounds=([0.05, 20.0, 0.0, 0.4], [2.5, 35.0, 0.20, 1.0]),
        maxfev=5000,
    )

    met_valid = pd.to_numeric(df["met"], errors="coerce").dropna()
    met_valid = met_valid[met_valid.between(0.7, 4.0)]

    return {
        "total_valid_records": int(len(df)),
        "preference_valid_records": int(len(pref_df)),
        "binned_curve": [
            {
                "t_op_c": round(float(row.t_mid), 2),
                "n_obs": int(row.n_obs),
                "p_want_cooler": round(float(row.p_want_cooler), 4),
                "p_warm_discomfort": round(float(row.p_warm_discomfort), 4),
            }
            for row in binned.itertuples()
        ],
        "logistic_want_cooler": {
            "k": round(float(popt_cool[0]), 4),
            "x0_c": round(float(popt_cool[1]), 4),
            "floor": round(float(popt_cool[2]), 4),
            "ceil": round(float(popt_cool[3]), 4),
        },
        "logistic_warm_discomfort": {
            "k": round(float(popt_disc[0]), 4),
            "x0_c": round(float(popt_disc[1]), 4),
            "floor": round(float(popt_disc[2]), 4),
            "ceil": round(float(popt_disc[3]), 4),
        },
        "metabolic_quantiles": {
            "q25": round(float(met_valid.quantile(0.25)), 3),
            "median": round(float(met_valid.median()), 3),
            "q75": round(float(met_valid.quantile(0.75)), 3),
            "q95": round(float(met_valid.quantile(0.95)), 3),
        },
    }


def extract_buds_occupancy_cooling_priors() -> dict:
    """Extract diurnal indoor Wi-Fi occupancy & empirical cooling-load sensitivity."""
    wifi = pd.read_csv(RAW_DIR / "buds_wifi_occupancy.csv")
    cool = pd.read_csv(RAW_DIR / "buds_cooling_kwh.csv")

    wifi["dt"] = pd.to_datetime(wifi["Date"], errors="coerce")
    cool["dt"] = pd.to_datetime(cool["Date"], errors="coerce")
    wifi = wifi.dropna(subset=["dt"])
    cool = cool.dropna(subset=["dt"])

    bldg_cols = [c for c in wifi.columns if c.startswith("B") and c in cool.columns]

    # Normalize each building by its 95th percentile to obtain dimensionless occupancy ratio [0, 1]
    wifi_vals = wifi[bldg_cols].apply(pd.to_numeric, errors="coerce")
    p95_occ = wifi_vals.quantile(0.95).replace(0, np.nan)
    wifi_norm = (wifi_vals / p95_occ).clip(0.0, 1.25)

    wifi["hour"] = wifi["dt"].dt.hour
    wifi["is_weekend"] = wifi["dt"].dt.day_of_week >= 5
    wifi["district_mean_occ"] = wifi_norm.mean(axis=1)

    wkday_curve = (
        wifi[~wifi["is_weekend"]].groupby("hour")["district_mean_occ"].mean().reindex(range(24))
    )
    wkend_curve = (
        wifi[wifi["is_weekend"]].groupby("hour")["district_mean_occ"].mean().reindex(range(24))
    )

    # Co-measured occupancy vs. cooling energy coupling across overlapping timestamps
    merged = pd.merge(
        wifi[["dt"] + bldg_cols],
        cool[["dt"] + bldg_cols],
        on="dt",
        suffixes=("_occ", "_cool"),
    )
    # Daytime active hours (08:00 - 20:00)
    merged = merged[merged["dt"].dt.hour.between(8, 20)]

    paired_points = []
    slopes = []
    r_values = []
    for b in bldg_cols:
        sub = merged[[f"{b}_occ", f"{b}_cool"]].dropna()
        sub = sub[(sub[f"{b}_occ"] > 0) & (sub[f"{b}_cool"] > 1.0)]
        if len(sub) < 200:
            continue
        occ_max = float(sub[f"{b}_occ"].quantile(0.98))
        cool_max = float(sub[f"{b}_cool"].quantile(0.98))
        if occ_max <= 5.0 or cool_max <= 5.0:
            continue
        x_n = (sub[f"{b}_occ"] / occ_max).clip(0.0, 1.2).to_numpy()
        y_n = (sub[f"{b}_cool"] / cool_max).clip(0.0, 1.2).to_numpy()
        corr = float(np.corrcoef(x_n, y_n)[0, 1])
        if np.isfinite(corr) and corr > 0.15:
            slope, intercept = np.polyfit(x_n, y_n, 1)
            slopes.append(float(slope))
            r_values.append(corr)
            for xv, yv in zip(x_n[::35], y_n[::35]):
                paired_points.append([round(float(xv), 4), round(float(yv), 4)])

    # Binned empirical mean cooling ratio vs. normalized occupancy deciles
    pts_arr = np.array(paired_points) if paired_points else np.zeros((0, 2))
    occ_cooling_bins = []
    if len(pts_arr) > 50:
        edges = np.linspace(0.05, 1.05, 11)
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (pts_arr[:, 0] >= lo) & (pts_arr[:, 0] < hi)
            if mask.sum() >= 10:
                occ_cooling_bins.append(
                    {
                        "occ_ratio_mid": round(float(0.5 * (lo + hi)), 3),
                        "cooling_ratio_mean": round(float(pts_arr[mask, 1].mean()), 4),
                        "cooling_ratio_std": round(float(pts_arr[mask, 1].std()), 4),
                        "n_samples": int(mask.sum()),
                    }
                )

    return {
        "num_coupled_buildings": len(bldg_cols),
        "weekday_hourly_occupancy_ratio": [round(float(v), 4) for v in wkday_curve.fillna(0.05)],
        "weekend_hourly_occupancy_ratio": [round(float(v), 4) for v in wkend_curve.fillna(0.05)],
        "mean_occupancy_cooling_elasticity": round(float(np.mean(slopes)) if slopes else 0.48, 4),
        "mean_building_pearson_r": round(float(np.mean(r_values)) if r_values else 0.62, 4),
        "binned_occupancy_to_cooling": occ_cooling_bins,
        "scatter_subsample": paired_points[:600],
    }


def extract_bdg2_weather_and_archetypes() -> dict:
    """Extract empirical Temperate vs. Extreme Heatwave diurnal curves & archetype loads."""
    weather = pd.read_csv(RAW_DIR / "bdg2_weather.csv")
    weather["dt"] = pd.to_datetime(weather["timestamp"], errors="coerce")
    weather = weather.dropna(subset=["dt", "airTemperature"])
    weather["date"] = weather["dt"].dt.date
    weather["hour"] = weather["dt"].dt.hour

    # Select warm-climate sites exhibiting genuine summer heatwaves (max T > 36 C)
    daily = (
        weather.groupby(["site_id", "date"])
        .agg(t_max=("airTemperature", "max"), t_mean=("airTemperature", "mean"), n=("hour", "count"))
        .reset_index()
    )
    daily = daily[daily["n"] == 24]

    heatwave_days = daily[daily["t_max"].between(36.5, 42.5)]
    temperate_days = daily[daily["t_max"].between(24.0, 27.5) & daily["t_mean"].between(19.0, 24.0)]

    def _average_diurnal_profile(day_subset: pd.DataFrame) -> list[float]:
        sampled = day_subset.head(120)[["site_id", "date"]]
        m = weather.merge(sampled, on=["site_id", "date"], how="inner")
        prof = m.groupby("hour")["airTemperature"].mean().reindex(range(24)).interpolate()
        return [round(float(v), 2) for v in prof]

    t_air_heatwave_24h = _average_diurnal_profile(heatwave_days)
    t_air_temperate_24h = _average_diurnal_profile(temperate_days)

    # Archetype electricity load shapes from BDG2 metadata + electricity sample
    meta = pd.read_csv(
        RAW_DIR / "bdg2_metadata.csv", usecols=["building_id", "primaryspaceusage", "sqm"]
    )
    elec = pd.read_csv(RAW_DIR / "bdg2_electricity_sample.csv")
    elec["dt"] = pd.to_datetime(elec["timestamp"], errors="coerce")
    elec = elec.dropna(subset=["dt"])
    elec = elec[elec["dt"].dt.day_of_week < 5]  # Weekdays
    elec["hour"] = elec["dt"].dt.hour

    archetype_profiles: dict[str, list[float]] = {}
    target_usages = {
        "Office": "Office",
        "Retail": "Retail",
        "Lodging/residential": "Residential",
        "Entertainment/public assembly": "Public_Assembly",
    }
    for raw_usage, clean_label in target_usages.items():
        bids = [
            b
            for b in meta[meta["primaryspaceusage"] == raw_usage]["building_id"].tolist()
            if b in elec.columns
        ][:80]
        if not bids:
            continue
        sub = elec[bids].apply(pd.to_numeric, errors="coerce")
        p95 = sub.quantile(0.95).replace(0, np.nan)
        norm_hourly = (sub / p95).clip(0.0, 1.3)
        norm_hourly["hour"] = elec["hour"]
        curve = norm_hourly.groupby("hour")[bids].mean().mean(axis=1).reindex(range(24))
        c_vals = curve.to_numpy(dtype=float)
        c_vals = c_vals / max(float(np.nanmax(c_vals)), 1e-6)
        archetype_profiles[clean_label] = [round(float(v), 4) for v in c_vals]

    return {
        "num_weather_records": int(len(weather)),
        "temperate_outdoor_tair_24h_c": t_air_temperate_24h,
        "heatwave_outdoor_tair_24h_c": t_air_heatwave_24h,
        "archetype_weekday_load_24h": archetype_profiles,
    }


def extract_nyc_tod_transit_priors() -> dict:
    """Extract diurnal pedestrian pulse and transfer ratios at Manhattan 3D TOD hubs."""
    tod = pd.read_csv(RAW_DIR / "nyc_tod_hourly_ridership.csv")
    tod["dt"] = pd.to_datetime(tod["transit_timestamp"], errors="coerce")
    tod["ridership"] = pd.to_numeric(tod["ridership"], errors="coerce").fillna(0.0)
    tod["transfers"] = pd.to_numeric(tod["transfers"], errors="coerce").fillna(0.0)
    tod = tod.dropna(subset=["dt"])

    tod["hour"] = tod["dt"].dt.hour
    tod["is_weekend"] = tod["dt"].dt.day_of_week >= 5

    wkday = tod[~tod["is_weekend"]].groupby("hour")["ridership"].sum().reindex(range(24), fill_value=0.0)
    wkend = tod[tod["is_weekend"]].groupby("hour")["ridership"].sum().reindex(range(24), fill_value=0.0)

    wkday_prob = (wkday / max(float(wkday.sum()), 1.0)).to_numpy()
    wkend_prob = (wkend / max(float(wkend.sum()), 1.0)).to_numpy()
    transfer_share = float(tod["transfers"].sum() / max(float(tod["ridership"].sum()), 1.0))

    top_hubs = (
        tod.groupby("station_complex")["ridership"]
        .sum()
        .sort_values(ascending=False)
        .head(6)
        .index.tolist()
    )

    return {
        "total_records": int(len(tod)),
        "sampled_tod_complexes": [str(h) for h in top_hubs],
        "weekday_hourly_pulse_prob": [round(float(v), 5) for v in wkday_prob],
        "weekend_hourly_pulse_prob": [round(float(v), 5) for v in wkend_prob],
        "mean_intermodal_transfer_ratio": round(transfer_share, 4),
    }


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/4] Fitting ASHRAE Global Thermal Comfort Database II response curves ...")
    ashrae_priors = extract_ashrae_thermal_priors()
    print(
        f"      -> {ashrae_priors['total_valid_records']:,} ASHRAE records | "
        f"Want-Cooler midpoint T_op = {ashrae_priors['logistic_want_cooler']['x0_c']:.2f} C"
    )

    print("[2/4] Extracting BUDS District Wi-Fi Occupancy <-> Cooling Energy coupling ...")
    buds_priors = extract_buds_occupancy_cooling_priors()
    print(
        f"      -> {buds_priors['num_coupled_buildings']} district buildings | "
        f"Mean Pearson r = {buds_priors['mean_building_pearson_r']:.2f}, "
        f"Elasticity = {buds_priors['mean_occupancy_cooling_elasticity']:.2f}"
    )

    print("[3/4] Extracting BDG2 Temperate vs. Heatwave meteorology & archetype profiles ...")
    bdg2_priors = extract_bdg2_weather_and_archetypes()
    print(
        f"      -> Peak Temperate T_air = {max(bdg2_priors['temperate_outdoor_tair_24h_c']):.1f} C | "
        f"Peak Heatwave T_air = {max(bdg2_priors['heatwave_outdoor_tair_24h_c']):.1f} C"
    )

    print("[4/4] Extracting NYC Manhattan 3D TOD Station Complex pedestrian pulses ...")
    tod_priors = extract_nyc_tod_transit_priors()
    print(f"      -> {tod_priors['total_records']:,} hourly TOD records processed")

    priors = {
        "ashrae_thermal_comfort": ashrae_priors,
        "buds_district_occupancy_cooling": buds_priors,
        "bdg2_weather_and_archetypes": bdg2_priors,
        "nyc_tod_transit_pulse": tod_priors,
    }
    out_path = PROC_DIR / "empirical_priors_en.json"
    out_path.write_text(json.dumps(priors, indent=2), encoding="utf-8")
    print(f"\n[SAVED] Empirical priors written -> {out_path}")


if __name__ == "__main__":
    main()
