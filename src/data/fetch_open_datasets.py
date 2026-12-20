"""Step 1a: Fetch peer-reviewed open-access English empirical datasets.

Downloads and verifies four real-world empirical sources anchoring Swarm-SLM:
1. ASHRAE Global Thermal Comfort Database II (v2.1.0, UC Berkeley CBE)
   -> 109,033 real human thermal sensation, operative temperature, metabolic rate,
      and thermostat preference ('cooler' / 'no change' / 'warmer') observations.
2. NUS BUDS Lab District Wi-Fi Occupancy & Cooling Energy Dataset (elastic-buildings)
   -> Simultaneously measured hourly indoor Wi-Fi crowd occupancy counts, chilled-water
      cooling load (kWh), and electricity consumption across district buildings.
3. Building Data Genome Project 2 (BDG2, Scientific Data 2020)
   -> Real non-residential building metadata (1,636 buildings), hourly weather,
      and empirical diurnal electricity load time-series across archetypes.
4. NYC Open Data Official Socrata API - MTA Subway TOD Station Complex Ridership
   -> Real hourly pedestrian transit inflow and transfer pulses across major
      high-density 3D Manhattan TOD station complexes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

DIRECT_FILES = [
    {
        "key": "ashrae_db2_metadata",
        "filename": "ashrae_db2_metadata.csv",
        "url": "https://raw.githubusercontent.com/CenterForTheBuiltEnvironment/ashrae-db-II/master/v2.1.0/db_metadata.csv",
        "params": None,
        "citation": "Földváry Ličina et al. (2018), Building and Environment, 142, 502-512.",
    },
    {
        "key": "ashrae_db2_measurements",
        "filename": "ashrae_db2_measurements.csv.gz",
        "url": "https://raw.githubusercontent.com/CenterForTheBuiltEnvironment/ashrae-db-II/master/v2.1.0/db_measurements_v2.1.0.csv.gz",
        "params": None,
        "citation": "ASHRAE Global Thermal Comfort Database II v2.1.0 (CBE, UC Berkeley).",
    },
    {
        "key": "buds_wifi_occupancy",
        "filename": "buds_wifi_occupancy.csv",
        "url": "https://raw.githubusercontent.com/buds-lab/elastic-buildings/master/meter_data/occupancy_wifi_2018-2020.csv",
        "params": None,
        "citation": "Zhan & Chong / Miller BUDS Lab (elastic-buildings): District Wi-Fi Occupancy & Cooling Dataset.",
    },
    {
        "key": "buds_cooling_kwh",
        "filename": "buds_cooling_kwh.csv",
        "url": "https://raw.githubusercontent.com/buds-lab/elastic-buildings/master/meter_data/cooling_kWh_2018-2020.csv",
        "params": None,
        "citation": "BUDS Lab (elastic-buildings): District Hourly Chilled-Water Cooling Energy (kWh).",
    },
    {
        "key": "bdg2_metadata",
        "filename": "bdg2_metadata.csv",
        "url": "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/metadata/metadata.csv",
        "params": None,
        "citation": "Miller et al. (2020), The Building Data Genome Project 2, Scientific Data, 7, 368.",
    },
    {
        "key": "bdg2_weather",
        "filename": "bdg2_weather.csv",
        "url": "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/weather/weather.csv",
        "params": None,
        "citation": "Miller et al. (2020), BDG2 Hourly Meteorological Records.",
    },
    {
        "key": "nyc_tod_hourly_ridership",
        "filename": "nyc_tod_hourly_ridership.csv",
        "url": "https://data.ny.gov/resource/wujg-7c2s.csv",
        "params": {
            "$where": "borough='Manhattan' AND transit_timestamp >= '2024-07-01T00:00:00' AND transit_timestamp < '2024-07-15T00:00:00'",
            "$limit": "50000",
        },
        "citation": "Metropolitan Transportation Authority (2024), MTA Subway Hourly Ridership by Station Complex, NY Open Data.",
    },
]

STREAM_SAMPLES = [
    {
        "key": "bdg2_electricity_sample",
        "filename": "bdg2_electricity_sample.csv",
        "url": "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/meters/cleaned/electricity_cleaned.csv",
        "max_lines": 2401,  # Header + 2,400 hourly timestamps (~100 days across 1,636 buildings)
        "citation": "Miller et al. (2020), BDG2 Cleaned Hourly Building Electricity Profiles.",
    },
]


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_direct_file(
    url: str, dest: Path, params: dict[str, str] | None = None, force: bool = False
) -> dict:
    if dest.exists() and dest.stat().st_size > 256 and not force:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"[FETCH] Downloading {dest.name} ...")
        with requests.get(url, params=params, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            with tmp.open("wb") as out:
                for chunk in resp.iter_content(chunk_size=512 * 1024):
                    if chunk:
                        out.write(chunk)
            tmp.rename(dest)
        print(f"[DONE] Saved {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")

    return {
        "filename": dest.name,
        "bytes": dest.stat().st_size,
        "sha256": sha256_of_file(dest),
        "source_url": url,
    }


def stream_csv_prefix(url: str, dest: Path, max_lines: int, force: bool = False) -> dict:
    if dest.exists() and dest.stat().st_size > 1024 and not force:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"[STREAM] Sampling first {max_lines - 1:,} empirical records -> {dest.name} ...")
        tmp = dest.with_suffix(".csv.part")
        lines_written = 0
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with tmp.open("w", encoding="utf-8") as out:
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if raw_line is None:
                        continue
                    out.write(raw_line + "\n")
                    lines_written += 1
                    if lines_written >= max_lines:
                        break
        tmp.rename(dest)
        print(
            f"[DONE] Streamed {lines_written - 1:,} rows into {dest.name} "
            f"({dest.stat().st_size / 1e6:.2f} MB)"
        )

    return {
        "filename": dest.name,
        "bytes": dest.stat().st_size,
        "sha256": sha256_of_file(dest),
        "sampled_max_lines": max_lines,
        "source_url": url,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch open empirical datasets for Swarm-SLM.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "language": "en",
        "files": {},
    }

    files_meta: dict[str, dict] = {}
    for item in DIRECT_FILES:
        meta = download_direct_file(
            item["url"],
            RAW_DIR / item["filename"],
            params=item.get("params"),  # type: ignore[arg-type]
            force=args.force,
        )
        meta["citation"] = item["citation"]
        files_meta[item["key"]] = meta

    for item in STREAM_SAMPLES:
        meta = stream_csv_prefix(
            url=str(item["url"]),
            dest=RAW_DIR / str(item["filename"]),
            max_lines=int(item["max_lines"]),
            force=args.force,
        )
        meta["citation"] = item["citation"]
        files_meta[item["key"]] = meta

    manifest["files"] = files_meta
    prov_path = RAW_DIR / "DATA_PROVENANCE.json"
    prov_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[PROVENANCE] Wrote verified dataset manifest -> {prov_path}")


if __name__ == "__main__":
    main()
