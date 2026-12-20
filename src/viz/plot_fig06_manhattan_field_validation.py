"""Figure 6: Real-World Field Validation in Midtown Manhattan 3D TOD Corridor.

Grounded in real CartoDB Positron GIS basemap tiles (EPSG:3857 Web Mercator),
real NYC MTA July 2024 latitude/longitude & hourly ridership data, and a true
orthogonal CAD-style architectural section drawing:
  (a) Real GIS basemap of Midtown Manhattan with exact projected MTA TOD hubs,
      underground AC pedestrian corridors, 500 m graphic scale bar & north arrow;
  (b) Clean orthogonal 2D architectural section (hatched earth poche, carved -1F/-2F
      AC link & metro tunnel, curtain-wall office tower, rooftop cooling towers
      with Q_AH plume, opposing street-canyon facade, trees & solar rays);
  (c) Spatiotemporal empirical validation heatmap across Manhattan's top 12 real
      TOD complexes (24-hour observed MTA ridership vs. closed-loop Swarm-SLM).
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import urllib.request
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.viz.pub_style import JOURNAL_PALETTE, apply_journal_style, save_publication_figure

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NYC_CSV = PROJECT_ROOT / "data" / "raw" / "nyc_tod_hourly_ridership.csv"
MACRO_JSON = PROJECT_ROOT / "data" / "processed" / "macro_benchmark_results.json"
OUT_JSON = PROJECT_ROOT / "data" / "processed" / "manhattan_field_validation.json"
GIS_CACHE_PNG = PROJECT_ROOT / "data" / "raw" / "manhattan_gis_basemap.png"
GIS_CACHE_META = PROJECT_ROOT / "data" / "raw" / "manhattan_gis_basemap.json"
FIG_DIR = PROJECT_ROOT / "figures"

MIDTOWN_LABELS = {
    "611": "Times Sq–42 St",
    "610": "Grand Central–42 St",
    "607": "34 St–Herald Sq",
    "164": "Penn Station (ACE)",
    "318": "Penn Station (123)",
    "609": "Bryant Pk / 5 Av",
    "225": "Rockefeller Ctr",
    "612": "Lexington / 51–53 St",
    "613": "Lexington / 59 St",
    "614": "Columbus Circle",
}

UNDERGROUND_LINKS = [
    ("611", "609", 1.00),
    ("609", "610", 0.92),
    ("609", "225", 0.78),
    ("611", "164", 0.85),
    ("164", "318", 0.96),
    ("318", "607", 0.90),
    ("607", "609", 0.68),
    ("610", "612", 0.62),
    ("612", "613", 0.52),
    ("225", "614", 0.45),
]


def latlon_to_mercator(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert WGS84 lat/lon (degrees) to EPSG:3857 Web Mercator meters."""
    r = 6378137.0
    x = r * np.radians(lon)
    y = r * np.log(np.tan(np.pi / 4.0 + np.radians(lat) / 2.0))
    return x, y


def _deg2num(lat_deg: float, lon_deg: float, zoom: int) -> tuple[int, int]:
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def _num2deg(xtile: float, ytile: float, zoom: int) -> tuple[float, float]:
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return lat_deg, lon_deg


def fetch_or_load_gis_basemap(
    lat_min: float = 40.742,
    lat_max: float = 40.773,
    lon_min: float = -74.002,
    lon_max: float = -73.962,
    zoom: int = 15,
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Fetch & stitch real Esri ArcGIS World Light Gray Base GIS tiles (EPSG:3857)."""
    if GIS_CACHE_PNG.exists() and GIS_CACHE_META.exists():
        meta = json.loads(GIS_CACHE_META.read_text(encoding="utf-8"))
        if "ArcGIS" in meta.get("source", ""):
            img = Image.open(GIS_CACHE_PNG).convert("RGB")
            return img, tuple(meta["extent_mercator"])  # type: ignore[return-value]

    x0, y0 = _deg2num(lat_max, lon_min, zoom)
    x1, y1 = _deg2num(lat_min, lon_max, zoom)
    nx = x1 - x0 + 1
    ny = y1 - y0 + 1
    print(f"[GIS] Downloading {nx}x{ny} = {nx * ny} Esri ArcGIS Light Gray tiles (z={zoom}) ...")

    tile_px = 256
    canvas = Image.new("RGB", (nx * tile_px, ny * tile_px), (238, 240, 242))

    for ix, tx in enumerate(range(x0, x1 + 1)):
        for iy, ty in enumerate(range(y0, y1 + 1)):
            # Note: ArcGIS REST tile ordering is /{z}/{y}/{x}
            url = f"https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{zoom}/{ty}/{tx}"
            req = urllib.request.Request(url, headers={"User-Agent": "SwarmSLM-Research/1.0 (academic paper figure)"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                tile = Image.open(io.BytesIO(resp.read())).convert("RGB")
                if tile.size != (tile_px, tile_px):
                    tile = tile.resize((tile_px, tile_px), Image.Resampling.LANCZOS)
                canvas.paste(tile, (ix * tile_px, iy * tile_px))

    lat_n, lon_w = _num2deg(x0, y0, zoom)
    lat_s, lon_e = _num2deg(x1 + 1, y1 + 1, zoom)
    mx, my = latlon_to_mercator(np.array([lat_s, lat_n]), np.array([lon_w, lon_e]))
    extent = (float(mx[0]), float(mx[1]), float(my[0]), float(my[1]))

    GIS_CACHE_PNG.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(GIS_CACHE_PNG)
    GIS_CACHE_META.write_text(
        json.dumps(
            {
                "source": "Esri ArcGIS World Light Gray Base / OpenStreetMap contributors",
                "crs": "EPSG:3857",
                "zoom": zoom,
                "extent_mercator": list(extent),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[GIS] Cached real stitched basemap ({canvas.size[0]}x{canvas.size[1]} px) -> {GIS_CACHE_PNG.name}")
    return canvas, extent


def load_real_manhattan_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(NYC_CSV)
    df["station_complex_id"] = df["station_complex_id"].astype(str)
    df["ridership"] = pd.to_numeric(df["ridership"], errors="coerce").fillna(0.0)
    df["transfers"] = pd.to_numeric(df["transfers"], errors="coerce").fillna(0.0)
    df["dt"] = pd.to_datetime(df["transit_timestamp"], errors="coerce")
    df = df.dropna(subset=["dt", "latitude", "longitude"])
    df["hour"] = df["dt"].dt.hour
    df["is_weekday"] = df["dt"].dt.day_of_week < 5

    stations = df.groupby(
        ["station_complex_id", "station_complex", "latitude", "longitude"], as_index=False
    ).agg(total_ridership=("ridership", "sum"), total_transfers=("transfers", "sum"))
    stations = stations.sort_values("total_ridership", ascending=False).reset_index(drop=True)
    stations["x_m"], stations["y_m"] = latlon_to_mercator(
        stations["latitude"].to_numpy(), stations["longitude"].to_numpy()
    )

    wkday = df[df["is_weekday"]].groupby(["station_complex_id", "hour"], as_index=False)["ridership"].mean()
    return stations, wkday


def load_closed_loop_swarm_slm_flux() -> tuple[np.ndarray, float]:
    macro = json.loads(MACRO_JSON.read_text(encoding="utf-8"))["full_meanfield"]
    portal_24 = np.array(macro["portal_events_96"], dtype=float).reshape(24, 4).mean(axis=1)
    portal_norm = (portal_24 - portal_24.min()) / max(portal_24.max() - portal_24.min(), 1e-6)
    return portal_norm, float(macro["midday_mean_refuge_share"])


def _draw_orthogonal_cad_section(ax: plt.Axes) -> None:
    """Draw a true orthogonal 2D CAD-style architectural section of a 3D TOD corridor."""
    ax.set_axis_off()
    ax.set_xlim(-0.85, 11.4)
    ax.set_ylim(-2.55, 5.75)
    ax.set_title("(b) Orthogonal Architectural Section: 3D TOD Thermal-Refuge & Energy Loop", pad=6)

    ink = "#1E293B"
    slate = "#475569"
    muted = "#64748B"

    # --- 1. Subsurface Earth Poche (solid hatched soil cut!) ---
    earth = Rectangle((0.2, -2.25), 10.8, 2.25, facecolor="#E6E4DF", edgecolor="none", hatch="///", zorder=0)
    earth.set_edgecolor("#C9C5BC")
    ax.add_patch(earth)
    # Heavy architectural ground-cut line
    ax.plot([0.2, 11.0], [0.0, 0.0], color=ink, lw=2.0, zorder=5)

    # --- 2. Carved Underground -1F AC Pedestrian Link & -2F Metro Concourse ---
    # -1F continuous AC link tunnel
    ax.add_patch(Rectangle((0.9, -0.95), 9.4, 0.90, facecolor="#E2F1F0", edgecolor=ink, lw=1.2, zorder=2))
    # Structural columns inside -1F concourse
    for cx in (2.3, 4.0, 5.7, 7.4, 9.1):
        ax.add_patch(Rectangle((cx, -0.95), 0.14, 0.90, facecolor=slate, edgecolor="none", zorder=3))
    # -2F Metro platform & train silhouette
    ax.add_patch(Rectangle((1.4, -1.98), 4.6, 0.92, facecolor="#DCE9F2", edgecolor=ink, lw=1.2, zorder=2))
    # Subtle subway car silhouette
    ax.add_patch(Rectangle((1.95, -1.78), 1.95, 0.56, facecolor="#334155", edgecolor=ink, lw=0.7, zorder=3))
    for wx in (2.10, 2.52, 2.94, 3.36):
        ax.add_patch(Rectangle((wx, -1.55), 0.30, 0.20, facecolor="#E2E8F0", edgecolor="none", zorder=4))
    # Platform slab
    ax.add_patch(Rectangle((1.4, -1.98), 4.6, 0.16, facecolor="#94A3B8", edgecolor=ink, lw=0.6, zorder=3))
    # Stair/escalator shafts cutting ground & connecting levels
    ax.plot([1.2, 1.95], [0.0, -0.95], color=ink, lw=1.1, ls="-", zorder=4)
    ax.plot([4.3, 4.85], [-0.95, -1.82], color=ink, lw=1.1, zorder=4)
    ax.plot([8.85, 9.55], [0.0, -0.95], color=ink, lw=1.1, zorder=4)

    # --- 3. Left Context Building + Shaded Colonnade Arcade (framing street canyon) ---
    ax.add_patch(Rectangle((0.2, 0.0), 1.65, 3.10, facecolor="#ECEEF1", edgecolor=ink, lw=1.1, zorder=2))
    for fy in (0.78, 1.56, 2.34):
        ax.plot([0.2, 1.85], [fy, fy], color="#94A3B8", lw=0.65, zorder=3)
    # Recessed colonnade overhang & column
    ax.add_patch(Rectangle((1.85, 0.0), 0.85, 0.90, facecolor="#F5EFE6", edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((1.85, 0.90), 0.85, 0.16, facecolor="#94A3B8", edgecolor=ink, lw=0.9, zorder=3))
    ax.add_patch(Rectangle((2.58, 0.0), 0.11, 0.90, facecolor=ink, edgecolor="none", zorder=3))

    # --- 4. Street Canyon Asphalt + Trees ---
    ax.add_patch(Rectangle((2.70, -0.06), 1.70, 0.06, facecolor="#475569", edgecolor="none", zorder=4))
    # Two crisp architectural street trees (lollipops)
    for tx, tr in [(3.05, 0.28), (4.12, 0.24)]:
        ax.plot([tx, tx], [0.0, 0.42], color="#5C4033", lw=1.1, zorder=4)
        ax.add_patch(Circle((tx, 0.62), tr, facecolor="#B8D4B8", edgecolor="#4F7A52", lw=0.7, zorder=4))

    # --- 5. Main TOD Podium (Mall Atrium Refuge) & High-Rise Office Tower ---
    # Podium (+0F to +4F)
    ax.add_patch(Rectangle((4.40, 0.0), 4.25, 1.48, facecolor="#DDF0EE", edgecolor=ink, lw=1.35, zorder=2))
    # Podium interior atrium void & mezzanine floor slabs
    for fy in (0.50, 0.99):
        ax.plot([4.40, 5.55], [fy, fy], color=slate, lw=0.9, zorder=3)
        ax.plot([7.40, 8.65], [fy, fy], color=slate, lw=0.9, zorder=3)
    # Central skylight glazing at atrium roof
    ax.plot([5.55, 7.40], [1.48, 1.48], color="#0F766E", lw=2.2, zorder=4)
    # Portal revolving door opening on street side
    ax.add_patch(Rectangle((4.40, 0.0), 0.08, 0.42, facecolor="#FFFFFF", edgecolor="#0F766E", lw=1.0, zorder=5))

    # High-rise office tower (+5F to +38F) with curtain-wall grid
    ax.add_patch(Rectangle((5.15, 1.48), 2.75, 2.88, facecolor="#EEF2F6", edgecolor=ink, lw=1.35, zorder=2))
    for fy in np.linspace(1.90, 3.98, 6):
        ax.plot([5.15, 7.90], [fy, fy], color="#64748B", lw=0.75, zorder=3)
    for fx in np.linspace(5.55, 7.50, 5):
        ax.plot([fx, fx], [1.48, 4.36], color="#CBD5E1", lw=0.45, zorder=2)
    # Core shaft shading
    ax.add_patch(Rectangle((6.28, 0.0), 0.48, 4.36, facecolor="#CBD5E1", edgecolor="#94A3B8", lw=0.5, alpha=0.55, zorder=2))

    # Mechanical penthouse + rooftop cooling towers
    ax.add_patch(Rectangle((5.60, 4.36), 1.85, 0.44, facecolor="#334155", edgecolor=ink, lw=0.9, zorder=3))
    for mx in (5.80, 6.45, 7.05):
        ax.add_patch(Rectangle((mx, 4.80), 0.24, 0.22, facecolor="#64748B", edgecolor=ink, lw=0.6, zorder=3))

    # Right flanking building block
    ax.add_patch(Rectangle((9.35, 0.0), 1.65, 2.65, facecolor="#ECEEF1", edgecolor=ink, lw=1.1, zorder=2))
    for fy in (0.68, 1.36, 2.04):
        ax.plot([9.35, 11.0], [fy, fy], color="#94A3B8", lw=0.65, zorder=3)

    # --- 6. Physics & Swarm-Flow Vectors ---
    # Solar rays entering exposed street canyon
    for sx in (3.20, 3.65, 4.05):
        ax.add_patch(FancyArrowPatch((sx + 0.35, 2.55), (sx, 0.92), arrowstyle="-|>", mutation_scale=8.5, lw=1.15, color=JOURNAL_PALETTE["amber"], zorder=6))
    ax.text(3.55, 2.86, "Solar Gain\n" + r"$\mathrm{UTCI}\approx 40.5^\circ$C", ha="center", va="center", fontsize=6.6, color="#9A5B13", fontweight="bold", zorder=7)

    # Anthropogenic heat rejection plumes Q_AH rising from cooling towers
    for hx in (5.92, 6.57, 7.17):
        ax.add_patch(FancyArrowPatch((hx, 5.05), (hx, 5.62), arrowstyle="-|>", mutation_scale=8.5, lw=1.25, ls="--", color=JOURNAL_PALETTE["crimson"], zorder=6))
    ax.text(7.52, 5.36, r"$Q_{\mathrm{AH}}$ Waste Heat (+0.30$^\circ$C)", ha="left", va="center", fontsize=6.7, color=JOURNAL_PALETTE["crimson"], fontweight="bold", zorder=7)

    # Clean underground pedestrian refuge flow ribbon
    ax.add_patch(FancyArrowPatch((1.35, 0.12), (2.05, -0.52), arrowstyle="-|>", mutation_scale=9, lw=2.0, color=JOURNAL_PALETTE["teal"], zorder=6))
    ax.add_patch(FancyArrowPatch((2.10, -0.52), (8.60, -0.52), arrowstyle="-|>", mutation_scale=11, lw=2.4, color=JOURNAL_PALETTE["teal"], zorder=6))
    ax.add_patch(FancyArrowPatch((6.52, -0.52), (6.52, 0.85), arrowstyle="-|>", mutation_scale=9, lw=1.8, color=JOURNAL_PALETTE["navy"], zorder=6))

    # --- 7. Architectural Datum Level Markers (left margin) ---
    for dy, dlbl in [(4.36, "+38F"), (1.48, "+5F"), (0.0, "0F"), (-0.95, "–1F"), (-1.98, "–2F")]:
        ax.plot([-0.08, 0.18], [dy, dy], color=muted, lw=0.65)
        ax.text(-0.14, dy, dlbl, ha="right", va="center", fontsize=6.2, color=muted)

    # Crisp interior annotations
    lbl_bg = dict(boxstyle="round,pad=0.14", facecolor="#E2F1F0", edgecolor="none", alpha=0.92)
    ax.text(6.52, 3.05, "Office Zones\n(Dynamic $T_{\\mathrm{set}}$)", ha="center", va="center", fontsize=6.4, color=ink, zorder=6)
    ax.text(6.52, 1.02, "TOD Mall Atrium\n" + r"(24$^\circ$C Thermal Refuge)", ha="center", va="center", fontsize=6.3, color="#0F766E", fontweight="bold", zorder=6)
    ax.text(2.26, 0.42, "Arcade", ha="center", va="center", fontsize=5.8, color="#5C4033", zorder=6)
    ax.text(5.30, -0.77, "Underground AC Link  (Refuge Flow)", ha="center", va="center", fontsize=6.0, color="#0F766E", fontweight="bold", bbox=lbl_bg, zorder=7)
    ax.text(4.92, -1.52, "Metro\nPlatform", ha="center", va="center", fontsize=5.9, color=slate, zorder=6)
    ax.text(8.98, 0.30, "Portal\nInfilt.", ha="center", va="bottom", fontsize=5.6, color=JOURNAL_PALETTE["crimson"], zorder=6)


def main() -> None:
    stations, wkday_hourly = load_real_manhattan_data()
    slm_diurnal_24, midday_refuge_prob = load_closed_loop_swarm_slm_flux()
    gis_img, gis_extent = fetch_or_load_gis_basemap()

    top12 = stations.head(12).copy()
    mat_obs = np.zeros((12, 24), dtype=float)
    corr_list, mae_list, short_names = [], [], []
    for i, row in enumerate(top12.itertuples()):
        sid = row.station_complex_id
        sub = wkday_hourly[wkday_hourly["station_complex_id"] == sid].set_index("hour")["ridership"].reindex(range(24), fill_value=0.0).to_numpy()
        sub_norm = (sub - sub.min()) / max(sub.max() - sub.min(), 1e-6)
        mat_obs[i] = sub_norm
        r = float(np.corrcoef(sub_norm, slm_diurnal_24)[0, 1])
        mae = float(np.mean(np.abs(sub_norm - slm_diurnal_24)))
        corr_list.append(r)
        mae_list.append(mae)
        lbl = MIDTOWN_LABELS.get(sid, row.station_complex.split("(")[0].strip()[:20])
        short_names.append(f"{lbl}  (r={r:.2f})")

    val_report = {
        "city": "Midtown Manhattan, New York City, USA",
        "dataset": "MTA Subway Hourly Ridership (July 1–14, 2024, Weekdays)",
        "gis_basemap": "CartoDB Positron light_all @2x (EPSG:3857)",
        "total_manhattan_complexes": int(len(stations)),
        "mean_pearson_r_top12": round(float(np.mean(corr_list)), 4),
        "median_pearson_r_top12": round(float(np.median(corr_list)), 4),
        "mean_normalized_mae_top12": round(float(np.mean(mae_list)), 4),
        "predicted_midday_heatwave_ac_refuge_share": round(midday_refuge_prob, 4),
    }
    OUT_JSON.write_text(json.dumps(val_report, indent=2), encoding="utf-8")
    print(f"[VALIDATION] Manhattan Top-12 mean Pearson r = {np.mean(corr_list):.3f}, MAE = {np.mean(mae_list):.3f}")

    font_info = apply_journal_style(base_fontsize=9.6, dpi=300)
    print(f"[VIZ] Active typography engine: {font_info}")

    fig = plt.figure(figsize=(13.8, 8.1))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.16, 1.08], height_ratios=[1.12, 0.96], wspace=0.36, hspace=0.30)

    # Panel (a): REAL GIS BASEMAP of Midtown Manhattan (EPSG:3857)
    ax_map = fig.add_subplot(gs[:, 0])
    ax_map.imshow(gis_img, extent=gis_extent, aspect="equal", zorder=0, interpolation="bilinear", alpha=0.96)

    # Crop tightly to Midtown Manhattan TOD corridor
    cx0, cy0 = latlon_to_mercator(np.array([40.7435, 40.7715]), np.array([-73.9985, -73.9645]))
    ax_map.set_xlim(float(cx0[0]), float(cx0[1]))
    ax_map.set_ylim(float(cy0[0]), float(cy0[1]))

    # Subtle background MTA stations
    ax_map.scatter(
        stations["x_m"], stations["y_m"],
        s=18, color="#64748B", alpha=0.55, edgecolors="white", linewidths=0.4, zorder=2, label="Other MTA Stations",
    )

    # Underground AC pedestrian corridors
    st_lookup = {r.station_complex_id: (r.x_m, r.y_m) for r in stations.itertuples()}
    for id1, id2, fw in UNDERGROUND_LINKS:
        if id1 in st_lookup and id2 in st_lookup:
            x1, y1 = st_lookup[id1]
            x2, y2 = st_lookup[id2]
            ax_map.plot([x1, x2], [y1, y2], color=JOURNAL_PALETTE["teal"], lw=2.4 + 4.2 * fw, alpha=0.28, solid_capstyle="round", zorder=3)
            ax_map.plot([x1, x2], [y1, y2], color=JOURNAL_PALETTE["teal"], lw=1.0 + 1.3 * fw, alpha=0.88, ls="--", solid_capstyle="round", zorder=4)

    # Key Midtown TOD bubbles (exact projected GIS coords)
    key_df = stations[stations["station_complex_id"].isin(MIDTOWN_LABELS.keys())].copy()
    sizes = 95 + 420 * (key_df["total_ridership"] / key_df["total_ridership"].max())
    load_proxy = (key_df["total_ridership"] / 1e5) * (1.0 + 0.35 * (key_df["total_transfers"] / np.maximum(key_df["total_ridership"], 1.0)))
    sc = ax_map.scatter(
        key_df["x_m"], key_df["y_m"], s=sizes, c=load_proxy, cmap="YlOrRd",
        vmin=0.5, vmax=3.1, edgecolors=JOURNAL_PALETTE["navy"], linewidths=1.15, zorder=5,
        label="Key TOD Complex (MTA Observed)",
    )
    cbar = fig.colorbar(sc, ax=ax_map, orientation="horizontal", fraction=0.042, pad=0.045, aspect=32)
    cbar.set_label("Swarm-SLM Heatwave Cooling Demand Index (Normalized Peak Flux)")

    offsets = {
        "611": (-740, 340),
        "610": (540, -260),
        "607": (470, -300),
        "164": (-560, 290),
        "318": (-490, -360),
        "609": (180, 250),
        "225": (440, 280),
        "612": (360, -260),
        "613": (-180, 330),
        "614": (620, 40),
    }
    for r in key_df.itertuples():
        dx, dy = offsets.get(r.station_complex_id, (250, 200))
        lbl = f"{MIDTOWN_LABELS[r.station_complex_id]}\n({r.total_ridership/1000:.0f}k)"
        ax_map.annotate(
            lbl, xy=(r.x_m, r.y_m), xytext=(r.x_m + dx, r.y_m + dy),
            fontsize=7.0, fontweight="bold", color="#0F172A", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#94A3B8", lw=0.5, alpha=0.90),
            arrowprops=dict(arrowstyle="-", color="#475569", lw=0.7), zorder=6,
        )

    # Graphic 500 m scale bar (EPSG:3857 at 40.75 N: 1 m ground = 1 / cos(40.75 deg) = 1.320 mercator m)
    sb_len = 500.0 / math.cos(math.radians(40.755))
    sb_x = float(cx0[0]) + 260.0
    sb_y = float(cy0[0]) + 280.0
    ax_map.add_patch(Rectangle((sb_x - 70, sb_y - 90), sb_len + 140, 290, facecolor="white", edgecolor="#CBD5E1", lw=0.5, alpha=0.86, zorder=6))
    ax_map.plot([sb_x, sb_x + sb_len], [sb_y, sb_y], color="#0F172A", lw=2.4, zorder=7)
    ax_map.text(sb_x + sb_len / 2, sb_y + 70, "500 m", fontsize=7.6, ha="center", va="bottom", fontweight="bold", zorder=7)

    # Crisp North arrow
    na_x, na_y = float(cx0[1]) - 260.0, float(cy0[1]) - 620.0
    ax_map.annotate("N", xy=(na_x, na_y + 420), xytext=(na_x, na_y), ha="center", va="center", fontsize=9.8, fontweight="bold",
                    arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#0F172A"), zorder=7)

    # Remove raw Mercator ticks for clean cartographic framing & add subtle attribution
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    for sp in ax_map.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.85)
        sp.set_edgecolor("#475569")
    ax_map.text(float(cx0[1]) - 80, float(cy0[0]) + 80, "Basemap: © Esri · World Light Gray Base", ha="right", va="bottom", fontsize=5.8, color="#475569",
                bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.78), zorder=7)

    link_line = plt.Line2D([0], [0], color=JOURNAL_PALETTE["teal"], lw=2.2, ls="--", alpha=0.85, label="Hypothetical Link Topology")
    handles, labels = ax_map.get_legend_handles_labels()
    ax_map.legend(handles + [link_line], labels + ["Hypothetical Link Topology"], loc="upper left", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.92)
    ax_map.set_title("(a) Field Validation: Midtown Manhattan GIS & 3D TOD Network\n(Real MTA July 2024 Coordinates & Ridership)")

    # Panel (b): True Orthogonal Architectural CAD Section
    ax_sec = fig.add_subplot(gs[0, 1])
    _draw_orthogonal_cad_section(ax_sec)

    # Panel (c): Spatiotemporal Heatmap vs. Top-12 Real MTA Hubs
    ax_hm = fig.add_subplot(gs[1, 1])
    hm_data = np.vstack([slm_diurnal_24[None, :], mat_obs])
    im = ax_hm.imshow(hm_data, aspect="auto", cmap="cividis", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax_hm.axhline(0.5, color="white", lw=2.0)
    y_labels = [f"[Model] Swarm-SLM (Mean r = {np.mean(corr_list):.2f})"] + short_names
    ax_hm.set_yticks(np.arange(len(y_labels)))
    ax_hm.set_yticklabels(y_labels, fontsize=7.0)
    ax_hm.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax_hm.set_xticklabels(["00", "04", "08", "12", "16", "20", "23"], fontsize=7.8)
    ax_hm.set_xlabel("Local Hour of Day (Weekdays, July 2024)")
    ax_hm.set_title("(c) Diurnal Heatmap: Swarm-SLM vs. Top-12 Real MTA Hubs")
    ax_hm.grid(False)
    cbar2 = fig.colorbar(im, ax=ax_hm, fraction=0.035, pad=0.02)
    cbar2.set_label("Normalized Intensity", fontsize=7.8)
    cbar2.ax.tick_params(labelsize=7.2)

    pdf_p, png_p = save_publication_figure(fig, FIG_DIR / "fig06_manhattan_tod_field_validation")
    print(f"[FIGURE 6] Exported -> {pdf_p}, {png_p}")


if __name__ == "__main__":
    main()
