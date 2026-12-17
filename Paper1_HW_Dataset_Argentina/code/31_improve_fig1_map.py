"""
31_improve_fig1_map.py
========================
Regenerates Fig 1 (fig01_city_map.png) with:
  - Argentina + neighboring country outlines (downloaded from Natural Earth via URL)
  - Provincial boundaries (from public GeoJSON)
  - City points coloured by IRAM bioclimatic zone
  - Clean publication-quality style for Energy and Buildings Q1

Fetches GeoJSON from GitHub on first run; caches in data/external/ for offline reuse.
"""
from __future__ import annotations
import json, logging, sys, urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s", stream=sys.stdout)
log = logging.getLogger(__name__)

ROOT    = Path(__file__).resolve().parents[2]
PAPER   = ROOT / "Paper1_HW_Dataset_Argentina"
FIGDIR  = PAPER / "figures"
EXTDIR  = PAPER / "data" / "external"
EXTDIR.mkdir(parents=True, exist_ok=True)

CLASS_CSV = PAPER / "data" / "processed" / "events" / "heatwave_classified.csv"
OUT_PNG   = FIGDIR / "fig01_city_map.png"

# ── GeoJSON URLs (public, stable) ─────────────────────────────────────────────
# Argentina provinces from a curated GitHub source
PROV_URL  = ("https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/"
             "World_Administrative_Divisions/FeatureServer/0/query"
             "?where=ISO_CC%3D%27AR%27&outFields=NAME&f=geojson"
             "&resultRecordCount=100")
PROV_FILE = EXTDIR / "argentina_provinces.geojson"   # cached Argentina-only subset
_NE_FULL  = EXTDIR / "ne_50m_admin1_full.geojson"    # full download cache (unused)

# Simplified world countries (Natural Earth 110m via raw GitHub mirror)
WORLD_URL  = ("https://raw.githubusercontent.com/datasets/"
              "geo-boundaries-world-110m/master/countries.geojson")
WORLD_FILE = EXTDIR / "world_countries_110m.geojson"

# ── Colors ────────────────────────────────────────────────────────────────────
ZONE_COLORS = {
    "I":    "#C0392B",   # deep red    — tropical
    "II":   "#E67E22",   # orange      — subtropical NOA
    "IIIa": "#2980B9",   # blue        — humid Pampa
    "IIIb": "#1ABC9C",   # teal        — S. Pampa
    "IV":   "#8B4513",   # brown       — arid
    "V":    "#6C3483",   # purple      — Patagonia
    "VI":   "#7F8C8D",   # grey        — Puna/altitude
}
ZONE_ORDER = ["I", "II", "IIIa", "IIIb", "IV", "V", "VI"]
ZONE_NAMES_ES = {
    "I":    "Zone I (tropical)",
    "II":   "Zone II (subtropical NOA)",
    "IIIa": "Zone IIIa (humid pampa)",
    "IIIb": "Zone IIIb (southern pampa)",
    "IV":   "Zone IV (arid)",
    "V":    "Zone V (Patagonia)",
    "VI":   "Zone VI (Puna/highland)",
}

plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.family": "sans-serif", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False,
})


# ── Geometry helpers ───────────────────────────────────────────────────────────

def fetch_geojson(url: str, cache_file: Path) -> dict:
    if not cache_file.exists():
        log.info("Descargando %s ...", url)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            urllib.request.urlretrieve(url, cache_file)
            log.info("  Guardado: %s (%.0f KB)", cache_file.name,
                     cache_file.stat().st_size / 1024)
        except Exception as e:
            log.error("  Fallo descarga: %s", e)
            return {}
    with open(cache_file, encoding="utf-8") as f:
        return json.load(f)


def fetch_argentina_provinces() -> dict:
    """Download Argentina provinces from ESRI Living Atlas; cache locally."""
    if PROV_FILE.exists():
        with open(PROV_FILE, encoding="utf-8") as f:
            return json.load(f)
    log.info("Descargando provincias Argentina (ESRI Living Atlas)...")
    try:
        req = urllib.request.Request(PROV_URL, headers={"User-Agent": "Python/3"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
        with open(PROV_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f)
        n = len(data.get("features", []))
        log.info("  Guardado: %d provincias/regiones", n)
        return data
    except Exception as e:
        log.error("  Fallo descarga provincias: %s", e)
        return {}


def polygon_to_mpl_path(coords: list) -> MplPath:
    """Convert a list of [lon, lat] pairs to a matplotlib Path."""
    verts = [(x, y) for x, y in coords]
    codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(verts) - 2) + [MplPath.CLOSEPOLY]
    return MplPath(verts, codes)


def draw_geojson(ax, geojson: dict, **kwargs) -> None:
    """Draw all polygons/multipolygons in a GeoJSON FeatureCollection."""
    if not geojson:
        return
    for feat in geojson.get("features", []):
        geom = feat.get("geometry", {})
        if not geom:
            continue
        gtype = geom["type"]
        if gtype == "Polygon":
            rings = [geom["coordinates"][0]]  # exterior ring only
        elif gtype == "MultiPolygon":
            rings = [poly[0] for poly in geom["coordinates"]]
        else:
            continue
        for ring in rings:
            if len(ring) < 3:
                continue
            path = polygon_to_mpl_path(ring)
            patch = PathPatch(path, transform=ax.transData, **kwargs)
            ax.add_patch(patch)


def filter_argentina_neighbors(geojson: dict) -> dict:
    """Keep only Argentina + immediate neighbors from world GeoJSON."""
    keep = {"Argentina", "Chile", "Uruguay", "Paraguay",
            "Bolivia", "Brazil", "Falkland Is."}
    features = [f for f in geojson.get("features", [])
                if f.get("properties", {}).get("ADMIN", "") in keep
                or f.get("properties", {}).get("name", "") in keep]
    return {"type": "FeatureCollection", "features": features}


# ── Main figure ───────────────────────────────────────────────────────────────

def main() -> None:
    # Load city data
    df = pd.read_csv(CLASS_CSV)
    cities = (df[["city_id", "city_name", "lat", "lon", "iram_zone"]]
              .drop_duplicates("city_id")
              .sort_values("city_id"))
    log.info("%d ciudades, %d zonas", len(cities), cities["iram_zone"].nunique())

    # Fetch geometries
    world_gj  = fetch_geojson(WORLD_URL, WORLD_FILE)
    prov_gj   = fetch_argentina_provinces()
    neighbors = filter_argentina_neighbors(world_gj) if world_gj else {}

    # ── Figure setup ─────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 11))
    ax.set_aspect("equal")
    # Argentina bounding box (+ small margin)
    ax.set_xlim(-74, -52)
    ax.set_ylim(-56, -21)
    ax.set_facecolor("#EAF4FB")  # light sea
    fig.patch.set_facecolor("white")
    ax.tick_params(left=False, bottom=False,
                   labelleft=False, labelbottom=False)

    # ── Draw layers ────────────────────────────────────────────────────────
    # Neighboring countries (filled, muted)
    draw_geojson(ax, neighbors,
                 facecolor="#DDEEDD", edgecolor="#AAAAAA",
                 linewidth=0.4, zorder=1)

    # Argentine provinces (white fill + thin gray border)
    draw_geojson(ax, prov_gj,
                 facecolor="#F5F5F0", edgecolor="#AAAAAA",
                 linewidth=0.35, zorder=2)

    # ── City scatter by zone ──────────────────────────────────────────────
    for zone in ZONE_ORDER:
        sub = cities[cities["iram_zone"] == zone]
        ax.scatter(sub["lon"], sub["lat"],
                   color=ZONE_COLORS[zone],
                   s=28, zorder=4, linewidths=0.5,
                   edgecolors="white",
                   label=ZONE_NAMES_ES[zone])

    # ── Legend ───────────────────────────────────────────────────────────
    legend = ax.legend(
        loc="lower left", frameon=True, fontsize=12,
        title="IRAM 11603 bioclimatic zone",
        title_fontsize=12, framealpha=0.92,
        edgecolor="#CCCCCC",
    )

    # ── Graticule (subtle) ───────────────────────────────────────────────
    for lon in range(-70, -50, 10):
        ax.axvline(lon, color="#CCCCCC", linewidth=0.3, zorder=0)
    for lat in range(-55, -20, 10):
        ax.axhline(lat, color="#CCCCCC", linewidth=0.3, zorder=0)

    # ── Labels ───────────────────────────────────────────────────────────
    ax.set_title(
        "Figure 1 — Network of 84 climate stations with ERA5 data (1981–2024)\n"
        "Classified by IRAM 11603 bioclimatic zone for EPW file generation",
        fontsize=14, fontweight="bold", pad=10
    )
    # n-cities annotation per zone
    zone_counts = cities["iram_zone"].value_counts()
    for zone in ZONE_ORDER:
        sub = cities[cities["iram_zone"] == zone]
        if sub.empty:
            continue
        cx, cy = sub["lon"].mean(), sub["lat"].mean()
        n = zone_counts.get(zone, 0)
        ax.text(cx, cy, f"n={n}", fontsize=11, ha="center", va="center",
                color=ZONE_COLORS[zone], zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", fc="white",
                          ec=ZONE_COLORS[zone], alpha=0.7, linewidth=0.5))

    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    log.info("Guardado: %s  (%.0f KB)", OUT_PNG.name, OUT_PNG.stat().st_size / 1024)
    plt.close(fig)


if __name__ == "__main__":
    main()
