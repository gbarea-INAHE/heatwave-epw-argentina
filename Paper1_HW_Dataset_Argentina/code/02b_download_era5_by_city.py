"""
02b_download_era5_by_city.py
────────────────────────────────────────────────────────────────────────────
Download ERA5 hourly data for all 84 Argentine cities, 1981–2024.

STRATEGY: one request per city using the ARCO timeseries endpoint.
  • ARCO endpoint: location + date range → 1-D timeseries per city
  • Fallback: standard ERA5 snapped to nearest 0.25° grid point (1 year chunks)
  • If full 1981–2024 fails, splits into 5 decennial date chunks

RESUME: already-downloaded parquets are skipped on restart.

OUTPUT
  <raw-dir>/<city_id>_era5.nc          (temp, deleted after extract)
  data/processed/timeseries/<city_id>_era5_hourly.parquet

USAGE
  python 02b_download_era5_by_city.py               # all cities
  python 02b_download_era5_by_city.py --city AR024  # single city test
  python 02b_download_era5_by_city.py --workers 2   # parallel cities
  python 02b_download_era5_by_city.py --overwrite   # force re-download
  python 02b_download_era5_by_city.py --raw-dir C:\\ERA5_Argentina\\raw

Author: Gustavo J. Barea Paci — INAHE CONICET Mendoza
"""

import argparse
import logging
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parents[2]
DEFAULT_RAW = Path("C:/ERA5_Argentina/raw")
PROCDIR    = ROOT / "Paper1_HW_Dataset_Argentina" / "data" / "processed" / "timeseries"
CITIES_CSV = ROOT / "shared" / "cities" / "argentina_cities.csv"
PROCDIR.mkdir(parents=True, exist_ok=True)

# ── CDS datasets ──────────────────────────────────────────────────────────────
DATASET_ARCO     = "reanalysis-era5-single-levels-timeseries"
DATASET_STANDARD = "reanalysis-era5-single-levels"

VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_pressure",
    "surface_solar_radiation_downwards",
    "surface_thermal_radiation_downwards",
    "total_precipitation",
]

DATE_FULL = "1981-01-01/2024-12-31"
DATE_CHUNKS_DECENNIAL = [
    "1981-01-01/1990-12-31",
    "1991-01-01/2000-12-31",
    "2001-01-01/2010-12-31",
    "2011-01-01/2020-12-31",
    "2021-01-01/2024-12-31",
]

YEARS  = [str(y) for y in range(1981, 2025)]
MONTHS = [f"{m:02d}" for m in range(1, 13)]
DAYS   = [f"{d:02d}" for d in range(1, 32)]
TIMES  = [f"{h:02d}:00" for h in range(24)]

VAR_MAP = {
    "t2m": "T2m_K",
    "d2m": "Td_K",
    "u10": "u10",
    "v10": "v10",
    "sp":  "SP_Pa",
    "ssrd": "SSRD",
    "strd": "STRD",
    "tp":  "TP_m",
    "2m_temperature": "T2m_K",
    "2m_dewpoint_temperature": "Td_K",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "surface_pressure": "SP_Pa",
    "surface_solar_radiation_downwards": "SSRD",
    "surface_thermal_radiation_downwards": "STRD",
    "total_precipitation": "TP_m",
}

N_WORKERS_DEF = 2
_log_lock = threading.Lock()

# ── Logging ───────────────────────────────────────────────────────────────────
def setup_logging(logfile=None):
    fmt      = "%(asctime)s  %(levelname)-8s  %(message)s"
    handlers = [logging.StreamHandler(sys.stdout)]
    if logfile:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(logfile, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)
    return logging.getLogger(__name__)

log = logging.getLogger(__name__)

def tlog(msg, level=logging.INFO):
    with _log_lock:
        log.log(level, msg)

# ── Request builders ──────────────────────────────────────────────────────────
def build_arco_request(lat, lon, date_range):
    """
    ARCO timeseries endpoint — point extraction via location + date range.
    - NO product_type, year, month, day, time, download_format
    - location uses latitude/longitude keys (not lat/lon)
    """
    return {
        "variable":    VARIABLES,
        "location":    {"latitude": float(lat), "longitude": float(lon)},
        "date":        [date_range],
        "data_format": "netcdf",
    }

def arco_date_chunks(use_decennial=False):
    return DATE_CHUNKS_DECENNIAL if use_decennial else [DATE_FULL]

def snap_to_era5_grid(lat, lon):
    return round(lat * 4) / 4, round(lon * 4) / 4

def build_standard_request(lat, lon, year):
    lat_g, lon_g = snap_to_era5_grid(lat, lon)
    box = 0.13
    return {
        "product_type":    ["reanalysis"],
        "variable":        VARIABLES,
        "year":            [str(year)],
        "month":           MONTHS,
        "day":             DAYS,
        "time":            TIMES,
        "area":            [lat_g + box, lon_g - box, lat_g - box, lon_g + box],
        "data_format":     "netcdf",
        "download_format": "unarchived",
    }

# ── NC extraction ─────────────────────────────────────────────────────────────
def _resolve_nc_path(download_path: Path):
    """Handle zip responses from CDS (ARCO may return a zip archive)."""
    if not download_path.exists() or download_path.stat().st_size < 100:
        return None
    if not zipfile.is_zipfile(download_path):
        return download_path if download_path.stat().st_size > 1_000 else None

    extracted = download_path.with_suffix(".extracted.nc")
    try:
        with zipfile.ZipFile(download_path) as zf:
            nc_entries = [n for n in zf.namelist() if n.endswith(".nc")]
            if not nc_entries:
                return None
            with zf.open(nc_entries[0]) as src, open(extracted, "wb") as dst:
                dst.write(src.read())
    except Exception:
        return None
    finally:
        download_path.unlink(missing_ok=True)
    return extracted if extracted.exists() else None

def nc_to_dataframe(nc_path, city):
    """Convert NC file to DataFrame (ARCO 1-D or standard spatial grid)."""
    try:
        import xarray as xr
    except ImportError:
        log.error("xarray not installed: pip install xarray netcdf4 scipy")
        sys.exit(1)

    lat, lon = float(city["lat"]), float(city["lon"])
    ds = xr.open_dataset(nc_path, engine="netcdf4")

    lat_dim = next((d for d in ("latitude", "lat") if d in ds.dims), None)
    lon_dim = next((d for d in ("longitude", "lon") if d in ds.dims), None)

    if lat_dim and lon_dim:
        pt = ds.interp({lat_dim: lat, lon_dim: lon}, method="linear")
    else:
        pt = ds

    df = pt.to_dataframe().reset_index()
    ds.close()

    if "valid_time" in df.columns and "time" not in df.columns:
        df = df.rename(columns={"valid_time": "time"})

    rename = {k: v for k, v in VAR_MAP.items() if k in df.columns}
    df = df.rename(columns=rename)

    if "T2m_K" in df.columns:
        df["T2m_C"] = df["T2m_K"] - 273.15
    if "Td_K" in df.columns:
        df["Td_C"] = df["Td_K"] - 273.15
    if {"T2m_C", "Td_C"}.issubset(df.columns):
        a, b = 17.625, 243.04
        df["RH_pct"] = np.clip(
            100 * np.exp(a * df["Td_C"] / (b + df["Td_C"])) /
                  np.exp(a * df["T2m_C"] / (b + df["T2m_C"])), 0, 100)
    if {"u10", "v10"}.issubset(df.columns):
        df["WS_ms"] = np.sqrt(df["u10"]**2 + df["v10"]**2)
    for col in ("SSRD", "STRD"):
        if col in df.columns:
            df[f"{col}_Wm2"] = (df[col] / 3600).clip(lower=0)
            df.drop(columns=[col], inplace=True)

    keep = ["time", "T2m_K", "T2m_C", "Td_C", "RH_pct",
            "u10", "v10", "WS_ms", "SSRD_Wm2", "STRD_Wm2", "SP_Pa", "TP_m"]
    df = df[[c for c in keep if c in df.columns]]
    df["time"] = pd.to_datetime(df["time"])
    return df

def finalize_city(cid, dfs, pq_path):
    if not dfs:
        tlog(f"  {cid}: no data to save — all chunks failed", logging.WARNING)
        return
    df = (pd.concat(dfs)
            .sort_values("time")
            .drop_duplicates("time")
            .reset_index(drop=True))
    df.to_parquet(pq_path, index=False)
    tlog(f"  SAVED {pq_path.name}  "
         f"({len(df):,} rows, {pq_path.stat().st_size / 1e6:.1f} MB)")

def download_arco_chunk(client, lat, lon, date_range, nc_path):
    """Download one ARCO date chunk. Returns Path or None."""
    req = build_arco_request(lat, lon, date_range)
    tlog(f"    ARCO {date_range}")
    try:
        client.retrieve(DATASET_ARCO, req, str(nc_path))
    except Exception as exc:
        short_exc = str(exc).split("\n")[0][:150]
        tlog(f"    ARCO failed: {short_exc}", logging.WARNING)
        nc_path.unlink(missing_ok=True)
        return None
    return _resolve_nc_path(nc_path)

def download_standard_year(client, lat, lon, year, nc_path):
    """Fallback: standard ERA5 for one year at snapped grid point."""
    req = build_standard_request(lat, lon, year)
    tlog(f"    STANDARD {year}")
    try:
        client.retrieve(DATASET_STANDARD, req, str(nc_path))
    except Exception as exc:
        short_exc = str(exc).split("\n")[0][:150]
        tlog(f"    STANDARD failed: {short_exc}", logging.WARNING)
        nc_path.unlink(missing_ok=True)
        return None
    return _resolve_nc_path(nc_path)

def download_city(city, rawdir, overwrite):
    """Download all data for one city → parquet."""
    import cdsapi

    cid     = city["city_id"]
    name    = str(city.get("city_name", cid))
    pq_path = PROCDIR / f"{cid}_era5_hourly.parquet"

    if pq_path.exists() and not overwrite:
        tlog(f"SKIP {cid} — parquet exists")
        return "skip"

    lat, lon = float(city["lat"]), float(city["lon"])

    try:
        client = cdsapi.Client()
    except Exception as exc:
        tlog(f"{cid}: cannot create cdsapi.Client: {exc}", logging.ERROR)
        return "failed"

    tlog(f"START {cid} ({name})  lat={lat:.2f} lon={lon:.2f}")
    dfs = []

    for use_decennial in (False, True):
        chunks = arco_date_chunks(use_decennial=use_decennial)
        chunk_dfs = []
        chunk_ok = 0

        for date_range in chunks:
            slug = date_range.replace("/", "_").replace("-", "")
            nc_path = rawdir / f"{cid}_arco_{slug}.nc"

            if nc_path.exists() and nc_path.stat().st_size > 1_000:
                resolved = nc_path
            else:
                resolved = download_arco_chunk(client, lat, lon, date_range, nc_path)

            if resolved is None:
                break

            try:
                df = nc_to_dataframe(resolved, city)
                chunk_dfs.append(df)
                chunk_ok += 1
                resolved.unlink(missing_ok=True)
                tlog(f"    chunk OK ({len(df):,} rows)  [{chunk_ok}/{len(chunks)}]")
            except Exception as exc:
                tlog(f"    extract failed: {exc}", logging.ERROR)
                resolved.unlink(missing_ok=True)
                break

        if chunk_ok == len(chunks):
            dfs = chunk_dfs
            break
        if chunk_ok > 0 and not use_decennial:
            tlog(f"  {cid}: full-period ARCO failed, retrying decennial chunks...")
            dfs = []

    if not dfs:
        tlog(f"  {cid}: ARCO failed — falling back to standard ERA5")
        n_ok = 0
        for year in YEARS:
            nc_path = rawdir / f"{cid}_{year}_era5.nc"
            if nc_path.exists() and nc_path.stat().st_size > 10_000:
                resolved = nc_path
            else:
                resolved = download_standard_year(client, lat, lon, year, nc_path)
            if resolved is None:
                continue
            try:
                df = nc_to_dataframe(resolved, city)
                dfs.append(df)
                n_ok += 1
                resolved.unlink(missing_ok=True)
                tlog(f"    {year} OK ({len(df):,} rows)  [{n_ok}/{len(YEARS)}]")
            except Exception as exc:
                tlog(f"    {year} extract failed: {exc}", logging.ERROR)
                resolved.unlink(missing_ok=True)

    if dfs:
        finalize_city(cid, dfs, pq_path)
        expected = len(YEARS) * 8760
        actual = sum(len(d) for d in dfs)
        if actual < expected * 0.9:
            return "partial"
        return "done"
    return "failed"

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Download ERA5 for 84 Argentine cities via ARCO timeseries.")
    ap.add_argument("--city",      type=str,  default=None,
                    help="Test with a single city_id (e.g. AR024)")
    ap.add_argument("--overwrite", action="store_true",
                    help="Re-download even if parquet already exists")
    ap.add_argument("--workers",   type=int,  default=N_WORKERS_DEF,
                    help=f"Parallel cities (default: {N_WORKERS_DEF})")
    ap.add_argument("--raw-dir",   type=str,  default=str(DEFAULT_RAW),
                    help=f"Temp NC directory (default: {DEFAULT_RAW})")
    ap.add_argument("--logfile",   type=str,
                    default=str(DEFAULT_RAW / "download_cities.log"))
    args = ap.parse_args()

    global log
    log = setup_logging(args.logfile)

    rawdir = Path(args.raw_dir)
    rawdir.mkdir(parents=True, exist_ok=True)

    try:
        import cdsapi
    except ImportError:
        log.error("cdsapi not installed: pip install cdsapi")
        sys.exit(1)

    try:
        client    = cdsapi.Client()
        cdsapi_ver = getattr(cdsapi, "__version__", "unknown")
        log.info("cdsapi version: %s  |  url: %s", cdsapi_ver, client.url)
    except Exception as exc:
        log.error("cdsapi.Client() failed — check ~/.cdsapirc: %s", exc)
        sys.exit(1)

    if not CITIES_CSV.exists():
        log.error("cities file not found: %s", CITIES_CSV)
        sys.exit(1)
    cities = pd.read_csv(CITIES_CSV, comment="#")

    if args.city:
        cities = cities[cities["city_id"] == args.city]
        if cities.empty:
            log.error("city_id '%s' not found in %s", args.city, CITIES_CSV)
            sys.exit(1)

    n_workers = min(args.workers, len(cities))

    log.info("=" * 65)
    log.info("ERA5 per-city download  |  %d cities  |  period %s",
             len(cities), DATE_FULL)
    log.info("Strategy: ARCO timeseries (1 req/city) -> fallback standard")
    log.info("Raw dir: %s", rawdir)
    log.info("Parallel workers: %d", n_workers)
    log.info("=" * 65)

    results = {"done": 0, "skip": 0, "partial": 0, "failed": 0}

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        future_to_cid = {
            executor.submit(download_city, city, rawdir, args.overwrite): city["city_id"]
            for _, city in cities.iterrows()
        }
        for future in as_completed(future_to_cid):
            cid = future_to_cid[future]
            try:
                result = future.result()
                results[result] = results.get(result, 0) + 1
                log.info("FINISHED %s -> %s", cid, result.upper())
            except Exception as exc:
                log.error("%s: unhandled exception: %s", cid, exc)
                results["failed"] += 1

    parquets = sorted(PROCDIR.glob("*_era5_hourly.parquet"))
    total_mb = sum(p.stat().st_size for p in parquets) / 1e6 if parquets else 0

    log.info("\n%s", "=" * 65)
    log.info("SUMMARY  done=%d  skip=%d  partial=%d  failed=%d",
             results["done"], results["skip"], results["partial"], results["failed"])
    log.info("Parquets: %d files  |  Total size: %.0f MB", len(parquets), total_mb)
    log.info("Next step: python 04_detect_heatwaves.py")
    log.info("=" * 65)


if __name__ == "__main__":
    main()
