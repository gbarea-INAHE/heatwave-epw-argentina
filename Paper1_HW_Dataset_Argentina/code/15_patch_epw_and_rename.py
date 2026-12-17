"""
15_patch_epw_and_rename.py
===========================
Patch existing EPW files to fix confirmed bugs and add city name to filename.

Fixes applied:
  B1 - Timezone: set TZ=-3.0 for ALL cities (Argentina is UTC-3 nationwide, no DST)
  B2 - Event year: replace 2001 in event-period rows with actual event year
  B3 - COMMENTS 1: add event dates, city name, and event Tmax

Also renames files from  AR024_cat4_catastrophic.epw
                      to  AR024_Mendoza_IIIa_cat4_Catastrophic.epw

NOTE: does NOT re-run the full EPW pipeline — patches the existing 291 files in-place.
"""
from __future__ import annotations
import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s", stream=sys.stdout)
log = logging.getLogger(__name__)

ROOT   = Path(__file__).resolve().parents[2]
PAPER  = ROOT / "Paper1_HW_Dataset_Argentina"
EPWDIR = PAPER / "data" / "epw"
EVTDIR = PAPER / "data" / "processed" / "events"
CITIES_CSV = ROOT / "shared" / "cities" / "argentina_cities.csv"

CAT_LABELS = {1: "Moderate", 2: "Severe", 3: "Extreme", 4: "Catastrophic"}
ARGENTINA_TZ = -3.0   # UTC-3, nationwide since 2009, no DST


def load_representative_events(catalog: pd.DataFrame) -> dict[tuple, dict]:
    """Return {(city_id, cat): {event info}} for the representative event per EPW."""
    rep: dict[tuple, dict] = {}
    for (cid, cat), grp in catalog.groupby(["city_id", "category"]):
        # Same selection logic as 06_generate_epw.py
        if "ehf_peak_matched" in grp.columns and grp["ehf_peak_matched"].notna().any():
            best = grp.sort_values(["ehf_peak_matched", "duration_days"],
                                    ascending=False).iloc[0]
        elif "ehf_peak" in grp.columns and grp["ehf_peak"].notna().any():
            best = grp.sort_values(["ehf_peak", "duration_days"],
                                    ascending=False).iloc[0]
        else:
            best = grp.sort_values("duration_days", ascending=False).iloc[0]
        rep[(cid, int(cat))] = {
            "start_date": pd.to_datetime(best["start_date"]).date(),
            "end_date":   pd.to_datetime(best["end_date"]).date(),
            "year":       pd.to_datetime(best["start_date"]).year,
            "tmax":       float(best["tmax_peak_C"]),
            "duration":   int(best["duration_days"]),
        }
    return rep


def parse_location_line(line: str) -> dict:
    """Parse LOCATION record into components."""
    parts = line.strip().split(",")
    return {
        "raw": line,
        "city":     parts[1] if len(parts) > 1 else "",
        "province": parts[2] if len(parts) > 2 else "",
        "country":  parts[3] if len(parts) > 3 else "ARG",
        "source":   parts[4] if len(parts) > 4 else "ERA5-INAHE",
        "wmo":      parts[5] if len(parts) > 5 else "",
        "lat":      parts[6] if len(parts) > 6 else "",
        "lon":      parts[7] if len(parts) > 7 else "",
        "tz_old":   float(parts[8]) if len(parts) > 8 else -3.0,
        "elev":     parts[9].strip() if len(parts) > 9 else "",
    }


def rebuild_location_line(loc: dict, new_tz: float = ARGENTINA_TZ) -> str:
    return (f"LOCATION,{loc['city']},{loc['province']},{loc['country']},"
            f"{loc['source']},{loc['wmo']},{loc['lat']},{loc['lon']},"
            f"{new_tz:.1f},{loc['elev']}")


def patch_data_rows(lines: list[str], event_year: int,
                    event_start_md: str, event_end_md: str) -> list[str]:
    """
    Replace year '2001' in data rows that fall within the event's month-day range
    with the actual event year.

    event_start_md / event_end_md: 'MM-DD' strings (e.g. '12-06')
    """
    patched = []
    # Build set of month-day strings in event range
    import datetime
    y = event_year
    # Parse dates for the loop (may span year boundary)
    raw_start = datetime.date(y, int(event_start_md[:2]), int(event_start_md[3:]))
    raw_end   = datetime.date(y, int(event_end_md[:2]),   int(event_end_md[3:]))
    # Allow for dec-jan cross (end < start means it crosses year)
    if raw_end < raw_start:
        raw_end = datetime.date(y + 1, int(event_end_md[:2]), int(event_end_md[3:]))

    event_days: set[tuple[int, int]] = set()
    d = raw_start
    while d <= raw_end:
        event_days.add((d.month, d.day))
        d += datetime.timedelta(days=1)

    for line in lines:
        if not line or line.startswith(("LOCATION", "DESIGN", "TYPICAL",
                                         "GROUND", "HOLIDAY", "COMMENTS", "DATA")):
            patched.append(line)
            continue
        parts = line.split(",", 4)
        if len(parts) < 3:
            patched.append(line); continue
        try:
            yr, mo, dy = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            patched.append(line); continue
        if (mo, dy) in event_days and yr == 2001:
            parts[0] = str(event_year)
            line = ",".join(parts)
        patched.append(line)
    return patched


def patch_one_epw(epw_path: Path, cities_meta: pd.DataFrame,
                  rep_events: dict, city_id: str, cat: int) -> Path | None:
    """
    Patch a single EPW file (in memory) and write to a new path with city name.
    Returns the new path or None on failure.
    """
    city_row = cities_meta[cities_meta["city_id"] == city_id]
    if city_row.empty:
        log.warning("City metadata not found for %s", city_id); return None
    city_name  = city_row.iloc[0]["city_name"]
    iram_zone  = city_row.iloc[0]["iram_zone"]
    # Clean city name for filename (remove spaces, accents etc.)
    fname_city = city_name.replace(" ", "_").replace("á","a").replace("é","e")\
                           .replace("í","i").replace("ó","o").replace("ú","u")\
                           .replace("ü","u").replace("ñ","n")\
                           .replace("(","").replace(")","")
    cat_label  = CAT_LABELS[cat]
    new_name   = f"{city_id}_{fname_city}_IRAM{iram_zone}_cat{cat}_{cat_label}.epw"
    new_path   = epw_path.parent / new_name

    ev = rep_events.get((city_id, cat))
    if ev is None:
        log.warning("No representative event found for %s cat%d", city_id, cat)
        event_year = 2001
        ev = {"start_date": None, "end_date": None, "year": 2001,
               "tmax": float("nan"), "duration": 0}
    else:
        event_year = ev["year"]

    try:
        content = epw_path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        log.error("Cannot read %s: %s", epw_path.name, e); return None

    lines = content.splitlines()
    out_lines = []
    for i, line in enumerate(lines):
        if i == 0 and line.startswith("LOCATION"):
            loc = parse_location_line(line)
            new_line = rebuild_location_line(loc, ARGENTINA_TZ)
            if loc["tz_old"] != ARGENTINA_TZ:
                log.debug("  TZ fixed: %.1f → %.1f", loc["tz_old"], ARGENTINA_TZ)
            out_lines.append(new_line)
        elif i == 5 and line.startswith("COMMENTS 1"):
            # Rebuild COMMENTS 1 with event info
            if ev["start_date"] is not None:
                comment = (f"COMMENTS 1,ERA5-based heatwave EPW | "
                           f"{city_name} ({iram_zone}) | "
                           f"Cat {cat} ({cat_label}) | "
                           f"Event: {ev['start_date']} / {ev['end_date']} "
                           f"({ev['duration']}d, Tmax={ev['tmax']:.1f}C) | "
                           f"{city_id}")
            else:
                comment = line
            out_lines.append(comment)
        else:
            out_lines.append(line)

    # Patch event year in data rows
    if ev["start_date"] is not None:
        start_md = ev["start_date"].strftime("%m-%d")
        end_md   = ev["end_date"].strftime("%m-%d")
        out_lines = patch_data_rows(out_lines, event_year, start_md, end_md)

    try:
        new_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    except Exception as e:
        log.error("Cannot write %s: %s", new_path.name, e); return None

    return new_path


def main() -> None:
    # Load metadata
    if not CITIES_CSV.exists():
        log.error("cities CSV not found: %s", CITIES_CSV); sys.exit(1)
    cities = pd.read_csv(CITIES_CSV, comment="#")
    log.info("Loaded %d cities", len(cities))

    if not (EVTDIR / "heatwave_classified.csv").exists():
        log.error("heatwave_classified.csv not found"); sys.exit(1)
    catalog = pd.read_csv(EVTDIR / "heatwave_classified.csv",
                          parse_dates=["start_date", "end_date"])
    rep_events = load_representative_events(catalog)
    log.info("Loaded representative events for %d city×cat pairs", len(rep_events))

    epw_files = sorted(EPWDIR.glob("AR???_cat?_*.epw"))
    log.info("Found %d EPW files to patch", len(epw_files))

    tz_fixed = 0
    renamed  = 0
    errors   = 0

    for epw in epw_files:
        # Parse city_id and cat from original filename AR024_cat4_catastrophic.epw
        stem = epw.stem        # AR024_cat4_catastrophic
        parts = stem.split("_")
        if len(parts) < 3:
            log.warning("Unexpected filename: %s", epw.name); continue
        city_id = parts[0]     # AR024
        try:
            cat = int(parts[1].replace("cat", ""))
        except ValueError:
            log.warning("Cannot parse cat from: %s", epw.name); continue

        new_path = patch_one_epw(epw, cities, rep_events, city_id, cat)
        if new_path is None:
            errors += 1
            continue

        # Count TZ fixes
        old_content = epw.read_text(encoding="utf-8", errors="replace").split("\n", 1)[0]
        if ",-3.0," not in old_content:
            tz_fixed += 1

        # Delete original if renamed
        if new_path != epw and new_path.exists():
            epw.unlink()
            renamed += 1

    log.info("Done. TZ fixed: %d | Renamed: %d | Errors: %d",
             tz_fixed, renamed, errors)
    final = sorted(EPWDIR.glob("*.epw"))
    log.info("EPW directory now: %d files", len(final))
    if final:
        log.info("Sample names:")
        for f in final[:5]:
            log.info("  %s", f.name)


if __name__ == "__main__":
    main()
