"""
21_fix_solar_decomposition.py
==============================
Bug B5 fix: DNI/DHI in all 291 EPW files were computed using UTC hour as
local solar time. After the B4 timezone fix (script 20), EPW time labels
correctly represent ART (local Argentina time), but the solar decomposition
(Reindl-2) still used UTC zenith angles — 3 hours early.

This script re-computes DNI and DHI for every EPW row using the EPW hour
field (which IS in ART after script 20) as local solar time.

Method:
  - Read LOCATION header → lat
  - For each of the 8760 data rows: read GHI (field 13), year/month/day/hour
  - Compute cos(zenith) using EPW hour (ART local, 1-24) as solar hour
  - Apply Reindl-2 decomposition → new DNI, DHI
  - Update illuminance fields (14 DNI_lux, 15 DHI_lux) proportionally
  - Write back to EPW in-place

Verification: after fix, AR026 (Buenos Aires) cat4 peak DNI hour should
shift from ~hour 10 (UTC noon) to ~hour 13 (ART solar noon).
"""
from __future__ import annotations
import logging, sys, math
from datetime import date as _date
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s", stream=sys.stdout)
log = logging.getLogger(__name__)

ROOT   = Path(__file__).resolve().parents[2]
PAPER  = ROOT / "Paper1_HW_Dataset_Argentina"
EPWDIR = PAPER / "data" / "epw"

# ── Solar geometry (copied from 06_generate_epw.py, unchanged) ───────────────

def solar_declination(doy: int) -> float:
    B = 2 * math.pi * (doy - 1) / 365
    return (0.006918 - 0.399912*math.cos(B) + 0.070257*math.sin(B)
            - 0.006758*math.cos(2*B) + 0.000907*math.sin(2*B)
            - 0.002697*math.cos(3*B) + 0.00148*math.sin(3*B))


def equation_of_time(doy_arr: np.ndarray) -> np.ndarray:
    """Equation of time in hours (Spencer 1971 approximation)."""
    B = 2 * np.pi * (doy_arr - 1) / 365
    eot_min = (0.000075 + 0.001868*np.cos(B) - 0.032077*np.sin(B)
               - 0.014615*np.cos(2*B) - 0.04089*np.sin(2*B)) * 229.18
    return eot_min / 60.0   # convert minutes → hours


def cos_zenith_array(doy_arr: np.ndarray, hour_arr: np.ndarray,
                     lat_rad: float, lon: float = -45.0) -> np.ndarray:
    """cos(zenith) using true solar time (local civil time + longitude + EoT).

    hour_arr: midpoint of EPW hour in ART local time (0..24 scale, e.g., 12.5 = noon).
    lon:      geographic longitude [degrees, negative = west].
    ART timezone meridian = -45° (UTC-3).
    """
    decl = np.array([solar_declination(int(d)) for d in doy_arr])
    # Longitude correction: cities west of -45° have solar noon AFTER civil noon
    lon_corr = (lon - (-45.0)) / 15.0             # hours (negative for lon < -45°)
    eot = equation_of_time(doy_arr)                # hours
    hour_solar = hour_arr + lon_corr + eot         # true solar time (midpoint)
    omega = np.deg2rad((hour_solar - 12.5) * 15)  # hour angle; 0 = solar noon
    cz = (np.sin(lat_rad)*np.sin(decl) +
          np.cos(lat_rad)*np.cos(decl)*np.cos(omega))
    return np.clip(cz, 0, 1)


def extraterrestrial_irradiance(doy_arr: np.ndarray) -> np.ndarray:
    B  = 2 * np.pi * (doy_arr - 1) / 365
    E0 = 1 + 0.033 * np.cos(B)
    return 1367.0 * E0


def reindl2_decomposition(ghi: np.ndarray, cz: np.ndarray,
                           doy_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reindl-2 (1990) → returns (dhi, dni) in W/m²."""
    I0  = extraterrestrial_irradiance(doy_arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        kt = np.where(cz > 0.05, ghi / (I0 * cz), 0.0)
    kt = np.clip(kt, 0, 1)
    se = cz   # sin(elevation) = cos(zenith)
    kd = np.where(kt <= 0.30,
            np.clip(1.020 - 0.254*kt + 0.0123*se, 0.1, 1.0),
         np.where(kt <= 0.78,
            np.clip(1.400 - 1.749*kt + 0.177*se, 0.1, 0.97),
            np.clip(0.486*kt - 0.182*se, 0.1, None)))
    dhi = np.clip(kd * ghi, 0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        dni = np.where(cz > 0.05, (ghi - dhi) / cz, 0.0)
    dni = np.clip(dni, 0, 1200)
    return dhi, dni


# ── Per-file fix ──────────────────────────────────────────────────────────────

def fix_one(epw_path: Path) -> bool:
    try:
        text = epw_path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        log.error("Cannot read %s: %s", epw_path.name, e)
        return False

    lines = text.splitlines()
    if len(lines) < 8 + 8760:
        log.warning("%s: only %d lines — skipping", epw_path.name, len(lines))
        return False

    # Extract latitude from LOCATION header (line 0)
    loc_parts = lines[0].split(",")
    try:
        lat = float(loc_parts[6])
        lon = float(loc_parts[7])
    except (IndexError, ValueError):
        log.error("%s: cannot parse lat/lon from LOCATION header", epw_path.name)
        return False
    lat_rad = math.radians(lat)

    header = lines[:8]
    data   = lines[8:8+8760]

    # Parse all data rows into field lists
    parsed: list[list[str] | None] = []
    for line in data:
        parts = line.split(",")
        if len(parts) < 16:
            parsed.append(None)
        else:
            parsed.append(parts)

    # Build arrays for vectorised computation
    n = 8760
    year_a  = np.zeros(n, dtype=int)
    month_a = np.zeros(n, dtype=int)
    day_a   = np.zeros(n, dtype=int)
    hour_a  = np.zeros(n, dtype=int)   # EPW hour 1-24 (ART local)
    ghi_a   = np.zeros(n)
    valid   = np.zeros(n, dtype=bool)

    for i, p in enumerate(parsed):
        if p is None:
            continue
        try:
            year_a[i]  = int(p[0])
            month_a[i] = int(p[1])
            day_a[i]   = int(p[2])
            hour_a[i]  = int(p[3])   # 1-24 ART
            ghi_a[i]   = float(p[13])
            valid[i]   = True
        except (ValueError, IndexError):
            pass

    # Day-of-year array
    doy_a = np.zeros(n, dtype=int)
    for i in np.where(valid)[0]:
        try:
            doy_a[i] = _date(int(year_a[i]), int(month_a[i]), int(day_a[i])).timetuple().tm_yday
        except ValueError:
            valid[i] = False

    if valid.sum() < 8700:
        log.warning("%s: only %d valid rows — skipping", epw_path.name, valid.sum())
        return False

    # Midpoint of EPW hour j (1-24) in 0-24 local hour scale = j - 0.5
    hour_mid = hour_a.astype(float) - 0.5

    # Vectorised solar computation (only for valid rows; rest → 0)
    cz_a = np.zeros(n)
    dhi_new = np.zeros(n)
    dni_new = np.zeros(n)

    idx = np.where(valid)[0]
    cz_a[idx]              = cos_zenith_array(doy_a[idx], hour_mid[idx], lat_rad, lon)
    dhi_new[idx], dni_new[idx] = reindl2_decomposition(ghi_a[idx], cz_a[idx], doy_a[idx])

    # Round as integers (Wh/m²)
    dni_int = np.round(dni_new).astype(int)
    dhi_int = np.round(dhi_new).astype(int)

    # Write back to parsed field lists
    for i, p in enumerate(parsed):
        if p is None or not valid[i]:
            continue
        p[14] = str(dni_int[i])    # Direct Normal Radiation
        p[15] = str(dhi_int[i])    # Diffuse Horizontal Radiation
        # Update illuminance proportionally (rough: factor 110 lux per W/m²)
        ghi_v = float(p[13])
        p[16] = str(round(ghi_v * 110)) if ghi_v > 0 else "999999"
        p[17] = str(round(dni_int[i] * 110)) if dni_int[i] > 0 else "999999"
        p[18] = str(round(dhi_int[i] * 110)) if dhi_int[i] > 0 else "999999"

    # Reconstruct lines
    out_lines = header[:]
    for p in parsed:
        if p is None:
            out_lines.append("")
        else:
            out_lines.append(",".join(p))

    try:
        epw_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    except Exception as e:
        log.error("Cannot write %s: %s", epw_path.name, e)
        return False

    return True


# ── Sanity check helper ───────────────────────────────────────────────────────

def peak_dni_hour(epw_path: Path) -> int | None:
    """Return EPW hour with max mean DNI across the event-year rows."""
    rows = []
    with open(epw_path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i < 8:
                continue
            p = line.strip().split(",")
            if len(p) < 15:
                continue
            try:
                rows.append((int(p[0]), int(p[3]), float(p[14])))
            except ValueError:
                continue
    if not rows:
        return None
    import pandas as pd
    df = pd.DataFrame(rows, columns=["year", "hour", "dni"])
    ev_years = [y for y in df["year"].unique() if y != 2001]
    if not ev_years:
        ev_df = df
    else:
        ev_df = df[df["year"] == ev_years[0]]
    return int(ev_df.groupby("hour")["dni"].mean().idxmax())


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    epw_files = sorted(EPWDIR.glob("*.epw"))
    log.info("Found %d EPW files", len(epw_files))

    ok = err = 0
    for epw in epw_files:
        if fix_one(epw):
            ok += 1
        else:
            err += 1

    log.info("Done. Fixed: %d | Errors: %d", ok, err)

    # Sanity: check AR026 cat4 peak DNI hour (should be ~13, ART solar noon)
    check = list(EPWDIR.glob("AR026*cat4*.epw"))
    if check:
        ph = peak_dni_hour(check[0])
        log.info("Post-fix sanity: AR026 cat4 peak DNI EPW hour = %s (peak GHI expected ~14 for Buenos Aires March)", ph)

    # Also check ERA5 baseline (2001-year rows) for AR026
    check_b = list(EPWDIR.glob("AR026*cat1*.epw"))
    if check_b:
        import pandas as pd
        rows = []
        with open(check_b[0], encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i < 8: continue
                p = line.strip().split(",")
                if len(p) < 15: continue
                try:
                    rows.append((int(p[0]), int(p[3]), float(p[14])))
                except ValueError: continue
        if rows:
            df = pd.DataFrame(rows, columns=["year","hour","dni"])
            bl = df[df["year"]==2001]
            if not bl.empty:
                ph_bl = int(bl.groupby("hour")["dni"].mean().idxmax())
                log.info("Post-fix sanity: AR026 cat1 baseline peak DNI EPW hour = %d", ph_bl)


if __name__ == "__main__":
    main()
