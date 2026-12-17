"""
06_generate_epw.py
Generate EnergyPlus EPW files for classified heatwave events.

Strategy:
  For each city × category:
    1. Select the most extreme event (highest EHF peak, then longest duration)
    2. Build a "typical year" baseline from ERA5 (median of each hour-of-year)
    3. Substitute actual ERA5 hours for the heatwave period
    4. Decompose GHI -> DNI + DHI via Reindl-2 model
    5. Write to EPW format (EnergyPlus v8+ compatible)

Input:
  data/processed/timeseries/<city_id>_era5_hourly.parquet
  data/processed/events/heatwave_classified.csv

Output:
  data/epw/<city_id>_cat<N>_<label>.epw   (4 files per city if all categories present)

Usage:
  python 06_generate_epw.py --synthetic               # all cities, synthetic mode
  python 06_generate_epw.py --synthetic --city AR024  # single city
  python 06_generate_epw.py                           # real ERA5 parquets
  python 06_generate_epw.py --city AR024              # single city, real data

Notes:
  - Synthetic mode generates temperature-only EPW; solar fields use clear-sky estimate.
  - EPW convention: hour 1 = 00:30 local solar time (EnergyPlus reads hour-ending).
  - Timezone offset estimated from longitude (lon / 15, rounded to nearest integer).
  - STRD (thermal infrared) -> Horizontal IR Intensity [Wh/m2] (already Wm2 in parquet).

Ref: Flores Larsen, Bre & Hongn (2022) doi:10.1016/j.rser.2022.112597
     Reindl, D.T., Beckman, W.A., Duffie, J.A. (1990). Solar Energy 45(1), 1-7.
     Barea Paci et al. (in revision). Solar Decomp validation, Argentina.
Author: Gustavo J. Barea Paci - INAHE CONICET Mendoza
"""

import argparse, logging, sys, math
import numpy as np
import pandas as pd
from pathlib import Path

ROOT       = Path(__file__).resolve().parents[2]
TSDIR      = ROOT / "Paper1_HW_Dataset_Argentina/data/processed/timeseries"
EVTDIR     = ROOT / "Paper1_HW_Dataset_Argentina/data/processed/events"
EPWDIR     = ROOT / "Paper1_HW_Dataset_Argentina/data/epw"
EPWDIR.mkdir(parents=True, exist_ok=True)
CITIES_CSV = ROOT / "shared/cities/argentina_cities.csv"

CAT_LABELS = {1:"Moderate", 2:"Severe", 3:"Extreme", 4:"Catastrophic"}

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s", stream=sys.stdout)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Solar geometry helpers
# ---------------------------------------------------------------------------

def solar_declination(doy):
    """Solar declination angle [radians] by Spencer (1971)."""
    B = 2 * math.pi * (doy - 1) / 365
    return (0.006918 - 0.399912*math.cos(B) + 0.070257*math.sin(B)
            - 0.006758*math.cos(2*B) + 0.000907*math.sin(2*B)
            - 0.002697*math.cos(3*B) + 0.00148*math.sin(3*B))


def cos_zenith_array(doy_arr, hour_arr, lat_rad):
    """cos(zenith) for arrays of doy and solar hour [1..24], vectorised."""
    decl = np.array([solar_declination(int(d)) for d in doy_arr])
    # hour angle: solar noon = 0, each hour = 15 deg
    omega = np.deg2rad((hour_arr - 12.5) * 15)  # midpoint of hour
    cz = (np.sin(lat_rad)*np.sin(decl) +
          np.cos(lat_rad)*np.cos(decl)*np.cos(omega))
    return np.clip(cz, 0, 1)


def extraterrestrial_irradiance(doy_arr):
    """Extraterrestrial horizontal irradiance [W/m2]."""
    B = 2 * np.pi * (doy_arr - 1) / 365
    E0 = 1 + 0.033 * np.cos(B)   # eccentricity correction
    return 1367.0 * E0            # I_sc * E0 [W/m2] — NOT multiplied by cos(z) here


def reindl2_decomposition(ghi, cz, doy_arr):
    """
    Reindl-2 (1990) two-variable diffuse fraction model.
    Predictors: clearness index Kt  +  sin(solar elevation) = cos(zenith) = cz.
    Best model for DNI estimation in Argentina (Barea Paci et al., in revision).
    Returns (dhi, dni) arrays in W/m2.

    Ref: Reindl, D.T., Beckman, W.A., Duffie, J.A. (1990).
         Diffuse fraction correlations. Solar Energy 45(1), 1-7.
         doi:10.1016/0038-092X(90)90030-Z
         Barea Paci et al. (in revision). Solar Decomp validation, Argentina.
    """
    I0 = extraterrestrial_irradiance(doy_arr)
    # Clearness index kt
    with np.errstate(divide="ignore", invalid="ignore"):
        kt = np.where(cz > 0.05, ghi / (I0 * cz), 0.0)
    kt = np.clip(kt, 0, 1)

    sin_elev = cz  # sin(elevation angle) = cos(zenith angle)

    kd = np.where(kt <= 0.30,
            np.clip(1.020 - 0.254*kt + 0.0123*sin_elev, 0.1, 1.0),
         np.where(kt <= 0.78,
            np.clip(1.400 - 1.749*kt + 0.177*sin_elev, 0.1, 0.97),
            np.clip(0.486*kt - 0.182*sin_elev, 0.1, None)))

    dhi = np.clip(kd * ghi, 0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        dni = np.where(cz > 0.05, (ghi - dhi) / cz, 0.0)
    dni = np.clip(dni, 0, 1200)
    return dhi, dni


def wind_direction(u, v):
    """Meteorological wind direction [deg] from u,v components."""
    wd = np.mod(270 - np.rad2deg(np.arctan2(v, u)), 360)
    return np.round(wd).astype(int)


# ---------------------------------------------------------------------------
# Synthetic data builder (mirrors 04_detect_heatwaves.make_synthetic)
# ---------------------------------------------------------------------------

def make_synthetic_hourly(city_id, zone, lat, lon, seed=42):
    """Generate synthetic 44-year hourly DataFrame for EPW construction."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1981-01-01", "2024-12-31 23:00", freq="h")
    n = len(dates)
    cfg = {"I":(33,22,5),"II":(30,18,7),"IIIa":(28,15,10),
           "IIIb":(25,12,10),"IV":(22,9,11),"V":(16,4,10),"VI":(18,2,8)}
    bmax, bmin, amp = cfg.get(zone, (28,15,10))

    doy = dates.day_of_year.values
    hour = dates.hour.values
    # Seasonal component
    seas = np.cos(2*np.pi*(doy-15)/365)
    # Diurnal component (max at 15h, min at 6h)
    diurn = -np.cos(2*np.pi*(hour-6)/24)
    t_mean = bmin + (bmax-bmin)/2 + amp*seas
    t_range = 10 + 4*np.cos(2*np.pi*(doy-15)/365)
    t = t_mean + (t_range/2)*diurn + rng.normal(0, 1.5, n)

    # Embed ~15 summer heatwave events (3-14 days) as daily offsets
    daily_dates = pd.date_range("1981-01-01", "2024-12-31", freq="D")
    nd = len(daily_dates)
    summer = np.where(pd.Series(daily_dates).dt.month.isin([12,1,2]))[0]
    hw_offset = np.zeros(nd)
    for _ in range(15):
        s = rng.choice(summer[:-14]); d = int(rng.integers(3,15))
        a = rng.uniform(4,12); e = min(s+d, nd-1)
        hw_offset[s:e] += a
    # Expand daily offset to hourly
    hw_hr = np.repeat(hw_offset, 24)[:n]
    t += hw_hr

    # Solar: simple clear-sky estimate (Iqbal model C, simplified)
    lat_rad = math.radians(lat)
    cz = cos_zenith_array(doy, hour + 0.5, lat_rad)
    I0 = extraterrestrial_irradiance(doy)
    ghi_clear = 0.75 * I0 * cz   # rough clear-sky
    ghi = np.clip(ghi_clear + rng.normal(0, 20, n), 0, None)
    dhi, dni = reindl2_decomposition(ghi, cz, doy)

    # Dewpoint: simplified (RH=50% of T scaled)
    td = t - 10 - rng.uniform(2, 5, n)
    # Pressure: standard atmosphere adjusted for elevation (use sea level here)
    sp = np.full(n, 101325.0)
    # Wind
    ws = np.abs(rng.normal(3, 2, n))
    wd_val = wind_direction(rng.normal(0,1,n), rng.normal(0,1,n))

    df = pd.DataFrame({
        "time":   dates,
        "T2m_C":  np.round(t, 2),
        "Td_C":   np.round(td, 2),
        "RH_pct": np.clip(100*np.exp(17.625*td/(243.04+td))/np.exp(17.625*t/(243.04+t)), 5, 100),
        "SP_Pa":  sp,
        "SSRD_Wm2": np.round(ghi, 1),
        "DNI_Wm2":  np.round(dni, 1),
        "DHI_Wm2":  np.round(dhi, 1),
        "STRD_Wm2": np.round(0.85 * 5.67e-8 * (t+273.15)**4, 1),
        "WS_ms":  np.round(ws, 1),
        "WD_deg": wd_val,
        "TP_m":   np.round(np.clip(rng.exponential(0.0001, n), 0, None), 6),
    })
    df["time"] = pd.to_datetime(df["time"])
    return df


def enrich_hourly(df, lat, lon):
    """Add solar decomposition + wind direction to real ERA5 hourly DataFrame."""
    lat_rad = math.radians(lat)
    doy  = df["time"].dt.day_of_year.values
    hour = df["time"].dt.hour.values
    ghi  = df["SSRD_Wm2"].values
    cz   = cos_zenith_array(doy, hour + 0.5, lat_rad)
    dhi, dni = reindl2_decomposition(ghi, cz, doy)
    df = df.copy()
    df["DNI_Wm2"] = np.round(dni, 1)
    df["DHI_Wm2"] = np.round(dhi, 1)
    # Wind direction from u/v if available
    if "u10" in df.columns and "v10" in df.columns:
        df["WD_deg"] = wind_direction(df["u10"].values, df["v10"].values)
    elif "WD_deg" not in df.columns:
        df["WD_deg"] = 0
    # Thermal IR already in W/m2 from script 03
    if "STRD_Wm2" not in df.columns:
        df["STRD_Wm2"] = 300.0
    return df


# ---------------------------------------------------------------------------
# EPW writer
# ---------------------------------------------------------------------------

EPW_HEADER_TEMPLATE = """\
LOCATION,{city},{province},ARG,ERA5-INAHE,{wmo},{lat:.2f},{lon:.2f},{tz:.1f},{elev:.0f}
DESIGN CONDITIONS,0
TYPICAL/EXTREME PERIODS,0
GROUND TEMPERATURES,0
HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0
COMMENTS 1,ERA5-based heatwave EPW - Category {cat} ({cat_label}) - {city_id}
COMMENTS 2,Generated by 06_generate_epw.py | Barea Paci G.J. INAHE-CONICET 2026 | doi:TBD
DATA PERIODS,1,1,Data,Sunday, 1/ 1,12/31
"""


def build_epw_year(hourly, event_start, event_end, lat, lon, base_year=2001):
    """
    Build 8760-row DataFrame for EPW output.
    - base_year: reference year (non-leap) used for the EPW skeleton
    - Event days are substituted with actual hourly data; rest uses TMY (median by hoy).
    """
    # Hour-of-year key for grouping (month, day, hour)
    hourly = hourly.copy()
    hourly["month"] = hourly["time"].dt.month
    hourly["day"]   = hourly["time"].dt.day
    hourly["hour"]  = hourly["time"].dt.hour
    hourly["hoy"]   = (hourly["month"]-1)*744 + (hourly["day"]-1)*24 + hourly["hour"]

    # Build TMY: median of each (month, day, hour) across all years
    cols_tmy = ["T2m_C","Td_C","RH_pct","SP_Pa","SSRD_Wm2","DNI_Wm2","DHI_Wm2",
                "STRD_Wm2","WS_ms","WD_deg","TP_m"]
    cols_tmy = [c for c in cols_tmy if c in hourly.columns]
    tmy = hourly.groupby(["month","day","hour"])[cols_tmy].median().reset_index()

    # Reference year skeleton (non-leap)
    base = pd.date_range(f"{base_year}-01-01", periods=8760, freq="h")
    skel = pd.DataFrame({
        "time": base,
        "month": base.month,
        "day":   base.day,
        "hour":  base.hour,
    })
    skel = skel.merge(tmy, on=["month","day","hour"], how="left")

    # Substitute HW event period with actual data
    ev_mask = (hourly["time"].dt.date >= event_start) & \
              (hourly["time"].dt.date <= event_end)
    ev_data = hourly[ev_mask].copy()
    ev_data["key"] = ev_data["time"].dt.strftime("%m-%d %H")

    # Find matching rows in skeleton by month-day-hour
    skel["key"] = skel["time"].dt.strftime("%m-%d %H")
    ev_dict = ev_data.set_index("key")[cols_tmy].to_dict("index")
    for col in cols_tmy:
        updates = {k: v[col] for k, v in ev_dict.items() if k in skel["key"].values}
        skel.loc[skel["key"].isin(updates), col] = skel.loc[
            skel["key"].isin(updates), "key"].map(updates)

    skel = skel.drop(columns=["key"])
    # Fill any NaN from rare dates (Feb 29 etc.)
    for col in cols_tmy:
        if col in skel.columns:
            skel[col] = skel[col].ffill().bfill()
    return skel


def write_epw(skel, city, province, city_id, lat, lon, elev, tz, cat, cat_label, out_path):
    """Write an EnergyPlus EPW file."""
    header = EPW_HEADER_TEMPLATE.format(
        city=city, province=province, wmo=city_id.replace("AR","960"),
        lat=lat, lon=lon, tz=tz, elev=elev,
        cat=cat, cat_label=cat_label, city_id=city_id,
    )

    rows = []
    for _, r in skel.iterrows():
        dt = r["time"]
        # EPW hour convention: 1-24 (hour-ending), so pandas hour 0 -> EPW hour 1
        epw_hour = int(dt.hour) + 1

        # Solar: EnergyPlus expects Wh/m2 (hourly average = W/m2 for 1-hr steps)
        ghi  = max(0, round(float(r.get("SSRD_Wm2", 0)), 0))
        dni  = max(0, round(float(r.get("DNI_Wm2",  0)), 0))
        dhi  = max(0, round(float(r.get("DHI_Wm2",  0)), 0))
        ir   = max(0, round(float(r.get("STRD_Wm2", 300)), 0))

        # Illuminance: approximate from irradiance (rough conversion)
        # EnergyPlus accepts 999999 as "missing"
        ghi_lux = round(ghi * 110) if ghi > 0 else 999999
        dni_lux = round(dni * 110) if dni > 0 else 999999
        dhi_lux = round(dhi * 110) if dhi > 0 else 999999

        t   = round(float(r.get("T2m_C", 20)), 1)
        td  = round(float(r.get("Td_C",  10)), 1)
        rh  = round(float(r.get("RH_pct", 50)), 0)
        sp  = round(float(r.get("SP_Pa", 101325)), 0)
        ws  = round(float(r.get("WS_ms",  3)), 1)
        wd  = int(r.get("WD_deg", 0)) % 360
        ppt = round(float(r.get("TP_m", 0)) * 1000, 1)   # m -> mm

        # EPW data row (56 fields)
        row = (
            f"{dt.year},{dt.month},{dt.day},{epw_hour},0,"  # Year,Mon,Day,Hr,Min
            f"?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9*9*9*9*9,"  # data flags
            f"{t:.1f},"           # Dry Bulb [C]
            f"{td:.1f},"          # Dew Point [C]
            f"{rh:.0f},"          # RH [%]
            f"{sp:.0f},"          # Atm Pressure [Pa]
            f"9999,"              # Extraterrestrial Horiz Radiation (calc by EP)
            f"9999,"              # Extraterrestrial Direct Normal Radiation
            f"{ir:.0f},"          # Horizontal Infrared Radiation Intensity [Wh/m2]
            f"{ghi:.0f},"         # Global Horiz Radiation [Wh/m2]
            f"{dni:.0f},"         # Direct Normal Radiation [Wh/m2]
            f"{dhi:.0f},"         # Diffuse Horiz Radiation [Wh/m2]
            f"{ghi_lux},"         # Global Horiz Illuminance [lux]
            f"{dni_lux},"         # Direct Normal Illuminance [lux]
            f"{dhi_lux},"         # Diffuse Horiz Illuminance [lux]
            f"999999,"            # Zenith Luminance [Cd/m2]
            f"{wd:.0f},"          # Wind Direction [deg]
            f"{ws:.1f},"          # Wind Speed [m/s]
            f"5,"                 # Total Sky Cover (0-10)
            f"5,"                 # Opaque Sky Cover
            f"9999,"              # Visibility [km]
            f"9999,"              # Ceiling Height [m]
            f"9,"                 # Present Weather Observation
            f"999999999,"         # Present Weather Codes
            f"999,"               # Precipitable Water [mm]
            f"999,"               # Aerosol Optical Depth
            f"999,"               # Snow Depth [cm]
            f"99,"                # Days Since Last Snowfall
            f"0.000,"             # Albedo
            f"{ppt:.1f},"         # Liquid Precipitation Depth [mm]
            f"1"                  # Liquid Precipitation Quantity [hr]
        )
        rows.append(row)

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(header)
        fh.write("\n".join(rows))
        fh.write("\n")

    log.info("  EPW written: %s  (%d rows)", out_path.name, len(rows))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--city", type=str, default=None)
    args = ap.parse_args()

    classified_path = EVTDIR / "heatwave_classified.csv"
    if not classified_path.exists():
        log.error("Not found: %s  Run 05_classify_events.py first.", classified_path)
        sys.exit(1)

    catalog = pd.read_csv(classified_path, parse_dates=["start_date","end_date"])
    cities  = pd.read_csv(CITIES_CSV, comment="#")

    if args.city:
        cities  = cities[cities["city_id"] == args.city]
        catalog = catalog[catalog["city_id"] == args.city]
        if cities.empty:
            log.error("city_id '%s' not found.", args.city); sys.exit(1)

    generated = 0
    for _, city in cities.iterrows():
        cid   = city["city_id"]
        name  = city["city_name"]
        prov  = city["province"]
        lat   = float(city["lat"])
        lon   = float(city["lon"])
        elev  = float(city.get("elev_m", 0) or 0)
        zone  = city["iram_zone"]
        tz    = round(lon / 15)  # approximate UTC offset

        city_events = catalog[catalog["city_id"] == cid]
        if city_events.empty:
            log.warning("SKIP %s -- no classified events", cid); continue

        # Load or generate hourly data
        if args.synthetic:
            hourly = make_synthetic_hourly(cid, zone, lat, lon,
                                            seed=abs(hash(cid)) % 9999)
        else:
            pq = TSDIR / f"{cid}_era5_hourly.parquet"
            if not pq.exists():
                log.warning("SKIP %s -- parquet missing", cid); continue
            hourly = pd.read_parquet(pq)
            hourly["time"] = pd.to_datetime(hourly["time"])
            hourly = enrich_hourly(hourly, lat, lon)

        log.info("%s  %s", cid, name)

        for cat in sorted(city_events["category"].unique()):
            cat_label = CAT_LABELS[cat]
            cat_evts  = city_events[city_events["category"] == cat]

            # Select representative event: highest EHF peak, then longest
            if "ehf_peak_matched" in cat_evts.columns:
                best = cat_evts.sort_values(
                    ["ehf_peak_matched","duration_days"], ascending=False).iloc[0]
            else:
                best = cat_evts.sort_values("duration_days", ascending=False).iloc[0]

            ev_start = best["start_date"].date() if hasattr(best["start_date"], "date") \
                       else best["start_date"]
            ev_end   = best["end_date"].date() if hasattr(best["end_date"], "date") \
                       else best["end_date"]

            log.info("  Cat%d %-15s | %s - %s | dur:%dd | Tmax:%.1fC",
                     cat, cat_label, ev_start, ev_end,
                     best["duration_days"], best["tmax_peak_C"])

            try:
                skel = build_epw_year(hourly, ev_start, ev_end, lat, lon)
                out  = EPWDIR / f"{cid}_cat{cat}_{cat_label.lower()}.epw"
                write_epw(skel, name, prov, cid, lat, lon, elev, tz,
                          cat, cat_label, out)
                generated += 1
            except Exception as exc:
                log.error("  ERROR generating Cat%d EPW for %s: %s", cat, cid, exc)

    log.info("EPW generation complete. Files generated: %d", generated)
    files = sorted(EPWDIR.glob("*.epw"))
    log.info("EPW directory: %d files", len(files))


if __name__ == "__main__":
    main()
