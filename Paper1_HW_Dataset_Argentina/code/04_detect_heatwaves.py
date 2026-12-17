"""
04_detect_heatwaves.py
Heatwave detection for all cities - three methods:
  A) Ouzeau  -- Tmax > P90 AND Tmin > P90, >= 3 consecutive days  (primary)
  B) EHF     -- Excess Heat Factor > 0, >= 3 consecutive days
  C) fixed_thr -- Fixed-threshold operational method (SMN-like): Tmax >= zone threshold, >= 3 consecutive days

Ref: Flores Larsen, Bre & Hongn (2022) doi:10.1016/j.rser.2022.112597
Author: Gustavo J. Barea Paci - INAHE CONICET Mendoza

Usage:
  python 04_detect_heatwaves.py --synthetic --zone-reps   # 1 city/zone (quick test)
  python 04_detect_heatwaves.py --synthetic               # all 84 cities
  python 04_detect_heatwaves.py                           # real ERA5 parquets
"""

import argparse, logging, sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT       = Path(__file__).resolve().parents[2]
TSDIR      = ROOT / "Paper1_HW_Dataset_Argentina/data/processed/timeseries"
EVTDIR     = ROOT / "Paper1_HW_Dataset_Argentina/data/processed/events"
EVTDIR.mkdir(parents=True, exist_ok=True)
CITIES_CSV = ROOT / "shared/cities/argentina_cities.csv"

BASELINE = (1981, 2010)
MIN_DUR  = 3
SMN_THR  = {"I":36,"II":35,"IIIa":35,"IIIb":33,"IV":31,"V":28,"VI":25}

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s", stream=sys.stdout)
log = logging.getLogger(__name__)


def make_synthetic(city_id, zone, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1981-01-01","2024-12-31",freq="D")
    n = len(dates)
    cfg = {"I":(33,22,5),"II":(30,18,7),"IIIa":(28,15,10),
           "IIIb":(25,12,10),"IV":(22,9,11),"V":(16,4,10),"VI":(18,2,8)}
    bmax,bmin,amp = cfg.get(zone,(28,15,10))
    seas = np.cos(2*np.pi*(dates.day_of_year.values-15)/365)
    tmax = bmax + amp*seas + rng.normal(0,2.5,n)
    tmin = bmin + amp*seas + rng.normal(0,2.0,n)
    summer = np.where(pd.Series(dates).dt.month.isin([12,1,2]))[0]
    for _ in range(15):
        s = rng.choice(summer[:-14]); d = int(rng.integers(3,15))
        a = rng.uniform(4,12);        e = min(s+d, n-1)
        tmax[s:e] += a; tmin[s:e] += a*0.7
    return pd.DataFrame({"date":dates,"Tmax_C":np.round(tmax,2),
                         "Tmin_C":np.round(tmin,2),
                         "Tmean_C":np.round((tmax+tmin)/2,2)})


def parquet_to_daily(path):
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["time"]).dt.normalize()
    return df.groupby("date").agg(
        Tmax_C=("T2m_C","max"),Tmin_C=("T2m_C","min"),
        Tmean_C=("T2m_C","mean")).reset_index()


def _p90_lut(bl_df, col):
    """Build DOY->P90 lookup using 11-day window. Numpy-accelerated."""
    doy_arr = bl_df["date"].dt.day_of_year.values
    val_arr = bl_df[col].values
    lut = np.full(367, np.nan)
    for doy in range(1, 367):
        w = np.array([(doy-5+d) % 366 + 1 for d in range(11)])
        mask = np.isin(doy_arr, w)
        if mask.sum() >= 10:
            lut[doy] = np.percentile(val_arr[mask], 90)
    return lut


def detect_ouzeau(daily, city_id):
    bl = daily[daily["date"].dt.year.between(*BASELINE)]
    lut_max = _p90_lut(bl, "Tmax_C")
    lut_min = _p90_lut(bl, "Tmin_C")
    d = daily.copy()
    doy = d["date"].dt.day_of_year.values
    d["p90_tmax"] = lut_max[doy]
    d["p90_tmin"] = lut_min[doy]
    d["hw_flag"]  = (d["Tmax_C"].values > d["p90_tmax"].values) & \
                    (d["Tmin_C"].values > d["p90_tmin"].values)
    return _extract(d, city_id, "ouzeau", ["p90_tmax","p90_tmin"])


def detect_ehf(daily, city_id):
    d = daily.copy().sort_values("date").reset_index(drop=True)
    d["T3d"]  = d["Tmean_C"].rolling(3,min_periods=3).mean().shift(-2)
    d["T30d"] = d["Tmean_C"].rolling(30,min_periods=25).mean().shift(1)
    bl = d[d["date"].dt.year.between(*BASELINE)]
    t90 = np.nanpercentile(bl["T3d"].dropna().values, 90)
    d["EHF"] = (d["T3d"]-t90) * (d["T3d"]-d["T30d"]).clip(lower=1)
    d["hw_flag"] = d["EHF"] > 0
    return _extract(d, city_id, "ehf", ["EHF"])


def detect_smn(daily, city_id, zone):
    """Fixed-threshold operational method (SMN-like).
    Uses zone-based absolute Tmax thresholds inspired by national
    operational warning criteria. Method label: 'fixed_thr'.
    """
    d = daily.copy()
    thr = SMN_THR.get(zone, 35.0)
    d["hw_flag"] = d["Tmax_C"] >= thr
    d["smn_thresh"] = thr
    return _extract(d, city_id, "fixed_thr", ["smn_thresh"])


def _extract(daily, city_id, method, extra):
    d = daily.sort_values("date").reset_index(drop=True)
    flag = d["hw_flag"].values.astype(bool)
    # Find run starts and ends with numpy (fast)
    padded = np.concatenate(([False], flag, [False]))
    diff   = np.diff(padded.astype(int))
    starts = np.where(diff ==  1)[0]
    ends   = np.where(diff == -1)[0]
    rows = []
    for i, (s, e) in enumerate(zip(starts, ends), 1):
        if e - s < MIN_DUR:
            continue
        grp = d.iloc[s:e]
        rec = {"city_id": city_id, "method": method,
               "event_id": f"{city_id}_{method}_{i:04d}",
               "start_date": grp["date"].iloc[0].date(),
               "end_date":   grp["date"].iloc[-1].date(),
               "duration_days": e - s,
               "tmax_peak_C":  grp["Tmax_C"].max(),
               "tmin_mean_C":  grp["Tmin_C"].mean(),
               "tmean_mean_C": grp["Tmean_C"].mean()}
        for col in extra:
            if col in grp.columns:
                rec[f"{col}_mean"] = grp[col].mean()
                if col == "EHF":
                    rec["ehf_peak"]       = grp[col].max()
                    rec["ehf_cumulative"] = grp[col].sum()
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic",  action="store_true")
    ap.add_argument("--zone-reps",  action="store_true",
                    help="One representative city per IRAM zone (quick test)")
    ap.add_argument("--city", type=str, default=None)
    args = ap.parse_args()

    cities = pd.read_csv(CITIES_CSV, comment="#")

    if args.city:
        cities = cities[cities["city_id"] == args.city]
    elif args.zone_reps:
        # First capital per zone — covers all 7 zones in ~7 seconds
        cities = cities.groupby("iram_zone", sort=False).first().reset_index()
        log.info("Zone-reps mode: %d cities selected", len(cities))

    all_events = []
    for _, city in cities.iterrows():
        cid, zone, name = city["city_id"], city["iram_zone"], city["city_name"]
        if args.synthetic:
            daily = make_synthetic(cid, zone, seed=abs(hash(cid)) % 9999)
        else:
            pq = TSDIR / f"{cid}_era5_hourly.parquet"
            if not pq.exists():
                log.warning("SKIP %s -- parquet missing", cid); continue
            daily = parquet_to_daily(pq)

        ev_a = detect_ouzeau(daily, cid)
        ev_b = detect_ehf(daily, cid)
        ev_c = detect_smn(daily, cid, zone)
        log.info("%-6s %-28s  Ouzeau:%3d  EHF:%4d  FixThr:%4d",
                 cid, name[:28], len(ev_a), len(ev_b), len(ev_c))
        all_events.extend([ev_a, ev_b, ev_c])

    catalog = pd.concat(all_events, ignore_index=True)
    out = EVTDIR / "heatwave_catalog_raw.csv"
    catalog.to_csv(out, index=False)
    log.info("Total events: %d -> %s", len(catalog), out.name)
    sm = catalog.groupby("method")["duration_days"].agg(
             n="count", mean_d="mean", max_d="max").round(1)
    log.info("\n%s", sm.to_string())


if __name__ == "__main__":
    main()
