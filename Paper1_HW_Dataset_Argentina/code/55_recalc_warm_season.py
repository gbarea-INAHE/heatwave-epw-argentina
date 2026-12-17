"""Warm-season (Oct-Mar) re-detection without median EHF fill, compared with the current results.

Reuses the functions of 04 and 05. Writes only to data/processed_v2_octmar/.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "Paper1_HW_Dataset_Argentina"
OLD = PAPER / "data" / "processed" / "events"
OUT = PAPER / "data" / "processed_v2_octmar"
OUT.mkdir(exist_ok=True)
WARM = [10, 11, 12, 1, 2, 3]
ZONES = ["I", "II", "IIIa", "IIIb", "IV", "V", "VI"]


def load(name):
    spec = importlib.util.spec_from_file_location(name[:-3], PAPER / "code" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


det, cls = load("04_detect_heatwaves.py"), load("05_classify_events.py")
cities = pd.read_csv(ROOT / "shared" / "cities" / "argentina_cities.csv", comment="#")

extract = det._extract


def warm_extract(daily, city_id, method, extra):
    d = daily.copy()
    d["hw_flag"] = d["hw_flag"] & d["date"].dt.month.isin(WARM)
    return extract(d, city_id, method, extra)


full, warm = [], []
for _, c in cities.iterrows():
    daily = det.parquet_to_daily(det.TSDIR / f"{c.city_id}_era5_hourly.parquet")
    for store, fn in ((full, extract), (warm, warm_extract)):
        det._extract = fn
        store += [det.detect_ouzeau(daily, c.city_id), det.detect_ehf(daily, c.city_id),
                  det.detect_smn(daily, c.city_id, c.iram_zone)]
det._extract = extract


def classify(events, ehf):
    """Category from the overlapping EHF peak; unmatched events use duration only."""
    by_city = dict(tuple(ehf.groupby("city_id")))

    def peak(r):
        e = by_city[r.city_id]
        hit = e[(e.start_date <= r.end_date) & (e.end_date >= r.start_date)]
        return hit.ehf_peak.max() if len(hit) else np.nan

    ev = events.copy()
    ev["ehf_peak_matched"] = ev.apply(peak, axis=1)
    ev["category"] = [cls.assign_category(p, d) for p, d in zip(ev.ehf_peak_matched, ev.duration_days)]
    ev["category_label"] = ev.category.map(cls.CAT_LABELS)
    return ev.merge(cities[["city_id", "city_name", "province", "iram_zone", "koppen", "lat", "lon"]],
                    on="city_id", how="left")


raw_full, raw_warm = pd.concat(full, ignore_index=True), pd.concat(warm, ignore_index=True)
old = pd.read_csv(OLD / "heatwave_classified.csv", parse_dates=["start_date", "end_date"])

# Self-check: the reused code must reproduce the published counts before anything is compared
old_raw = pd.read_csv(OLD / "heatwave_catalog_raw.csv")
assert raw_full.method.value_counts().to_dict() == old_raw.method.value_counts().to_dict()

# EHF peaks are matched against the all-year EHF events, as in 05
for f in (raw_full, raw_warm):
    f["start_date"] = pd.to_datetime(f.start_date)
    f["end_date"] = pd.to_datetime(f.end_date)
ehf_all = raw_full[(raw_full.method == "ehf") & raw_full.ehf_peak.notna()]
new = classify(raw_warm[raw_warm.method == "ouzeau"], ehf_all)
assert new.start_date.dt.month.isin(WARM).all() and (new.duration_days >= 3).all()

raw_warm.to_csv(OUT / "heatwave_catalog_raw.csv", index=False)
new.to_csv(OUT / "heatwave_classified.csv", index=False)


def representative(ev):
    return (ev.sort_values(["ehf_peak_matched", "duration_days"], ascending=False)
              .groupby(["city_id", "category"]).head(1)
              .set_index(["city_id", "category"]).start_date)


def figures(ev, raw):
    m = {"Events (compound P90)": len(ev),
         "Events (EHF)": int((raw.method == "ehf").sum()),
         "Events (fixed threshold)": int((raw.method == "fixed_thr").sum())}
    for k, v in cls.CAT_LABELS.items():
        m[f"Cat {k} {v}"] = int((ev.category == k).sum())
    for z in ZONES:
        m[f"Events zone {z}"] = int((ev.iram_zone == z).sum())
    for d in range(1980, 2030, 10):
        m[f"Events {d}s"] = int((ev.start_date.dt.year // 10 * 10 == d).sum())
    m["Events without EHF match"] = int(ev.ehf_peak_matched.isna().sum()) if ev is new else np.nan
    m["Mean duration (d)"] = round(ev.duration_days.mean(), 2)
    m["Max duration (d)"] = int(ev.duration_days.max())
    m["Max Tmax (C)"] = round(ev.tmax_peak_C.max(), 1)
    for z in ZONES:
        e = ev[ev.iram_zone == z]
        a = e[e.start_date.dt.year <= 2000].tmax_peak_C
        b = e[e.start_date.dt.year >= 2001].tmax_peak_C
        m[f"Tmax shift zone {z} (C)"] = round(b.median() - a.median(), 2)
        m[f"Tmax shift zone {z} p"] = float(f"{mannwhitneyu(a, b).pvalue:.3g}")
        lam = (e.category >= 3).sum() / (e.city_id.nunique() * 44)
        m[f"Cat3-4 rate zone {z} (/city/yr)"] = round(lam, 3)
        m[f"P(Cat3-4) 10 yr zone {z} (%)"] = round(100 * (1 - (1 - lam) ** 10), 1)
    m["EPW files (city x category)"] = len(representative(ev))
    for k in cls.CAT_LABELS:
        m[f"EPW files Cat {k}"] = int((representative(ev).index.get_level_values(1) == k).sum())
    return m


table = pd.DataFrame({"current": figures(old, old_raw), "octmar_nofill": figures(new, raw_warm)})
table.to_csv(OUT / "comparison.csv")
print(table.to_string())

a, b = representative(old), representative(new)
common = a.index.intersection(b.index)
same = int((a[common] == b[common]).sum())
print(f"\nEPW: same event {same} | other event {len(common) - same} | "
      f"dropped {len(a.index.difference(b.index))} | new {len(b.index.difference(a.index))}")

sim = ["AR001", "AR009", "AR024", "AR025", "AR026", "AR057"]
for key in sorted(set(a.index) | set(b.index)):
    if key[0] in sim:
        o = a.get(key)
        n = b.get(key)
        if o is None or n is None or o != n:
            print("simulation city", key, "|", "-" if o is None else o.date(), "->",
                  "-" if n is None else n.date())
