"""
05_classify_events.py
Classify Ouzeau heatwave events into 4 intensity categories using EHF severity.

Cat 1 Moderate:     EHF_peak  0-10  C2  D 3-4 d
Cat 2 Severe:       EHF_peak 10-25  C2  D 5-7 d
Cat 3 Extreme:      EHF_peak 25-50  C2  D 8-12 d
Cat 4 Catastrophic: EHF_peak >50    C2  D >12 d

Input:  data/processed/events/heatwave_catalog_raw.csv
Output: data/processed/events/heatwave_classified.csv
        data/processed/events/event_stats_by_zone.csv

Usage:
    python 05_classify_events.py

Ref: Flores Larsen, Bre & Hongn (2022) doi:10.1016/j.rser.2022.112597
Author: Gustavo J. Barea Paci - INAHE CONICET Mendoza
"""

import logging
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT       = Path(__file__).resolve().parents[2]
EVTDIR     = ROOT / "Paper1_HW_Dataset_Argentina" / "data" / "processed" / "events"
CITIES_CSV = ROOT / "shared" / "cities" / "argentina_cities.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

# Category thresholds
EHF_BINS = [0, 10, 25, 50, np.inf]
EHF_CATS = [1, 2, 3, 4]
DUR_BINS = [0, 4, 7, 12, np.inf]
DUR_CATS = [1, 2, 3, 4]
CAT_LABELS = {1: "Moderate", 2: "Severe", 3: "Extreme", 4: "Catastrophic"}


def assign_category(ehf_peak_val, duration):
    """Return the higher of EHF-based and duration-based category."""
    if pd.notna(ehf_peak_val) and ehf_peak_val >= 0:
        cat_ehf = int(pd.cut([ehf_peak_val], bins=EHF_BINS, labels=EHF_CATS)[0])
    else:
        cat_ehf = 1
    cat_dur = int(pd.cut([duration], bins=DUR_BINS, labels=DUR_CATS)[0])
    return max(cat_ehf, cat_dur)


def main():
    raw_path = EVTDIR / "heatwave_catalog_raw.csv"
    if not raw_path.exists():
        log.error("Not found: %s  Run 04_detect_heatwaves.py first.", raw_path)
        sys.exit(1)

    catalog = pd.read_csv(raw_path, parse_dates=["start_date", "end_date"])
    log.info("Loaded %d raw events (all methods)", len(catalog))

    ouzeau = catalog[catalog["method"] == "ouzeau"].copy()
    ehf    = catalog[catalog["method"] == "ehf"].copy()
    log.info("Ouzeau events: %d  |  EHF events: %d", len(ouzeau), len(ehf))

    # Cross-reference EHF peak onto each Ouzeau event by date overlap
    ehf_valid = ehf.dropna(subset=["ehf_peak"]).copy()

    def find_ehf_peak(row):
        city_ehf = ehf_valid[ehf_valid["city_id"] == row["city_id"]]
        overlap = city_ehf[
            (city_ehf["start_date"] <= row["end_date"]) &
            (city_ehf["end_date"]   >= row["start_date"])
        ]
        return float(overlap["ehf_peak"].max()) if not overlap.empty else np.nan

    ouzeau["ehf_peak_matched"] = ouzeau.apply(find_ehf_peak, axis=1)
    matched = ouzeau["ehf_peak_matched"].notna().sum()
    log.info("EHF peaks matched to Ouzeau events: %d/%d", matched, len(ouzeau))

    # Fallback: composite score for synthetic data (no real EHF overlap)
    if ouzeau["ehf_peak_matched"].isna().all():
        log.info("No EHF matches -- using composite score (synthetic mode)")
        score = (ouzeau["tmax_peak_C"] - ouzeau["tmax_peak_C"].min()) \
                * ouzeau["duration_days"]
        score_norm = (score - score.min()) / (score.max() - score.min() + 1e-9)
        ouzeau["ehf_peak_matched"] = score_norm * 60   # map to EHF-like range
    else:
        median_ehf = ouzeau["ehf_peak_matched"].median()
        ouzeau["ehf_peak_matched"] = ouzeau["ehf_peak_matched"].fillna(median_ehf)

    # Severity components (separate fields for reviewers / reutilization)
    ouzeau["severity_ehf"] = pd.cut(
        ouzeau["ehf_peak_matched"], bins=EHF_BINS, labels=EHF_CATS
    ).astype("Int64")
    ouzeau["severity_duration"] = pd.cut(
        ouzeau["duration_days"], bins=DUR_BINS, labels=DUR_CATS
    ).astype("Int64")

    # Compound category: max of the two components (Nairn & Fawcett 2015)
    ouzeau["category"] = ouzeau.apply(
        lambda r: assign_category(r["ehf_peak_matched"], r["duration_days"]),
        axis=1
    )
    ouzeau["category_label"] = ouzeau["category"].map(CAT_LABELS)

    # EHF and duration percentile ranks (within city, for normalised comparison)
    ouzeau["ehf_peak_pct"] = ouzeau.groupby("city_id")["ehf_peak_matched"] \
        .rank(pct=True).round(3)
    ouzeau["duration_pct"] = ouzeau.groupby("city_id")["duration_days"] \
        .rank(pct=True).round(3)

    # Add city metadata
    cities = pd.read_csv(CITIES_CSV, comment="#")
    cols = ["city_id", "city_name", "province", "iram_zone", "koppen", "lat", "lon"]
    ouzeau = ouzeau.merge(cities[cols], on="city_id", how="left")

    # Save classified catalog
    out_cat = EVTDIR / "heatwave_classified.csv"
    ouzeau.to_csv(out_cat, index=False)
    log.info("Classified catalog saved: %s (%d events)", out_cat.name, len(ouzeau))

    # Summary by zone x category (Table 2 of paper)
    summary = (
        ouzeau
        .groupby(["iram_zone", "category", "category_label"])
        .agg(
            n_events=("event_id", "count"),
            dur_mean=("duration_days", "mean"),
            dur_max=("duration_days", "max"),
            tmax_mean=("tmax_peak_C", "mean"),
            tmax_max=("tmax_peak_C", "max"),
        )
        .round(1)
        .reset_index()
        .sort_values(["iram_zone", "category"])
    )
    out_stats = EVTDIR / "event_stats_by_zone.csv"
    summary.to_csv(out_stats, index=False)
    log.info("Zone stats saved: %s", out_stats.name)

    # Console report
    log.info("\nEvents by category:")
    for cat, label in CAT_LABELS.items():
        n = (ouzeau["category"] == cat).sum()
        log.info("  Cat %d %-15s : %d", cat, label, n)

    log.info("\nEvents per IRAM zone:")
    for zone, grp in ouzeau.groupby("iram_zone"):
        log.info("  Zone %-5s : %d events", zone, len(grp))

    log.info("\nTop 5 most extreme events (by Tmax peak):")
    top = ouzeau.sort_values("tmax_peak_C", ascending=False).head(5)
    for _, r in top.iterrows():
        log.info("  %s | %s | start:%s dur:%dd Tmax:%.1fC [%s]",
                 r["city_name"], r["iram_zone"], r["start_date"].date(),
                 r["duration_days"], r["tmax_peak_C"], r["category_label"])


if __name__ == "__main__":
    main()
