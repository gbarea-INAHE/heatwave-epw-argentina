"""
07_figures_paper.py
Publication-quality figures for Paper 1.

Figures generated:
  fig02_events_per_decade_zone.png  - Count of Ouzeau events per decade × IRAM zone (stacked bar)
  fig03_duration_boxplot.png        - Duration [days] by zone × category (boxplot)
  fig04_tmax_distribution.png       - Tmax peak [C] by zone (violin + strip)
  fig05_method_comparison.png       - Event count Ouzeau vs SMN vs EHF per zone (grouped bar)
  fig06_category_heatmap.png        - Event count heatmap (zone × category)
  fig07_seasonal_distribution.png   - Seasonal (monthly) distribution of HW start dates

Style: Energy and Buildings, 300 DPI, colorblind-safe (Wong 2011 + Nature palette)
Author: Gustavo J. Barea Paci - INAHE CONICET Mendoza
"""

import logging, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
from pathlib import Path

ROOT      = Path(__file__).resolve().parents[2]
EVTDIR    = ROOT / "Paper1_HW_Dataset_Argentina/data/processed/events"
FIGDIR    = ROOT / "Paper1_HW_Dataset_Argentina/figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
RAW_CSV   = EVTDIR / "heatwave_catalog_raw.csv"
CLASS_CSV = EVTDIR / "heatwave_classified.csv"

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s", stream=sys.stdout)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Style constants (Energy and Buildings compatible)
# ---------------------------------------------------------------------------
WONG = {
    "black":   "#000000",
    "orange":  "#E69F00",
    "sky":     "#56B4E9",
    "green":   "#009E73",
    "yellow":  "#F0E442",
    "blue":    "#0072B2",
    "red":     "#D55E00",
    "purple":  "#CC79A7",
}
ZONE_ORDER  = ["I","II","IIIa","IIIb","IV","V","VI"]
CAT_LABELS  = {1:"Moderate", 2:"Severe", 3:"Extreme", 4:"Catastrophic"}
CAT_COLORS  = {1:WONG["sky"], 2:WONG["green"], 3:WONG["orange"], 4:WONG["red"]}
ZONE_COLORS = [WONG["red"], WONG["orange"], WONG["yellow"],
               WONG["green"], WONG["sky"], WONG["blue"], WONG["purple"]]

RC = {
    "figure.dpi":          300,
    "savefig.dpi":         300,
    "font.family":         "sans-serif",
    "font.size":           14,
    "axes.titlesize":      16,
    "axes.labelsize":      15,
    "xtick.labelsize":     13,
    "ytick.labelsize":     13,
    "legend.fontsize":     13,
    "figure.constrained_layout.use": True,
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "lines.linewidth":     1.6,
    "axes.linewidth":      0.8,
    "xtick.major.width":   0.8,
    "ytick.major.width":   0.8,
}
plt.rcParams.update(RC)


def save_fig(fig, name):
    out = FIGDIR / name
    fig.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved: %s", out.name)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load_data():
    if not CLASS_CSV.exists():
        log.error("Missing: %s  Run 05_classify_events.py first.", CLASS_CSV)
        sys.exit(1)
    classified = pd.read_csv(CLASS_CSV, parse_dates=["start_date","end_date"])
    classified["iram_zone"] = pd.Categorical(classified["iram_zone"],
                                              categories=ZONE_ORDER, ordered=True)
    # Ensure category column is int
    classified["category"] = classified["category"].astype(int)

    raw = None
    if RAW_CSV.exists():
        raw = pd.read_csv(RAW_CSV, parse_dates=["start_date","end_date"])

    return classified, raw


# ---------------------------------------------------------------------------
# Fig 02: Events per decade × zone (stacked bar)
# ---------------------------------------------------------------------------

def fig_events_per_decade_zone(df):
    df = df.copy()
    df["decade"] = (df["start_date"].dt.year // 10) * 10
    decades = sorted(df["decade"].unique())

    pivot = (df.groupby(["decade","iram_zone"])
               .size()
               .unstack(fill_value=0)
               .reindex(columns=ZONE_ORDER, fill_value=0))

    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = np.zeros(len(decades))
    x = np.arange(len(decades))
    for i, zone in enumerate(ZONE_ORDER):
        vals = pivot[zone].reindex(decades, fill_value=0).values
        ax.bar(x, vals, bottom=bottom, color=ZONE_COLORS[i],
               label=f"Zone {zone}", edgecolor="white", linewidth=0.3, width=0.7)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}s" for d in decades])
    ax.set_xlabel("Decade")
    ax.set_ylabel("Number of heatwave events", fontsize=13)
    ax.legend(loc="upper left", ncol=4, frameon=False)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    save_fig(fig, "fig02_events_per_decade_zone.png")


# ---------------------------------------------------------------------------
# Fig 03: Duration boxplot by zone × category
# ---------------------------------------------------------------------------

def fig_duration_boxplot(df):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10), sharey=True)
    axes = axes.ravel()
    for idx, (ax, (cat, label)) in enumerate(zip(axes, CAT_LABELS.items())):
        sub = df[df["category"] == cat]
        data_by_zone = [sub[sub["iram_zone"] == z]["duration_days"].values
                        for z in ZONE_ORDER]
        # Drop empty zones
        labels_used = [z for z, d in zip(ZONE_ORDER, data_by_zone) if len(d) > 0]
        data_used   = [d for d in data_by_zone if len(d) > 0]
        if not data_used:
            ax.text(0.5, 0.5, "No events", ha="center", va="center",
                    transform=ax.transAxes, fontsize=12, color="grey")
            ax.set_title(f"({['a','b','c','d'][cat-1]}) Cat {cat}: {label}")
            continue
        bp = ax.boxplot(data_used, tick_labels=labels_used, patch_artist=True,
                        medianprops=dict(color="black", linewidth=1.5),
                        whiskerprops=dict(linewidth=0.8),
                        capprops=dict(linewidth=0.8),
                        flierprops=dict(marker="o", markersize=3,
                                        markerfacecolor=CAT_COLORS[cat],
                                        linestyle="none", alpha=0.5))
        for patch in bp["boxes"]:
            patch.set_facecolor(CAT_COLORS[cat])
            patch.set_alpha(0.7)
        ax.tick_params(labelsize=15)
        if idx in (2, 3):
            ax.set_xlabel("IRAM zone", fontsize=17)
        ax.set_title(f"({['a','b','c','d'][cat-1]}) Cat {cat}: {label}",
                     color=CAT_COLORS[cat], fontweight="bold", fontsize=18)
        if idx in (0, 2):
            ax.set_ylabel("Duration (days)", fontsize=17)
    fig.suptitle("Duration distribution by intensity category and climate zone",
                 fontsize=19, fontweight="bold", y=1.06)
    save_fig(fig, "fig03_duration_boxplot.png")


# ---------------------------------------------------------------------------
# Fig 04: Tmax violin plot by zone (all categories combined)
# ---------------------------------------------------------------------------

def fig_tmax_distribution(df):
    fig, ax = plt.subplots(figsize=(9, 4))
    parts = ax.violinplot(
        [df[df["iram_zone"] == z]["tmax_peak_C"].dropna().values for z in ZONE_ORDER],
        positions=range(len(ZONE_ORDER)),
        showmedians=True, showextrema=True,
    )
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(ZONE_COLORS[i])
        pc.set_alpha(0.7)
        pc.set_edgecolor("black")
        pc.set_linewidth(0.5)
    parts["cmedians"].set_color("black")
    parts["cmedians"].set_linewidth(1.5)
    parts["cbars"].set_linewidth(0.5)
    parts["cmins"].set_linewidth(0.5)
    parts["cmaxes"].set_linewidth(0.5)

    # Overlay individual points (strip)
    for i, zone in enumerate(ZONE_ORDER):
        vals = df[df["iram_zone"] == zone]["tmax_peak_C"].dropna().values
        jitter = np.random.default_rng(i).uniform(-0.15, 0.15, len(vals))
        ax.scatter(i + jitter, vals, s=8, alpha=0.4,
                   color=ZONE_COLORS[i], edgecolors="none", zorder=3)

    ax.set_xticks(range(len(ZONE_ORDER)))
    ax.set_xticklabels([f"Zone {z}" for z in ZONE_ORDER])
    ax.set_xlabel("IRAM 11603 climate zone")
    ax.set_ylabel("Peak Tmax during event (°C)", fontsize=13)
    save_fig(fig, "fig04_tmax_distribution.png")


# ---------------------------------------------------------------------------
# Fig 05: Method comparison (events per zone)
# ---------------------------------------------------------------------------

def fig_method_comparison(raw):
    if raw is None:
        log.warning("Raw catalog not available — skipping Fig 05")
        return

    classified_zone = pd.read_csv(CLASS_CSV)[["city_id","iram_zone"]].drop_duplicates()
    if "iram_zone" not in raw.columns:
        raw = raw.merge(classified_zone, on="city_id", how="left")
    raw = raw[raw["city_id"].isin(classified_zone["city_id"])]
    raw["iram_zone"] = pd.Categorical(raw["iram_zone"], categories=ZONE_ORDER, ordered=True)
    raw = raw.dropna(subset=["iram_zone"])

    pivot = (raw.groupby(["method","iram_zone"], observed=False)
               .size()
               .unstack(fill_value=0)
               .reindex(columns=ZONE_ORDER, fill_value=0))

    methods   = ["ouzeau", "ehf", "fixed_thr"]
    m_labels  = {"ouzeau":"Ouzeau (primary)", "ehf":"EHF/BOM", "fixed_thr":"Fixed-threshold (SMN-like)"}
    m_colors  = {"ouzeau":WONG["blue"], "ehf":WONG["orange"], "fixed_thr":WONG["green"]}
    n_methods = len(methods)
    n_zones   = len(ZONE_ORDER)
    x         = np.arange(n_zones)
    width     = 0.25

    fig, ax = plt.subplots(figsize=(9, 4))
    for i, m in enumerate(methods):
        if m in pivot.index:
            vals = pivot.loc[m].reindex(ZONE_ORDER, fill_value=0).values
        else:
            vals = np.zeros(n_zones)
        offset = (i - 1) * width
        ax.bar(x + offset, vals, width=width, label=m_labels[m],
               color=m_colors[m], edgecolor="white", linewidth=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Zone {z}" for z in ZONE_ORDER])
    ax.set_xlabel("IRAM 11603 climate zone")
    ax.set_ylabel("Number of detected events", fontsize=13)
    ax.legend(frameon=False)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    save_fig(fig, "fig05_method_comparison.png")


# ---------------------------------------------------------------------------
# Fig 06: Category heatmap (zone × category)
# ---------------------------------------------------------------------------

def fig_category_heatmap(df):
    pivot = (df.groupby(["iram_zone","category"], observed=False)
               .size()
               .unstack(fill_value=0)
               .reindex(index=ZONE_ORDER)
               .reindex(columns=[1,2,3,4], fill_value=0))

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd", vmin=0)
    plt.colorbar(im, ax=ax, label="Number of events", shrink=0.8)

    ax.set_xticks(range(4))
    ax.set_xticklabels([f"Cat {c}\n{CAT_LABELS[c]}" for c in [1,2,3,4]], fontsize=8)
    ax.set_yticks(range(len(ZONE_ORDER)))
    ax.set_yticklabels([f"Zone {z}" for z in ZONE_ORDER])
    ax.set_xlabel("Intensity category")
    ax.set_ylabel("IRAM 11603 climate zone", fontsize=13)

    for i in range(len(ZONE_ORDER)):
        for j in range(4):
            val = pivot.values[i, j]
            ax.text(j, i, str(val), ha="center", va="center",
                    fontsize=8, color="black" if val < pivot.values.max()*0.6 else "white")
    save_fig(fig, "fig06_category_heatmap.png")


# ---------------------------------------------------------------------------
# Fig 07: Seasonal distribution (month of start date)
# ---------------------------------------------------------------------------

def fig_seasonal_distribution(df):
    months = range(1, 13)
    month_labels = ["J","F","M","A","M","J","J","A","S","O","N","D"]
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = np.zeros(12)
    for cat, label in CAT_LABELS.items():
        sub = df[df["category"] == cat]
        counts = sub["start_date"].dt.month.value_counts().reindex(months, fill_value=0).values
        ax.bar(months, counts, bottom=bottom, color=CAT_COLORS[cat],
               label=f"Cat {cat}: {label}", edgecolor="white", linewidth=0.3)
        bottom += counts

    ax.set_xticks(list(months))
    ax.set_xticklabels(month_labels)
    ax.set_xlabel("Month of heatwave start")
    ax.set_ylabel("Number of events")
    ax.set_title("(a) Seasonal distribution of heatwave events (Ouzeau method, all zones)")
    ax.legend(frameon=False, ncol=2)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    save_fig(fig, "fig07_seasonal_distribution.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    classified, raw = load_data()
    log.info("Loaded %d classified Ouzeau events from %d zones",
             len(classified), classified["iram_zone"].nunique())

    fig_events_per_decade_zone(classified)
    fig_duration_boxplot(classified)
    fig_tmax_distribution(classified)
    fig_method_comparison(raw)
    fig_category_heatmap(classified)
    fig_seasonal_distribution(classified)

    figs = sorted(FIGDIR.glob("fig0[2-7]*.png"))
    log.info("Figures generated: %d", len(figs))
    for f in figs:
        log.info("  %s  (%.0f KB)", f.name, f.stat().st_size/1024)


if __name__ == "__main__":
    main()
