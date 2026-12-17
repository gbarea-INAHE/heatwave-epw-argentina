"""
17_advanced_stats.py
====================
Advanced statistical analyses for the Energy and Buildings manuscript.

Outputs (all saved to manuscript/):
  stats_decadal_shift.csv    — Mann-Whitney U: 1981-2000 vs 2001-2024
  stats_lifetime_risk.csv    — GEV-based P(Cat4 in 50yr lifetime) by zone
  stats_compound_events.csv  — Days with >=2 simultaneous Cat3/4 cities per zone
  fig20_decadal_shift.png    — Box plots of event Tmax peak by decade and zone
  fig21_lifetime_risk.png    — Heatmap of P(Cat4) by zone × building lifetime
  fig22_compound_heatmap.png — Annual compound event day count over time
"""
from __future__ import annotations

import logging, sys, warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s", stream=sys.stdout)
log = logging.getLogger(__name__)

ROOT   = Path(__file__).resolve().parents[2]
PAPER  = ROOT / "Paper1_HW_Dataset_Argentina"
EVTDIR = PAPER / "data" / "processed" / "events"
MSDIR  = PAPER / "manuscript"
FIGDIR = PAPER / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

WONG = {
    "sky": "#56B4E9", "green": "#009E73", "orange": "#E69F00",
    "red": "#D55E00", "blue": "#0072B2", "purple": "#CC79A7",
}
CAT_COLORS = {1: WONG["sky"], 2: WONG["green"], 3: WONG["orange"], 4: WONG["red"]}
ZONE_ORDER = ["I", "II", "IIIa", "IIIb", "IV", "V", "VI"]
DECADES = [(1981, 1990), (1991, 2000), (2001, 2010), (2011, 2024)]
DECADE_LABELS = ["1981–90", "1991–00", "2001–10", "2011–24"]

plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.family": "sans-serif", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    class_csv = EVTDIR / "heatwave_classified.csv"
    cat = pd.read_csv(class_csv, parse_dates=["start_date", "end_date"])
    cat["year"]    = cat["start_date"].dt.year
    cat["month"]   = cat["start_date"].dt.month
    cat["decade"]  = (cat["year"] // 10 * 10).astype(str) + "s"
    cat["iram_zone"] = pd.Categorical(
        cat["iram_zone"], categories=ZONE_ORDER, ordered=True)
    cat["category"] = cat["category"].astype(int)

    raw_csv = EVTDIR / "heatwave_catalog_raw.csv"
    raw = None
    if raw_csv.exists():
        raw = pd.read_csv(raw_csv, parse_dates=["start_date", "end_date"])
    return cat, raw


# ── Analysis 1: Decadal shift (Mann-Whitney U) ────────────────────────────

def analysis_decadal_shift(cat: pd.DataFrame) -> pd.DataFrame:
    """
    Per zone: Mann-Whitney U test comparing Tmax peak in 1981-2000 vs 2001-2024.
    Also computes median shift and rank-biserial correlation (effect size).
    """
    rows = []
    for zone in ZONE_ORDER:
        df_z = cat[cat["iram_zone"] == zone]
        early = df_z[df_z["year"] <= 2000]["tmax_peak_C"].dropna().values
        late  = df_z[df_z["year"] >= 2001]["tmax_peak_C"].dropna().values
        if len(early) < 5 or len(late) < 5:
            rows.append({"zone": zone, "n_early": len(early), "n_late": len(late),
                         "median_early": np.nan, "median_late": np.nan,
                         "delta_median": np.nan, "U": np.nan, "p_mw": np.nan,
                         "r_rb": np.nan, "significant": False})
            continue
        U, p = mannwhitneyu(late, early, alternative="greater")
        r_rb = 1 - 2 * U / (len(late) * len(early))  # rank-biserial
        rows.append({
            "zone": zone,
            "n_early": len(early), "n_late": len(late),
            "median_early": float(np.median(early)),
            "median_late":  float(np.median(late)),
            "delta_median": float(np.median(late) - np.median(early)),
            "U": float(U), "p_mw": float(p),
            "r_rb": float(r_rb),
            "significant": p < 0.05,
        })
    df = pd.DataFrame(rows)
    df.to_csv(MSDIR / "stats_decadal_shift.csv", index=False, float_format="%.4f")
    log.info("Decadal shift:\n%s", df[["zone","median_early","median_late",
                                       "delta_median","p_mw","significant"]].to_string())
    return df


def fig20_decadal_shift(cat: pd.DataFrame, decadal_stats: pd.DataFrame) -> None:
    """Box plots of Tmax peak by decade, faceted by IRAM zone."""
    n_zones = len(ZONE_ORDER)
    fig, axes = plt.subplots(4, 2, figsize=(13, 17), sharey=False)
    axes_flat = axes.flatten()

    decade_colors = [WONG["sky"], WONG["green"], WONG["orange"], WONG["red"]]

    for i, zone in enumerate(ZONE_ORDER):
        ax = axes_flat[i]
        df_z = cat[cat["iram_zone"] == zone]

        data_by_decade = []
        labels = []
        for (y0, y1), lbl in zip(DECADES, DECADE_LABELS):
            sub = df_z[(df_z["year"] >= y0) & (df_z["year"] <= y1)]["tmax_peak_C"].dropna()
            data_by_decade.append(sub.values)
            labels.append(lbl)

        bp = ax.boxplot(data_by_decade, patch_artist=True, notch=False,
                        widths=0.55, showfliers=True,
                        flierprops=dict(marker=".", markersize=3, alpha=0.5))
        for patch, col in zip(bp["boxes"], decade_colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.8)
        for med in bp["medians"]:
            med.set(color="black", linewidth=1.5)

        ax.set_xticklabels(labels, fontsize=15, rotation=30, ha="right")
        ax.set_title(f"Zone {zone}", fontsize=19, fontweight="bold")
        ax.set_ylabel("Peak Tmax (°C)" if i % 2 == 0 else "", fontsize=17)
        ax.tick_params(labelsize=15)
        ax.set_ylim(0, 45)  # shared scale across zones for comparison

        # Add MW significance annotation
        row = decadal_stats[decadal_stats["zone"] == zone]
        if not row.empty and row.iloc[0]["significant"]:
            dm = row.iloc[0]["delta_median"]
            p  = row.iloc[0]["p_mw"]
            p_str = "p<0.001" if p < 0.001 else f"p={p:.3f}"
            ax.text(0.97, 0.97, f"+{dm:.1f}°C\n{p_str}",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=16, color="darkred",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="darkred",
                              alpha=0.8, linewidth=0.7))

    # Hide the 8th panel (only 7 zones)
    axes_flat[7].set_visible(False)

    fig.suptitle(
        "Figure 10 — Decadal shift in heatwave peak temperatures by IRAM bioclimatic zone\n"
        "Mann–Whitney U test (late 2001–2024 vs early 1981–2000) reported where p < 0.05",
        fontsize=20, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIGDIR / "fig20_decadal_shift.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved %s (%.0f KB)", out.name, out.stat().st_size / 1024)
    plt.close(fig)


# ── Analysis 2: Lifetime exceedance probability ───────────────────────────

def gev_fit_zone(cat: pd.DataFrame, zone: str, cat_thresh: int = 4) -> dict:
    """
    Annual maximum Tmax peak per zone. Fit GEV. Return P(exceedance in T years).
    """
    df_z = cat[(cat["iram_zone"] == zone) & (cat["category"] >= cat_thresh)]
    if df_z.empty:
        return {}

    # Annual maximum Tmax (only years with at least one event of this cat)
    ann_max = df_z.groupby("year")["tmax_peak_C"].max().dropna()
    if len(ann_max) < 10:
        return {}

    try:
        c, loc, scale = sp_stats.genextreme.fit(ann_max.values, method="MLE")
    except Exception:
        return {}

    # Annual exceedance probability = fraction of years with cat4 event
    n_years = 2024 - 1981 + 1
    n_with_event = len(ann_max)
    p_annual = n_with_event / n_years

    # P(at least one event in T years) = 1 - (1 - p_annual)^T
    lifetimes = [10, 25, 50, 75, 100]
    exceedance = {T: 1 - (1 - p_annual) ** T for T in lifetimes}
    return {"zone": zone, "p_annual": p_annual,
            "n_years_with_event": n_with_event, "n_years_total": n_years,
            "gev_shape": c, "gev_loc": loc, "gev_scale": scale,
            **{f"P_exceed_{T}yr": exceedance[T] for T in lifetimes}}


def analysis_lifetime_risk(cat: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for zone in ZONE_ORDER:
        r = gev_fit_zone(cat, zone, cat_thresh=3)  # Cat3+ events
        if r:
            rows.append(r)
    if not rows:
        log.warning("No GEV fits computed")
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df.to_csv(MSDIR / "stats_lifetime_risk.csv", index=False, float_format="%.4f")
    log.info("Lifetime risk:\n%s",
             df[["zone","p_annual","P_exceed_25yr","P_exceed_50yr","P_exceed_100yr"]].to_string())
    return df


def fig21_lifetime_risk(lifetime_df: pd.DataFrame) -> None:
    """Heatmap: P(Cat3+ event in building lifetime) by zone × lifetime."""
    if lifetime_df.empty:
        log.warning("No lifetime risk data — skipping fig21")
        return

    lifetimes = [10, 25, 50, 75, 100]
    col_names = [f"P_exceed_{T}yr" for T in lifetimes]

    zones_present = [z for z in ZONE_ORDER if z in lifetime_df["zone"].values]
    matrix = lifetime_df.set_index("zone").reindex(zones_present)[col_names].values

    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(lifetimes)))
    ax.set_xticklabels([f"{T} yr" for T in lifetimes], fontsize=9)
    ax.set_yticks(range(len(zones_present)))
    ax.set_yticklabels([f"Zone {z}" for z in zones_present], fontsize=9)
    ax.set_xlabel("Building design lifetime", fontsize=10)
    ax.set_title(
        "Fig 21 — Probability of experiencing ≥1 Cat 3–4 heatwave\n"
        "during building design lifetime (GEV-based, 1981–2024 baseline)",
        fontsize=10, fontweight="bold"
    )

    for i in range(len(zones_present)):
        for j in range(len(lifetimes)):
            v = matrix[i, j]
            if not np.isnan(v):
                text_col = "white" if v > 0.6 else "black"
                ax.text(j, i, f"{v:.0%}", ha="center", va="center",
                        fontsize=8, color=text_col, fontweight="bold")

    plt.colorbar(im, ax=ax, shrink=0.8, label="Exceedance probability")
    plt.tight_layout()
    out = FIGDIR / "fig21_lifetime_risk.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved %s (%.0f KB)", out.name, out.stat().st_size / 1024)
    plt.close(fig)


# ── Analysis 3: Compound events ───────────────────────────────────────────

def expand_to_days(df: pd.DataFrame) -> pd.DataFrame:
    """Expand event records to individual days."""
    rows = []
    for _, r in df.iterrows():
        d = r["start_date"]
        while d <= r["end_date"]:
            rows.append({"date": d, "city_id": r["city_id"],
                          "category": r["category"],
                          "iram_zone": r["iram_zone"],
                          "year": d.year, "month": d.month})
            d += pd.Timedelta(days=1)
    return pd.DataFrame(rows)


def analysis_compound_events(cat: pd.DataFrame) -> pd.DataFrame:
    """
    Compound events: days with >=2 cities simultaneously in Cat 3 or 4 heatwave.
    Returns annual count of such days per IRAM zone pair.
    """
    log.info("Expanding events to daily records…")
    cat34 = cat[cat["category"] >= 3].copy()
    if cat34.empty:
        log.warning("No Cat3/4 events found"); return pd.DataFrame()

    daily = expand_to_days(cat34)
    # Count simultaneous cities per day
    day_counts = (daily.groupby(["date", "iram_zone"])["city_id"]
                       .nunique().rename("n_cities").reset_index())
    compound = day_counts[day_counts["n_cities"] >= 2].copy()
    compound["year"] = pd.to_datetime(compound["date"]).dt.year

    annual = (compound.groupby(["year", "iram_zone"])["date"]
                       .count().rename("compound_days").reset_index())
    annual.to_csv(MSDIR / "stats_compound_events.csv", index=False)

    total_by_zone = (annual.groupby("iram_zone")["compound_days"]
                           .agg(["sum", "mean", "max"]).reset_index())
    log.info("Compound event days by zone:\n%s", total_by_zone.to_string())
    return annual


def fig22_compound_heatmap(compound: pd.DataFrame) -> None:
    """Heatmap: compound event days per year × zone."""
    if compound.empty:
        log.warning("No compound data — skipping fig22"); return

    pivot = (compound.pivot_table(index="iram_zone", columns="year",
                                   values="compound_days", fill_value=0)
                     .reindex(ZONE_ORDER))
    pivot = pivot.dropna(how="all")
    if pivot.empty:
        log.warning("Empty compound pivot"); return

    years = pivot.columns.tolist()
    zones = pivot.index.tolist()
    mat = pivot.values.astype(float)

    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto",
                   vmin=0, vmax=max(mat.max(), 5))

    ax.set_yticks(range(len(zones)))
    ax.set_yticklabels([f"Zone {z}" for z in zones], fontsize=9)
    step = max(1, len(years) // 20)
    ax.set_xticks(range(0, len(years), step))
    ax.set_xticklabels([str(years[i]) for i in range(0, len(years), step)],
                        fontsize=8, rotation=45, ha="right")
    ax.set_xlabel("Year", fontsize=10)
    ax.set_title(
        "Fig 22 — Annual count of compound heatwave days\n"
        "(≥2 cities simultaneously in Cat 3–4 per IRAM zone, 1981–2024)",
        fontsize=10, fontweight="bold"
    )
    plt.colorbar(im, ax=ax, shrink=0.7, pad=0.02,
                 label="Days with ≥2 simultaneous Cat 3–4 cities")
    plt.tight_layout()
    out = FIGDIR / "fig22_compound_heatmap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved %s (%.0f KB)", out.name, out.stat().st_size / 1024)
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────

def main() -> None:
    cat, raw = load_data()
    log.info("Loaded %d classified events, %d cities",
             len(cat), cat["city_id"].nunique())

    log.info("=== Analysis 1: Decadal shift ===")
    decadal_stats = analysis_decadal_shift(cat)
    fig20_decadal_shift(cat, decadal_stats)

    log.info("=== Analysis 2: Lifetime exceedance risk ===")
    lifetime_df = analysis_lifetime_risk(cat)
    fig21_lifetime_risk(lifetime_df)

    log.info("=== Analysis 3: Compound events ===")
    compound = analysis_compound_events(cat)
    fig22_compound_heatmap(compound)

    log.info("=== Done. Generated figures: fig20, fig21, fig22 ===")


if __name__ == "__main__":
    main()
