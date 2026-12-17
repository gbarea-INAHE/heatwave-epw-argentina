"""
19_fig19_enhanced_tmy_comparison.py
=====================================
Enhanced Fig 19: TMYx (external) vs ERA5 baseline vs Cat4 heatwave EPW.

For 5 cities (one per IRAM zone I, II, IIIa, IIIb, IV, V):
  Panel: mean hourly diurnal profile for the heatwave month(s)
    - Blue:   TMYx 2009-2023 (what designers currently use)
    - Grey dashed: ERA5 baseline from our EPW (2001-year rows)
    - Red:    Cat4 heatwave event period (actual event)
  Bottom bar: Cooling Degree-Hours above 25°C for each source

Shows clearly how much existing TMY files underestimate peak heat stress.
"""
from __future__ import annotations
import logging, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s", stream=sys.stdout)
log = logging.getLogger(__name__)

ROOT     = Path(__file__).resolve().parents[2]
PAPER    = ROOT / "Paper1_HW_Dataset_Argentina"
EPWDIR   = PAPER / "data" / "epw"
TMYDIR   = PAPER / "data" / "tmy_external"
FIGDIR   = PAPER / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

# Cities: (our_city_id, zone_label, tmydir_key, display_label)
CITY_MAP = [
    ("AR001", "Zone I\n(tropical)",    "Formosa_ZoneI",        "Formosa"),
    ("AR026", "Zone IIIa\n(humid)",    "BuenosAires_ZoneIIIa", "Buenos Aires"),
    ("AR052", "Zone IIIb\n(s.pampa)", "BahiaBlanca_ZoneIIIb", "Bahía Blanca"),
    ("AR024", "Zone IV\n(arid)",       "Mendoza_ZoneIV",       "Mendoza"),
    ("AR001", "Zone V\n(neuquén)",     "Neuquen_ZoneV",        None),  # placeholder
]

# Override: use Neuquén city_id from catalog
NEUQUEN_PLACEHOLDER = True  # will find the actual city_id below

# Style
C_TMY      = "#0072B2"   # blue
C_ERA5     = "#555555"   # dark grey
C_CAT4     = "#D55E00"   # red
C_CAT1     = "#56B4E9"   # sky (optional lighter event)

plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.family": "sans-serif", "font.size": 12,
    "axes.spines.top": False, "axes.spines.right": False,
})


def find_epw(glob_pattern: str) -> Path | None:
    matches = list(EPWDIR.glob(glob_pattern))
    return matches[0] if matches else None


def read_epw_hourly(path: Path) -> pd.DataFrame:
    """Read EPW data rows → DataFrame(year,month,day,hour,drybulb)."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i < 8:
                continue
            p = line.strip().split(",")
            if len(p) < 7:
                continue
            try:
                rows.append((int(p[0]), int(p[1]), int(p[2]),
                              int(p[3]), float(p[6])))
            except ValueError:
                continue
    return pd.DataFrame(rows, columns=["year", "month", "day", "hour", "drybulb"])


def diurnal_mean(df: pd.DataFrame, years=None, months=None) -> np.ndarray:
    mask = pd.Series(True, index=df.index)
    if years:
        mask &= df["year"].isin(years)
    if months:
        mask &= df["month"].isin(months)
    sub = df[mask]
    if sub.empty:
        return np.full(24, np.nan)
    return sub.groupby("hour")["drybulb"].mean().reindex(range(1, 25)).values


def event_info(df: pd.DataFrame) -> dict | None:
    """Find event year and months from non-2001 rows."""
    ev_years = [y for y in df["year"].unique() if y != 2001]
    if not ev_years:
        return None
    y = ev_years[0]
    months = sorted(df[df["year"] == y]["month"].unique())
    return {"year": y, "months": months}


def cdh25_raw(df: pd.DataFrame, years=None, months=None,
              base: float = 25.0) -> tuple[float, int]:
    """CDH computed on raw hourly data (not averaged profile).
    Returns (total_cdh, n_days) so callers can normalise per-day."""
    mask = pd.Series(True, index=df.index)
    if years:
        mask &= df["year"].isin(years)
    if months:
        mask &= df["month"].isin(months)
    sub = df[mask]
    if sub.empty:
        return 0.0, 0
    cdh   = float((sub["drybulb"] - base).clip(lower=0).sum())
    n_days = sub[["month","day"]].drop_duplicates().shape[0]
    return cdh, n_days


def find_neuquen_id() -> str | None:
    """Find city_id for Neuquén in the catalog."""
    import pandas as pd
    cities = pd.read_csv(ROOT / "shared" / "cities" / "argentina_cities.csv",
                          comment="#")
    row = cities[cities["city_name"].str.contains("Neuqu", case=False, na=False)]
    if not row.empty:
        return row.iloc[0]["city_id"]
    # Try Zone V cities
    row = cities[cities["iram_zone"] == "V"]
    if not row.empty:
        log.info("Zone V cities: %s", row[["city_id","city_name"]].to_string())
        return row.iloc[0]["city_id"]
    return None


def main() -> None:
    # Resolve Neuquén city_id
    neuquen_id = find_neuquen_id()
    log.info("Neuquén city_id: %s", neuquen_id)

    # Build final city list
    city_list = [
        ("AR001", "Zone I\n(tropical)",    "Formosa_ZoneI",        "Formosa"),
        ("AR026", "Zone IIIa\n(humid)",    "BuenosAires_ZoneIIIa", "Buenos Aires"),
        ("AR052", "Zone IIIb\n(s.pampa)", "BahiaBlanca_ZoneIIIb", "Bahía Blanca"),
        ("AR024", "Zone IV\n(arid)",       "Mendoza_ZoneIV",       "Mendoza"),
    ]
    if neuquen_id:
        city_list.append(
            (neuquen_id, "Zone V\n(Patagonia)", "Neuquen_ZoneV", "Neuquén")
        )
    else:
        # Fall back to Salta (Zone II)
        city_list.append(
            ("AR026", "Zone II\n(Salta proxy)", "Salta_ZoneII", "Salta")
        )

    n_cities = len(city_list)
    fig = plt.figure(figsize=(15, 11))
    gs  = fig.add_gridspec(2, n_cities, hspace=0.45, wspace=0.32,
                            height_ratios=[3, 1])
    axes_top = [fig.add_subplot(gs[0, i]) for i in range(n_cities)]
    axes_bot = [fig.add_subplot(gs[1, i]) for i in range(n_cities)]

    hours = np.arange(1, 25)

    for i, (cid, zone_lbl, tmy_key, city_name) in enumerate(city_list):
        ax_top = axes_top[i]
        ax_bot = axes_bot[i]

        # ── Load TMYx EPW ────────────────────────────────────────────────
        tmy_folder = TMYDIR / tmy_key
        tmy_epw = list(tmy_folder.glob("*.epw"))
        if not tmy_epw:
            log.warning("No TMYx EPW found for %s", tmy_key)
            continue
        df_tmy = read_epw_hourly(tmy_epw[0])
        log.info("TMYx %s: %d rows", tmy_key, len(df_tmy))

        # ── Load Cat4 heatwave EPW ────────────────────────────────────────
        cat4_epw = find_epw(f"{cid}*cat4*.epw")
        cat4_ev = None
        if cat4_epw:
            df_cat4 = read_epw_hourly(cat4_epw)
            cat4_ev = event_info(df_cat4)
        if cat4_ev is None:
            # Fall back to cat3
            cat3_epw = find_epw(f"{cid}*cat3*.epw")
            if cat3_epw:
                df_cat4 = read_epw_hourly(cat3_epw)
                cat4_ev = event_info(df_cat4)
                log.info("%s: using cat3 as highest available", cid)

        if cat4_ev is None:
            log.warning("No event EPW for %s", cid)
            ax_top.set_title(f"{city_name}\n({zone_lbl})", fontsize=9)
            ax_top.text(0.5, 0.5, "No data", ha="center", va="center",
                       transform=ax_top.transAxes)
            continue

        ev_months = cat4_ev["months"]
        ev_year   = cat4_ev["year"]
        log.info("%s: event %d, months %s", cid, ev_year, ev_months)

        # ── Load ERA5 baseline (lowest-cat EPW, 2001-year rows) ───────────
        df_era5 = None
        for _cat in [1, 2, 3]:
            _epw = find_epw(f"{cid}*cat{_cat}*.epw")
            if _epw:
                df_era5 = read_epw_hourly(_epw)
                log.info("%s: ERA5 baseline from cat%d EPW", cid, _cat)
                break

        # ── Compute profiles ──────────────────────────────────────────────
        # TMYx: same months as the event
        tmy_profile  = diurnal_mean(df_tmy, months=ev_months)
        # ERA5 baseline: 2001 rows, same months
        era5_profile = (diurnal_mean(df_era5, years=[2001], months=ev_months)
                        if df_era5 is not None else np.full(24, np.nan))
        # Cat4 event period
        cat4_profile = diurnal_mean(df_cat4, years=[ev_year], months=ev_months)

        # ── Plot diurnal profiles ─────────────────────────────────────────
        ax_top.plot(hours, tmy_profile, color=C_TMY, linewidth=2.0,
                    linestyle="-", label="TMYx 2009–2023", zorder=3)
        ax_top.plot(hours, era5_profile, color=C_ERA5, linewidth=1.5,
                    linestyle="--", label="ERA5 baseline (this study)", zorder=4)
        ax_top.plot(hours, cat4_profile, color=C_CAT4, linewidth=2.5,
                    linestyle="-", label="Cat 4 event", zorder=5)

        # Shading between TMYx and Cat4
        ax_top.fill_between(hours,
                            np.minimum(tmy_profile, cat4_profile),
                            np.maximum(tmy_profile, cat4_profile),
                            color=C_CAT4, alpha=0.12, zorder=2)

        # 25°C comfort line
        ax_top.axhline(25, color="grey", linewidth=0.6, linestyle=":", alpha=0.6)

        ax_top.set_title(f"{city_name}\n{zone_lbl}", fontsize=14,
                         fontweight="bold", pad=3)
        ax_top.set_ylabel("Dry-bulb temp (°C)", fontsize=13)
        ax_top.set_xlabel("Hour", fontsize=13)
        ax_top.set_xlim(1, 24)
        ax_top.set_xticks([1, 6, 12, 18, 24])
        ax_top.tick_params(labelsize=12)

        # ── CDH₂₅ bar chart — computed on raw hourly data, per event day ──
        # TMYx: same months as event (all years in TMYx file → typical climatology)
        cdh_tmy_tot,  n_tmy  = cdh25_raw(df_tmy,  months=ev_months)
        cdh_era5_tot, n_era5 = cdh25_raw(df_era5, years=[2001], months=ev_months)
        cdh_cat4_tot, n_cat4 = cdh25_raw(df_cat4, years=[ev_year], months=ev_months)

        # Normalise to per-day values so all three are comparable
        cdh_tmy  = cdh_tmy_tot  / max(n_tmy,  1)
        cdh_era5 = cdh_era5_tot / max(n_era5, 1)
        cdh_cat4 = cdh_cat4_tot / max(n_cat4, 1)

        bars = ax_bot.bar(["TMYx", "ERA5\nbaseline", "Cat 4"],
                          [cdh_tmy, cdh_era5, cdh_cat4],
                          color=[C_TMY, C_ERA5, C_CAT4],
                          width=0.6, alpha=0.85)
        for bar, val in zip(bars, [cdh_tmy, cdh_era5, cdh_cat4]):
            ax_bot.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.5,
                        f"{val:.0f}", ha="center", va="bottom", fontsize=10)

        # Ratio annotation
        if cdh_tmy > 0 and cdh_cat4 > 0:
            ratio = cdh_cat4 / cdh_tmy
            ax_bot.text(0.97, 0.97, f"×{ratio:.1f}\nvs TMYx",
                        transform=ax_bot.transAxes,
                        ha="right", va="top", fontsize=11,
                        color=C_CAT4, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                  ec=C_CAT4, alpha=0.8, lw=0.7))

        ax_bot.set_ylabel("CDH₂₅ (°C·h / day)" if i == 0 else "", fontsize=13)
        ax_bot.tick_params(labelsize=12)
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)

    # Shared Y-scale across the bottom (CDH) row so bars are comparable and in view
    bot_ymax = max((a.get_ylim()[1] for a in axes_bot), default=1.0)
    for j, a in enumerate(axes_bot):
        a.set_ylim(0, bot_ymax * 1.12)
        if j > 0:
            a.set_yticklabels([])
    fig.text(0.5, 0.30, "Cooling degree-hours > 25 °C (per event day)",
             ha="center", va="bottom", fontsize=12, fontweight="bold", color="#333333")

    # Unified legend on first panel only
    legend_handles = [
        mpatches.Patch(color=C_TMY,  label="TMYx 2009–2023 (climate.onebuilding.org)"),
        mpatches.Patch(color=C_ERA5, label="ERA5 baseline – this study (2001 proxy year)"),
        mpatches.Patch(color=C_CAT4, label="Cat 4 heatwave event – this study"),
    ]
    fig.legend(handles=legend_handles, frameon=False, fontsize=12,
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))

    fig.suptitle(
        "Figure 9 — TMYx vs ERA5 baseline vs Cat 4 heatwave EPW: diurnal temperature and cooling demand\n"
        "Hourly mean dry-bulb temperature during the event month(s) and cooling degree-hours above 25°C",
        fontsize=15, fontweight="bold", y=1.01,
    )

    out = FIGDIR / "fig19_enhanced_tmy_vs_epw.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved %s (%.0f KB)", out.name, out.stat().st_size / 1024)
    plt.close(fig)
    log.info("Done.")


if __name__ == "__main__":
    main()
