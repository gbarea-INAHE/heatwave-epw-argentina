"""
44_analyze_IPV_results.py
=========================
Reads EnergyPlus ESO output from 43_run_IPV_batch.py (Casa IPV, 6 cities)
and computes thermal resilience metrics using the area-weighted average of
Dormi (25.3 m2) and Estar (21.2 m2) zones.

Metrics computed per city x EPW:
  ODH25       Overheating Degree Hours above 25 degC [degC-h]   (EN 16798-1)
  HOT32       Hours with Ti > 32 degC [h]                       (CIBSE TM59)
  Ti_peak     Maximum area-weighted indoor temperature [degC]
  NightRecov  Ti(7am) - To(7am) mean over simulated days [deltaC]
  Amplif      ODH25_indoor / CDH25_outdoor  (amplification factor, adim.)
  CoolLoad_kWh Total cooling energy Dormi+Estar (Scenario B only) [kWh]

Output:
  data/processed/simulation_IPV_metrics_scA.csv
  data/processed/simulation_IPV_metrics_scB.csv
  figures/fig25_indoor_temperature_scA.png   (replaces old reference-building fig)
  figures/fig25_indoor_temperature_scB.png
  figures/fig26_resilience_heatmap_scA.png
  figures/fig26_resilience_heatmap_scB.png

Usage:
    python code/44_analyze_IPV_results.py [--scenario A|B|both]

Prerequisites:
    python code/43_run_IPV_batch.py --scenario both
"""
from __future__ import annotations
import argparse, logging, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

PAPER   = Path(__file__).resolve().parents[1]
RUNDIR  = PAPER / "data" / "simulation" / "runs_ipv"
FIGDIR  = PAPER / "figures"
PROCDIR = PAPER / "data" / "processed"

# Zone floor areas (from OSM inspection)
DORMI_AREA = 25.3   # m2
ESTAR_AREA = 21.2   # m2
HABIT_AREA = DORMI_AREA + ESTAR_AREA   # 46.5 m2

# ── City and EPW order ────────────────────────────────────────────────────────
CITIES_ORDER = ["AR001", "AR009", "AR024", "AR025", "AR026", "AR057"]
CITY_LABELS  = {
    "AR001": "Formosa\n(Zona I)",
    "AR009": "Tucuman\n(Zona II)",
    "AR024": "Mendoza\n(Zona IIIa)",
    "AR025": "Cordoba\n(Zona IIIa)",
    "AR026": "Buenos Aires\n(Zona IIIa)",
    "AR057": "Neuquen\n(Zona IV)",
}
# Which EPW categories each city actually has (determines plot panels)
CITY_CATS = {
    "AR001": ["TMYx", "Cat1", "Cat3", "Cat4"],
    "AR009": ["TMYx", "Cat1", "Cat3", "Cat4"],
    "AR024": ["TMYx", "Cat1", "Cat3"],
    "AR025": ["Cat1", "Cat3", "Cat4"],
    "AR026": ["TMYx", "Cat1", "Cat3", "Cat4"],
    "AR057": ["TMYx", "Cat3", "Cat4"],
}
EPW_ORDER  = ["TMYx", "Cat1", "Cat3", "Cat4"]
EPW_COLORS = {
    "TMYx": "#7F8C8D",
    "Cat1": "#5DADE2",
    "Cat3": "#F39C12",
    "Cat4": "#C0392B",
}
EPW_LABELS_ES = {
    "TMYx": "TMYx (ref.)",
    "Cat1": "Cat 1 Moderada",
    "Cat3": "Cat 3 Extrema",
    "Cat4": "Cat 4 Catastrofica",
}
# English labels for the JBPS submission figures
EPW_LABELS_EN = {
    "TMYx": "TMYx (ref.)",
    "Cat1": "Cat 1 Moderate",
    "Cat3": "Cat 3 Extreme",
    "Cat4": "Cat 4 Catastrophic",
}


def city_en(cid):
    return CITY_LABELS.get(cid, cid).replace("Zona", "Zone")

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.family": "sans-serif", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
})

# ── ESO variable → column-abbreviation mapping ────────────────────────────────
# ESO dictionary line format:  id, n_vals, zone_name, VarName [units] !Freq
# Site-wide variables have zone_name = "Environment"
_ESO_VAR_MAP: dict[str, str] = {
    # E+ 25.2 reports "Zone Air Temperature" (not "Zone Mean Air Temperature")
    "Zone Air Temperature [C]":                                   "Ti_C",
    "Zone Mean Air Temperature [C]":                              "Ti_C",   # fallback
    "Zone Operative Temperature [C]":                             "Top_C",
    "Zone Mean Radiant Temperature [C]":                          "Tmrt_C",
    "Zone Ventilation Current Density Volume Flow Rate [m3/s]":   "VentFlow",
    "Site Outdoor Air Drybulb Temperature [C]":                   "To_C",
    "Site Outdoor Air Relative Humidity [%]":                     "RH",
    "Zone Ideal Loads Supply Air Total Cooling Energy [J]":       "CoolEnergy_J",
    "Zone Ideal Loads Zone Total Cooling Energy [J]":             "ZoneCoolEnergy_J",
}
_SITE_WIDE = {"To_C", "RH"}   # no zone prefix for site-wide variables


def parse_eso_multizone(eso_path: Path) -> pd.DataFrame | None:
    """
    Parse an EnergyPlus ESO file with multiple thermal zones.

    Returns a DataFrame with columns:
        month, day, hour,
        Dormi_Ti_C, Estar_Ti_C, Bano_Ti_C, Cielorraso_Ti_C,
        To_C, RH,
        Dormi_IdealLoads_CoolEnergy_J, Estar_IdealLoads_CoolEnergy_J,
        ... (whatever variables are present)
    Returns None on failure.
    """
    if not eso_path.exists():
        return None

    # ── Step 1: parse data dictionary ────────────────────────────────────────
    var_info: dict[int, str] = {}   # id -> column_name
    in_dict = True
    dict_lines: list[str] = []
    data_lines: list[str] = []

    try:
        with open(eso_path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                stripped = line.rstrip("\n\r")
                if in_dict:
                    if stripped == "End of Data Dictionary":
                        in_dict = False
                    else:
                        dict_lines.append(stripped)
                else:
                    data_lines.append(stripped)
    except OSError as exc:
        log.warning("Cannot read %s: %s", eso_path, exc)
        return None

    for line in dict_lines:
        parts = line.split(",", 3)
        if len(parts) < 4:
            continue
        id_str = parts[0].strip()
        if not id_str.isdigit():
            continue
        vid = int(id_str)
        if vid < 7:
            continue  # ids 1-6 are reserved time/env headers
        zone_raw  = parts[2].strip()          # e.g. "Dormi", "Environment", "Dormi IdealLoads"
        desc_full = parts[3].split("!")[0].strip()  # "VarName [units]"

        abbrev = _ESO_VAR_MAP.get(desc_full)
        if not abbrev:
            continue

        if abbrev in _SITE_WIDE or zone_raw.lower() == "environment":
            col_name = abbrev
        else:
            zone_safe = zone_raw.replace(" ", "_").replace("-", "_")
            col_name  = f"{zone_safe}_{abbrev}"

        # Avoid duplicate ids (keep first occurrence)
        if vid not in var_info:
            var_info[vid] = col_name

    if not var_info:
        log.warning("No recognised output variables in %s", eso_path)
        return None

    # ── Step 2: parse data rows ───────────────────────────────────────────────
    rows: list[dict] = []
    cur: dict = {}

    for line in data_lines:
        if not line:
            continue
        parts = line.split(",")
        try:
            lid = int(parts[0].strip())
        except (ValueError, IndexError):
            continue

        if lid == 1:
            cur = {}
        elif lid == 2:        # timestamp row
            if cur:
                rows.append(cur.copy())
            try:
                cur = {
                    "month": int(parts[2].strip()),
                    "day":   int(parts[3].strip()),
                    "hour":  int(parts[5].strip()),  # 1-based
                }
            except (ValueError, IndexError):
                cur = {}
        elif lid in var_info and cur:
            try:
                val = float(parts[1].strip())
                # Sum duplicate columns (e.g. when same var appears twice — shouldn't
                # happen, but guard against zone aggregation quirks)
                col = var_info[lid]
                if col in cur:
                    cur[col] = cur[col] + val
                else:
                    cur[col] = val
            except (ValueError, IndexError):
                pass

    if cur:
        rows.append(cur)

    if not rows:
        return None

    df = pd.DataFrame(rows)
    df.reset_index(drop=True, inplace=True)
    return df


# ── Area-weighted average helpers ─────────────────────────────────────────────

def _find_col(df: pd.DataFrame, zone: str, abbrev: str) -> str | None:
    """Return column name for a zone+variable pair (case-insensitive zone match).

    E+ 25.2 emits zone names in UPPERCASE in the ESO dictionary regardless of
    the IDF definition case (e.g. 'DORMI' not 'Dormi').  We normalise both the
    stored column names and the requested zone name to upper-case for matching.
    """
    zone_up = zone.upper()
    abbrev_lo = abbrev.lower()
    for col in df.columns:
        col_up = col.upper()
        # Exact match after upper-casing
        if col_up == f"{zone_up}_{abbrev_lo.upper()}":
            return col
        # Prefix+suffix match (handles 'DORMI_IDEALLOADS_COOLENERGY_J')
        if col_up.startswith(zone_up) and col.lower().endswith(abbrev_lo):
            return col
    return None


def weighted_Ti(df: pd.DataFrame) -> np.ndarray | None:
    """Area-weighted mean air temperature of Dormi + Estar [degC]."""
    c_d = _find_col(df, "Dormi", "Ti_C")
    c_e = _find_col(df, "Estar", "Ti_C")
    if c_d and c_e:
        return (df[c_d].values * DORMI_AREA + df[c_e].values * ESTAR_AREA) / HABIT_AREA
    if c_d:
        return df[c_d].values
    if c_e:
        return df[c_e].values
    return None


def total_cool_energy_J(df: pd.DataFrame) -> float:
    """Sum cooling energy across all CoolEnergy_J columns [J]."""
    cols = [c for c in df.columns if c.endswith("CoolEnergy_J")]
    if not cols:
        return np.nan
    total = df[cols].sum(axis=1).sum()
    return float(total)


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(df: pd.DataFrame, epw_label: str, city_id: str) -> dict:
    """Compute thermal resilience metrics from multi-zone ESO DataFrame."""
    Ti = weighted_Ti(df)
    if Ti is None:
        log.warning("No Ti_C columns found for %s / %s", city_id, epw_label)
        return {}

    To_col = "To_C" if "To_C" in df.columns else None
    To = df[To_col].values if To_col else np.full(len(Ti), np.nan)

    # ODH25: EN 16798-1 overheating degree-hours above 25 degC
    odh25 = float(np.nansum(np.clip(Ti - 25.0, 0, None)))

    # HOT32: CIBSE TM59 passive survivability threshold 32 degC
    hot32 = int(np.nansum(Ti > 32.0))

    # Peak Ti
    ti_peak = float(np.nanmax(Ti))

    # Night recovery: Ti(7am) - To(7am) averaged across all days
    n = len(Ti)
    night_recov_vals = []
    for d in range(n // 24):
        idx_7am = d * 24 + 6  # 0-based: hour 7 = index 6
        if idx_7am < n and not np.isnan(To[idx_7am]):
            night_recov_vals.append(Ti[idx_7am] - To[idx_7am])
    night_recov = float(np.mean(night_recov_vals)) if night_recov_vals else np.nan

    # Amplification factor: ODH25_indoor / CDH25_outdoor
    cdh25_out = float(np.nansum(np.clip(To - 25.0, 0, None)))
    amplif = round(odh25 / cdh25_out, 2) if cdh25_out > 0 else np.nan

    # Cooling load (Scenario B)
    cool_j = total_cool_energy_J(df)
    cool_kwh = round(cool_j / 3_600_000, 1) if not np.isnan(cool_j) else np.nan

    return {
        "city_id":       city_id,
        "epw_label":     epw_label,
        "ODH25":         round(odh25, 1),
        "HOT32":         hot32,
        "Ti_peak":       round(ti_peak, 1),
        "NightRecov":    round(night_recov, 2),
        "Amplif":        amplif,
        "CoolLoad_kWh":  cool_kwh,
    }


# ── Data collection ───────────────────────────────────────────────────────────

def collect_all(scenario_dir: Path) -> tuple[pd.DataFrame, dict]:
    records = []
    hourly_data: dict[tuple[str, str], pd.DataFrame] = {}

    for city_id in CITIES_ORDER:
        city_dir = scenario_dir / city_id
        if not city_dir.exists():
            log.info("City dir not found: %s — skip", city_dir.name)
            continue

        for epw_label in CITY_CATS.get(city_id, EPW_ORDER):
            run_dir = city_dir / epw_label
            if not run_dir.exists():
                continue

            df = parse_eso_multizone(run_dir / "eplusout.eso")
            if df is None:
                log.warning("No ESO data: %s / %s", city_id, epw_label)
                continue

            metrics = compute_metrics(df, epw_label, city_id)
            if not metrics:
                continue

            metrics["city_label"] = CITY_LABELS.get(city_id, city_id)
            records.append(metrics)
            hourly_data[(city_id, epw_label)] = df

            log.info(
                "%-6s %-5s | ODH25=%7.1f  HOT32=%3d  Ti_peak=%5.1f  "
                "NightRecov=%+5.2f  Amplif=%s  CoolLoad=%s kWh",
                city_id, epw_label,
                metrics["ODH25"], metrics["HOT32"], metrics["Ti_peak"],
                metrics["NightRecov"],
                f"{metrics['Amplif']:.2f}" if not np.isnan(metrics["Amplif"]) else "  n/a",
                f"{metrics['CoolLoad_kWh']:.0f}" if not np.isnan(metrics["CoolLoad_kWh"]) else "  n/a",
            )

    summary = pd.DataFrame(records) if records else pd.DataFrame()
    return summary, hourly_data


# ── Figure 25: hourly indoor T profiles ───────────────────────────────────────

def make_fig25(hourly_data: dict, scenario_label: str) -> None:
    cities_present = [c for c in CITIES_ORDER
                      if any(k[0] == c for k in hourly_data)]
    n = len(cities_present)
    if n == 0:
        log.warning("No data for Fig 25")
        return

    from matplotlib.lines import Line2D
    is_A = "A" in scenario_label
    sc_txt = "A (natural night ventilation, 5 ACH, 21:00–07:00)" if is_A \
             else "B (mechanical cooling, 26 °C, habitable zones)"

    # 3x2 grid (2 top, 2 middle, 2 bottom) for legible panels at page width
    plt.rcParams.update({"font.size": 14})
    nrows, ncols = 3, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 13.5), sharey=True)
    axes = axes.ravel()
    fig.subplots_adjust(wspace=0.11, hspace=0.33, left=0.09, right=0.985,
                        top=0.90, bottom=0.10)

    for ax, city_id in zip(axes, cities_present):
        avail_cats = CITY_CATS.get(city_id, EPW_ORDER)
        has_outdoor = False
        for epw_label in EPW_ORDER:
            if epw_label not in avail_cats:
                continue
            df = hourly_data.get((city_id, epw_label))
            if df is None:
                continue
            Ti = weighted_Ti(df)
            if Ti is None:
                continue
            n_plot = min(30 * 24, len(Ti))
            x = np.arange(n_plot) / 24  # days
            ax.plot(x, Ti[:n_plot], color=EPW_COLORS[epw_label], lw=1.8,
                    label=EPW_LABELS_EN[epw_label], alpha=0.9, zorder=3)
            if not has_outdoor and "To_C" in df.columns:
                ax.plot(x, df["To_C"].values[:n_plot], color="#444444", lw=1.0,
                        ls="--", alpha=0.5, label="Outdoor T", zorder=2)
                has_outdoor = True
        ax.axhline(25.0, color="#C0392B", lw=1.2, ls=":", alpha=0.7, zorder=1)
        ax.axhline(32.0, color="#7B241C", lw=1.2, ls="--", alpha=0.7, zorder=1)
        ax.text(0.4, 25.3, "25 °C (ODH25)", fontsize=10.5, color="#C0392B",
                va="bottom", ha="left", zorder=5,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
        ax.text(0.4, 32.3, "32 °C (HOT32)", fontsize=10.5, color="#7B241C",
                va="bottom", ha="left", zorder=5,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
        for d in range(30):
            ax.axvspan(d + 21/24, d + 31/24, color="#D6EAF8", alpha=0.18, lw=0)
        ax.set_title(city_en(city_id), fontsize=16, fontweight="bold")
        ax.tick_params(labelsize=13.5)
        ax.set_xlim(0, 30)

    for i in range(len(cities_present), len(axes)):
        axes[i].set_visible(False)
    for r in range(nrows):
        axes[r * ncols].set_ylabel("Area-weighted indoor T [°C]", fontsize=15)
    for c in range(ncols):
        axes[(nrows - 1) * ncols + c].set_xlabel("Days from simulation start", fontsize=15)

    handles, labels = [], []
    for epw_label in EPW_ORDER:
        if any(epw_label in CITY_CATS.get(c, []) for c in cities_present):
            handles.append(Line2D([0], [0], color=EPW_COLORS[epw_label], lw=2.4))
            labels.append(EPW_LABELS_EN[epw_label])
    handles += [Line2D([0], [0], color="#444444", lw=1.0, ls="--"),
                Line2D([0], [0], color="#C0392B", lw=1.2, ls=":"),
                Line2D([0], [0], color="#7B241C", lw=1.2, ls="--")]
    labels  += ["Outdoor T", "25 °C (ODH25)", "32 °C (HOT32)"]
    fig.legend(handles, labels, loc="lower center", ncol=min(len(handles), 4),
               fontsize=14, frameon=False, bbox_to_anchor=(0.5, 0.005),
               columnspacing=2.4, handlelength=2.4)

    sfx = "A" if is_A else "B"
    fig.suptitle(
        f"Figure 13 — Hourly indoor temperature (Bedroom+Living, area-weighted)\n"
        f"Unit of analysis, Junín, Mendoza — Scenario {sc_txt}",
        fontsize=16, fontweight="bold", y=0.995,
    )

    out = FIGDIR / f"fig25_indoor_temperature_sc{sfx}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved %s  (%.0f KB)", out.name, out.stat().st_size / 1024)
    plt.close(fig)


# ── Figure 26: resilience heatmap ─────────────────────────────────────────────

def make_fig26(summary: pd.DataFrame, scenario_label: str) -> None:
    if summary.empty:
        log.warning("No data for Fig 26")
        return

    is_A = "A" in scenario_label
    sfx  = "A" if is_A else "B"
    sc_txt = "A (natural night ventilation)" if is_A else "B (mechanical cooling, 26 °C)"

    cities_present = [c for c in CITIES_ORDER if c in summary["city_id"].values]
    epw_present    = [e for e in EPW_ORDER    if e in summary["epw_label"].values]

    metrics_to_plot = [
        ("ODH25",  "ODH25 [°C·h]\n(overheating > 25 °C)"),
        ("HOT32",  "HOT32 [h]\n(Ti > 32 °C)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, max(5.5, 0.95 * len(cities_present) + 2.5)))
    fig.subplots_adjust(wspace=0.9, left=0.17, right=0.96, top=0.82, bottom=0.16)

    for ax, (metric, ylabel) in zip(axes, metrics_to_plot):
        grid = np.full((len(cities_present), len(epw_present)), np.nan)
        for r, cid in enumerate(cities_present):
            for c, elbl in enumerate(epw_present):
                sub = summary[(summary["city_id"] == cid) & (summary["epw_label"] == elbl)]
                if not sub.empty:
                    grid[r, c] = sub[metric].values[0]

        vmax = np.nanmax(grid) if not np.all(np.isnan(grid)) else 1.0
        im = ax.imshow(grid, aspect="auto", cmap="YlOrRd",
                       vmin=0, vmax=vmax * 1.05)
        cb = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.04)
        cb.set_label(ylabel, fontsize=13)
        cb.ax.tick_params(labelsize=12)

        ax.set_xticks(range(len(epw_present)))
        ax.set_xticklabels([EPW_LABELS_EN.get(e, e) for e in epw_present],
                           rotation=30, ha="right", fontsize=13)
        ax.set_yticks(range(len(cities_present)))
        ax.set_yticklabels([city_en(c).replace("\n", " ") for c in cities_present],
                           fontsize=13)

        for r in range(len(cities_present)):
            for c in range(len(epw_present)):
                val = grid[r, c]
                if not np.isnan(val):
                    txt_color = "white" if val > vmax * 0.65 else "black"
                    ax.text(c, r, f"{val:.0f}",
                            ha="center", va="center",
                            fontsize=12.5, color=txt_color, fontweight="bold")
                else:
                    ax.text(c, r, "—", ha="center", va="center",
                            fontsize=12.5, color="#AAAAAA")

    fig.suptitle(
        f"Figure 14 — Indoor thermal-resilience metrics (Unit of analysis, 6 cities)\n"
        f"Scenario {sc_txt}. "
        f"Ti = area-weighted Bedroom ({DORMI_AREA} m²) + Living ({ESTAR_AREA} m²).",
        fontsize=16, fontweight="bold", y=1.01,
    )

    out = FIGDIR / f"fig26_resilience_heatmap_sc{sfx}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved %s  (%.0f KB)", out.name, out.stat().st_size / 1024)
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_scenario(sc_char: str) -> None:
    sc_dir_name  = "A_passive" if sc_char == "A" else "B_cooled"
    scenario_dir = RUNDIR / sc_dir_name

    if not scenario_dir.exists():
        log.error("Run dir not found: %s  — run 43_run_IPV_batch.py first", scenario_dir)
        return

    log.info("")
    log.info("=" * 65)
    log.info("=== Scenario %s  (%s) ===", sc_char, sc_dir_name)
    log.info("=" * 65)

    summary, hourly_data = collect_all(scenario_dir)

    if summary.empty:
        log.error("No simulation results found in %s", scenario_dir)
        return

    # Print table
    print("\n=== METRICS SUMMARY — Scenario", sc_char, "===")
    cols = ["city_id", "epw_label", "ODH25", "HOT32", "Ti_peak",
            "NightRecov", "Amplif", "CoolLoad_kWh"]
    print(summary[[c for c in cols if c in summary.columns]].to_string(index=False))

    # Save CSV
    out_csv = PROCDIR / f"simulation_IPV_metrics_sc{sc_char}.csv"
    summary.to_csv(out_csv, index=False)
    log.info("CSV saved: %s", out_csv.name)

    # Figures
    make_fig25(hourly_data, sc_dir_name)
    make_fig26(summary, sc_dir_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze IPV EnergyPlus results")
    parser.add_argument("--scenario", choices=["A", "B", "both"], default="both")
    args = parser.parse_args()

    scenarios = ["A", "B"] if args.scenario == "both" else [args.scenario]
    for sc in scenarios:
        run_scenario(sc)

    log.info("")
    log.info("Done. Next: update manuscript section 3.8 with new IPV results.")


if __name__ == "__main__":
    main()
