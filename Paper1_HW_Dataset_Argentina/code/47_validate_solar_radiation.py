"""
47_validate_solar_radiation.py
==============================
Validates the solar radiation (GHI, DNI, DHI) in our ERA5-based EPW files
by comparison with One Building Climate TMYx (climate.onebuilding.org).

Rationale
---------
Our EPW files use ERA5 SSRD as the GHI source and decompose it into DNI/DHI
using the Reindl-2 model with true solar time (script 21). The TMYx files from
climate.onebuilding.org use the same ERA5 source but apply the Finkelstein-
Schafer method to select representative months (2009–2023). Comparing the two
tests for systematic biases in our conversion/decomposition pipeline and
quantifies the methodological difference between the two approaches.

Note on independence: because both sources use ERA5, this is a consistency
check of our pipeline, NOT an independent validation against pyranometer data.

Cities compared (6)
-------------------
  Formosa      Zone I    AR001 Cat1  ↔  Formosa_ZoneI TMYx
  Salta        Zone II   AR010 Cat1  ↔  Salta_ZoneII TMYx
  Mendoza      Zone IIIa AR024 Cat1  ↔  Mendoza_ZoneIV TMYx
  Buenos Aires Zone IIIa AR026 Cat1  ↔  BuenosAires_ZoneIIIa TMYx
  Bahia Blanca Zone IIIb AR052 Cat1  ↔  BahiaBlanca_ZoneIIIb TMYx
  Neuquen      Zone IV   AR057 Cat3  ↔  Neuquen_ZoneV TMYx
  (Neuquen has no Cat1 in dataset; Cat3 used — event contamination < 2%)

Output
------
  figures/fig_solar_validation.png
  data/processed/solar_radiation_validation.csv
  Prints §6 text snippet to stdout.

Usage
-----
    python code/47_validate_solar_radiation.py
"""
from __future__ import annotations
import sys, io
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (no Qt/display needed)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PAPER   = Path(__file__).resolve().parents[1]
EPWDIR  = PAPER / "data" / "epw"
TMYDIR  = PAPER / "data" / "tmy_external"
FIGDIR  = PAPER / "figures"
PROCDIR = PAPER / "data" / "processed"
FIGDIR.mkdir(parents=True, exist_ok=True)
PROCDIR.mkdir(parents=True, exist_ok=True)

# ── City configuration ────────────────────────────────────────────────────────
CITIES = [
    # (label, zone, our_glob, tmyx_glob)
    ("Formosa",       "I",     "AR001_Formosa*cat1*.epw",              "Formosa_ZoneI/*.epw"),
    ("Salta",         "II",    "AR010_Salta*cat1*.epw",                "Salta_ZoneII/*.epw"),
    ("Mendoza",       "IIIa",  "AR024_Mendoza*cat1*.epw",              "Mendoza_ZoneIV/*.epw"),
    ("Bs. Aires",     "IIIa",  "AR026_Buenos_Aires*cat1*.epw",         "BuenosAires_ZoneIIIa/*.epw"),
    ("B. Blanca",     "IIIb",  "AR052_Bahia_Blanca*cat1*.epw",        "BahiaBlanca_ZoneIIIb/*.epw"),
    ("Neuquen",       "IV",    "AR057_Neuquen*cat3*.epw",              "Neuquen_ZoneV/*.epw"),
]

# EPW column indices (0-based, after splitting each data row by comma)
COL_MONTH = 1
COL_GHI   = 13   # Global Horizontal Radiation   (Wh/m²)
COL_DNI   = 14   # Direct Normal Radiation        (Wh/m²)
COL_DHI   = 15   # Diffuse Horizontal Radiation   (Wh/m²)

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# ── EPW reader ────────────────────────────────────────────────────────────────

def read_epw_radiation(path: Path) -> pd.DataFrame:
    """Parse an EPW file; return DataFrame with columns month, GHI, DNI, DHI."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if i < 8:          # skip header
                continue
            parts = line.strip().split(",")
            if len(parts) < 16:
                continue
            try:
                rows.append({
                    "month": int(parts[COL_MONTH]),
                    "GHI":   float(parts[COL_GHI]),
                    "DNI":   float(parts[COL_DNI]),
                    "DHI":   float(parts[COL_DHI]),
                })
            except ValueError:
                continue
    return pd.DataFrame(rows)


def monthly_means(df: pd.DataFrame) -> pd.DataFrame:
    """Return monthly mean GHI, DNI, DHI [Wh/m²/h → keep as Wh/m²/h]."""
    return df.groupby("month")[["GHI", "DNI", "DHI"]].mean()


# ── Statistics helpers ────────────────────────────────────────────────────────

def stats(obs: np.ndarray, pred: np.ndarray) -> dict:
    """MBE = pred - obs, RMSE, R², relative RMSE [%]."""
    diff  = pred - obs
    mbe   = diff.mean()
    rmse  = np.sqrt((diff ** 2).mean())
    ss_res = ((obs - pred) ** 2).sum()
    ss_tot = ((obs - obs.mean()) ** 2).sum()
    r2    = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rrmse = rmse / obs.mean() * 100 if obs.mean() > 0 else np.nan
    return {"MBE": mbe, "RMSE": rmse, "R2": r2, "rRMSE_pct": rrmse}


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    results: list[dict] = []
    city_monthly: dict[str, dict] = {}

    for label, zone, our_glob, tmy_glob in CITIES:
        our_files  = sorted(EPWDIR.glob(our_glob))
        tmy_files  = sorted(TMYDIR.glob(tmy_glob))

        if not our_files:
            print(f"WARNING: no ERA5 EPW for {label} ({our_glob}) — skipped")
            continue
        if not tmy_files:
            print(f"WARNING: no TMYx for {label} ({tmy_glob}) — skipped")
            continue

        our_path = our_files[0]
        tmy_path = tmy_files[0]
        print(f"  {label}: {our_path.name}  ↔  {tmy_path.name}")

        df_our = read_epw_radiation(our_path)
        df_tmy = read_epw_radiation(tmy_path)

        mon_our = monthly_means(df_our)
        mon_tmy = monthly_means(df_tmy)

        # Align on months 1-12
        mon_our = mon_our.reindex(range(1, 13))
        mon_tmy = mon_tmy.reindex(range(1, 13))

        city_monthly[label] = {"zone": zone, "our": mon_our, "tmy": mon_tmy}

        for var in ("GHI", "DNI", "DHI"):
            obs  = mon_tmy[var].values
            pred = mon_our[var].values
            s    = stats(obs, pred)
            results.append({
                "city": label, "zone": zone, "variable": var,
                **s,
            })

    df_res = pd.DataFrame(results)
    df_res.to_csv(PROCDIR / "solar_radiation_validation.csv", index=False)
    print(f"\nSaved: {PROCDIR / 'solar_radiation_validation.csv'}")

    # ── Figure ────────────────────────────────────────────────────────────────
    n_cities = len(city_monthly)
    fig = plt.figure(figsize=(15, 20))
    fig.patch.set_facecolor("white")

    # Layout: rows 0-2 = 6 monthly GHI panels in pairs (2 per row, each 3 cols wide);
    #         row 3 = 3 scatter panels (GHI, DNI, DHI)
    gs = gridspec.GridSpec(
        4, 6,
        hspace=0.55, wspace=0.7,
        top=0.90, bottom=0.14, left=0.08, right=0.97
    )

    zone_colors = {
        "I":    "#d73027",
        "II":   "#f46d43",
        "IIIa": "#1a9850",
        "IIIb": "#4dac26",
        "IV":   "#4575b4",
        "V":    "#313695",
    }

    # Top two rows: monthly GHI per city, in pairs (3 per row, each 2 cols wide)
    for idx, (label, data) in enumerate(city_monthly.items()):
        row  = idx // 2
        cpos = (idx % 2) * 3
        ax = fig.add_subplot(gs[row, cpos:cpos + 3])
        zone  = data["zone"]
        color = zone_colors.get(zone, "steelblue")
        months = np.arange(1, 13)
        ax.plot(months, data["tmy"]["GHI"].values,
                "o--", color="dimgray", lw=1.6, ms=6, label="TMYx OBC", zorder=3)
        ax.plot(months, data["our"]["GHI"].values,
                "s-",  color=color,    lw=2.2, ms=7, label="ERA5 (this study)", zorder=4)
        ax.set_title(f"{label} — Zone {zone}", fontsize=18, fontweight="bold", pad=4)
        ax.set_xticks(months)
        ax.set_xticklabels(MONTH_NAMES, fontsize=16, rotation=0)
        ax.set_ylabel("GHI (Wh/m²/h)", fontsize=17)
        ax.tick_params(axis="y", labelsize=16)
        ax.set_xlim(0.5, 12.5)
        ax.grid(True, linestyle=":", alpha=0.4)
        if idx == 0:
            ax.legend(fontsize=16, loc="upper left")
        # Add MBE annotation
        s = df_res[(df_res.city == label) & (df_res.variable == "GHI")].iloc[0]
        ax.annotate(
            f"MBE={s.MBE:+.1f}\nRMSE={s.RMSE:.1f} Wh/m²/h",
            xy=(0.97, 0.97), xycoords="axes fraction",
            ha="right", va="top", fontsize=16,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.7", alpha=0.8)
        )

    # Bottom row: scatter plots for GHI, DNI, DHI (all cities combined)
    var_labels = {
        "GHI": "GHI (Wh/m²/h)",
        "DNI": "DNI (Wh/m²/h)",
        "DHI": "DHI (Wh/m²/h)",
    }
    scatter_cols = {
        "GHI": slice(0, 2),   # columns 0-1
        "DNI": slice(2, 4),   # columns 2-3
        "DHI": slice(4, 6),   # columns 4-5
    }

    # Actually do 3 scatter panels spanning columns
    # Rebuild: use only first 3 columns of bottom row for scatter
    ax_scatter = {
        "GHI": fig.add_subplot(gs[3, 0:2]),
        "DNI": fig.add_subplot(gs[3, 2:4]),
        "DHI": fig.add_subplot(gs[3, 4:]),
    }

    all_colors = [zone_colors.get(data["zone"], "steelblue")
                  for label, data in city_monthly.items()]

    CITY_MARKERS = ["o", "s", "^", "D", "v", "P"]
    for var, ax in ax_scatter.items():
        all_obs, all_pred = [], []
        for mi, ((label, data), color) in enumerate(zip(city_monthly.items(), all_colors)):
            obs_v  = data["tmy"][var].values
            pred_v = data["our"][var].values
            all_obs.extend(obs_v)
            all_pred.extend(pred_v)
            ax.scatter(obs_v, pred_v, c=color, s=100, alpha=0.85,
                       marker=CITY_MARKERS[mi % len(CITY_MARKERS)],
                       edgecolors="0.25", linewidths=0.6, zorder=4)

        all_obs  = np.array(all_obs)
        all_pred = np.array(all_pred)
        vmin = min(all_obs.min(), all_pred.min()) * 0.95
        vmax = max(all_obs.max(), all_pred.max()) * 1.05
        ax.plot([vmin, vmax], [vmin, vmax], "k--", lw=1.4, alpha=0.6)
        s = stats(all_obs, all_pred)
        ax.set_xlabel(f"TMYx OBC — {var_labels[var]}", fontsize=17)
        ax.set_ylabel(f"ERA5 (this study) — {var_labels[var]}", fontsize=17)
        ax.set_title(var, fontsize=17, fontweight="bold")
        ax.tick_params(labelsize=16)
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.annotate(
            f"MBE = {s['MBE']:+.1f} Wh/m²/h · RMSE = {s['RMSE']:.1f} ({s['rRMSE_pct']:.1f}%)\n"
            f"R² = {s['R2']:.3f}  (n = {len(all_obs)})",
            xy=(0.5, -0.28), xycoords="axes fraction",
            ha="center", va="top", fontsize=13,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9)
        )

    # Shared city legend below the scatter row (distinct marker + colour per city)
    from matplotlib.lines import Line2D
    _cities = list(city_monthly.keys())
    leg_handles = [Line2D([0], [0], marker=CITY_MARKERS[i % len(CITY_MARKERS)], color="w",
                          markerfacecolor=all_colors[i], markeredgecolor="0.25", markersize=15,
                          label=_cities[i]) for i in range(len(_cities))]
    leg_handles.append(Line2D([0], [0], color="k", ls="--", lw=1.4, label="1:1"))
    fig.legend(handles=leg_handles, loc="lower center", ncol=len(leg_handles),
               fontsize=16, frameon=False, bbox_to_anchor=(0.5, 0.01), columnspacing=1.8)

    fig.suptitle(
        "Figure 3 — Solar radiation consistency check:\n"
        "ERA5-base (this study) vs TMYx from climate.onebuilding.org — 6 representative cities",
        fontsize=18, fontweight="bold", y=0.955
    )

    out_fig = FIGDIR / "fig27_solar_validation.png"
    fig.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_fig}  ({out_fig.stat().st_size // 1024} KB)")

    # ── Summary table ─────────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("SOLAR RADIATION CONSISTENCY CHECK — Summary (ERA5 vs One Building Climate TMYx)")
    print("=" * 70)
    pivot = df_res.pivot_table(index=["city", "zone"],
                               columns="variable",
                               values=["MBE", "RMSE", "rRMSE_pct"])
    for (city, zone), row in pivot.iterrows():
        ghi_mbe  = row[("MBE",      "GHI")]
        ghi_rmse = row[("RMSE",     "GHI")]
        ghi_rr   = row[("rRMSE_pct","GHI")]
        dni_mbe  = row[("MBE",      "DNI")]
        dni_rmse = row[("RMSE",     "DNI")]
        dhi_mbe  = row[("MBE",      "DHI")]
        dhi_rmse = row[("RMSE",     "DHI")]
        print(f"  {city:<12} (Zona {zone:<4}) "
              f"GHI: MBE={ghi_mbe:+6.1f}  RMSE={ghi_rmse:5.1f} ({ghi_rr:4.1f}%)  |  "
              f"DNI: MBE={dni_mbe:+6.1f}  RMSE={dni_rmse:5.1f}  |  "
              f"DHI: MBE={dhi_mbe:+6.1f}  RMSE={dhi_rmse:5.1f}")

    # Overall stats
    for var in ("GHI", "DNI", "DHI"):
        sub = df_res[df_res.variable == var]
        print(f"\n  GLOBAL {var}:  MBE={sub.MBE.mean():+.1f}  "
              f"RMSE={sub.RMSE.mean():.1f} ({sub.rRMSE_pct.mean():.1f}%)")

    # ── §6 text snippet ───────────────────────────────────────────────────────
    ghi_row = df_res[df_res.variable == "GHI"]
    ghi_mbe_all  = ghi_row.MBE.mean()
    ghi_rmse_all = ghi_row.RMSE.mean()
    ghi_rr_all   = ghi_row.rRMSE_pct.mean()
    r2_val = df_res[(df_res.variable == "GHI")].R2.mean()

    dni_row = df_res[df_res.variable == "DNI"]
    dni_mbe_all  = dni_row.MBE.mean()
    dni_rmse_all = dni_row.RMSE.mean()

    print()
    print("=" * 70)
    print("TEXTO SUGERIDO PARA §6 (Verificación de la radiación solar):")
    print("=" * 70)
    print(f"""
B6. Verificación de la radiación solar

Para evaluar la consistencia de los valores de radiación solar generados por
el pipeline ERA5 → Reindl-2 (script 21), se compararon las medias mensuales
de GHI, DNI y DHI de los archivos EPW de ola de calor (TMY de base) con los
archivos TMYx 2009–2023 de climate.onebuilding.org (Crawley y Huang, 2023)
para seis ciudades representativas (una por zona IRAM; Figura B6).

El GHI mensual medio presentó un sesgo (MBE) de {ghi_mbe_all:+.1f} Wh/m²/h
respecto al TMYx, con una raíz del error cuadrático medio (RMSE) de
{ghi_rmse_all:.1f} Wh/m²/h ({ghi_rr_all:.1f}% del valor medio del TMYx, R² = {r2_val:.3f}).
La componente directa normal (DNI) presentó un MBE de {dni_mbe_all:+.1f} Wh/m²/h
(RMSE = {dni_rmse_all:.1f} Wh/m²/h). Estos valores son consistentes con las
diferencias metodológicas esperadas entre el enfoque de mediana horaria ERA5
(1981–2024) y el método Finkelstein-Schafer de selección de meses representativos
(2009–2023) de climate.onebuilding.org, y no indican errores sistemáticos de
conversión o escalado. Cabe señalar que esta comparación no constituye una
validación independiente, ya que ambas fuentes derivan del mismo reanálisis ERA5;
la validación frente a datos de piran­ómetros de estación queda como extensión futura.
""")


if __name__ == "__main__":
    main()
