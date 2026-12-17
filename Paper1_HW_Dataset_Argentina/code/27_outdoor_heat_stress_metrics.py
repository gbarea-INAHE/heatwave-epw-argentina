"""
27_outdoor_heat_stress_metrics.py
===================================
Computes outdoor heat-stress metrics from all 288 EPW files for the heatwave
event periods (non-2001 rows) and generates Fig 23.

Metrics (following Flores-Larsen & Bre, 2026, adapted to outdoor conditions):
  - HI  : Heat Index (Rothfusz regression, T + RH)  [degrees C]
  - WBGT: Wet-Bulb Globe Temperature (Stull approx, outdoor simplified)
  - CDH  : Cooling Degree-Hours above thresholds 26, 27, 28, 29 C

Figure 23 — three panels:
  (a) Distribution of peak daily HI during event days by IRAM zone
      (box plots; threshold lines for Caution 32.2 C, Extreme Caution 40.6 C)
  (b) % of event hours with WBGT > 28 C by zone and category
      (stacked bars; colour = category severity)
  (c) Mean CDH per event day at thresholds 26-29 C by zone
      (grouped bar chart matching Fig 19 colours)

Scientific rationale:
  EPW outdoor T and RH characterise the *forcing* on the building envelope.
  HI and WBGT quantify the compound heat-humidity stress that occupants face
  when adaptive cooling (open windows, outdoor space) is the only strategy,
  as is the case for the majority of Argentine housing (Flores-Larsen & Bre, 2026).
  These metrics complement our dry-bulb-based classification and are especially
  discriminating in humid zones (I, IIIa) where the same peak Tmax produces
  very different physiological stress depending on humidity.
"""
from __future__ import annotations
import logging, re, sys
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s", stream=sys.stdout)
log = logging.getLogger(__name__)

ROOT   = Path(__file__).resolve().parents[2]
PAPER  = ROOT / "Paper1_HW_Dataset_Argentina"
EPWDIR = PAPER / "data" / "epw"
FIGDIR = PAPER / "figures"
FIGDIR.mkdir(exist_ok=True)

ZONES_ORDER = ["I", "II", "IIIa", "IIIb", "IV"]  # V/VI have no heat-stress EPW data

plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.family": "sans-serif", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
})

# ── Zone colours (consistent with other figures) ─────────────────────────────
ZONE_COLORS = {
    "I":    "#E04B2D",
    "II":   "#F0A500",
    "IIIa": "#5B8DB8",
    "IIIb": "#2E7D6E",
    "IV":   "#7B4F2E",
    "V":    "#6B5B95",
    "VI":   "#888888",
}

# Cat colours
CAT_COLORS = {1: "#AED6F1", 2: "#F9E79F", 3: "#F0A500", 4: "#C0392B"}


# ── Heat stress functions ─────────────────────────────────────────────────────

def heat_index(T: np.ndarray, RH: np.ndarray) -> np.ndarray:
    """Rothfusz Heat Index (°C). Returns HI for each (T, RH) pair.
    Uses simplified linear formula when HI_approx <= 26.7°C."""
    HI = np.where(
        1.1 * T + 0.0261 * RH - 3.94 > 26.7,
        (-8.785 + 1.61139411 * T + 2.338549 * RH
         - 0.14611605 * T * RH - 0.012308094 * T**2
         - 0.016424828 * RH**2 + 0.002211732 * T**2 * RH
         + 0.00072546 * T * RH**2 - 0.000003582 * T**2 * RH**2),
        1.1 * T + 0.0261 * RH - 3.94
    )
    return HI


def wet_bulb_stull(T: np.ndarray, RH: np.ndarray) -> np.ndarray:
    """Stull (2011) wet-bulb approximation. Valid near sea level."""
    RH_s = np.clip(RH, 1, 100)
    Tw = (T * np.arctan(0.151977 * (RH_s + 8.313659)**0.5)
          + np.arctan(T + RH_s)
          - np.arctan(RH_s - 1.676331)
          + 0.00391838 * RH_s**1.5 * np.arctan(0.023101 * RH_s)
          - 4.686035)
    return Tw


def wbgt_outdoor(T: np.ndarray, RH: np.ndarray) -> np.ndarray:
    """Outdoor WBGT simplified (no globe temp correction; same as Flores-Larsen eq.5)."""
    Tw = wet_bulb_stull(T, RH)
    return 0.67 * Tw + 0.33 * T


# ── EPW filename parser ───────────────────────────────────────────────────────

_ZONE_RE  = re.compile(r"IRAM(I{1,3}[Vab]?(?:Ia|IIa|IIIa|IIIb)?)", re.IGNORECASE)
_CAT_RE   = re.compile(r"cat(\d)", re.IGNORECASE)

def parse_epw_name(fname: str) -> tuple[str | None, int | None]:
    """Extract (iram_zone, category) from EPW filename."""
    zm = _ZONE_RE.search(fname)
    cm = _CAT_RE.search(fname)
    zone = zm.group(1) if zm else None
    cat  = int(cm.group(1)) if cm else None
    return zone, cat


def normalise_zone(raw: str | None) -> str | None:
    """Map raw zone string (from filename) to canonical key."""
    if raw is None:
        return None
    # Normalise capitalisation variants: IIIa, IIIa, IIIA → IIIa
    mapping = {
        "I": "I", "II": "II",
        "IIIa": "IIIa", "IIIb": "IIIb", "IIIA": "IIIa", "IIIB": "IIIb",
        "IV": "IV", "V": "V", "VI": "VI",
    }
    return mapping.get(raw.upper().replace("IIIA", "IIIa").replace("IIIB", "IIIb"), raw)


# ── EPW reader ────────────────────────────────────────────────────────────────

def read_epw_event(path: Path) -> pd.DataFrame | None:
    """Read EPW data rows for the EVENT period (year != 2001) only.
    Returns DataFrame with columns: hour, T, RH (event hours only)."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i < 8:
                continue
            p = line.strip().split(",")
            if len(p) < 9:
                continue
            try:
                yr  = int(p[0])
                if yr == 2001:
                    continue   # baseline rows
                hr  = int(p[3])
                T   = float(p[6])
                RH  = float(p[8])
                rows.append((hr, T, RH))
            except (ValueError, IndexError):
                continue
    if not rows:
        return None
    return pd.DataFrame(rows, columns=["hour", "T", "RH"])


# ── Main collection loop ──────────────────────────────────────────────────────

def collect_metrics() -> pd.DataFrame:
    """Iterate all EPWs, compute HI/WBGT/CDH for event period.
    Returns DataFrame: zone, cat, hi_peak_day, wbgt_pct28, cdh26..29"""
    epw_files = sorted(EPWDIR.glob("*.epw"))
    log.info("Found %d EPW files", len(epw_files))

    records = []
    for epw in epw_files:
        zone_raw, cat = parse_epw_name(epw.name)
        zone = normalise_zone(zone_raw)
        if zone is None or cat is None:
            continue

        df = read_epw_event(epw)
        if df is None or df.empty:
            continue

        T  = df["T"].values
        RH = df["RH"].values

        hi    = heat_index(T, RH)
        wbgt  = wbgt_outdoor(T, RH)

        # Peak daily HI: group by day index (8760/24=365 days; event rows vary)
        # Simplify: use max HI over all event hours (represents worst day)
        hi_max = float(np.percentile(hi, 95))    # 95th pct ≈ representative peak

        # % event hours with WBGT > 28°C
        wbgt_pct28 = float(np.mean(wbgt > 28.0) * 100)

        # CDH at multiple thresholds (°C·h per event day)
        n_days = max(len(df) / 24, 1)
        cdh = {}
        for thr in [26, 27, 28, 29]:
            cdh[f"cdh{thr}"] = float(np.sum(np.clip(T - thr, 0, None)) / n_days)

        # HI risk categories (% of hours)
        hi_caution   = float(np.mean(hi >= 26.7) * 100)
        hi_extreme   = float(np.mean(hi >= 32.2) * 100)
        hi_danger    = float(np.mean(hi >= 40.6) * 100)

        records.append({
            "zone": zone, "cat": cat, "file": epw.name,
            "hi_p95": hi_max,
            "hi_caution_pct": hi_caution,
            "hi_extreme_pct": hi_extreme,
            "hi_danger_pct":  hi_danger,
            "wbgt_pct28": wbgt_pct28,
            **cdh,
        })

    df_all = pd.DataFrame(records)
    log.info("Collected metrics for %d EPW files", len(df_all))
    return df_all


# ── Figure 23 ────────────────────────────────────────────────────────────────

def make_figure(df: pd.DataFrame) -> None:
    # Filter to only zones in canonical order
    df = df[df["zone"].isin(ZONES_ORDER)].copy()
    df["zone"] = pd.Categorical(df["zone"], categories=ZONES_ORDER, ordered=True)

    # 2-column layout (a, b on top; c spanning the bottom) for larger, legible panels
    fig = plt.figure(figsize=(14, 13))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.24,
                          top=0.88, bottom=0.09, left=0.09, right=0.97)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]

    # ── Panel A: HI p95 box plots by zone ────────────────────────────────────
    ax = axes[0]
    zone_hi_data = [df[df["zone"] == z]["hi_p95"].dropna().values
                    for z in ZONES_ORDER]
    bp = ax.boxplot(zone_hi_data, patch_artist=True,
                    positions=range(len(ZONES_ORDER)),
                    widths=0.55, showfliers=True,
                    medianprops=dict(color="white", linewidth=1.5))
    for patch, zone in zip(bp["boxes"], ZONES_ORDER):
        patch.set_facecolor(ZONE_COLORS[zone])
        patch.set_alpha(0.85)
    for element in ["whiskers", "caps", "fliers"]:
        for item in bp[element]:
            item.set(color="#555555", linewidth=0.9)

    # Threshold lines
    ax.axhline(26.7, color="#F0A500", lw=1.2, ls="--", label="Caution 26.7°C")
    ax.axhline(32.2, color="#E04B2D", lw=1.2, ls="--", label="Ext. Caution 32.2°C")
    ax.axhline(40.6, color="#7B0D1E", lw=1.2, ls=":",  label="Danger 40.6°C")

    ax.set_xticks(range(len(ZONES_ORDER)))
    ax.set_xticklabels([f"Zone {z}" for z in ZONES_ORDER], rotation=30, ha="right",
                       fontsize=19)
    ax.set_ylabel("Heat Index P95 (°C) — event period", fontsize=19)
    ax.set_title("(a) Outdoor Heat Index\n(HI P95, all events)",
                 fontsize=18, fontweight="bold")
    ax.legend(fontsize=17, frameon=False, loc="lower left")

    # ── Panel B: % hours WBGT > 28°C by zone and category ───────────────────
    ax = axes[1]
    x    = np.arange(len(ZONES_ORDER))
    cats = [1, 2, 3, 4]
    bw   = 0.18

    for k, cat in enumerate(cats):
        vals = []
        for zone in ZONES_ORDER:
            sub = df[(df["zone"] == zone) & (df["cat"] == cat)]["wbgt_pct28"]
            vals.append(sub.mean() if not sub.empty else 0)
        offset = (k - 1.5) * bw
        bars = ax.bar(x + offset, vals, width=bw, color=CAT_COLORS[cat],
                      label=f"Cat {cat}", edgecolor="white", linewidth=0.5, alpha=0.88)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Zone {z}" for z in ZONES_ORDER], rotation=30, ha="right",
                       fontsize=19)
    ax.set_ylabel("% event hours with WBGT > 28 °C", fontsize=19)
    ax.set_title("(b) Outdoor heat stress (WBGT)\n(% event hours > 28 °C)",
                 fontsize=19, fontweight="bold")
    ax.legend(fontsize=19, frameon=False, title="Category", title_fontsize=19)
    ax.set_ylim(0, max(35, ax.get_ylim()[1] * 1.15))

    # ── Panel C: CDH by threshold and zone (Cat4 only) ───────────────────────
    ax  = axes[2]
    df4 = df[df["cat"] == 4]
    thrs = [26, 27, 28, 29]
    thr_colors = ["#AED6F1", "#5DADE2", "#E67E22", "#C0392B"]
    bw2  = 0.18

    for k, (thr, col) in enumerate(zip(thrs, thr_colors)):
        vals = []
        for zone in ZONES_ORDER:
            sub = df4[df4["zone"] == zone][f"cdh{thr}"]
            vals.append(sub.mean() if not sub.empty else 0)
        offset = (k - 1.5) * bw2
        ax.bar(x + offset, vals, width=bw2, color=col,
               label=f"CDH≥{thr}°C", edgecolor="white", linewidth=0.5, alpha=0.88)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Zone {z}" for z in ZONES_ORDER], rotation=30, ha="right",
                       fontsize=19)
    ax.set_ylabel("Mean CDH (°C·h / event day) — Cat 4", fontsize=19)
    ax.set_title("(c) Cooling degree-hours (CDH)\n(Cat 4, discomfort thresholds)",
                 fontsize=19, fontweight="bold")
    ax.legend(fontsize=17, frameon=False, title="Threshold", title_fontsize=17, loc="upper right")

    # ── Suptitle ──────────────────────────────────────────────────────────────
    fig.suptitle(
        "Figure 11 — Outdoor heat-stress metrics in EPW files by IRAM zone\n"
        "Heat Index (Rothfusz), WBGT (Stull 2011) and CDH during the event period",
        fontsize=19, fontweight="bold", y=0.995
    )
    out = FIGDIR / "fig23_outdoor_heat_stress.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved %s (%.0f KB)", out.name, out.stat().st_size / 1024)
    plt.close(fig)


def main():
    df = collect_metrics()

    # Summary table
    summary = (df.groupby(["zone", "cat"])
               [["hi_p95", "hi_caution_pct", "hi_extreme_pct",
                 "wbgt_pct28", "cdh26", "cdh27", "cdh28"]]
               .mean().round(1))
    log.info("\n%s", summary.to_string())

    make_figure(df)

    # Save summary CSV for manuscript stats
    out_csv = PAPER / "data" / "processed" / "heat_stress_metrics_by_zone.csv"
    df.to_csv(out_csv, index=False)
    log.info("Stats CSV saved: %s", out_csv.name)


if __name__ == "__main__":
    main()
