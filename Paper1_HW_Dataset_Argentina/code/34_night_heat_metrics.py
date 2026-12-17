"""
34_night_heat_metrics.py
==========================
Computes night-time heat exposure metrics from all 288 EPW files (event period only)
and generates Fig 24 (3-panel night-time characterisation).

Night-time = EPW hours in {24, 1, 2, 3, 4, 5, 6, 7}  →  23:00–07:00 ART.

Metrics per EPW:
  - night_tmean   : mean night-time Tdb during event period (°C)
  - night_tmax    : maximum night-time Tdb during event period (°C)
  - night_pct26   : % night-time hours with Tdb > 26 °C
  - night_pct28   : % night-time hours with Tdb > 28 °C
  - tropical_pct  : % event nights with Tmin > 25 °C  (tropical night threshold)
  - night_cdh26   : cooling degree-hours above 26 °C (night only, per event day)

Fig 24 panels:
  (a) Box plots: mean night-time T by IRAM zone (all events)
  (b) % night-time hours > 28 °C by zone and category (grouped bars)
  (c) % tropical nights (Tmin > 25 °C) by zone and category (grouped bars)

Also saves night_heat_metrics_by_zone.csv and prints summary for manuscript text.
"""
from __future__ import annotations
import logging, re, sys
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s", stream=sys.stdout)
log = logging.getLogger(__name__)

ROOT   = Path(__file__).resolve().parents[2]
PAPER  = ROOT / "Paper1_HW_Dataset_Argentina"
EPWDIR = PAPER / "data" / "epw"
FIGDIR = PAPER / "figures"
PROCDIR = PAPER / "data" / "processed"

ZONES_ORDER = ["I", "II", "IIIa", "IIIb", "IV"]  # V/VI have no heat-stress EPW data

# Night-time hours (EPW format: 1–24, where hour 24 = 23:00–00:00)
NIGHT_HOURS = {24, 1, 2, 3, 4, 5, 6, 7}

plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.family": "sans-serif", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
})

ZONE_COLORS = {
    "I": "#E04B2D", "II": "#F0A500", "IIIa": "#5B8DB8",
    "IIIb": "#2E7D6E", "IV": "#7B4F2E", "V": "#6B5B95", "VI": "#888888",
}
CAT_COLORS = {1: "#AED6F1", 2: "#F9E79F", 3: "#F0A500", 4: "#C0392B"}

_ZONE_RE = re.compile(r"IRAM(I{1,3}[IVab]*)", re.IGNORECASE)
_CAT_RE  = re.compile(r"cat(\d)", re.IGNORECASE)

def parse_fname(fname):
    zm = _ZONE_RE.search(fname)
    cm = _CAT_RE.search(fname)
    raw = zm.group(1) if zm else None
    # Normalise
    mapping = {"I":"I","II":"II","III":"IIIa","IIIa":"IIIa","IIIb":"IIIb",
               "IV":"IV","V":"V","VI":"VI"}
    zone = mapping.get(raw, raw) if raw else None
    cat  = int(cm.group(1)) if cm else None
    return zone, cat


def read_epw_nighttime(path):
    """Return DataFrame of event-period rows, night hours only."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i < 8:
                continue
            p = line.strip().split(",")
            if len(p) < 9:
                continue
            try:
                yr = int(p[0])
                if yr == 2001:
                    continue  # baseline
                hr = int(p[3])
                T  = float(p[6])
                rows.append((hr, T))
            except (ValueError, IndexError):
                continue
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["hour", "T"])
    night = df[df["hour"].isin(NIGHT_HOURS)].copy()
    return night if not night.empty else None


def nightly_tmin(df_all_event):
    """Compute per-night minimum Tdb for counting tropical nights."""
    # All event hours (not just night) to get day index for grouping
    # Use day bucket: hours 1-24 of each calendar day
    # Approximate: assign day index by sequential 24-h blocks
    # Since we have all hours of the event period, group every 24 consecutive rows
    # Simpler: just check if any 24-h window has Tmin > 25 for night hours
    # Even simpler: what fraction of event nights had Tmin > 25 °C?
    # "Event night" = one 8-h block (hours 24,1,2,3,4,5,6,7)
    # We count nights: each night has 8 rows; n_nights = len(night_df) / 8
    n_night_hours = len(df_all_event)
    n_nights = max(n_night_hours / 8, 1)
    # Count nights where any hour > 25 (approximation — use daily min over night hours)
    # Group by day: create pseudo-day index from row position
    df_all_event = df_all_event.reset_index(drop=True)
    df_all_event["night_idx"] = df_all_event.index // 8
    night_min = df_all_event.groupby("night_idx")["T"].min()
    tropical_pct = float((night_min > 25.0).mean() * 100)
    return tropical_pct


def collect():
    epws = sorted(EPWDIR.glob("*.epw"))
    log.info("Found %d EPW files", len(epws))
    records = []
    for epw in epws:
        zone, cat = parse_fname(epw.name)
        if zone is None or cat is None or zone not in ZONES_ORDER:
            continue
        night_df = read_epw_nighttime(epw)
        if night_df is None:
            continue
        T = night_df["T"].values
        n_days = max(len(night_df) / 8, 1)  # 8 night hours per day
        rec = {
            "zone": zone, "cat": cat, "file": epw.name,
            "night_tmean":  float(np.mean(T)),
            "night_tmax":   float(np.max(T)),
            "night_pct26":  float(np.mean(T > 26.0) * 100),
            "night_pct28":  float(np.mean(T > 28.0) * 100),
            "tropical_pct": nightly_tmin(night_df),
            "night_cdh26":  float(np.sum(np.clip(T - 26.0, 0, None)) / n_days),
        }
        records.append(rec)
    df = pd.DataFrame(records)
    log.info("Collected night metrics for %d EPW files", len(df))
    return df


def print_summary(df):
    """Print key numbers for manuscript text."""
    log.info("\n=== NIGHT-TIME SUMMARY BY ZONE (Cat 4) ===")
    df4 = df[df["cat"] == 4]
    for zone in ZONES_ORDER:
        sub = df4[df4["zone"] == zone]
        if sub.empty:
            continue
        log.info(
            "Zone %-5s | T_night_mean=%.1f C | T_night_max=%.1f C | "
            "pct>28C=%.1f%% | tropical_nights=%.1f%%",
            zone,
            sub["night_tmean"].mean(),
            sub["night_tmax"].mean(),
            sub["night_pct28"].mean(),
            sub["tropical_pct"].mean(),
        )
    log.info("\n=== ZONE I all cats (night_pct28) ===")
    for cat in [1, 2, 3, 4]:
        sub = df[(df["zone"] == "I") & (df["cat"] == cat)]
        if not sub.empty:
            log.info("  Cat %d: night_pct28=%.1f%%  tropical_pct=%.1f%%",
                     cat, sub["night_pct28"].mean(), sub["tropical_pct"].mean())


def make_figure(df):
    df = df[df["zone"].isin(ZONES_ORDER)].copy()
    df["zone"] = pd.Categorical(df["zone"], categories=ZONES_ORDER, ordered=True)

    # 2-column layout (a, b on top; c spanning the bottom) for larger, legible panels
    fig = plt.figure(figsize=(14, 13))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.24,
                          top=0.88, bottom=0.09, left=0.09, right=0.97)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]

    # ── Panel (a): Box plots mean night-time T by zone ─────────────────────
    ax = axes[0]
    data_by_zone = [df[df["zone"] == z]["night_tmean"].dropna().values for z in ZONES_ORDER]
    bp = ax.boxplot(data_by_zone, patch_artist=True,
                    positions=range(len(ZONES_ORDER)),
                    widths=0.55, showfliers=True,
                    medianprops=dict(color="white", linewidth=1.5))
    for patch, zone in zip(bp["boxes"], ZONES_ORDER):
        patch.set_facecolor(ZONE_COLORS[zone])
        patch.set_alpha(0.85)
    for elem in ["whiskers", "caps", "fliers"]:
        for item in bp[elem]:
            item.set(color="#555555", linewidth=0.8)
    ax.axhline(25.0, color="#C0392B", lw=1.1, ls="--", label="Tropical-night threshold (25 °C)")
    ax.axhline(20.0, color="#F0A500", lw=1.1, ls=":",  label="20 °C")
    ax.set_xticks(range(len(ZONES_ORDER)))
    ax.set_xticklabels([f"Zone {z}" for z in ZONES_ORDER], rotation=30, ha="right", fontsize=19)
    ax.set_ylabel("Mean night T during event (°C)", fontsize=19)
    ax.set_title("(a) Mean night T (23:00–07:00)\n(all events)",
                 fontsize=18, fontweight="bold")
    ax.legend(fontsize=19, frameon=False)

    # ── Panel (b): % night hours > 28 C by zone and category ───────────────
    ax = axes[1]
    x, bw = np.arange(len(ZONES_ORDER)), 0.18
    cats = [1, 2, 3, 4]
    for k, cat in enumerate(cats):
        vals = []
        for zone in ZONES_ORDER:
            sub = df[(df["zone"] == zone) & (df["cat"] == cat)]["night_pct28"]
            vals.append(sub.mean() if not sub.empty else 0)
        ax.bar(x + (k - 1.5) * bw, vals, width=bw, color=CAT_COLORS[cat],
               label=f"Cat {cat}", edgecolor="white", linewidth=0.5, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Zone {z}" for z in ZONES_ORDER], rotation=30, ha="right", fontsize=19)
    ax.set_ylabel("% night hours with outdoor Tdb > 28 °C", fontsize=19)
    ax.set_title("(b) Night exceedance of 28 °C\n(by category)",
                 fontsize=18, fontweight="bold")
    ax.legend(fontsize=19, frameon=False, title="Category", title_fontsize=19)
    ax.set_ylim(0, max(60, ax.get_ylim()[1] * 1.1))

    # ── Panel (c): % tropical nights (Tmin > 25 C) ─────────────────────────
    ax = axes[2]
    for k, cat in enumerate(cats):
        vals = []
        for zone in ZONES_ORDER:
            sub = df[(df["zone"] == zone) & (df["cat"] == cat)]["tropical_pct"]
            vals.append(sub.mean() if not sub.empty else 0)
        ax.bar(x + (k - 1.5) * bw, vals, width=bw, color=CAT_COLORS[cat],
               label=f"Cat {cat}", edgecolor="white", linewidth=0.5, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Zone {z}" for z in ZONES_ORDER], rotation=30, ha="right", fontsize=19)
    ax.set_ylabel("% event nights with outdoor Tmin > 25 °C", fontsize=19)
    ax.set_title("(c) Tropical nights (Tmin > 25 °C)\n(by category)",
                 fontsize=18, fontweight="bold")
    ax.legend(fontsize=19, frameon=False, title="Category", title_fontsize=19)

    fig.suptitle(
        "Figure 12 — Outdoor night thermal exposure (23:00–07:00 ART) during the event period\n"
        "Night period: EPW hours {24, 1, 2, 3, 4, 5, 6, 7}. All metrics are outdoor (forcing on the envelope).",
        fontsize=19, fontweight="bold", y=0.995
    )
    out = FIGDIR / "fig24_night_heat_exposure.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved %s (%.0f KB)", out.name, out.stat().st_size / 1024)
    plt.close(fig)


def main():
    df = collect()
    print_summary(df)
    make_figure(df)
    out_csv = PROCDIR / "night_heat_metrics_by_zone.csv"
    df.to_csv(out_csv, index=False)
    log.info("CSV saved: %s", out_csv.name)


if __name__ == "__main__":
    main()
