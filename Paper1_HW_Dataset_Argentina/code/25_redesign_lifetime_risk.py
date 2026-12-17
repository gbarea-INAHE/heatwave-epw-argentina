"""
25_redesign_lifetime_risk.py
==============================
Replaces the trivial all-100% Fig 21 with a two-panel figure:
  (a) Exceedance probability heatmap: P(>=1 Cat3-4 during design lifetime)
      computed PER CITY (normalised by n_cities x 44 yrs) then aggregated.
  (b) Annual Cat3+ rate per city by zone (bar) + return period annotation.

This reveals genuine zone-to-zone variation (Zone VI << Zone IIIa).
"""
from __future__ import annotations
import logging, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s", stream=sys.stdout)
log = logging.getLogger(__name__)

ROOT   = Path(__file__).resolve().parents[2]
PAPER  = ROOT / "Paper1_HW_Dataset_Argentina"
FIGDIR = PAPER / "figures"

ZONES_ORDER = ["I", "II", "IIIa", "IIIb", "IV", "V", "VI"]
LIFETIMES   = [10, 25, 50, 75, 100]
N_YEARS     = 44   # 1981-2024

plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.family": "sans-serif", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
})


def find_csv() -> Path:
    for candidate in (PAPER / "data").rglob("heatwave_classified.csv"):
        return candidate
    raise FileNotFoundError("heatwave_classified.csv not found")


def load_rates() -> dict[str, dict]:
    """Return dict zone -> {lambda_city: float, n_cities: int, n_cat3: int}."""
    df = pd.read_csv(find_csv())
    df.columns = [c.lower().strip() for c in df.columns]

    zone_col = next(c for c in df.columns if "iram" in c or "zone" in c)
    cat_col  = "category"

    # Normalise zone values: strip leading 'Zone '
    df["_zone"] = (df[zone_col].astype(str)
                   .str.replace(r"(?i)zone\s*", "", regex=True)
                   .str.strip())

    rates = {}
    for zone in ZONES_ORDER:
        mask_zone = df["_zone"] == zone
        n_cities  = df.loc[mask_zone, "city_id"].nunique()
        n_total   = mask_zone.sum()
        n_cat3    = (mask_zone & (pd.to_numeric(df[cat_col], errors="coerce") >= 3)).sum()

        # Annual rate per city = cat3 events / (n_cities * N_YEARS)
        lam = n_cat3 / (n_cities * N_YEARS) if n_cities > 0 else 0

        rates[zone] = {"lambda_city": lam, "n_cities": n_cities,
                       "n_cat3": n_cat3, "n_total": n_total}
        log.info("Zone %-4s  cities=%2d  Cat3+=%4d  lam=%.4f/yr  Tr=%.1f yr",
                 zone, n_cities, n_cat3, lam, 1/lam if lam > 0 else float("inf"))
    return rates


def main():
    rates    = load_rates()
    lam_vals = [rates[z]["lambda_city"] for z in ZONES_ORDER]

    # ── Exceedance probability matrix (zones x lifetimes) ─────────────────────
    prob_mat = np.zeros((len(ZONES_ORDER), len(LIFETIMES)))
    for i, zone in enumerate(ZONES_ORDER):
        lam = rates[zone]["lambda_city"]
        for j, T in enumerate(LIFETIMES):
            prob_mat[i, j] = 1 - (1 - lam) ** T

    zone_labels = [f"Zone {z}" for z in ZONES_ORDER]

    fig = plt.figure(figsize=(15, 7))
    gs  = gridspec.GridSpec(1, 2, wspace=0.48, left=0.08, right=0.97,
                            top=0.85, bottom=0.13)

    # ── Panel A: heatmap ──────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    im1 = ax1.imshow(prob_mat, aspect="auto", cmap="YlOrRd",
                     vmin=0, vmax=1, origin="upper")

    ax1.set_xticks(range(len(LIFETIMES)))
    ax1.set_xticklabels([f"{t} yr" for t in LIFETIMES], fontsize=13)
    ax1.set_yticks(range(len(ZONES_ORDER)))
    ax1.set_yticklabels(zone_labels, fontsize=13)
    ax1.set_xlabel("Building service life", fontsize=14)
    ax1.set_ylabel("IRAM bioclimatic zone", fontsize=14)
    ax1.set_title("(a)  P(≥1 Cat 3–4 event per city during service life)\n"
                  "Exceedance probability by IRAM zone",
                  fontsize=14, fontweight="bold")

    cb1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cb1.set_label("Exceedance probability", fontsize=13)
    cb1.ax.tick_params(labelsize=14)

    for i in range(len(ZONES_ORDER)):
        for j in range(len(LIFETIMES)):
            val = prob_mat[i, j]
            tc  = "white" if val > 0.60 else "black"
            ax1.text(j, i, f"{val:.0%}", ha="center", va="center",
                     fontsize=13, color=tc, fontweight="bold")

    # ── Panel B: annual rate + return period ───────────────────────────────────
    ax2 = fig.add_subplot(gs[1])

    pal = plt.cm.YlOrRd(np.linspace(0.25, 0.85, len(ZONES_ORDER)))
    bars = ax2.barh(zone_labels, lam_vals, color=pal,
                    edgecolor="white", linewidth=0.8, height=0.60)

    for bar, lam in zip(bars, lam_vals):
        rp  = 1 / lam if lam > 0 else float("inf")
        txt = f"Tr = {rp:.1f} yr" if np.isfinite(rp) else "Tr = inf"
        ax2.text(lam + 0.003, bar.get_y() + bar.get_height() / 2,
                 txt, va="center", fontsize=14, color="#333333")

    ax2.set_xlabel("Annual Cat 3–4 rate per city (events / yr)", fontsize=14)
    ax2.set_title("(b)  Annual rate and return period\n"
                  "of Cat 3–4 events per city",
                  fontsize=14, fontweight="bold")
    ax2.set_xlim(0, max(lam_vals) * 1.7 if lam_vals else 1)
    ax2.invert_yaxis()
    ax2.tick_params(labelsize=13)

    # ── Suptitle ──────────────────────────────────────────────────────────────
    fig.suptitle(
        "Figure 15 — Cat 3–4 heatwave risk over the building service life  "
        "(base 1981–2024, 84 cities)",
        fontsize=15, fontweight="bold", y=0.97
    )
    out = FIGDIR / "fig21_lifetime_risk_redesigned.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved %s (%.0f KB)", out.name, out.stat().st_size / 1024)
    plt.close(fig)


if __name__ == "__main__":
    main()
