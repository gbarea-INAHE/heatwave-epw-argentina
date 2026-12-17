"""
24_redesign_workflow_figure.py
================================
Professional academic methodology flowchart for Fig 2.
Clean vertical flow, no Unicode bullets, proper proportions.
"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

ROOT   = Path(__file__).resolve().parents[2]
PAPER  = ROOT / "Paper1_HW_Dataset_Argentina"
FIGDIR = PAPER / "figures"
FIGDIR.mkdir(exist_ok=True)

# ── Palette ───────────────────────────────────────────────────────────────────
C_INPUT  = "#3D6B8E"   # slate blue  — ERA5 / entrada
C_PROC   = "#2E7D6E"   # teal        — procesamiento
C_CLASS  = "#5B8DB8"   # medium blue — clasificacion
C_VALID  = "#6B5B95"   # purple      — validacion
C_OUT    = "#8B4513"   # brown       — salida
C_BG     = "#F7F7F7"
WHITE    = "#FFFFFF"
DARK     = "#222222"
ARROW    = "#555555"


def box(ax, cx, cy, w, h, color, lines, fsz=8.5):
    """Draw rounded rect centered at (cx,cy) with multi-line text."""
    rect = FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.01",
        facecolor=color, edgecolor=WHITE, linewidth=1.5, zorder=3
    )
    ax.add_patch(rect)
    n = len(lines)
    for k, line in enumerate(lines):
        # distribute lines evenly inside the box
        dy = (k - (n-1)/2) * (h / (n + 0.5))
        bold  = (k == 0)   # first line bold
        style = "normal"
        ax.text(cx, cy - dy, line,
                ha="center", va="center",
                fontsize=fsz if k == 0 else fsz - 1,
                fontweight="bold" if bold else "normal",
                style="italic" if k > 0 and n > 1 else "normal",
                color=WHITE, zorder=4, clip_on=False)


def arr(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=ARROW,
                                lw=1.4, mutation_scale=13), zorder=2)


def hline(ax, x0, x1, y):
    ax.plot([x0, x1], [y, y], color=ARROW, lw=1.1, zorder=2)


def main():
    # Figure: wide format, cm scale — content spans ~15 units vertically
    FW, FH = 20, 17     # cm → inches
    fig, ax = plt.subplots(figsize=(FW/2.54, FH/2.54))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 17)
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)

    # ── Layout constants ──────────────────────────────────────────────────────
    CX  = 10.0   # center x of main column
    BW  = 16.5   # main box width
    BH  = 1.10   # main box height
    SBW = 4.0    # sub-box width
    SBH = 1.45   # sub-box height
    GAP = 0.35   # vertical gap between bottom of one box and top of next

    # Y positions of box CENTERS (top to bottom), calibrated for 17-unit height
    y1  = 15.7   # Step 1: ERA5
    y2  = y1  - BH - GAP - 0.25
    y3h = y2  - BH - GAP              # detection header
    y3  = y3h - 0.28 - SBH/2         # detection sub-boxes
    y4  = y3  - SBH/2 - GAP - 0.18 - BH/2
    y5h = y4  - BH/2 - GAP            # EPW header
    y5  = y5h - 0.28 - SBH/2         # EPW sub-boxes
    y6  = y5  - SBH/2 - GAP - 0.12 - BH/2
    y7h = y6  - BH/2 - GAP            # output header
    y7  = y7h - 0.28 - 1.15/2        # output boxes

    # ── Title ─────────────────────────────────────────────────────────────────
    ax.text(CX, 16.6,
            "Figure 2 — Methodological pipeline of the heatwave dataset",
            ha="center", va="center", fontsize=12, fontweight="bold",
            color=DARK)

    # ── Step 1 ────────────────────────────────────────────────────────────────
    box(ax, CX, y1, BW, BH, C_INPUT, [
        "1. ERA5 download — hourly reanalysis (ARCO / CDS)",
        "84 cities  ·  8 variables  ·  1981–2024  ·  528 months  ·  0.25°"
    ])

    arr(ax, CX, y1 - BH/2, CX, y2 + BH/2)

    # ── Step 2 ────────────────────────────────────────────────────────────────
    box(ax, CX, y2, BW, BH, C_PROC, [
        "2. Extraction and unit conversion",
        "K→°C  ·  J/m²→W/m²  ·  Pa→hPa  ·  bilinear interpolation"
    ])

    # ── Step 3: Detection (3 branches) ───────────────────────────────────────
    box(ax, CX, y3h + 0.14, BW, 0.52, C_PROC,
        ["3. Heatwave detection  (3 independent methods)"], fsz=10)

    top_branch = y3h - 0.22
    arr(ax, CX, y2 - BH/2, CX, y3h + 0.46)

    sub_xs = [CX - SBW - 0.5, CX, CX + SBW + 0.5]
    sub_labels = [
        ["Ouzeau (P90)", "Primary method", "n = 4,873 events"],
        ["EHF", "Nairn & Fawcett 2015", "Excess heat factor"],
        ["Fixed threshold", "SMN-type", "Operational"],
    ]
    hline(ax, sub_xs[0], sub_xs[2], top_branch)
    for sx, lbl in zip(sub_xs, sub_labels):
        arr(ax, sx, top_branch, sx, y3 + SBH/2)
        box(ax, sx, y3, SBW, SBH, C_PROC, lbl, fsz=8.0)

    bot_branch = y3 - SBH/2 - 0.15
    hline(ax, sub_xs[0], sub_xs[2], bot_branch)
    arr(ax, CX, bot_branch, CX, y4 + BH/2)

    # ── Step 4: Classification ────────────────────────────────────────────────
    box(ax, CX, y4, BW, BH, C_CLASS, [
        "4. Severity classification  (Cat 1–4)",
        "EHF × duration  ·  Nairn & Fawcett 2015  ·  4,873 Ouzeau events"
    ])

    # ── Step 5: EPW generation (3 sub-steps) ─────────────────────────────────
    box(ax, CX, y5h + 0.14, BW, 0.52, C_PROC,
        ["5. EPW file generation  (288 files)"], fsz=10)
    arr(ax, CX, y4 - BH/2, CX, y5h + 0.46)

    top_b5 = y5h - 0.22
    hline(ax, sub_xs[0], sub_xs[2], top_b5)

    epw_labels = [
        ["TMY base", "Hourly ERA5 median", "1981–2024 per city"],
        ["HW substitution", "Replaces period", "in TMY skeleton"],
        ["Solar radiation", "Reindl-2  ·  true", "solar hour"],
    ]
    for sx, lbl in zip(sub_xs, epw_labels):
        arr(ax, sx, top_b5, sx, y5 + SBH/2)
        box(ax, sx, y5, SBW, SBH, C_PROC, lbl, fsz=8.0)

    bot_b5 = y5 - SBH/2 - 0.15
    hline(ax, sub_xs[0], sub_xs[2], bot_b5)
    arr(ax, CX, bot_b5, CX, y6 + BH/2)

    # ── Step 6: Validation ────────────────────────────────────────────────────
    box(ax, CX, y6, BW, BH, C_VALID, [
        "6. Technical validation",
        "8,760 rows  ·  Tdb ≤ Tdew  ·  rad. range  ·  EP+ parse  ·  TZ = -3"
    ])

    # ── Step 7: Outputs ───────────────────────────────────────────────────────
    box(ax, CX, y7h + 0.14, BW, 0.52, C_OUT,
        ["7. Dataset outputs"], fsz=10)
    arr(ax, CX, y6 - BH/2, CX, y7h + 0.46)

    out_h = 1.30
    out_xs = [CX - 3.8, CX + 3.8]
    out_labels = [
        ["CSV catalog", "heatwave_classified.csv", "4,873 events  ·  84 cities"],
        ["288 EPW files", "1 per event  ·  Cat 1–4", "IRAM zone  ·  ART-corrected"],
    ]
    hline(ax, out_xs[0], out_xs[1], y7h - 0.18)
    for ox, lbl in zip(out_xs, out_labels):
        arr(ax, ox, y7h - 0.18, ox, y7 + out_h/2)
        box(ax, ox, y7, 7.0, out_h, C_OUT, lbl, fsz=8.0)

    # ── Legend ────────────────────────────────────────────────────────────────
    leg_y  = 0.52
    leg_items = [
        (C_INPUT, "Input (ERA5)"),
        (C_PROC,  "Processing"),
        (C_CLASS, "Classification"),
        (C_VALID, "Validation"),
        (C_OUT,   "Outputs"),
    ]
    lx0 = 0.8
    for k, (col, lbl) in enumerate(leg_items):
        lx = lx0 + k * 3.8
        r = FancyBboxPatch((lx, leg_y - 0.22), 0.55, 0.44,
                            boxstyle="round,pad=0.02",
                            facecolor=col, edgecolor="none", zorder=3)
        ax.add_patch(r)
        ax.text(lx + 0.70, leg_y, lbl, va="center",
                fontsize=9, color=DARK, zorder=4)

    out = FIGDIR / "fig02_workflow_redesigned.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=C_BG)
    print(f"Saved {out.name} ({out.stat().st_size/1024:.0f} KB)")
    plt.close(fig)


if __name__ == "__main__":
    main()
