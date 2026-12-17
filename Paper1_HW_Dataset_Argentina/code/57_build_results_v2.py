"""Figures, metrics and EnergyPlus runs for the warm-season version, all into new folders.

Re-runs the v20 scripts with redirected paths. Run after 56_build_epw_v2.py.
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
CODE = PAPER / "code"
EVT = PAPER / "data" / "processed_v2_octmar"
EPW = PAPER / "data" / "epw_v2_octmar"
RUNS = PAPER / "data" / "simulation" / "runs_ipv_v2_octmar"
FIGS = PAPER / "figures" / "v21"
FIGS.mkdir(parents=True, exist_ok=True)


def load(script, repl=(), **over):
    """Execute a script with text replacements (each must match) and overridden globals."""
    path = CODE / script
    src = path.read_text(encoding="utf-8")
    for old, new in repl:
        assert old in src, (script, old)
        src = src.replace(old, new)
    matplotlib.rcdefaults()  # one process per script originally: do not leak styles
    ns = {"__file__": str(path), "__name__": "patched"}
    exec(compile(src, str(path), "exec"), ns)
    for k, v in over.items():
        assert k in ns, (script, k)
        ns[k] = v
    return ns


def figures():
    g = load("07_figures_paper.py", [
        ('"Ouzeau (primary)"', '"Compound P90 (primary)"'), ('"EHF/BOM"', '"EHF (P90)"'),
        ('"Fixed-threshold (SMN-like)"', '"Fixed threshold"'),
        ('ncol=4, frameon=False)', 'ncol=4, frameon=False)\n    ax.set_ylim(top=ax.get_ylim()[1] * 1.2)'),
    ], EVTDIR=EVT, RAW_CSV=EVT / "heatwave_catalog_raw.csv",
        CLASS_CSV=EVT / "heatwave_classified.csv", FIGDIR=FIGS)
    g["main"]()

    # Two-sided test: the text reports "differences", and zones V and VI shift downwards
    g = load("17_advanced_stats.py", [
        ('alternative="greater"', 'alternative="two-sided"'),
        ('f"+{dm:.1f}°C', 'f"{dm:+.1f}°C'), ('Mann–Whitney U test (', 'Two-sided Mann–Whitney U test ('),
    ], EVTDIR=EVT, MSDIR=EVT, FIGDIR=FIGS)
    cat, _ = g["load_data"]()
    g["fig20_decadal_shift"](cat, g["analysis_decadal_shift"](cat))

    g = load("25_redesign_lifetime_risk.py", FIGDIR=FIGS, find_csv=lambda: EVT / "heatwave_classified.csv")
    g["main"]()

    g = load("27_outdoor_heat_stress_metrics.py", [
        ('PAPER / "data" / "processed" / "heat_stress', 'PAPER / "data" / "processed_v2_octmar" / "heat_stress'),
    ], EPWDIR=EPW, FIGDIR=FIGS)
    g["main"]()

    g = load("34_night_heat_metrics.py", EPWDIR=EPW, FIGDIR=FIGS, PROCDIR=EVT)
    g["main"]()

    # Figure 9: the v20 panels labelled Cat 3 files as Cat 4 and two zones wrongly
    g = load("19_fig19_enhanced_tmy_comparison.py", [
        ('if cat4_ev is None:\n            # Fall back to cat3',
         'hw_label = "Cat 4" if cat4_ev else "Cat 3"\n        if cat4_ev is None:\n            # Fall back to cat3'),
        ('label="Cat 4 event", zorder=5)', 'label=f"{hw_label} event", zorder=5)'),
        (r'["TMYx", "ERA5\nbaseline", "Cat 4"]', r'["TMYx", "ERA5\nbaseline", hw_label]'),
        ('"Cat 4 heatwave event – this study"', '"Highest-category heatwave event – this study"'),
        ('Cat 4 heatwave EPW: diurnal', 'highest-category heatwave EPW: diurnal'),
        (r'"Zone IV\n(arid)"', r'"Zone IIIa\n(arid)"'),
        (r'"Zone V\n(Patagonia)"', r'"Zone IV\n(Patagonia)"'),
    ], EPWDIR=EPW, FIGDIR=FIGS)
    g["main"]()

    g = load("47_validate_solar_radiation.py", [('AR057_Neuquen*cat3*', 'AR057_Neuquen*cat1*')],
             EPWDIR=EPW, FIGDIR=FIGS, PROCDIR=EVT)
    g["main"]()


def workflow():
    """Figure 2: run with the Anaconda interpreter (matplotlib 3.7), as in v20."""
    g = load("24_redesign_workflow_figure.py", [
        ('(3 independent methods)', '(3 methods, October–March)'),
        ('["Ouzeau (P90)", "Primary method", "n = 4,873 events"]',
         '["Compound P90", "Primary method", "n = 2,312 events"]'),
        ('["Fixed threshold", "SMN-type", "Operational"]', '["Fixed threshold", "Zonal Tmax", "Reference"]'),
        ('4,873 Ouzeau events', 'max of both classes  ·  2,312 events'),
        ('EHF × duration  ·  Nairn & Fawcett 2015  ·  ', 'EHF peak and duration  ·  '),
        ('"4,873 events  ·  84 cities"', '"2,312 events  ·  84 cities"'),
        ('(288 files)', '(293 files)'), ('"288 EPW files"', '"293 EPW files"'),
        ('"1 per event  ·  Cat 1–4"', '"1 per city × category"'),
        ('["TMY base", ', '["ERA5 baseline", '), ('"in TMY skeleton"', '"in baseline year"'),
        ('Tdb ≤ Tdew', 'Tdb ≥ Tdew'), ('bilinear interpolation', 'point time series'),
    ], FIGDIR=FIGS)
    g["main"]()


def simulations():
    g = load("43_run_IPV_batch.py", [
        ('[3, 4]),     # no Cat1 in dataset', '[1, 3, 4]),'),
    ], EPWDIR=EPW, RUNDIR=RUNS)
    g["run_all"]("both")
    g = load("44_analyze_IPV_results.py", [
        ('"AR057": ["TMYx", "Cat3", "Cat4"]', '"AR057": ["TMYx", "Cat1", "Cat3", "Cat4"]'),
    ], RUNDIR=RUNS, FIGDIR=FIGS, PROCDIR=EVT)
    for sc in ("A", "B"):
        g["run_scenario"](sc)


if __name__ == "__main__":
    for step in sys.argv[1:] or ["figures", "workflow", "simulations"]:
        {"figures": figures, "workflow": workflow, "simulations": simulations}[step]()
    print("OK", sorted(p.name for p in FIGS.glob("*.png")))
