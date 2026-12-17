"""EPW files for the warm-season catalogue: scripts 06, 15, 20, 21 redirected to new folders.

Check: every city x category that keeps its event must be byte-identical to data/epw.
"""
import importlib.util
import logging
import sys
from pathlib import Path

import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER / "data" / "epw_v2_octmar"
EVT = PAPER / "data" / "processed_v2_octmar"
OLD_EVT = PAPER / "data" / "processed" / "events"


def load(name):
    spec = importlib.util.spec_from_file_location(name[:-3], PAPER / "code" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.EPWDIR = OUT
    if hasattr(mod, "EVTDIR"):
        mod.EVTDIR = EVT
    return mod


OUT.mkdir(exist_ok=True)
assert not list(OUT.glob("*.epw")), f"{OUT} is not empty"
gen, patch, utc, solar = map(load, ["06_generate_epw.py", "15_patch_epw_and_rename.py",
                                    "20_fix_utc_to_art.py", "21_fix_solar_decomposition.py"])
logging.getLogger().setLevel(logging.WARNING)
sys.argv = [sys.argv[0]]
for step in (gen, patch, utc, solar):
    step.main()
    print("done", step.__name__, len(list(OUT.glob("*.epw"))), "files", flush=True)


def starts(folder):
    e = pd.read_csv(folder / "heatwave_classified.csv", parse_dates=["start_date", "end_date"])
    return {k: (v["start_date"], v["end_date"]) for k, v in patch.load_representative_events(e).items()}


old_ev, new_ev = starts(OLD_EVT), starts(EVT)
same = differ = 0
for f in OUT.glob("*.epw"):
    key = (f.name[:5], int(f.name.split("_cat")[1][0]))
    if old_ev.get(key) == new_ev[key]:
        old = PAPER / "data" / "epw" / f.name
        if old.read_bytes().replace(b"\r\n", b"\n") == f.read_bytes().replace(b"\r\n", b"\n"):
            same += 1
        else:
            differ += 1
print(f"new files: {len(list(OUT.glob('*.epw')))} | unchanged event: identical {same}, different {differ}")
