"""Technical verification of the warm-season EPW set: format, physical ranges, EnergyPlus run."""
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
EPWDIR = PAPER / "data" / "epw_v2_octmar"
IDF = PAPER / "data" / "simulation" / "building_IPV_passive.idf"
EPLUS = r"C:\openstudioapplication-1.11.0\EnergyPlus\EnergyPlus.exe"


def ranges(path):
    d = pd.read_csv(path, skiprows=8, header=None)
    tdb, tdew, rh, pres = d[6], d[7], d[8], d[9]
    checks = {
        "rows": len(d) == 8760,
        "missing": not d[[6, 7, 8, 9, 13, 14, 15, 20, 21]].isna().any().any(),
        "tdb>=tdew": bool((tdb >= tdew - 0.05).all()),
        "rh": bool(rh.between(1, 100).all()),
        "solar>=0": bool((d[[13, 14, 15]] >= 0).all().all()),
        "ghi<=1400": bool((d[13] <= 1400).all()),
        "pressure": bool(pres.between(50_000, 110_000).all()),
    }
    return [k for k, ok in checks.items() if not ok]


def simulate(path):
    with tempfile.TemporaryDirectory() as out:
        subprocess.run([EPLUS, "-w", str(path), "-d", out, str(IDF)], capture_output=True, timeout=600)
        end = Path(out) / "eplusout.end"
        return end.exists() and "Completed Successfully" in end.read_text()


files = sorted(EPWDIR.glob("*.epw"))
assert len(files) == 293, len(files)
bad = {f.name: r for f in files if (r := ranges(f))}
print("range failures:", len(bad), dict(list(bad.items())[:5]), flush=True)
with ThreadPoolExecutor(6) as pool:
    ok = list(pool.map(simulate, files))
failed = [f.name for f, good in zip(files, ok) if not good]
print("EnergyPlus completed:", sum(ok), "/", len(files), "failed:", failed[:10])
