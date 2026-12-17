"""
20_fix_utc_to_art.py
=====================
Bug B4 fix: EPW data rows were written in UTC instead of local Argentine time
(ART = UTC-3). Fixes all 291 EPW files by circularly shifting the meteorological
data 3 positions to the left, which converts UTC→ART without changing the
year/month/day/hour labels (the time skeleton stays correct; only the met values
move to the right time slot).

Strategy:
  - Read each EPW; separate 8-line header from 8760 data rows.
  - Split each data row at the 5th comma → (time_label, met_fields).
  - Circular-shift only the met_fields array left by 3 positions.
  - Write back: time_labels[i] + met_shifted[i] for each row.

This ensures that:
  - EPW hour 1 (local ART 00:00) now contains the data that was at UTC 03:00 ✓
  - The diurnal temperature peak aligns with true local solar noon ✓
  - TMYx diurnal profiles and ERA5 baseline profiles are now in phase ✓

After fix: re-run fig19_enhanced_tmy_comparison.py to verify alignment.
"""
from __future__ import annotations
import logging, sys
from pathlib import Path
from collections import deque

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s", stream=sys.stdout)
log = logging.getLogger(__name__)

ROOT   = Path(__file__).resolve().parents[2]
PAPER  = ROOT / "Paper1_HW_Dataset_Argentina"
EPWDIR = PAPER / "data" / "epw"

SHIFT = 3   # hours: UTC → ART (UTC-3)


def fix_one(epw_path: Path) -> bool:
    """Apply UTC→ART time shift to one EPW file. Returns True on success."""
    try:
        content = epw_path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        log.error("Cannot read %s: %s", epw_path.name, e)
        return False

    lines = content.splitlines()
    if len(lines) < 8 + 8760:
        log.warning("%s: unexpected line count %d", epw_path.name, len(lines))
        return False

    header = lines[:8]
    data   = lines[8:]

    # Split each data row into (time_prefix, met_suffix) at the 5th comma
    # EPW format: Year,Month,Day,Hour,Minute,<flags and data...>
    # Fields 0-4: Year, Month, Day, Hour, Minute
    # Field 5+:   flags + 35 met variables
    # We split at position 5 to keep Year,Month,Day,Hour,Minute unchanged
    time_labels = []
    met_fields  = []
    for i, line in enumerate(data):
        if not line.strip():
            time_labels.append(line)
            met_fields.append("")
            continue
        parts = line.split(",", 5)   # max 6 parts → ['Y','M','D','H','Min','rest...']
        if len(parts) < 6:
            # Malformed row — keep as-is
            time_labels.append(line)
            met_fields.append(None)
            continue
        time_labels.append(",".join(parts[:5]))  # Year,Month,Day,Hour,Minute
        met_fields.append(parts[5])               # flags + all met variables

    # Validate
    valid = [m for m in met_fields if m is not None and m != ""]
    if len(valid) < 8760:
        log.warning("%s: only %d valid data rows (expected 8760) — skipping",
                    epw_path.name, len(valid))
        return False

    # Circular shift met_fields left by SHIFT positions
    # Left shift by 3: new[i] = old[i+3]  (old[8758] → new[8755] etc.)
    dq = deque(met_fields)
    dq.rotate(-SHIFT)
    met_shifted = list(dq)

    # Reconstruct output lines
    out_lines = header[:]
    for tlbl, mfld in zip(time_labels, met_shifted):
        if mfld is None:
            out_lines.append(tlbl)  # malformed row kept as-is
        elif mfld == "" and tlbl == "":
            out_lines.append("")
        else:
            out_lines.append(f"{tlbl},{mfld}")

    try:
        epw_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    except Exception as e:
        log.error("Cannot write %s: %s", epw_path.name, e)
        return False

    return True


def main() -> None:
    epw_files = sorted(EPWDIR.glob("*.epw"))
    log.info("Found %d EPW files to fix", len(epw_files))

    ok = 0
    err = 0
    for epw in epw_files:
        if fix_one(epw):
            ok += 1
        else:
            err += 1

    log.info("Done. Fixed: %d | Errors: %d", ok, err)

    # Quick sanity check: verify peak hour in AR026 cat4 moved to ~hour 16
    check = list(EPWDIR.glob("AR026*cat4*.epw"))
    if check:
        import pandas as pd
        rows = []
        with open(check[0], encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i < 8: continue
                p = line.strip().split(",")
                if len(p) < 7: continue
                try:
                    rows.append((int(p[0]), int(p[1]), int(p[2]),
                                  int(p[3]), float(p[6])))
                except: continue
        df = pd.DataFrame(rows, columns=["year","month","day","hour","drybulb"])
        ev_years = [y for y in df["year"].unique() if y != 2001]
        if ev_years:
            peak = df[df["year"]==ev_years[0]].groupby("hour")["drybulb"].mean().idxmax()
            log.info("Post-fix sanity: AR026 cat4 event peak hour = %d (expected ~16)", peak)


if __name__ == "__main__":
    main()
