# Heatwave EPW files for Argentina (1981–2024)

Code of the article *A reproducible methodological workflow to generate heatwave-specific EPW
files for building performance simulation: application to 84 Argentine cities* (Barea, G.J. and
Ganem, C.).

The data (293 EPW files, hourly ERA5 series and event catalogues) are deposited in Mendeley Data
(DOI to be assigned).

## Requirements

- Python 3.14 with the packages in `requirements.txt`
- EnergyPlus 25.2 (scripts 43 and 58; set the path at the top of each script)
- To download ERA5 again: `cdsapi`, `xarray` and a Copernicus CDS key in `~/.cdsapirc`

## Input data

| Folder | Content | Source |
|--------|---------|--------|
| `Paper1_HW_Dataset_Argentina/data/processed/timeseries/` | `AR{id}_era5_hourly.parquet` | Mendeley deposit, or script 02b |
| `Paper1_HW_Dataset_Argentina/data/tmy_external/` | TMYx 2009–2023 files, one folder per city (see the `CITIES` list in script 43) | [climate.onebuilding.org](https://climate.onebuilding.org) (not redistributed here) |

## Run order

Run from the repository root, as `python Paper1_HW_Dataset_Argentina/code/<script>`.

The warm-season version of the article is derived from an all-months run, so the first block
is needed even though its outputs are not the published ones.

| Step | Script | Output |
|------|--------|--------|
| 1 | `02b_download_era5_by_city.py` (optional) | ERA5 series |
| 2 | `04_detect_heatwaves.py`, `05_classify_events.py` | All-months catalogue |
| 3 | `06_generate_epw.py`, `15_patch_epw_and_rename.py`, `20_fix_utc_to_art.py`, `21_fix_solar_decomposition.py` | All-months EPW files |
| 4 | `55_recalc_warm_season.py` | October–March catalogue (published) |
| 5 | `56_build_epw_v2.py` | 293 EPW files (published) |
| 6 | `57_build_results_v2.py` | Figures, metrics and simulations |
| 7 | `58_verify_epw_v2.py` | Range checks and EnergyPlus import of every EPW file |

`57_build_results_v2.py` runs scripts 07, 17, 19, 24, 25, 27, 34, 43, 44 and 47. Figure 1 comes
from `31_improve_fig1_map.py`, which downloads the boundaries it draws. The EnergyPlus models
are in `data/simulation/` (`42_build_IPV_scenarios.py` derives them from
`building_IPV_base.idf`).

In the catalogues, `ouzeau` is a legacy label for the compound P90 criterion; it is not the
Ouzeau et al. method.

## Licence

Code: MIT. Data and figures: CC BY 4.0. See `LICENSE`. Contains modified Copernicus Climate
Change Service information.
