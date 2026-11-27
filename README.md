> **Note on the data.** The datasets required to run this code (stake data, thermistor records, snow-cover series and model inputs) are **not stored in this GitHub repository**. They are archived on Zenodo together with this version of the code: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24591589.svg)](https://doi.org/10.5281/zenodo.24591589). Download the Zenodo archive and place the data in the folders described in Section 1 before running the model.

# PYDEB v1.0.1 — code and data for "Debris-driven ablation in the Horcones Superior Glacier, Central Andes of Argentina"

This package contains the exact code, input data and outputs used in

> Ghilardi Truffa, J. C., Ruiz, L., Fyffe, C., Pitte, P., Viale, M., Falaschi, D., and Toum, E.:
> Debris-driven ablation in the Horcones Superior Glacier, Central Andes of Argentina,
> *The Cryosphere* (revised version of EGUSPHERE-2026-5820), 2026.

**PYDEB** is a Python implementation of the DEB-Model of Reid and Brock (2010), in
the version of Fyffe et al. (2014) that couples the debris model to snow and
bare-ice modules. The package runs the model at the six ablation stakes of
Horcones Superior Glacier (Aconcagua, Central Andes of Argentina) and reproduces
every figure and table of the paper and its supplement.

- **Version:** 1.0.1, the version that produced the results of the revised manuscript.
- **Code license:** MIT (`LICENSE`).
- **Data license:** CC BY 4.0, except third-party data (`LICENSE-DATA`).
- **Language:** this README, the figure labels and the output column names of
  the model are in English. Code comments are in Spanish.

---

## 1. Quick start: run the model

```bash
conda env create -f environment.yml     # Python 3.10 and the packages used
conda activate pydeb
python scripts/PYDEB_rev1/DEBruncode.py
```

This runs PYDEB at the six sites from 22 February 2023 to 28 February 2026
(about 2 minutes) with the forcings in `datasets/forcings_v2/` and the
parameters in `scripts/PYDEB_rev1/config.py`. It writes to `outputs/pydeb_runs/`:

| File | Content |
|---|---|
| `outputs_<site>_2023_2026.csv` | Hourly model output (melt, surface temperature, energy fluxes, sublimation, debris temperatures) |
| `ablation_filled_<site>.csv` | Hourly ablation with forcing gaps filled; column `ablation_m_we` is the central estimate used in the paper |
| `plot_ALL_sites_cumulative_*.png` | Control figure: modelled cumulative ablation and stake readings at the six sites |

Run the whole script (not only some cells): `ablation_filled_<site>.csv` is
written in its last section. All paths are relative to the package folder, so
the scripts run from any working directory.

---

## 2. Package contents

```
Zenodo_PYDEB_v1_0_1/
├── README.md, LICENSE, LICENSE-DATA, environment.yml
├── scripts/
│   ├── PYDEB_rev1/        the model (entry point DEBruncode.py; all parameters in config.py)
│   └── *.py               forcings, field-derived parameters, calibration, experiments, figures and tables
├── datasets/              input data
└── outputs/               every result used in the paper, one folder per script
```

**The model** (`scripts/PYDEB_rev1/`)

| File | Role |
|---|---|
| `DEBruncode.py` | Runs the six sites; chooses snow, bare-ice or debris configuration every hour |
| `config.py` | Physical constants, model settings and site parameters (the only place where parameters are set) |
| `DEBmodel.py` | Energy balance at the debris surface and melt beneath debris (Reid and Brock, 2010) |
| `debristemp.py` | Heat conduction through the debris layer (Crank–Nicolson) |
| `CleanIceModel.py` | Energy balance and melt of bare-ice and snow surfaces |
| `H.py`, `Lat.py`, `Lup.py`, `P.py`, `G.py` | Sensible heat, latent heat, outgoing longwave, rain heat and conductive fluxes |
| `gapfill.py` | Gap filling of the daily ablation series |

---

## 3. Data

### 3.1 Ablation stakes — `datasets/ablation_stakes_v1.xlsx`

One sheet (`ablation_stakes`), one row per stake reading. Cumulative values are
counted from the installation of each stake.

| Column | Description |
|---|---|
| `site` | Site code: `4400_DC`, `4500_DC` (thick debris), `4500_T`, `4600_T` (thin debris), `4500_I`, `4600_I` (debris-free ice) |
| `valley` | Horcones or El Cuerno |
| `d_m`, `d_err_m` | Debris thickness and its uncertainty (m) |
| `h_cm`, `h_m` | Cumulative surface lowering at the stake (cm and m) |
| `h_m_err` | Uncertainty of `h_m` (m) |
| `cum_ablation_mweq` | Cumulative ablation (m w.e.) = `h_m` × 0.916 (ice density of 916 kg m⁻³) |
| `cum_ablation_err_mweq` | Uncertainty of the cumulative ablation (m w.e.) = `h_m_err` × 0.916 |
| `start_date`, `end_date` | Installation date and reading date |
| `day_diff` | Days between `start_date` and `end_date` |
| `year_interval` | Label of the reading (informative, not used by the code) |

### 3.2 Debris temperature records — `datasets/HOBO_HS_ALL.csv`

HOBO MX2201 Pendant thermistors (±0.5 °C) at the two thick-debris sites,
at 0, 10, 20, 30, 40 and 50 cm below the debris surface (debris thickness
0.53 m at 4400-DC and 0.68 m at 4500-DC). One row per record.

| Column | Description |
|---|---|
| `#` | Record number |
| `Fecha/hora (Argentina Standard Time)` | Timestamp, local time (UTC−3) |
| `temperature` | Temperature (°C) |
| `depth` | Depth below the debris surface (cm) |
| `site` | `4400-dc` or `4500-dc` |
| `date`, `time` | Date and time of the record |
| `id_sensor` | Logger serial number |

Records start on 20–23 February 2023 (installation). Sampling was every 30 min,
and every 5 min after the February 2024 revisit; the loggers are not
synchronised. The surface sensor recorded until 28 March 2024 at 4400-DC and
13 August 2024 at 4500-DC. The sensors were removed on 5 February 2025; later
records are not used.

### 3.3 Snow-cover series

The daily snow series of each site comes from ANDESMAG facies maps
(`datasets/andesmag/facies_map/`, Landsat and Sentinel-2) sampled within 50 m of
each stake (`datasets/andesmag/shapes/`). It is available in two forms:

- **Daily:** `outputs/snow_days_andesmag/serie_nieve_diaria.csv`, 1 January 2023
  to 1 March 2026. `snow_<site>` is 1 for snow-covered days and 0 otherwise.
  `conf_<site>` tells how the day was classified: `obs` (day with an ANDESMAG
  scene), `same` (between two scenes with the same state), `transition`
  (between two scenes with different states) or `edge` (before the first or
  after the last scene).
- **Hourly, as used by the model:** column `snow_presence` of the forcing files.

### 3.4 Model forcings — `datasets/forcings_v2/`

`met_data_<site>.csv` holds the hourly forcing of each site in local time (UTC−3).

| Column | Description |
|---|---|
| `date` | Hour (local time) |
| `t_a_k` | Air temperature (K) |
| `rh_a_per` | Air relative humidity (%) |
| `u_ms` | Wind speed (m s⁻¹) |
| `sdown_wm2` | Incoming shortwave radiation, corrected for topography (W m⁻²) |
| `ldown_wm2` | Incoming longwave radiation (W m⁻²) |
| `p_a_pa` | Air pressure (Pa) |
| `r_mm` | Liquid precipitation (mm h⁻¹) |
| `rh_sfc_per` | Relative humidity at the debris surface used for the latent heat flux, set equal to the air relative humidity (%) |
| `d_m` | Debris thickness (m) |
| `snow_presence` | Snow cover (1) or not (0) |

The folder also contains `gaps.csv` (forcing gaps by variable), `horizons.csv`
(horizon angle by azimuth for cast shadows) and `sources.csv` (station used for
each variable and hour).

### 3.5 Other inputs

| Data | Location |
|---|---|
| Automatic weather stations: AWS Mulas-C1 (`2.08 MUL hot.xlsx`), AWS Mulas-C2 (`2.08 MUL.xlsx`) and AWS Nido de Cóndores (`2.05 NID.xlsx`), sheet `hour` | `datasets/aws_series/` |
| Constants of the forcing reconstruction (lapse rates, Eqs. S1 and S2, station and site coordinates) | `datasets/aws_interpolation_parameters.csv` |
| UAV DEMs of February 2024 (five flights), used for z0 | `datasets/vant_2024/dem/` |
| Site and station elevations (m a.s.l., EGM2008) | `datasets/site_elevations_egm2008.csv` |
| ERA5-Land hourly wind extracted at the glacier | `datasets/era5_land/era5_land_viento_horcones.csv` |
| SRTM 30 m DEM, for cast shadows | `datasets/dem_hs_rsun_clip.tif` |

---

## 4. Reproducing the paper

`outputs/` already contains every result, so any step can be rerun on its own
(for example, only the figures). To regenerate everything, run the scripts in
this order. Scripts in the same step are independent of each other.

| Step | Script | What it does | Time |
|---|---|---|---|
| 1 | `forcings_PYDEB.py` | Hourly forcings of the six sites from the three AWS, and the snow series (writes `datasets/forcings_v2/`) | ~2 min |
| 2 | `thermal_conductivity.py` | Debris thermal conductivity k from the HOBO profiles (amplitude method; Horton et al., 1983) | seconds |
| 2 | `z0_DEMestimation.py` | Aerodynamic roughness length z0 from the UAV DEMs (Rounce et al., 2015) | seconds |
| 2 | `snow_days_andesmag.py` | Snow series with control plots and validation against the HOBO sensors | <1 min |
| 2 | `albedo_estimation.py` | Bare-ice albedo of 4500-I and 4600-I from Landsat and Sentinel-2 (uses the included reflectance cache; Google Earth Engine is only needed to download again) | <1 min |
| 3 | `sweep_parameters.py` | Calibration of k and z0 against the stakes (the adopted values are those in `config.py`) | hours |
| 4 | `PYDEB_rev1/DEBruncode.py` | Reference model run (Sect. 1 of this README) | ~2 min |
| 5 | `equifinality_ablation_effect.py` | Optimised versus measured parameters and their effect on ablation | ~1 min |
| 5 | `parameters_sensibility.py` | Sensitivity of ablation to z0 and k | ~25 min |
| 5 | `ostrem_curves.py` | Østrem curves with the equifinality band | ~40 min |
| 5 | `snow_uncertanty_effect.py` | Monte Carlo of the snow series and its effect on glacier ablation | ~45 min |
| 5 | `contrafacting_experiment_sublimation.py` | Counterfactual run without latent heat at the debris-free sites | <1 min |
| 5 | `AWS_reubication_effect.py` | Effect of the relocation of AWS Mulas on wind, compared with ERA5-Land | ~2 min |
| 6 | `tables_main_manuscript.py` | Tables 3 and 4 | seconds |
| 6 | `plots_main_manuscript.py` | Figs. 2–7; the analysis cell after each figure prints the numbers quoted in the text (Fig. 1 is skipped, see below) | ~1 min |
| 6 | `plots_supplementary.py` | Figs. S1–S4 and S6–S12 | <1 min |

Each script writes only to `outputs/<script name>/`, except `forcings_PYDEB.py`,
which writes the model inputs to `datasets/`. The scripts are organised as
Spyder cells (`# %%`); they can also be run as plain scripts.

The long scripts have a `FAST_TEST` option (small grids or few runs) to check
that they run. A fast test overwrites the outputs of that script, so run the
full version again before using them.

### Where each figure and table comes from

| Item | Script that draws it | Script that produces the data |
|---|---|---|
| Fig. 1 | Not reproduced (map layers not included) | — |
| Fig. 2 | `plots_main_manuscript.py` | `DEBruncode.py` |
| Fig. 3 | `plots_main_manuscript.py` | `DEBruncode.py` and the HOBO records |
| Figs. 4 and 5 | `plots_main_manuscript.py` | `DEBruncode.py` |
| Fig. 6 | `plots_main_manuscript.py` | `parameters_sensibility.py` |
| Fig. 7 | `plots_main_manuscript.py` | `ostrem_curves.py` |
| Table 3 | `tables_main_manuscript.py` | `config.py` |
| Table 4 | `tables_main_manuscript.py` | `equifinality_ablation_effect.py` |
| Figs. S1–S4 | `plots_supplementary.py` | `forcings_PYDEB.py` (cell 11) |
| Fig. S5 | `AWS_reubication_effect.py` | `AWS_reubication_effect.py` |
| Figs. S6–S8 | `plots_supplementary.py` | `snow_days_andesmag.py` |
| Fig. S9 | `plots_supplementary.py` | `snow_uncertanty_effect.py` |
| Fig. S10 | `plots_supplementary.py` | `snow_days_andesmag.py` |
| Fig. S11 | `plots_supplementary.py` | `snow_uncertanty_effect.py` |
| Fig. S12 | `plots_supplementary.py` | `z0_DEMestimation.py` |
| Table S4 | — | `sweep_parameters.py` (cell 4) |

Fig. 1 (location map) is not reproduced by this package, because its base
layers are third-party data that are not included (Section 6).
`plots_main_manuscript.py` skips Fig. 1 when `datasets/fig01_layers/` is missing
and draws all the other figures.

---

## 5. Model parameters

All constants and site parameters are in `scripts/PYDEB_rev1/config.py`. The
debris thermal conductivity k and the roughness length z0 of each site are the
values adopted by `sweep_parameters.py`: the combination with the lowest RMSE
among those that fall within the measurement error of every stake reading. Code
comments refer to internal decision codes (for example D19.3); they document
the development history and are not needed to run the code.

Sign convention: energy fluxes are positive towards the surface.

---

## 6. Data used in the paper but not included

- **Pléiades stereo DEM and orthoimage (March 2024).** Airbus Defence and Space
  imagery cannot be redistributed. It was used to check the field elevations
  and to derive the slope and aspect of each site (Table S2), which are fixed
  constants in `forcings_PYDEB.py`, and as the background of Fig. 1c.
- **Full UAV orthomosaics (3.4 GB), GNSS tracks and geoid grids.** Not included
  because of their size. The package includes the UAV DEMs, the 40 m
  orthomosaic windows used in Fig. S12 (`outputs/vant_2024_inputs/`) and the
  site elevations derived from GNSS (`datasets/site_elevations_egm2008.csv`).
- **ERA5-Land NetCDF files.** Only the wind series extracted at the glacier is
  included; the original files can be downloaded from the Copernicus Climate
  Data Store.
- **Map layers of Fig. 1:** Argentine glacier inventory (Inventario Nacional de
  Glaciares, IANIGLA), Chilean glacier inventory (IPG 2022, DGA), Mendoza River
  basin and Horcones Superior outlines, and Natural Earth country boundaries.

---

## 7. Data sources and licenses

| Data | Location | Source | License |
|---|---|---|---|
| AWS series, ablation stakes, HOBO temperatures, UAV DEMs and orthomosaic windows, site elevations | `datasets/`, `outputs/vant_2024_inputs/` | Authors (IANIGLA) | CC BY 4.0 |
| ANDESMAG facies maps and 50 m stake buffers | `datasets/andesmag/` | Authors, from Landsat and Sentinel-2 | CC BY 4.0 |
| Model forcings, parameters and outputs | `datasets/forcings_v2/`, `outputs/` | This work | CC BY 4.0 |
| ERA5-Land hourly wind | `datasets/era5_land/` | Copernicus Climate Change Service (C3S) Climate Data Store | Copernicus licence (attribution) |
| Geoid undulation in `site_elevations_egm2008.csv` | — | Copernicus DEM GLO-30 (© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA) | Copernicus DEM licence |
| SRTM 30 m DEM | `datasets/dem_hs_rsun_clip.tif` | SRTM (NASA) | Public domain |

---

## 8. References

- Fyffe, C. L., Reid, T. D., Brock, B. W., Kirkbride, M. P., Diolaiuti, G., Smiraglia, C., and Diotri, F.: A distributed energy-balance melt model of an alpine debris-covered glacier, J. Glaciol., 60, 587–602, https://doi.org/10.3189/2014JoG13J148, 2014.
- Horton, R., Wierenga, P. J., and Nielsen, D. R.: Evaluation of methods for determining the apparent thermal diffusivity of soil near the surface, Soil Sci. Soc. Am. J., 47, 25–32, https://doi.org/10.2136/sssaj1983.03615995004700010005x, 1983.
- Reid, T. D. and Brock, B. W.: An energy-balance model for debris-covered glaciers including heat conduction through the debris layer, J. Glaciol., 56, 903–916, https://doi.org/10.3189/002214310794457218, 2010.
- Rounce, D. R., Quincey, D. J., and McKinney, D. C.: Debris-covered glacier energy balance model for Imja–Lhotse Shar Glacier in the Everest region of Nepal, The Cryosphere, 9, 2295–2310, https://doi.org/10.5194/tc-9-2295-2015, 2015.
