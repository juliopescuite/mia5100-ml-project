# MIA5100 – Wildfire-ignition forecasting for Canada

```
+============================================================+
|                    University of Ottawa                    |
| MIA5100 - Foundations and Applications of Machine Learning |
+------------------------------------------------------------+
|                        Team Members                        |
+------------------------------------------------------------+
| Guilherme Soares Jardim                                    |
| Gustavo De Faro Orlando                                    |
| Julio Cesar Pescuite Goncalves Batista                     |
| Kulbir Singh                                               |
| Suyash Sinha                                               |
+============================================================+
```

> **Disclaimer:** this code was co-authored with [Claude Code](https://claude.com/claude-code)
> (Anthropic's AI coding assistant). The team reviewed, tested and is responsible for all of it.

**Goal:** for every ~10 km grid cell in Canada and every day of the fire season (April–October),
estimate the probability that a **new large wildfire (≥ 200 ha) starts** in that cell. The
model is a LightGBM gradient-boosted tree classifier trained on 2021–2025 fire starts,
daily weather, Fire Weather Index (FWI) observations and forest-fuel maps. A local web map
shows the forecast for a day or for a typical month. A second model with the same inputs
estimates the probability that a large fire starts in a cell **during the next 7 days**
(`wildfire_lgbm_next_7_days.joblib`); the web map offers it as a "Next 7 days" option.

---

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows (source .venv/bin/activate elsewhere)
pip install -e ".[convert]"                            # [convert] only to rebuild the CSVs

python -m modeling convert --delete-source             # 1. raw files -> CSV (already done here)
python -m modeling build-snowpack                      # 2. snowpack proxy states
python -m modeling train                               # 3. CV + holdout + comparison + final model (~6 min)
python -m modeling train --next-7-days                 # 3b. 7-day model -> models/wildfire_lgbm_next_7_days.joblib (~45 min)
python -m modeling score-grid                          # 4. climatology + per-area evaluation (~1 h)
python -m modeling predict --lat 56.7 --lon -111.4 --radius-km 75 --date 2025-07-15
python -m modeling predict --lat 56.7 --lon -111.4 --radius-km 75 --month 7
python -m modeling predict-areas                       # forecasts for 11 test areas
python -m webapp.server                                # map at http://127.0.0.1:8000
```

`train --next-7-days` builds `datasets/processed/training_table_next_7_days.csv` first if it does
not exist yet (most of the run time). You can build only the table with
`python -m modeling build-next-7-days`, and re-sample it with `--rebuild-table`. The map loads
both models; if the 7-day file is missing, its option is simply hidden.

More ERA5-Land months: `python -m modeling download 2026-09` (needs a free CDS account and `~/.cdsapirc`).

## Repository layout

```
pyproject.toml                       dependencies and the `wildfire` / `wildfire-webapp` commands
modeling/
  __main__.py                        command line (python -m modeling <command>)
  config.py, geo_utils.py            paths, grid, feature list; distance/probability helpers
  step1_data_preparation/            download, convert to CSV, clean and load each dataset
    era5land.py  cwfis.py  nfdb.py  scanfi.py  convert_datasets.py
  step2_feature_engineering/         weather + snowpack, FWI interpolation, fuel, history, sampling
    weather_features.py  snowpack.py  tabular_features.py  training_table.py
  step3_model_training/              LOYO cross-validation, holdout test, final fit, metrics
    train.py  metrics.py
  step4_model_prediction/            day/month forecasts, full-grid scoring, area runs
    predict.py  full_grid_scoring.py  area_predictions.py
webapp/                              server.py (HTTP), api.py (JSON), static/index.html (Leaflet map)
datasets/  models/  predictions/     data and outputs (git-ignored)
```

Model outputs in `models/`:

| File | Target | Trained on |
|---|---|---|
| `wildfire_lgbm.joblib` | a fire starts in the cell **that day** | 2021–2025 |
| `wildfire_lgbm_holdout.joblib` | same, used to score the 2025 holdout | 2021–2024 |
| `wildfire_lgbm_next_7_days.joblib` | a fire starts in the cell **in the next 7 days** | 2021–2025 |
| `wildfire_lgbm_holdout_next_7_days.joblib` | same, used to score the 2025 holdout | 2021–2024 |
| `reports/training_report.json`, `reports/training_report_next_7_days.json` | CV grid, holdout metrics, feature importance | – |

Python packages cannot start with a digit, so the numbered steps are named `step1_…` to `step4_…`.

---

## Datasets (all converted to CSV)

| Dataset | What it gives the model | File (CSV) |
|---|---|---|
| [NFDB](https://cwfis.cfs.nrcan.gc.ca/ha/nfdb) large-fire points | **Target**: where and when fires ≥ 200 ha started (1970–2025) | `fire_occurrence_nfdb/NFDB_point_large_fires.csv` |
| [CWFIS FWI stations](https://cwfis.cfs.nrcan.gc.ca/downloads/fwi_obs/) | Fire-danger codes FFMC, DMC, DC, ISI, BUI, FWI, DSR per station-day (2020-01 → 2025-08-31), 3,200 stations | `fire_weather_index_cwfis/cwfis_fwi2020sv3.0_ll.csv` (from parquet) |
| [ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land) | Gap-free 0.1° (~10 km) daily weather: noon temperature, RH, wind, soil moisture, 24 h rain (2021-01 → 2026-08) | `weather_era5land/csv/era5land_daily_YYYY_MM.csv` (69 months, from NetCDF) |
| [SCANFI](https://open.canada.ca/data/en/dataset/18e6a919-53fd-41ce-b4e2-44a9707c52dc) | Fuel: above-ground biomass, black-spruce share and forest cover, aggregated from 30 m to the ERA5 grid; also the Canada land mask | `forest_fuel_scanfi/scanfi_fuel_grid_era5land.csv` (from GeoTIFF) |

Together they cover the fire triangle: an ignition record, weather/fuel dryness and fuel.

**Conversion decisions** (`step1_data_preparation`)
* **ERA5-Land NetCDF → daily CSV**, one row per land cell per day. Every month was read back and
  compared with the NetCDF (differences ≤ CSV rounding) before the NetCDF was deleted. Formulas:
  K → °C (−273.15); RH from the Magnus formula `RH = 100·exp(aT_d/(b+T_d)) / exp(aT/(b+T))`;
  wind `|u,v|·3.6` km/h; 24 h rain = next day's 00 UTC accumulation × 1000 (m → mm), clipped at 0.
* **SCANFI 30 m GeoTIFF (10 GB) → ERA5-grid CSV.** A raw 30 m CSV would be ~21 billion rows,
  so the 480 m overview pixels are re-projected (Canada Lambert → WGS84) and averaged per
  0.1° cell (≈ 270 sub-pixels per cell). `forest_cover_pct` = share of sub-pixels with ≥ 10 t/ha.
  This grid matches the previous one with r = 0.97. The rasters are still in `datasets.zip`.
* **CWFIS parquet → CSV** with identical columns (verified row by row).
* **Derived files** in `datasets/processed/`: training table, month-start snowpack states and
  the monthly climatology.

**Cleaning:** prescribed burns and out-of-Canada points are removed from the NFDB, and duplicate
reports are merged. Fires without a month/day (24 % in 2022) only feed the history feature.
Missing FWI codes are **not** filled with 0 (that means "no danger"); out-of-range codes are
treated as missing.

## Feature engineering (`step2_feature_engineering`)

| Group | Features | Rationale |
|---|---|---|
| Same-day weather | `temp_c`, `rh_pct`, `wind_kmh`, `precip_mm`, `soil_moisture` | Direct drivers of drying and ignition |
| Dryness | `vpd_kpa` = e_s(T)·(1 − RH/100), e_s = 0.6108·exp(17.27T/(T+237.3)) | Air's drying power in one number |
| Antecedent | `precip_7d`, `precip_30d`, `dry_days_14`, `temp_7d_mean`, `rh_7d_mean`, `soil_moisture_anom_30d` | Fires depend on accumulated dryness (cumulative-sum windows, look back only) |
| FWI system | `ffmc`, `dmc`, `dc`, `isi`, `bui`, `fwi`, `dsr` + `fwi_station_km` | Operational fuel-moisture codes, IDW of the 3 nearest stations (w = 1/d², ≤ 200 km) |
| Fuel | `biomass`, `black_spruce_pct` | Fuel load and the most flammable boreal conifer |
| History | `hist_fires_50km` (fires/yr within 50 km, 1970–2020 only) | Ignition climatology (lightning, people); no leakage into 2021+ labels |
| Place / season | `lat`, `lon`, `doy_sin`, `doy_cos` | Regional regimes; cyclic day of year |

**New candidates tested:** a degree-day **snowpack proxy** `snow_swe_mm` (snowfall if T_noon ≤ 2 °C,
melt 3 mm per °C above 3 °C; the downloaded ERA5-Land has no snow variable) and `forest_cover_pct`.
Seed-averaged CV shows they **do not improve** skill (snow overlaps with temperature and season),
so the model keeps the 27 inputs above. Both are still shown on the map.

## Model and training (`step3_model_training`)

**Why LightGBM:** the data is tabular, mixed-scale and full of missing values (FWI far from
stations, after Aug 2025). Fire behaviour is threshold-driven ("FFMC > 85 *and* wind > 20 km/h").
Boosted trees need no scaling, learn interactions and route NaNs natively, and they train on
400 k rows in seconds on a laptop. Boosted trees also match or beat deep nets on tabular
benchmarks (Grinsztajn et al., 2022), and gain/SHAP importances keep the model explainable.

* **Unit:** one (cell, day), April–October 2021–2025, Canadian land cells only (SCANFI footprint).
* **Imbalance:** ~1 fire per 100 000 cell-days. Keep all 2,901 fire cell-days plus 0.3 % of
  the rest → 436,234 rows. The sampling is undone exactly with
  `logit(p_true) = logit(p) + ln(0.003)`. Platt scaling was also tried, but it over-predicted
  the 2025 holdout 5× (the 1/0.003 weights make it chase a few extreme negatives), so it was dropped.
* **Validation by time, never random:** leave-one-year-out (LOYO) CV on 2021–2024 for model
  selection, each fold averaged over 3 seeds (seed noise ≈ ±0.01 PR-AUC, the same size as the
  differences between configurations). 2025 is a fully unseen **holdout season**.
* **Grid searched:** 3 feature sets × 3 regularisation levels. **Selected:** the 27 features
  above, `num_leaves 15`, `min_child_samples 200`, `colsample 0.7`, `reg_lambda 5`, learning
  rate 0.03, 126 trees (median early-stopping point); LOYO PR-AUC 0.121. The final model is
  refit on 2021–2025.

---

## Results: previous model (v1) vs this model (v2)

v1 was trained on one season (Apr–Jul 2025, 384 fires) with `num_leaves 31`. Both models are
scored on **exactly the same rows** (2025-07-24 → 08-31, 122 fires). Neither saw these days in
training.

| Metric (same validation rows) | v1 | **v2** | FWI-only baseline |
|---|---|---|---|
| PR-AUC (average precision) | 0.085 (95 % CI 0.061–0.128) | **0.119** (0.085–0.170) | 0.035 |
| ROC-AUC | 0.902 | **0.932** | 0.821 |
| Recall in top 10 % of cell-days | 70 % | **83 %** | – |
| Brier skill score | 0.034 | **0.065** | – |
| F1 at its best threshold (precision / recall) | 0.16 (0.14 / 0.19) | **0.19** (0.13 / 0.36) | – |
| Expected / observed fires (calibration) | 62 / 122 = **0.51** | 122 / 122 = **1.00** | – |

**Over/under-fitting (train vs unseen data):**

| | Train PR-AUC | Unseen PR-AUC | Train ROC-AUC | Unseen ROC-AUC | Verdict |
|---|---|---|---|---|---|
| v1 (validation window) | 0.993 | 0.085 | 1.000 | 0.902 | strong over-fitting (memorised 384 fires) |
| v2 (2021–24 → 2025 holdout) | 0.251 | 0.090 (CI 0.078–0.105) | 0.959 | 0.943 | small gap, no under-fitting |

v2 on the whole **2025 holdout season** (521 fires): ROC-AUC 0.943, PR-AUC 0.090 (15× the
0.006 no-skill rate and 2.5× FWI alone), top 10 % of cell-days capture **83 %** of fires, and
the model expects **563** fires for 521 observed (ratio 1.08).

**What changed and why it helped:** 5× more fires (2,901 over five seasons instead of 384 in
one), stronger regularisation (shallower, better-supported leaves), selection by
leave-one-year-out instead of a 5-week window, and an exact probability correction. The
model is now well calibrated, so `P(at least one fire)` can be read as a probability, not just
a relative risk. Accuracy stays uninformative (always "no fire" scores 99.4 %); use PR-AUC,
recall@top-k and calibration.

**Feature importance (gain, final model):** DMC 31 %, temperature 13 %, fire history 13 %,
VPD 8 %, 7-day RH 5 %, season 5 %. Medium-term fuel dryness and atmospheric dryness dominate,
followed by where fires historically start, which matches fire science.

### Prediction across areas (real, un-sampled population)

`score-grid` runs the holdout model on **every** Canadian cell-day (≈ 4 M per month) inside a
150 km radius of 11 fire-prone towns: in-sample 2021–2024 vs unseen 2025.

| Area (150 km) | Fires 2021–24 | Exp/obs 2021–24 | ROC-AUC 2021–24 | Fires 2025 | Exp/obs 2025 | ROC-AUC 2025 |
|---|---|---|---|---|---|---|
| Whitehorse, YT | 10 | 1.31 | 0.977 | 7 | 0.34 | 0.912 |
| Prince George, BC | 33 | 0.93 | 0.959 | 3 | 1.45 | 0.999 |
| Kelowna, BC | 64 | 1.11 | 0.907 | 6 | 2.26 | 0.725 |
| Yellowknife, NT | 21 | 1.78 | 0.917 | 5 | 1.84 | 0.930 |
| Fort McMurray, AB | 59 | 0.84 | 0.928 | 15 | 0.79 | 0.786 |
| La Ronge, SK | 113 | 0.79 | 0.935 | 30 | 1.14 | 0.855 |
| Thompson, MB | 35 | 0.77 | 0.934 | 24 | 0.53 | 0.875 |
| Red Lake, ON | 42 | 0.69 | 0.942 | 14 | 0.87 | 0.897 |
| Chibougamau, QC | 26 | 0.96 | 0.984 | 0 | – | – |
| Labrador City, NL | 18 | 0.50 | 0.967 | 1 | 2.04 | 0.956 |
| Halifax, NS | 1 | 1.25 | 0.998 | 2 | 0.32 | 0.767 |
| **All of Canada** | 2380 | 0.97 | 0.959 | 521 | 1.09 | 0.942 |

Canada-wide on 29 M unseen 2025 cell-days the model ranks fires at ROC-AUC 0.942 (in-sample 0.959) and expects 566 fires for 521 observed. The in/out-of-sample gap is small, so the model generalises across years. Per area, calibration swings between ~0.3× and ~2× in 2025 because most areas have fewer than 15 fires: a single season and area is a very small sample. Kelowna (human-caused interface fires) and Fort McMurray rank worst; northern boreal areas rank best. `python -m modeling predict-areas` also writes each area's day forecasts for mid-May to mid-August 2025 to `predictions/` (plus `area_predictions_summary.csv` with the fires actually observed).

---

## 7-day forecast model (`python -m modeling train --next-7-days`)

**Target `fire-next-7-days`:** for a cell and a prediction date *d*, the label is 1 if at least one
NFDB large fire starts in **the same cell** on any day from *d* + 1 to *d* + 7. The inputs are the
same 27 features as the daily model, all measured on day *d*, so the model uses only information
available when the forecast is made. Prediction dates stop 7 days before the last NFDB fire
(2025-09-21), so every label covers a full week.

**What changes compared with the daily model** (`training_table.py`, `train.py`):
* **Sampling:** the same 0.3 % negative rate and the same `ln(0.003)` correction. One fire marks up
  to 7 prediction dates as positive, so the table has 20,163 positives in 437,181 rows (about 5 %),
  compared with 2,901 positives in the daily table.
* **Forward validation instead of LOYO.** Labels look a week ahead, so each fold trains only on
  years before the test year, with a 7-day gap (folds 2022, 2023, 2024). The 2025 holdout model
  is also trained only on dates at least 7 days before the first 2025 test day. Only the 27-feature
  set is searched (3 regularisation levels, one seed).
* **Selected:** `regularised` parameters (as for the daily model), 58 trees; mean forward-CV
  PR-AUC 0.311 (2022: 0.239, 2023: 0.326, 2024: 0.369). All three parameter sets were within 0.004.

**2025 holdout** (2025-04-01 → 09-21, 74,139 sampled rows, 3,637 positives):

| Metric | Train (2021–24) | **Holdout 2025** | FWI-only baseline (2025) |
|---|---|---|---|
| PR-AUC | 0.455 | **0.273** | 0.136 |
| ROC-AUC | 0.930 | **0.893** | 0.800 |
| Recall in top 10 % of rows | 69 % | **53 %** | – |
| Brier skill score | 0.248 | **0.147** | – |
| Expected / observed positives | 0.92 | **1.01** | – |

**Feature importance (gain):** DMC 33 %, fire history 20 %, 7-day RH 11 %, season (sin + cos) 18 %,
VPD 5 %. Compared with the daily model, same-day temperature matters less and slower signals
(fuel dryness, climatology, season) matter more, as expected when the forecast looks a week ahead.

**Reading the numbers:** the base rate is about 5 % of the sampled rows instead of 0.6 %, so its
PR-AUC cannot be compared directly with the daily model's. The useful comparison is against FWI
alone (2× better PR-AUC). Calibration on 2025 is close to 1, so `P(at least one fire in 7 days)`
can be read as a probability. The model uses weather on day *d* only and no weather forecast, so
skill drops for fires driven by weather changes later in the week. The train/holdout gap
(0.455 → 0.273) is larger than for the daily model, because consecutive positive days of the
same fire are correlated. `score-grid` and `predict-areas` still use the daily model.

---

## Web map (`python -m webapp.server`)

* **Three forecast options:** **a specific day** (daily model, `wildfire_lgbm.joblib`),
  **next 7 days** (`wildfire_lgbm_next_7_days.joblib`: the chance that a fire starts in the 7 days
  after the chosen date, using that date's conditions; legend and tooltips say "next 7 days") and
  **a typical month**. Override the files with `--model` / `--next-7-days-model`.
* **Forecast for a specific day** (actual ERA5-Land weather and station FWI) **or a typical
  month** (mean of the model's daily probabilities over 2021–2025 for that month, not a
  prediction from averaged weather).
* **Usual weather:** the area's average conditions for the month are shown, and in day mode
  compared with the selected day (red = riskier than usual), with the usual number of large fires.
* **Layers:** fire-risk cells; CWFIS **weather stations** (icons with that day's FWI codes);
  **snow cover** (dashed outlines plus a ❄ gauge with the share of snowy cells and mean SWE);
  **fuel/biomass** (green shading plus 🌲 icons on the heaviest-fuel cells).
* API: `/api/info`, `/api/predict?lat&lon&radius_km&date=YYYY-MM-DD[&days=1|7]` or `…&month=1-12`.

### Screenshots

Captured from the live map (`python -m webapp.server`). Files are in
[`docs/screenshots/`](docs/screenshots/).

#### Forecast for a specific day (daily model)

| Lytton, BC, 2021-06-30 (heat dome), 100 km | Kelowna, BC, 2023-08-17, 100 km |
|---|---|
| ![Day forecast, Lytton 2021-06-30](docs/screenshots/01_day_lytton_2021-06-30.png) | ![Day forecast, Kelowna 2023-08-17](docs/screenshots/02_day_kelowna_2023-08-17.png) |
| 30.6% chance of a new large fire that day; two fires (83.7k ha and 7.5k ha) did start. Snow outlines and the ❄ gauge mark the snowy peaks. | 7.9% for the day; the 733 ha fire that started 5 km from the point is shown as a ★. The table compares the day's weather with a usual August. |

#### Next 7 days (7-day model)

| Kelowna, BC, issued 2023-08-15, 100 km | Yellowknife, NT, issued 2023-08-10, 200 km |
|---|---|
| ![7-day forecast, Kelowna 2023-08-15](docs/screenshots/03_week_kelowna_2023-08-15.png) | ![7-day forecast, Yellowknife 2023-08-10](docs/screenshots/04_week_yellowknife_2023-08-10.png) |
| 31.6% for Aug 16–22; three large fires (373 ha to 2.0k ha) started in that window. The calendar and hint show the 7 days covered. | 48.0% for Aug 11–17 over a 200 km radius; no large fire started, which shows a false alarm. |

#### A typical month (mean of daily probabilities, 2021–2025)

| Chibougamau, QC, June, 200 km | Fort Nelson, BC, May, 200 km |
|---|---|
| ![Monthly forecast, Chibougamau June](docs/screenshots/05_month_chibougamau_june.png) | ![Monthly forecast, Fort Nelson May](docs/screenshots/06_month_fort_nelson_may.png) |
| 16.3% on a typical June day; the ★ are the June fires of 2021 onward (the 2023 Quebec fires). | 7.1% on a typical May day; snow still covers the Rockies to the west (hatched cells, ❄ 20%). |

#### Observed large fires (NFDB ★ layer)

Risk and snow layers turned off; large stars are fires ≥ 10,000 ha, and the tooltip gives name,
size, start date, cause and distance.

| Chibougamau, QC, June | Fort Nelson, BC, May |
|---|---|
| ![Large fires near Chibougamau](docs/screenshots/07_large_fires_chibougamau_june.png) | ![Large fires near Fort Nelson](docs/screenshots/08_large_fires_fort_nelson_may.png) |
| 143.8k ha lightning fire that started on 2023-06-02, 193 km from the point. | 2023 Donnie Creek fire: 619.1k ha, started 2023-05-12, the largest recorded wildfire in BC. |

#### Forest fuel (SCANFI biomass layer)

Green shading by above-ground biomass (t/ha); 🌲 marks the heaviest-fuel cells.

| La Ronge, SK, 150 km | Prince George, BC, 150 km |
|---|---|
| ![Fuel layer near La Ronge](docs/screenshots/09_fuel_la_ronge.png) | ![Fuel layer near Prince George](docs/screenshots/10_fuel_prince_george.png) |
| Light boreal fuel (mean 22 t/ha), mostly on the Canadian Shield. | Heavy fuel (mean 120 t/ha); the tooltip shows a cell with 207 t/ha and 95% forest cover. |

## Limitations and next steps

* **FWI ends 2025-08-31.** Later dates rely on weather and fuel only (the page warns about it).
  Computing FWI directly from ERA5-Land would remove this gap.
* **Large fires only**, and NFDB lags a season; 2026 has weather but no labels yet.
* **Snow is a proxy.** Downloading ERA5-Land `snow_depth_water_equivalent` would replace it.
* **Year-to-year variance is large** (LOYO PR-AUC 0.06–0.18), so five seasons are still few;
  lightning density, roads/population and terrain are the most promising extra inputs.
