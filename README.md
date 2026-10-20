# mia5100-ml-project

MIA 5100 Machine Learning — Project

**Goal:** estimate, for every ~10 km grid cell in Canada and for every day of the fire
season, the probability that a **new wildfire starts** in that cell. The model is a
LightGBM gradient-boosted tree classifier. It is trained on historical fire starts,
daily weather, Fire Weather Index (FWI) observations and fuel/forest maps.

Once trained, you can query the model with a point (lat/lon), a radius and a date. It
returns a probability for every grid cell inside that circle and for "at least one new
fire in the area".

---

## Contents

1. [Repository layout](#repository-layout)
2. [Datasets and why they were chosen](#datasets-and-why-they-were-chosen)
3. [Data cleaning and preparation](#data-cleaning-and-preparation)
4. [Feature engineering](#feature-engineering)
5. [Model: why LightGBM](#model-why-lightgbm)
6. [Running the sample code](#running-the-sample-code)
7. [Model fitting and performance](#model-fitting-and-performance)
8. [Limitations and next steps](#limitations-and-next-steps)

---

## Repository layout

```
converters/
  era5land_to_csv.py          download ERA5-Land from Copernicus CDS -> NetCDF -> daily CSV
  scanfi_data_converter.py    aggregate a SCANFI 30 m raster to ~10 km
data_exploration/             first-look scripts for CWFIS and NFDB
datasets/
  fire_occurrence_nfdb/        NFDB_point_large_fires.csv          fire starts (target)
  fire_weather_index_cwfis/    cwfis_fwi2020sv3.0_ll.parquet       station FWI indices
  weather_era5land/netcdf/     era5land_2025_03.nc … 2025_10.nc    gridded daily weather
  forest_fuel_scanfi/          SCANFI_*_2025_v2_*.tif (+ .tif.ovr) fuel / forest rasters
  processed/                   static_fuel_grid.parquet            created by `build-static`
modeling/
  wildfire_lgbm.py            command-line entry point: build-static / train / predict
  common.py                   paths, constants, shared helpers
  data_preparation.py         dataset loading/cleaning, fuel grid, training-table sampling
  features.py                 weather, FWI, fuel, fire-history and calendar features
  training.py                 model fit and evaluation
  prediction.py               per-cell probabilities around a point
models/                       trained model (created by `train`)
predictions/                  per-cell prediction CSVs (created by `predict`)
sample_colabs/                course notebooks (ensembles, trees, imbalanced data)
webapp/
  server.py                   local map UI for `predict` (python -m webapp.server)
  api.py                      loads the model once, returns predictions as JSON
  static/index.html           Leaflet map page served by server.py
```

---

## Datasets and why they were chosen

Predicting where and when a fire starts needs four kinds of information:

| Question the model must answer | Dataset that answers it |
|---|---|
| **Where and when did fires actually start?** (the label) | Canadian National Fire Database (NFDB) |
| **How dry is the fuel right now?** (fire-danger science) | CWFIS Fire Weather Index station data |
| **What is the weather everywhere, every day?** (gap-free gridded drivers) | ERA5-Land reanalysis |
| **Is there anything to burn, and how flammable is it?** (fuel) | SCANFI forest inventory maps |

All four are free, open, official sources, documented and still maintained. Together they
cover the fire triangle: an ignition record, weather and fuel.

### 1. Canadian National Fire Database (NFDB): the target

* **Page:** <https://cwfis.cfs.nrcan.gc.ca/ha/nfdb>
* **Fire points (all fires), CSV:** <https://cwfis.cfs.nrcan.gc.ca/downloads/nfdb/fire_pnt/current_version/NFDB_point_txt.zip>
* **Fire points (large fires ≥ 200 ha), CSV:** <https://cwfis.cfs.nrcan.gc.ca/downloads/nfdb/fire_pnt/current_version/NFDB_point_large_fires_txt.zip>
* **Fire points, shapefile:** <https://cwfis.cfs.nrcan.gc.ca/downloads/nfdb/fire_pnt/current_version/NFDB_point_shp.zip>
* **Fire polygons (burned areas):** <https://cwfis.cfs.nrcan.gc.ca/downloads/nfdb/fire_poly/current_version/NFDB_poly.zip>
* **Documentation:** <https://cwfis.cfs.nrcan.gc.ca/downloads/nfdb/fire_poly/current_version/NFDB_documentation_EN.pdf>
* **Download folder:** <https://cwfis.cfs.nrcan.gc.ca/downloads/nfdb/fire_pnt/current_version/>
* **Local file:** `datasets/fire_occurrence_nfdb/NFDB_point_large_fires.csv`

**Why:** the NFDB is the authoritative national record of wildfires. Every provincial,
territorial and Parks Canada agency contributes to it. Each record has an ignition location
(`latitude`, `longitude`), a start date (`year`, `month`, `day`), a size (`size_ha`), a cause
(`cause`: N = natural/lightning, H = human, U = unknown) and the reporting agency. These are
exactly the fields needed to build a "did a fire start in this cell on this day" label. No
other Canadian source covers the whole country back to the 1970s.

**Note on the local copy:** the CSV in this repo has 10,000 rows from 1970–2025, and every
fire in it is ≥ 200 ha, so it looks like an extract of the *large fires* file. The model
trained on it therefore predicts **large-fire starts**. To predict all ignitions, swap in
`NFDB_point_txt.zip`. Large fires are a small share of all fires but cause most of the area
burned, so they are also a useful target on their own.

### 2. CWFIS Fire Weather Index (FWI) station observations: fire-danger indices

* **CWFIS Datamart (landing page):** <https://cwfis.cfs.nrcan.gc.ca/datamart>
* **FWI observation download folder:** <https://cwfis.cfs.nrcan.gc.ca/downloads/fwi_obs/>
* **File used (2020s, with lat/lon):** <https://cwfis.cfs.nrcan.gc.ca/downloads/fwi_obs/cwfis_fwi2020sv3.0_ll.csv.bz2>
* **Earlier decades:** e.g. [`cwfis_fwi2010sv3.0_ll.csv.bz2`](https://cwfis.cfs.nrcan.gc.ca/downloads/fwi_obs/cwfis_fwi2010sv3.0_ll.csv.bz2), [`cwfis_fwi2000sv3.0_ll.csv.bz2`](https://cwfis.cfs.nrcan.gc.ca/downloads/fwi_obs/cwfis_fwi2000sv3.0_ll.csv.bz2)
* **Station list / metadata:** <https://cwfis.cfs.nrcan.gc.ca/downloads/fwi_obs/WeatherStations_CWFIS_export.xml>
* **Readme:** <https://cwfis.cfs.nrcan.gc.ca/downloads/fwi_obs/readme.txt>
* **Local file:** `datasets/fire_weather_index_cwfis/cwfis_fwi2020sv3.0_ll.parquet`
  (the CSV converted to Parquet; 3.5 M station-days, 2,375 stations, 2020-01-01 → 2025-08-31)

**Why:** the Canadian Forest Fire Weather Index System is the operational fire-danger
standard in Canada. Its moisture codes are physically based fuel-moisture models that
integrate weather over different time scales:

* **FFMC** (Fine Fuel Moisture Code): surface litter, which reacts within hours. It drives ignition.
* **DMC** (Duff Moisture Code): loosely compacted organic layer, about 2 weeks of memory.
* **DC** (Drought Code): deep organic layer, months of memory.
* **ISI, BUI, FWI, DSR**: combined spread, fuel availability and intensity indices.

These indices hold decades of fire-science knowledge, which makes them strong ready-made
features. The station file also has raw noon weather (`temp`, `rh`, `ws`, `precip`), which is
useful for cross-checking ERA5-Land.

### 3. ERA5-Land hourly reanalysis (Copernicus): gridded daily weather

* **Dataset page:** <https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land>
* **DOI:** <https://doi.org/10.24381/cds.e2161bac>
* **API setup (needed by `converters/era5land_to_csv.py`):** <https://cds.climate.copernicus.eu/how-to-api>
* **Local files:** `datasets/weather_era5land/netcdf/era5land_2025_03.nc … era5land_2025_10.nc`
  (Canada bounding box, 00 and 18 UTC; the 2025 fire season plus March as look-back)

**Why:** fire stations are sparse, especially in the north, and their records have gaps.
ERA5-Land gives a **complete, consistent 0.1° grid (≈ 9–11 km)** for every day since 1950.
That grid is the "daily 10 km grid" the model predicts on. It covers temperature, dew point
(converted to RH), wind, precipitation and **top-layer soil moisture**, which FWI stations do
not measure. It is free, has a Python API (`cdsapi`), and the converter in this repo already
produces exactly the variables used here.

### 4. SCANFI: Spatialized CAnadian National Forest Inventory (fuel)

* **Catalogue record (open.canada.ca):** <https://open.canada.ca/data/en/dataset/18e6a919-53fd-41ce-b4e2-44a9707c52dc>
* **SCANFI v2 download folder (1985–2025, 5-year steps):** <https://www.download-telecharger.services.geo.ca/pub/nrcan_rncan/Forests_Foret/SCANFI/v2/>
* **Files used (in that folder):** `SCANFI_att_biomass_2025_v2_20260119.tif` (+ `.tif.ovr`),
  `SCANFI_spsCC_blackSpruce_2025_v2_20260119.tif` (+ `.tif.ovr`). The large `.tif` files may
  refuse scripted downloads (HTTP 403), so download them in a browser.
* **Readme:** <https://www.download-telecharger.services.geo.ca/pub/nrcan_rncan/Forests_Foret/SCANFI/v2/_SCANFI_v2_read_me.txt>
* **Local files:** `datasets/forest_fuel_scanfi/`

**Why:** weather alone cannot tell a dry spruce forest from a dry parking lot. SCANFI gives
wall-to-wall 30 m maps of Canada's forest attributes:

* **Above-ground biomass** (t/ha) is a proxy for fuel load.
* **Black spruce crown-cover %** matters because black spruce is the most flammable,
  crown-fire-prone conifer in the boreal forest (FBP fuel type C-2).

SCANFI also only covers Canada, so its valid-data footprint doubles as a **Canada land
mask**. That mask removes US and Greenland cells from the ERA5 bounding box, where NFDB has
no records and every cell would otherwise be a false "no fire".

> **Tip:** download the `.tif.ovr` overview files next to the `.tif`. Without them,
> aggregating to 10 km reads all ~21 billion pixels. With them, it takes under a second.

### Temporal overlap

| Dataset | Coverage in this repo |
|---|---|
| NFDB (target) | 1970 – 2025 |
| CWFIS FWI stations | 2020-01-01 – 2025-08-31 |
| ERA5-Land | 2025-03 – 2025-10 (more via the converter) |
| SCANFI | 2025 snapshot (v2 has 1985–2025 every 5 years) |

All four overlap in **April – August 2025**, which is the default training window. Download
ERA5-Land for 2020–2024 to train on several seasons (see [next steps](#limitations-and-next-steps)).

---

## Data cleaning and preparation

### NFDB (fire starts)

1. **Drop records with no usable date.** About 5 % have `month = 0` / `day = 0`. They can still be
   used for the fire-history feature, but not as daily labels.
2. **Drop prescribed burns** (`prescribed == "PB"`). They are planned, not wildfire ignitions.
3. **Validate coordinates**: drop missing lat/lon and points outside the Canada bounding box.
4. **De-duplicate** on (lat, lon, date). Agencies sometimes report the same fire twice (for
   example a provincial record and a Parks Canada record).
5. **Snap each fire to its ERA5-Land grid cell** (nearest 0.1° node). Multiple fires in the same
   cell on the same day become a single positive (the target is "≥ 1 new fire").
6. Optional: train separate models by `cause` (lightning vs human). The drivers differ:
   lightning fires follow dry thunderstorms, human fires follow roads and population.

### CWFIS FWI stations

1. **Do not fill missing FWI values with 0.** `data_exploration/CWFisDatasetExploration.py`
   currently does `fillna(0)`, but 0 means "no fire danger". That injects false, very
   confident information. Drop station-days with missing indices and let neighbouring
   stations fill the gap (rows with `calcstatus = -3` have NaN indices in this file).
2. Parse `rep_date` to a calendar date and de-duplicate (date, station location).
3. Sanity-check ranges: FFMC 0–101, RH 0–100, precip ≥ 0, DC/DMC ≥ 0. Treat impossible values
   as missing.
4. **Map stations onto the grid** by inverse-distance weighting (IDW) of the 3 nearest
   stations reporting that day, capped at 200 km. Keep the distance to the nearest station as
   its own feature, so the model knows how much to trust the interpolated value.

### ERA5-Land

1. Convert hourly to daily with `converters/era5land_to_csv.py`. It uses 18 UTC as "local
   noon" (the FWI convention), takes the 24 h precipitation total from the next day's 00 UTC
   accumulation, and derives RH (Magnus formula) and wind speed from u/v.
2. Drop ocean cells (ERA5-Land is NaN over water).
3. Clip negative precipitation, which comes from numerical artefacts.
4. Keep data as `float32` and process **one month at a time with a 30-day look-back
   buffer**. The full Canada grid is about 370 k cells/day, so a year is ~135 M cell-days.

### SCANFI

1. Use nodata masking (`-32768` for biomass, `255` for species %).
2. Average-aggregate 30 m pixels to ~10 km blocks (factor 333), reproject block centres from
   Canada Lambert to WGS84, and assign each ERA5 cell its nearest block (≤ 15 km). The result
   is cached in `datasets/processed/static_fuel_grid.parquet`.

### Building the training table

* **Unit of analysis:** one row = one (grid cell, day), April–October only.
* **Class imbalance:** fire cell-days are extremely rare (about 1 in 10⁵–10⁶). Keep **all
  positives** and a random **0.3 % of negatives**. This keeps the table small and the classes
  learnable. Probabilities are corrected afterwards for the sampling rate:
  `odds_true = odds_model × neg_rate`.
* **Region mask:** negatives come only from cells inside SCANFI's Canada footprint.
* **No leakage:** every feature uses information available on or before the prediction day.
  Rolling windows look back only, and the fire-history feature uses only years before the
  training period.
* **Validation:** use a **time-based split** (train on earlier days, validate on later days;
  default is the last 25 %). With multiple seasons, hold out whole years and consider
  spatial blocks (for example by province) to measure geographic generalisation.
* **Metrics:** PR-AUC (average precision) is the main metric because the classes are so
  imbalanced. Also report ROC-AUC, log loss / Brier skill, recall and lift in the top-ranked
  cells (useful for "where do we send patrols"), a calibration check, and a comparison with an
  FWI-only baseline. Plain accuracy is reported only to show why it is misleading here. See
  [Model fitting and performance](#model-fitting-and-performance).

---

## Feature engineering

All features are computed per (cell, day) by `modeling/wildfire_lgbm.py`.

| Group | Features | Rationale |
|---|---|---|
| **Same-day weather** (ERA5-Land) | `temp_c`, `rh_pct`, `wind_kmh`, `precip_mm`, `soil_moisture` | Direct drivers of fuel drying and ignition |
| **Atmospheric dryness** | `vpd_kpa`, vapour-pressure deficit from T and RH | Single best "drying power" variable; combines heat and humidity |
| **Antecedent conditions** | `precip_7d`, `precip_30d`, `dry_days_14`, `temp_7d_mean`, `rh_7d_mean` | Fires depend on accumulated dryness, not just today |
| **Soil-moisture anomaly** | `soil_moisture_anom_30d` (today − 30-day mean) | Captures rapid drying ("flash drought") |
| **Fire Weather Index system** (CWFIS, IDW-interpolated) | `ffmc`, `dmc`, `dc`, `isi`, `bui`, `fwi`, `dsr` | Physically based fuel-moisture codes; operational standard |
| **Data quality** | `fwi_station_km` | Lets the model discount FWI values interpolated from far-away stations |
| **Fuel** (SCANFI) | `biomass`, `black_spruce_pct` | Fuel load and flammable fuel type |
| **Fire history** (NFDB, prior years only) | `hist_fires_50km`, fires/yr within 50 km | Encodes ignition sources (lightning climatology, roads, people) without needing extra datasets |
| **Location** | `lat`, `lon` | Lets trees learn regional regimes (e.g. BC interior vs. Quebec) |
| **Season** | `doy_sin`, `doy_cos` | Cyclic day-of-year; captures spring (pre-green-up) vs. summer fires |

Implementation notes:

* Rolling sums use a **cumulative-sum trick** instead of `xarray.rolling`, which keeps
  memory flat on the 370 k-cell grid.
* Missing values are **left as NaN**. LightGBM learns which branch missing values should
  take, which beats any imputation that invents numbers.

Ideas for further features:

* **Lightning:** the Canadian Lightning Detection Network (flash counts per cell-day) is the
  strongest missing predictor for natural fires.
* **Human access:** distance to roads and population density (Statistics Canada) for human-caused fires.
* **Terrain:** elevation, slope and aspect from a DEM.
* **Recent burns:** cells burned in the last ~10 years (NFDB polygons) have little fuel.
* **SCANFI extras:** land cover, stand age, other conifer shares, crown closure.
* **Neighbourhood stats:** max FWI or min RH in the surrounding 3×3 cells.
* **Interactions** like `wind × ffmc`. Trees find many of these on their own, but explicit
  ones help when data is small.

---

## Model: why LightGBM

The model is **LightGBM**, a gradient-boosted decision-tree ensemble. It predicts the
probability of a new fire on a daily grid of ~10 km cells. It is fast, handles this kind of
mixed data well, and usually matches or beats more complex models.

Why it fits this problem specifically:

1. **Tabular, heterogeneous features.** The inputs mix temperatures, codes on different
   scales (FFMC 0–101, DC 0–1000+), percentages, counts and coordinates. Trees split on
   thresholds, so they need **no scaling or normalisation**. They are also unaffected by skewed
   distributions such as precipitation.
2. **Non-linear thresholds and interactions.** Fire behaviour is threshold-driven ("FFMC
   above ~85 *and* wind above 20 km/h"). Boosted trees capture these interactions without
   manual feature crosses.
3. **Native missing-value handling.** FWI is missing far from stations and after the CWFIS
   file ends; SCANFI is missing over water. LightGBM routes NaNs to the best branch instead of
   requiring imputation.
4. **Speed and scale.** Histogram-based splits and leaf-wise growth train on millions of
   cell-days in minutes on a laptop CPU. That makes repeated experiments practical (tuning, new
   features, cross-validation by year). Deep learning on the same grid would need GPUs and much
   more engineering.
5. **Strong on tabular benchmarks.** Studies comparing gradient-boosted trees with deep nets on
   tabular data (e.g. Grinsztajn et al., 2022, *"Why do tree-based models still outperform deep
   learning on tabular data?"*) consistently find boosted trees as good or better. Wildfire
   occurrence studies frequently report the same.
6. **Handles imbalance well.** It works with negative down-sampling (as here) or with
   `scale_pos_weight` / `is_unbalance`, and optimises log-loss, so probabilities can be
   recalibrated.
7. **Interpretable enough.** Gain importance (printed after training) and SHAP values
   (`model.booster_.predict(X, pred_contrib=True)`) show *why* a cell is high-risk. This
   matters for fire managers and for the project report.
8. **Fits the course material.** It builds directly on the decision-tree, ensemble and
   imbalanced-data notebooks in `sample_colabs/`.

Main settings used: `learning_rate=0.03`, `num_leaves=31`, `min_child_samples=40`,
row/column subsampling of 0.8, early stopping on validation PR-AUC (patience 100). The model
is then refit on all data with the chosen number of trees.

---

## Running the sample code

```bash
pip install -r requirements.txt

# 1. one-time: put SCANFI fuel attributes on the ERA5-Land grid (~20 s with .ovr files)
python -m modeling.wildfire_lgbm build-static

# 2. train (defaults: 2025-04 .. 2025-08, the window where all datasets overlap)
python -m modeling.wildfire_lgbm train
python -m modeling.wildfire_lgbm train --start 2025-04 --end 2025-08 --neg-rate 0.003

# 3. predict: every grid cell within --radius-km of (--lat, --lon) on --date
python -m modeling.wildfire_lgbm predict --lat 55.0 --lon -115.0 --radius-km 50 --date 2025-07-15
```

Run the commands from the project root. `predict` needs the ERA5-Land NetCDF for the
requested month (and ideally the month before, for the 30-day look-back). Get more months
with:

```bash
python converters/era5land_to_csv.py --start 2024-04 --end 2024-10 --out-dir datasets/weather_era5land
```

### Example prediction

`train` prints every metric in [Model fitting and performance](#model-fitting-and-performance)
and stores them in `models/wildfire_lgbm.joblib` (`metrics`, `train_metrics`). Example
`predict` output:

```
111 grid cells within 50.0 km of (55.0, -115.0) on 2025-07-15
  mean cell probability     : 0.00004
  max cell probability      : 0.00018
  P(at least one new fire)  : 0.0039
```

Per-cell results (lat, lon, distance, `p_fire` and the main drivers) are saved to
`predictions/fire_risk_<date>_<lat>_<lon>_<radius>km.csv`. `P(at least one new fire)` is
`1 − Π(1 − p_cell)`, which assumes cells are independent.

### Interactive map

```bash
python -m webapp.server        # then open http://127.0.0.1:8000
```

Click a point in Canada, set the radius and date, and the page shows `P(at least one new
fire)`, the per-cell probabilities as a heat map and the highest-risk cells. It runs the
same `modeling.prediction.predict_area` function as the `predict` command, with the model, NFDB history and
fuel grid loaded once at start-up. It uses only the Python standard library; the map tiles
(OpenStreetMap) and Leaflet are loaded from the internet.

---

## Model fitting and performance

All numbers below come from `python -m modeling.wildfire_lgbm train` with the defaults
(seed 42) on the local data. They are reproducible from the printed output.

### Training setup

| Item | Value |
|---|---|
| Period | 2025-04-01 → 2025-08-31 (fire season where all four datasets overlap) |
| Grid | ERA5-Land 0.1° (≈ 10 km), Canada only (SCANFI footprint): ≈ 150 k cells/day |
| Target | ≥ 1 NFDB large-fire (≥ 200 ha) start in the cell that day |
| Sampled rows | 63,044 cell-days: **506 fire** + 62,538 no-fire (0.3 % of all no-fire cell-days) |
| Features | 27: 12 weather, 7 FWI indices + nearest-station distance, 2 fuel, fire history, lat/lon, 2 season |
| Split | Time-based. **Train** 2025-04-01 → 07-23 (47,134 rows, 384 fires); **validation** 2025-07-24 → 08-31 (15,910 rows, 122 fires) |
| Hyper-parameters | `learning_rate` 0.03, `num_leaves` 31, `min_child_samples` 40, row/col subsample 0.8, `reg_lambda` 1 |
| Early stopping | Patience 100 on validation log loss / PR-AUC → **126 trees** (of max 2,000) |
| Fit time | 0.6 s for the model (CPU). The whole `train` run, including building the table from ERA5-Land, takes ~30 s |
| Final model | Refit on train + validation with 126 trees |

### Validation performance

Validation is on later days than training (no shuffling), so it measures what matters
operationally: forecasting days the model has not seen.

| Metric | LightGBM (95 % CI³) | FWI-only baseline¹ | No-skill reference |
|---|---|---|---|
| **PR-AUC** (average precision) | **0.085** (0.059 – 0.129) | 0.036 (0.026 – 0.051) | 0.0077 (base rate) |
| **ROC-AUC** | **0.904** (0.877 – 0.926) | 0.820 | 0.500 |
| Log loss | 0.035 | – | 0.045² |
| Brier score | 0.0073 | – | 0.0076² |
| Brier skill score | 0.038 | – | 0 |

¹ Ranking cells by the interpolated FWI value alone, i.e. the operational fire-danger index.<br>
² Score of always predicting the base rate.<br>
³ 2,000 bootstrap resamples of the validation rows.

The model ranks fire cell-days **2.4× better than FWI alone** by PR-AUC (95 % CI 1.5× – 3.9×;
the model won in all 2,000 bootstrap resamples), and 11× better than random. Adding fuel,
fire history, antecedent weather and location to the fire-danger indices therefore adds real
information.

### Ranking quality: "where do we look first?"

The most useful way to read a risk map is to rank cells and inspect the top ones:

| Top-ranked share of validation cell-days | Fires captured (recall) | Lift over random |
|---|---|---|
| Top 1 % | 17 % | 17× |
| Top 5 % | 49 % | 9.8× |
| Top 10 % | **69 %** (95 % CI 60 – 78 %) | 6.9× |

Patrolling the riskiest 10 % of cell-days would cover about two-thirds of the large-fire
starts.

### Accuracy and the confusion matrix

**Accuracy is not a useful metric for this problem.** With 0.77 % positives, a model that
always says "no fire" is 99.23 % accurate. At the default 0.5 threshold, this model scores
exactly the same 99.23 %, so it adds nothing at that threshold. A threshold has to be
chosen for the task. At the threshold that maximises F1 on validation (p ≥ 0.054):

|  | Predicted fire | Predicted no fire |
|---|---|---|
| **Actual fire** | 26 (TP) | 96 (FN) |
| **Actual no fire** | 174 (FP) | 15,614 (TN) |

| Precision | Recall | F1 | Accuracy |
|---|---|---|---|
| 0.13 | 0.21 | 0.16 | 98.3 % |

About 1 alert in 8 is a real large-fire start. Given how rare these fires are, that is a
reasonable hit rate for a screening tool, but the model is not a yes/no detector. Use
probabilities or rankings, and choose the threshold from the cost of missed fires versus
false alarms.

### Fit: training vs. validation (over-fitting check)

| Metric | Train (in-sample) | Validation | Gap |
|---|---|---|---|
| PR-AUC | 0.872 | 0.085 | large |
| ROC-AUC | 0.997 | 0.904 | moderate |
| Recall @ top 10 % | 99.7 % | 68.9 % | large |
| Brier skill | 0.52 | 0.04 | large |

The model **over-fits**: with only 384 training fires, 31-leaf trees memorise individual
fire cell-days. Early stopping limits the damage, but the gap means validation numbers are
the ones to report. To close it, add more seasons first (most important), then use stronger
regularisation (`num_leaves` 7–15, `min_child_samples` 100+, larger `reg_lambda`), drop
`lat`/`lon` in favour of fire history, and tune on leave-one-year-out cross-validation.

### Calibration

After correcting for negative down-sampling, the model expected **79** large-fire starts
in the validation period. **122** actually occurred, so it under-predicts by about 35 %. It
under-predicts in-sample too (252 expected vs 384 observed). Absolute probabilities, such as
the `P(at least one new fire)` output by `predict`, should therefore be read as **relative
risk** until the model is recalibrated (isotonic or Platt scaling on a held-out season).

### Feature importance (gain, final model)

| Rank | Feature | Share of gain | Rank | Feature | Share of gain |
|---|---|---|---|---|---|
| 1 | `dmc` (Duff Moisture Code) | 16.9 % | 6 | `temp_c` | 4.9 % |
| 2 | `hist_fires_50km` | 8.0 % | 7 | `biomass` | 4.8 % |
| 3 | `vpd_kpa` | 7.1 % | 8 | `doy_cos` | 4.2 % |
| 4 | `bui` (Buildup Index) | 5.6 % | 9 | `black_spruce_pct` | 3.8 % |
| 5 | `lon` | 5.1 % | 10 | `precip_30d` | 3.4 % |

This matches fire science. Medium-term fuel dryness (DMC, BUI) and atmospheric dryness (VPD,
temperature) dominate, followed by where fires historically start and how much and what kind
of fuel is present.

### How much to trust these numbers

The validation set has only **122 fires from one 5-week window** of a single season, so
every metric above has wide uncertainty. The bootstrap intervals above (e.g. PR-AUC
0.059 – 0.129) only capture row-level sampling noise. Day-to-day and year-to-year variation
is not included, so the true uncertainty is larger. Treat this as a working baseline. The first priority is
multi-year data with leave-one-year-out validation (see below).

---

## Limitations and next steps

* **More seasons.** Download ERA5-Land for 2020–2024 (CWFIS already covers them) and
  validate by **leave-one-year-out**. This is the single biggest improvement available.
* **All fires vs. large fires.** Swap in the full `NFDB_point_txt.zip` to model every ignition.
  Alternatively, keep the large-fire target and say so explicitly in the report.
* **NFDB lag.** Agencies submit NFDB data after each season. For real-time use, combine it with
  satellite hotspots (CWFIS / NASA FIRMS) as the target.
* **FWI coverage ends 2025-08-31** in the local file. After that date the model sees NaN FWI
  features, so predictions rely on ERA5 weather only. Computing FWI directly from ERA5-Land
  (e.g. with the `cffdrs` equations) would remove this dependency.
* **Calibration.** After the sampling correction, check reliability curves per region and
  consider isotonic calibration on a held-out year.
* **Spatial autocorrelation.** Neighbouring cells and days are correlated, so random splits
  overstate skill. Keep time-based (and ideally spatial-block) validation.
