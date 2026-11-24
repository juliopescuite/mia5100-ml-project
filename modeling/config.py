# +============================================================+
# |                    University of Ottawa                    |
# | MIA5100 - Foundations and Applications of Machine Learning |
# +------------------------------------------------------------+
# |                        Team Members                        |
# +------------------------------------------------------------+
# | Guilherme Soares Jardim                                    |
# | Gustavo De Faro Orlando                                    |
# | Julio Cesar Pescuite Goncalves Batista                     |
# | Kulbir Singh                                               |
# | Suyash Sinha                                               |
# +============================================================+

"""Project-wide paths, grid definition, constants and the model feature list."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------------------------- datasets
DATA_DIR = ROOT / "datasets"
ERA5_DIR = DATA_DIR / "weather_era5land"
ERA5_CSV_DIR = ERA5_DIR / "csv"                  # era5land_daily_YYYY_MM.csv (one per month)
ERA5_NETCDF_DIR = ERA5_DIR / "netcdf"            # raw CDS downloads (deleted after conversion)
NFDB_CSV = DATA_DIR / "fire_occurrence_nfdb" / "NFDB_point_large_fires.csv"
CWFIS_DIR = DATA_DIR / "fire_weather_index_cwfis"
CWFIS_CSV = CWFIS_DIR / "cwfis_fwi2020sv3.0_ll.csv"
SCANFI_DIR = DATA_DIR / "forest_fuel_scanfi"
FUEL_GRID_CSV = SCANFI_DIR / "scanfi_fuel_grid_era5land.csv"
PROCESSED_DIR = DATA_DIR / "processed"
SNOWPACK_CSV = PROCESSED_DIR / "snowpack_month_start.csv"
CLIMATOLOGY_CSV = PROCESSED_DIR / "monthly_climatology.csv"

# ----------------------------------------------------------------------------- outputs
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "wildfire_lgbm.joblib"
NEXT_7_DAYS_MODEL_PATH = MODEL_DIR / "wildfire_lgbm_next_7_days.joblib"
HOLDOUT_MODEL_PATH = MODEL_DIR / "wildfire_lgbm_holdout.joblib"
PREVIOUS_MODEL_PATH = MODEL_DIR / "previous" / "wildfire_lgbm_v1.joblib"
REPORT_DIR = MODEL_DIR / "reports"
PRED_DIR = ROOT / "predictions"

# ----------------------------------------------------------------------------- ERA5-Land grid
# The CDS request box is [North, West, South, East]; ERA5-Land is a regular 0.1 degree grid,
# so cell (i, j) sits at lat = GRID_NORTH - i * 0.1, lon = GRID_WEST + j * 0.1.
GRID_NORTH, GRID_WEST, GRID_SOUTH, GRID_EAST = 83.2, -141.1, 41.6, -52.5
GRID_STEP = 0.1
EARTH_RADIUS_KM = 6371.0
CANADA_BOUNDS = {"lat": (41.0, 84.0), "lon": (-142.0, -52.0)}

# ----------------------------------------------------------------------------- time
NOON_HOUR_UTC = 18          # "local noon" used by the Fire Weather Index system (UTC-6)
LOOKBACK_DAYS = 30          # longest backward-looking window used by the weather features
FIRE_SEASON_MONTHS = range(4, 11)   # April-October
FIRST_TRAINING_YEAR = 2021  # first year with ERA5-Land data in the repository

# ----------------------------------------------------------------------------- features
# Model inputs, chosen by seed-averaged leave-one-year-out CV (see README). The extended
# candidate set (snowpack proxy, forest cover, without the redundant precip_mm / dsr) did
# not beat this one, so those extra columns are only used by the map layers.
FWI_COLS = ["ffmc", "dmc", "dc", "isi", "bui", "fwi", "dsr"]
WEATHER_COLS = ["temp_c", "rh_pct", "wind_kmh", "precip_mm", "soil_moisture", "vpd_kpa",
                "precip_7d", "precip_30d", "dry_days_14", "temp_7d_mean", "rh_7d_mean",
                "soil_moisture_anom_30d"]
FUEL_COLS = ["biomass", "black_spruce_pct", "forest_cover_pct"]
FEATURES = (WEATHER_COLS + FWI_COLS + ["fwi_station_km", "biomass", "black_spruce_pct",
                                       "hist_fires_50km", "lat", "lon", "doy_sin", "doy_cos"])
EXTENDED_FEATURES = ([c for c in FEATURES if c not in ("precip_mm", "dsr")]
                     + ["snow_swe_mm", "forest_cover_pct"])
