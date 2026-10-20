"""Paths, constants and small helpers shared by the modeling modules."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
ERA5_DIR = DATA / "weather_era5land" / "netcdf"
NFDB_CSV = DATA / "fire_occurrence_nfdb" / "NFDB_point_large_fires.csv"
CWFIS_PARQUET = DATA / "fire_weather_index_cwfis" / "cwfis_fwi2020sv3.0_ll.parquet"
SCANFI_DIR = DATA / "forest_fuel_scanfi"
STATIC_CACHE = DATA / "processed" / "static_fuel_grid.parquet"
MODEL_PATH = ROOT / "models" / "wildfire_lgbm.joblib"
PRED_DIR = ROOT / "predictions"

EARTH_KM = 6371.0
NOON_HOUR = 18             # same "local noon" the ERA5 converter uses
LOOKBACK_DAYS = 30         # longest rolling window in features.weather_features()
SEASON_MONTHS = range(4, 11)

SCANFI_LAYERS = {
    "biomass": "SCANFI_att_biomass_*.tif",               # t/ha above-ground biomass
    "black_spruce_pct": "SCANFI_spsCC_blackSpruce_*.tif",  # % of crown cover that is black spruce
}
FWI_COLS = ["ffmc", "dmc", "dc", "isi", "bui", "fwi", "dsr"]
WEATHER_COLS = ["temp_c", "rh_pct", "wind_kmh", "precip_mm", "soil_moisture", "vpd_kpa",
                "precip_7d", "precip_30d", "dry_days_14", "temp_7d_mean", "rh_7d_mean",
                "soil_moisture_anom_30d"]
FEATURES = (WEATHER_COLS + FWI_COLS + ["fwi_station_km"] + list(SCANFI_LAYERS)
            + ["hist_fires_50km", "lat", "lon", "doy_sin", "doy_cos"])


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. All arguments are degrees (scalars or broadcastable arrays)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def grid_index(values, axis):
    """Index of the nearest grid line for each value (works for ascending or descending axes).

    Args:
        values: coordinates to look up (degrees).
        axis: evenly spaced grid coordinates, e.g. the ERA5 latitude axis.

    Returns:
        (idx, ok): clipped indices, and a mask of values that fall inside the axis.
    """
    step = axis[1] - axis[0]
    idx = np.rint((np.asarray(values) - axis[0]) / step).astype(int)
    ok = (idx >= 0) & (idx < len(axis))
    return np.clip(idx, 0, len(axis) - 1), ok


def to_true_probability(p, neg_rate):
    """Undo negative down-sampling: true odds = model odds * sampling rate.

    Args:
        p: probabilities from the model trained on down-sampled data.
        neg_rate: share of no-fire rows kept for training.
    """
    odds = p / (1 - p) * neg_rate
    return odds / (1 + odds)
