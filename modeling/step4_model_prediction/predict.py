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

"""Per-cell fire probability around a point, either for one day (actual weather) or for a
calendar month (typical conditions from the 2021-2025 climatology)."""

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from modeling.config import (CLIMATOLOGY_CSV, FIRE_SEASON_MONTHS, MODEL_PATH, PRED_DIR, ROOT)
from modeling.geo_utils import haversine_km, population_probability, prob_at_least_one
from modeling.step1_data_preparation import cwfis, era5land
from modeling.step2_feature_engineering.tabular_features import add_tabular_features
from modeling.step2_feature_engineering.training_table import canada_mask
from modeling.step2_feature_engineering.weather_features import gather_weather, load_feature_window

# weather shown as "usual conditions" and compared with the selected day
USUAL_WEATHER_COLS = ["temp_c", "rh_pct", "wind_kmh", "precip_mm", "fwi", "snow_swe_mm"]


def bounding_box(lat, lon, radius_km, pad_deg=0.2):
    """(north, west, south, east) box that contains the circle, plus a small margin.

    1 degree of latitude ~ 111 km; 1 degree of longitude ~ 111 km * cos(latitude).
    """
    pad_lat = radius_km / 111 + pad_deg
    pad_lon = radius_km / (111 * np.cos(np.radians(lat))) + pad_deg
    return lat + pad_lat, lon - pad_lon, lat - pad_lat, lon + pad_lon


def cells_in_radius(lat, lon, radius_km, grid_lat, grid_lon, valid):
    """Mask of valid cells within radius_km; falls back to the nearest valid cell."""
    dist = haversine_km(lat, lon, grid_lat, grid_lon)
    inside = valid & (dist <= radius_km)
    if not inside.any() and valid.any():          # radius smaller than one cell
        inside = valid & (dist == dist[valid].min())
    return inside, dist


def predict_day(lat, lon, radius_km, date, bundle, warn=print):
    """Probability that a new large fire starts in each Canadian cell within the radius.

    Returns:
        (rows, daily_cells): rows sorted by p_fire with all features, and the day's weather.
    Raises:
        ValueError: no ERA5-Land data for the date, or no Canadian land cell near the point.
    """
    date = pd.Timestamp(date).normalize()
    period = date.to_period("M")
    if not era5land.csv_path(period).exists():
        raise ValueError(f"No ERA5-Land data for {date:%Y-%m-%d}")
    if date.month not in FIRE_SEASON_MONTHS:
        warn("The model was trained on April-October only; off-season output is unreliable")
    if date > cwfis.last_observation_date():
        warn(f"CWFIS station data ends {cwfis.last_observation_date():%Y-%m-%d}; the FWI "
             f"features are missing for this date, so the forecast relies on weather and fuel")

    daily, _ = load_feature_window(period, bounding_box(lat, lon, radius_km))
    times = pd.DatetimeIndex(daily.time.values)
    if date not in times:
        raise ValueError(f"No ERA5-Land data for {date:%Y-%m-%d}")
    ti = times.get_loc(date)
    grid_lat, grid_lon = np.meshgrid(daily.latitude.values, daily.longitude.values, indexing="ij")
    valid = (canada_mask(daily.latitude.values, daily.longitude.values)
             & daily.temp_c.isel(time=ti).notnull().values)
    inside, dist = cells_in_radius(lat, lon, radius_km, grid_lat, grid_lon, valid)
    if not inside.any():
        raise ValueError(f"No Canadian land grid cells near ({lat}, {lon})")
    yi, xi = np.nonzero(inside)

    rows = pd.DataFrame({"date": date, "lat": grid_lat[yi, xi], "lon": grid_lon[yi, xi],
                         "distance_km": dist[yi, xi]})
    rows = gather_weather(rows, daily, np.full(len(yi), ti), yi, xi)
    rows = add_tabular_features(rows, cwfis.load_observations([date]))
    p = bundle["model"].predict_proba(rows[bundle["features"]])[:, 1]
    rows["p_fire"] = population_probability(p, **bundle["calibration"])
    return rows.sort_values("p_fire", ascending=False).reset_index(drop=True)


@lru_cache(maxsize=1)
def load_climatology():
    """Monthly climatology table built by full_grid_scoring (one row per cell and month)."""
    if not CLIMATOLOGY_CSV.exists():
        raise FileNotFoundError(f"{CLIMATOLOGY_CSV.name} is missing; run "
                                f"`python -m modeling score-grid`")
    return pd.read_csv(CLIMATOLOGY_CSV, engine="pyarrow")


def predict_month(lat, lon, radius_km, month, warn=print):
    """Typical daily fire probability per cell for a calendar month (2021-2025 average).

    p_fire is the mean of the model's daily probabilities over every day of that month in
    every year, i.e. the average of predictions (not a prediction of average weather).
    """
    clim = load_climatology()
    clim = clim[clim["month"] == int(month)]
    if int(month) not in FIRE_SEASON_MONTHS:
        warn("Outside the fire season (April-October): only the usual weather is shown")
    inside, dist = cells_in_radius(lat, lon, radius_km, clim["lat"].to_numpy(),
                                   clim["lon"].to_numpy(), np.ones(len(clim), bool))
    if not inside.any():
        raise ValueError(f"No Canadian land grid cells near ({lat}, {lon})")
    rows = clim[inside].copy()
    rows["distance_km"] = dist[inside]
    return rows.sort_values("p_fire", ascending=False, na_position="last").reset_index(drop=True)


def usual_weather(lat, lon, radius_km, month):
    """Area-mean climatology of USUAL_WEATHER_COLS for a calendar month, or None."""
    try:
        rows = predict_month(lat, lon, radius_km, month, warn=lambda _: None)
    except (FileNotFoundError, ValueError):
        return None
    out = {c: float(rows[c].mean()) for c in USUAL_WEATHER_COLS if c in rows}
    out["snow_cover_pct"] = float(rows["snow_cover_pct"].mean())
    out["precip_month_mm"] = float(rows["precip_month_mm"].mean())
    out["fires_per_year"] = float(rows["observed_fires_per_year"].sum())
    return out


def predict_cli(lat, lon, radius_km, date=None, month=None, model_path=MODEL_PATH):
    """Print a prediction report and save per-cell results as CSV in PRED_DIR."""
    if (date is None) == (month is None):
        raise SystemExit("Give exactly one of --date or --month")
    try:
        if date is not None:
            rows = predict_day(lat, lon, radius_km, date, joblib.load(model_path))
            label = pd.Timestamp(date).strftime("%Y%m%d")
        else:
            rows = predict_month(lat, lon, radius_km, month)
            label = f"month{int(month):02d}"
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e))
    print(f"\n{len(rows)} grid cells within {radius_km} km of ({lat}, {lon}), {label}")
    print(f"  mean cell probability    : {rows.p_fire.mean():.2e}")
    print(f"  max cell probability     : {rows.p_fire.max():.2e}")
    print(f"  P(at least one new fire) : {prob_at_least_one(rows.p_fire.dropna()):.4f}")
    PRED_DIR.mkdir(exist_ok=True)
    out = PRED_DIR / f"fire_risk_{label}_{lat}_{lon}_{radius_km:g}km.csv"
    rows.to_csv(out, index=False, float_format="%.6g")
    print(f"Saved per-cell predictions to {out.relative_to(ROOT)}")
    return rows
