"""Feature engineering: rolling weather features, interpolated FWI indices, fuel,
fire history and calendar features."""

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from modeling.common import EARTH_KM, FWI_COLS, SCANFI_LAYERS


# --------------------------------------------------------------------------- weather

def _roll_sum(da, n):
    """Trailing n-day sum along time (NaN counted as 0)."""
    # cumulative-sum trick: much lighter on memory than DataArray.rolling() without bottleneck
    c = da.fillna(0).cumsum("time")
    return c - c.shift(time=n, fill_value=0)


def _roll_mean(da, n):
    """Trailing n-day mean along time, ignoring NaN."""
    return _roll_sum(da, n) / _roll_sum(da.notnull().astype("float32"), n)


def weather_features(daily):
    """Yield (name, DataArray) for each weather feature. Windows only look back in time.

    Args:
        daily: daily ERA5-Land dataset with temp_c, rh_pct, wind_kmh, precip_mm, soil_moisture.
    """
    t, rh, p, sm = daily.temp_c, daily.rh_pct, daily.precip_mm, daily.soil_moisture
    yield "temp_c", t
    yield "rh_pct", rh
    yield "wind_kmh", daily.wind_kmh
    yield "precip_mm", p
    yield "soil_moisture", sm
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))         # saturation vapour pressure, kPa
    yield "vpd_kpa", es * (1 - rh / 100)
    yield "precip_7d", _roll_sum(p, 7)
    yield "precip_30d", _roll_sum(p, 30)
    yield "dry_days_14", _roll_sum((p < 1).astype("float32"), 14)
    yield "temp_7d_mean", _roll_mean(t, 7)
    yield "rh_7d_mean", _roll_mean(rh, 7)
    yield "soil_moisture_anom_30d", sm - _roll_mean(sm, 30)


def gather_weather(rows, daily, ti, yi, xi):
    """Copy weather features at (time, lat, lon) indices into the rows DataFrame.

    Args:
        rows: DataFrame with one row per cell-day; columns are added in place.
        daily: daily ERA5-Land dataset.
        ti, yi, xi: per-row time, latitude and longitude indices into daily.
    """
    for name, da in weather_features(daily):
        rows[name] = da.transpose("time", "latitude", "longitude").values[ti, yi, xi]
    return rows


# --------------------------------------------------------------------------- tabular

def add_fwi_features(rows, cwfis, k=3, max_km=200):
    """Inverse-distance-weighted FWI indices from the k nearest stations reporting that day.

    Args:
        rows: cell-days with date, lat, lon; FWI columns and fwi_station_km are added.
        cwfis: station observations from data_preparation.load_cwfis().
        k: number of nearest stations to blend.
        max_km: stations farther than this get zero weight.
    """
    out = np.full((len(rows), len(FWI_COLS)), np.nan, dtype="float32")
    nearest = np.full(len(rows), np.nan, dtype="float32")
    by_date = dict(tuple(cwfis.groupby("date")))
    for date, idx in rows.groupby("date").indices.items():
        st = by_date.get(date)
        if st is None or st.empty:
            continue
        tree = BallTree(np.radians(st[["lat", "lon"]].to_numpy()), metric="haversine")
        d, j = tree.query(np.radians(rows[["lat", "lon"]].to_numpy()[idx]), k=min(k, len(st)))
        d *= EARTH_KM
        w = 1 / np.maximum(d, 1.0) ** 2
        w[d > max_km] = 0
        vals = st[FWI_COLS].to_numpy()[j]                    # (n, k, n_indices)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[idx] = (vals * w[..., None]).sum(1) / w.sum(1)[:, None]
        nearest[idx] = d[:, 0]
    rows[FWI_COLS] = out
    rows["fwi_station_km"] = nearest
    return rows


def fire_history(lat, lon, fires, before_year, radius_km=50):
    """Fires per year within radius_km, using only years before `before_year` (no leakage).

    Args:
        lat, lon: cell coordinates (arrays, degrees).
        fires: NFDB fire starts from data_preparation.load_fires().
        before_year: only fires from earlier years are counted.
        radius_km: search radius around each cell.
    """
    past = fires[fires.year < before_year]
    if past.empty:
        return np.zeros(len(lat), dtype="float32")
    tree = BallTree(np.radians(past[["lat", "lon"]].to_numpy()), metric="haversine")
    counts = tree.query_radius(np.radians(np.c_[lat, lon]), r=radius_km / EARTH_KM,
                               count_only=True)
    return (counts / (before_year - past.year.min())).astype("float32")


def add_tabular_features(rows, cwfis, static, fires, hist_before_year):
    """Add FWI, fuel, fire-history and day-of-year features to the cell-day rows.

    Args:
        rows: cell-days with date, lat, lon (and usually the weather features).
        cwfis: station observations for the days in rows.
        static: SCANFI fuel grid from load_static(), or None (fuel columns become NaN).
        fires: NFDB fire starts.
        hist_before_year: first year excluded from the fire-history count.
    """
    rows = add_fwi_features(rows, cwfis)
    key = pd.MultiIndex.from_arrays([rows.lat.round(2), rows.lon.round(2)])
    for col in SCANFI_LAYERS:
        rows[col] = (static.set_index(["lat", "lon"])[col].reindex(key).to_numpy()
                     if static is not None and col in static else np.nan)
    rows["hist_fires_50km"] = fire_history(rows.lat.to_numpy(), rows.lon.to_numpy(),
                                           fires, hist_before_year)
    doy = pd.DatetimeIndex(rows.date).dayofyear.to_numpy()
    rows["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    rows["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return rows
