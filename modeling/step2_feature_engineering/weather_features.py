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

"""Gridded weather features from daily ERA5-Land: same-day values, dryness and
backward-looking (no future information) rolling windows."""

import numpy as np
import pandas as pd

from modeling.step1_data_preparation import era5land
from modeling.step2_feature_engineering import snowpack


def trailing_sum(da, n_days):
    """Sum of the last n_days (today included) along time; NaN counts as 0.

    Cumulative-sum trick: sum(t-n+1 .. t) = C(t) - C(t-n), where C is the running total.
    One cumsum + one shift is much lighter than DataArray.rolling() on a 370k-cell grid.
    """
    c = da.fillna(0).cumsum("time")
    return c - c.shift(time=n_days, fill_value=0)


def trailing_mean(da, n_days):
    """Mean of the last n_days ignoring NaN: trailing sum / number of valid days."""
    return trailing_sum(da, n_days) / trailing_sum(da.notnull().astype("float32"), n_days)


def vapour_pressure_deficit(temp_c, rh_pct):
    """Vapour-pressure deficit (kPa): how much more water the air could hold.

    Tetens equation for saturation pressure: e_s = 0.6108 * exp(17.27 T / (T + 237.3)) kPa;
    the actual vapour pressure is e_s * RH/100, so VPD = e_s * (1 - RH/100).
    """
    e_sat = 0.6108 * np.exp(17.27 * temp_c / (temp_c + 237.3))
    return e_sat * (1 - rh_pct / 100)


def weather_features(daily):
    """Yield (name, DataArray) for every candidate weather feature of a daily dataset."""
    t, rh, rain, soil = daily.temp_c, daily.rh_pct, daily.precip_mm, daily.soil_moisture
    yield "temp_c", t
    yield "rh_pct", rh
    yield "wind_kmh", daily.wind_kmh
    yield "precip_mm", rain
    yield "soil_moisture", soil
    yield "vpd_kpa", vapour_pressure_deficit(t, rh)
    yield "precip_7d", trailing_sum(rain, 7)
    yield "precip_30d", trailing_sum(rain, 30)
    yield "dry_days_14", trailing_sum((rain < 1).astype("float32"), 14)   # days with < 1 mm
    yield "temp_7d_mean", trailing_mean(t, 7)
    yield "rh_7d_mean", trailing_mean(rh, 7)
    # today's soil moisture minus its 30-day mean: negative = rapid drying ("flash drought")
    yield "soil_moisture_anom_30d", soil - trailing_mean(soil, 30)
    yield "snow_swe_mm", daily.snow_swe_mm


def load_feature_window(period, bbox=None):
    """Daily weather for `period` plus the whole previous month as look-back history.

    The snowpack proxy is added as `snow_swe_mm`, started from its saved state at the
    first day of the window.

    Returns:
        (daily, n_days): the dataset and the number of days that belong to `period`
        (always the last n_days of the time axis).
    """
    period = pd.Period(period, freq="M")
    first = period - 1 if era5land.csv_path(period - 1).exists() else period
    daily = era5land.load_daily_weather(first, period, bbox)
    start_state = snowpack.month_start_state(first, daily.latitude.values,
                                             daily.longitude.values)
    daily = daily.assign(snow_swe_mm=snowpack.run_snowpack(daily, start_state))
    n_days = int((pd.DatetimeIndex(daily.time.values).to_period("M") == period).sum())
    return daily, n_days


def gather_weather(rows, daily, ti, yi, xi, names=None):
    """Copy weather features at (time, lat, lon) indices into the rows DataFrame.

    Args:
        rows: one row per cell-day; feature columns are added in place.
        daily: daily dataset from load_feature_window().
        ti, yi, xi: per-row indices into the time, latitude and longitude axes.
        names: optional subset of feature names to compute (default: all).
    """
    for name, da in weather_features(daily):
        if names is None or name in names:
            rows[name] = da.transpose("time", "latitude", "longitude").values[ti, yi, xi]
    return rows
