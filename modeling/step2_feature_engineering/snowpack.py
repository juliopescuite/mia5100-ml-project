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

"""Snow-on-the-ground proxy: a degree-day snowpack model driven by ERA5-Land noon
temperature and daily precipitation (the downloaded ERA5-Land files have no snow variable).

Snow water equivalent (SWE, mm of water stored as snow) is updated every day:
    snowfall = precip           if T_noon <= SNOW_TEMP_C   (else it falls as rain)
    melt     = DDF * max(T_noon - MELT_TEMP_C, 0)
    SWE(t)   = clip(SWE(t-1) + snowfall - melt, 0, MAX_SWE_MM)
18 UTC is close to the daily maximum, so both thresholds sit a few degrees above 0 C to
approximate the usual daily-mean thresholds.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
import xarray as xr

from modeling.config import SNOWPACK_CSV
from modeling.geo_utils import era5_axes, nearest_grid_index

SNOW_TEMP_C = 2.0       # precipitation falls as snow at or below this noon temperature
MELT_TEMP_C = 3.0       # melting starts above this noon temperature
DEGREE_DAY_FACTOR = 3.0  # mm of SWE melted per degree above MELT_TEMP_C per day
MAX_SWE_MM = 1500.0     # cap so glaciers do not accumulate forever
SNOW_COVER_MM = 5.0     # SWE above this counts as "snow on the ground" in the UI


def run_snowpack(daily, start_state):
    """Daily SWE (mm) for every day of `daily`, starting from `start_state` (2-D array)."""
    temp = daily.temp_c.transpose("time", "latitude", "longitude").values
    rain = np.nan_to_num(daily.precip_mm.transpose("time", "latitude", "longitude").values)
    swe = np.where(np.isnan(temp[0]), np.nan, np.nan_to_num(start_state)).astype("float32")
    out = np.empty_like(temp)
    for t in range(temp.shape[0]):
        snowfall = np.where(temp[t] <= SNOW_TEMP_C, rain[t], 0.0)
        melt = DEGREE_DAY_FACTOR * np.maximum(temp[t] - MELT_TEMP_C, 0.0)
        swe = np.clip(swe + snowfall - melt, 0.0, MAX_SWE_MM)
        out[t] = swe
    return xr.DataArray(out, coords=daily.temp_c.transpose("time", "latitude", "longitude").coords)


@lru_cache(maxsize=1)
def _load_states():
    """Saved month-start SWE states as {"YYYY-MM": rows}."""
    if not SNOWPACK_CSV.exists():
        raise FileNotFoundError(f"{SNOWPACK_CSV.name} is missing; run "
                                f"`python -m modeling build-snowpack`")
    return {m: g for m, g in pd.read_csv(SNOWPACK_CSV).groupby("month")}


def month_start_state(period, lat_axis, lon_axis):
    """SWE on the first day of `period` on the given (lat, lon) axes; 0 where not stored."""
    state = np.zeros((len(lat_axis), len(lon_axis)), dtype="float32")
    rows = _load_states().get(str(pd.Period(period, freq="M")))
    if rows is None:
        return state
    yi, ok_y = nearest_grid_index(rows.lat.to_numpy(), lat_axis)
    xi, ok_x = nearest_grid_index(rows.lon.to_numpy(), lon_axis)
    keep = ok_y & ok_x
    state[yi[keep], xi[keep]] = rows.swe_mm.to_numpy()[keep]
    return state


def build_month_start_states(months, canada_mask):
    """Run the snowpack over every month in order and save its first-day state per month.

    The record starts in January 2021 without the snow that fell in late 2020, so the
    model is spun up once: the state reached on 1 January 2022 is reused as the
    1 January 2021 starting point (a "typical mid-winter" pack), then the run is repeated.

    Args:
        months: consecutive monthly Periods with ERA5-Land CSV files, starting in January.
        canada_mask: 2-D boolean ERA5 grid mask; only these cells are saved.
    """
    from modeling.step1_data_preparation import era5land

    def simulate(initial, stop=None):
        state, saved = initial, {}
        for p in months:
            if stop is not None and p == stop:
                break
            daily = era5land.load_daily_weather(p, p)
            saved[p] = state
            state = run_snowpack(daily, state).values[-1]
        return state, saved

    lat_axis, lon_axis = era5_axes()
    zero = np.zeros((len(lat_axis), len(lon_axis)), dtype="float32")
    spin_up, _ = simulate(zero, stop=months[0] + 12)
    _, saved = simulate(spin_up)

    frames = []
    for p, state in saved.items():
        yi, xi = np.nonzero(canada_mask & (np.nan_to_num(state) > 0))
        frames.append(pd.DataFrame({"month": str(p), "lat": lat_axis[yi], "lon": lon_axis[xi],
                                    "swe_mm": np.round(state[yi, xi], 1)}))
    SNOWPACK_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(SNOWPACK_CSV, index=False)
    return SNOWPACK_CSV
