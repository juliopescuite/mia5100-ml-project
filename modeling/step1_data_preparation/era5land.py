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

"""ERA5-Land weather: download from the Copernicus CDS, convert NetCDF to daily CSV and
load the monthly CSV files back as a (time, latitude, longitude) grid.

Daily CSV columns (one row per land grid cell per day):
    date, lat, lon, temp_c, rh_pct, wind_kmh, soil_moisture, precip_mm
temp_c, rh_pct, wind_kmh and soil_moisture are the 18 UTC ("local noon") values used by the
Fire Weather Index system; precip_mm is the 24 h total for the UTC day.

CDS setup (only needed to download new months): create an account at
https://cds.climate.copernicus.eu, accept the ERA5-Land licence and put your API token in
~/.cdsapirc (see https://cds.climate.copernicus.eu/how-to-api).
"""

import calendar
import shutil
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from modeling.config import (ERA5_CSV_DIR, ERA5_NETCDF_DIR, GRID_EAST, GRID_NORTH, GRID_SOUTH,
                             GRID_WEST, NOON_HOUR_UTC)
from modeling.geo_utils import era5_axes, nearest_grid_index

CDS_DATASET = "reanalysis-era5-land"
CDS_VARIABLES = [
    "2m_temperature",                 # t2m (K)
    "2m_dewpoint_temperature",        # d2m (K), used for relative humidity
    "10m_u_component_of_wind",        # u10 (m/s), eastward wind
    "10m_v_component_of_wind",        # v10 (m/s), northward wind
    "total_precipitation",            # tp (m, accumulated since 00 UTC)
    "volumetric_soil_water_layer_1",  # swvl1 (m3/m3, top 7 cm of soil)
]
DAILY_COLS = ["temp_c", "rh_pct", "wind_kmh", "soil_moisture", "precip_mm"]
CSV_DECIMALS = {"lat": 2, "lon": 2, "temp_c": 2, "rh_pct": 1, "wind_kmh": 2,
                "soil_moisture": 4, "precip_mm": 2}


# ----------------------------------------------------------------------------- file names

def netcdf_path(period):
    """Raw NetCDF file of one month, e.g. era5land_2025_07.nc."""
    return ERA5_NETCDF_DIR / f"era5land_{period.year}_{period.month:02d}.nc"


def csv_path(period):
    """Daily CSV file of one month, e.g. era5land_daily_2025_07.csv."""
    return ERA5_CSV_DIR / f"era5land_daily_{period.year}_{period.month:02d}.csv"


def available_months():
    """Sorted monthly Periods that have a daily CSV file."""
    return sorted(pd.Period(f"{p.stem[-7:-3]}-{p.stem[-2:]}", freq="M")
                  for p in ERA5_CSV_DIR.glob("era5land_daily_????_??.csv"))


# ----------------------------------------------------------------------------- download

def download_month(client, period, out_dir=ERA5_NETCDF_DIR):
    """Download one month (00 and 18 UTC of every day) from the CDS; skip existing files."""
    target = Path(out_dir) / f"era5land_{period.year}_{period.month:02d}.nc"
    if target.exists():
        return target
    n_days = calendar.monthrange(period.year, period.month)[1]
    request = {
        "variable": CDS_VARIABLES,
        "year": str(period.year),
        "month": f"{period.month:02d}",
        "day": [f"{d:02d}" for d in range(1, n_days + 1)],
        # 00 UTC carries yesterday's precipitation total; 18 UTC is the FWI "noon"
        "time": ["00:00", f"{NOON_HOUR_UTC:02d}:00"],
        "area": [GRID_NORTH, GRID_WEST, GRID_SOUTH, GRID_EAST],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    tmp = target.with_suffix(".part")
    print(f"  requesting {period} from CDS (requests can queue for a while) ...")
    client.retrieve(CDS_DATASET, request, str(tmp))
    if zipfile.is_zipfile(tmp):                 # the CDS sometimes zips several NetCDF files
        with tempfile.TemporaryDirectory() as d:
            with zipfile.ZipFile(tmp) as z:
                z.extractall(d)
            parts = [open_netcdf(p) for p in sorted(Path(d).glob("*.nc"))]
            xr.merge(parts).load().to_netcdf(target)
            for p in parts:
                p.close()
        tmp.unlink()
    else:
        shutil.move(tmp, target)
    return target


# ----------------------------------------------------------------------------- NetCDF -> daily

def open_netcdf(path):
    """Open an ERA5-Land NetCDF file and normalise its time coordinate name."""
    ds = xr.open_dataset(path)
    if "valid_time" in ds.variables:
        ds = ds.rename({"valid_time": "time"})
    return ds.drop_vars(["number", "expver"], errors="ignore")


def relative_humidity(temp_c, dew_c):
    """Relative humidity (%) from air and dew-point temperature (Magnus formula).

    Saturation vapour pressure follows e_s(T) ~ exp(a*T / (b + T)); RH is the ratio of the
    actual vapour pressure e_s(dew point) to the saturation pressure e_s(T), times 100.
    """
    a, b = 17.625, 243.04
    rh = 100 * np.exp(a * dew_c / (b + dew_c)) / np.exp(a * temp_c / (b + temp_c))
    return rh.clip(max=100)


def netcdf_to_daily(ds, next_ds=None):
    """Turn one month of 2-per-day ERA5-Land data into a daily dataset of DAILY_COLS.

    Args:
        ds: the month's NetCDF dataset (00 and 18 UTC steps).
        next_ds: next month's dataset, needed for the last day's precipitation (or None).
    """
    hour = ds.time.dt.hour
    noon = ds.sel(time=hour == NOON_HOUR_UTC)
    temp_c = noon["t2m"] - 273.15                       # Kelvin -> Celsius
    dew_c = noon["d2m"] - 273.15
    daily = xr.Dataset({
        "temp_c": temp_c,
        "rh_pct": relative_humidity(temp_c, dew_c),
        # wind speed = |(u, v)| in m/s; 1 m/s = 3.6 km/h
        "wind_kmh": np.sqrt(noon["u10"] ** 2 + noon["v10"] ** 2) * 3.6,
        "soil_moisture": noon["swvl1"],
    })
    daily = daily.assign_coords(time=daily.time.dt.floor("D"))

    # ERA5-Land precipitation accumulates from 00 UTC, so the 00 UTC value of day D+1 is the
    # full total of day D. The month's last day needs the first 00 UTC step of next month.
    tp00 = ds["tp"].sel(time=hour == 0)
    if next_ds is not None:
        first_next = next_ds["tp"].sel(time=next_ds.time.dt.hour == 0).isel(time=[0])
        tp00 = xr.concat([tp00, first_next], dim="time")
    tp_daily = tp00.assign_coords(time=(tp00.time - np.timedelta64(1, "D")).dt.floor("D"))
    # metres -> millimetres; small negative values are numerical artefacts, so clip at 0
    daily["precip_mm"] = (tp_daily * 1000).clip(min=0).reindex(time=daily.time)
    return daily


def daily_to_frame(daily):
    """Flatten a daily dataset into CSV rows, dropping ocean cells (NaN in ERA5-Land)."""
    df = daily.to_dataframe().reset_index()
    df = df.dropna(subset=["temp_c"])
    df = df.rename(columns={"time": "date", "latitude": "lat", "longitude": "lon"})
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df[["date", "lat", "lon", *DAILY_COLS]].astype({c: "float64" for c in DAILY_COLS})
    return df.round(CSV_DECIMALS)


def convert_month_to_csv(period):
    """Convert one month's NetCDF file to its daily CSV; returns (period, number of rows)."""
    ds = open_netcdf(netcdf_path(period))
    nxt = open_netcdf(netcdf_path(period + 1)) if netcdf_path(period + 1).exists() else None
    df = daily_to_frame(netcdf_to_daily(ds, nxt).load())
    ds.close()
    if nxt is not None:
        nxt.close()
    ERA5_CSV_DIR.mkdir(parents=True, exist_ok=True)
    tmp = csv_path(period).with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(csv_path(period))           # atomic rename: no half-written CSV on failure
    return period, len(df)


# ----------------------------------------------------------------------------- CSV -> grid

def read_month_csv(period, bbox=None):
    """Read one month's daily CSV, optionally keeping only a (north, west, south, east) box."""
    df = pd.read_csv(csv_path(period), engine="pyarrow")
    if bbox is not None:
        north, west, south, east = bbox
        df = df[df.lat.between(south, north) & df.lon.between(west, east)]
    df["date"] = pd.to_datetime(df["date"])
    return df


@lru_cache(maxsize=4)
def _cached_month_grid(period):
    """Whole-grid version of a month, cached because the web app reuses recent months."""
    return rows_to_grid(read_month_csv(period))


def rows_to_grid(df, bbox=None):
    """Scatter daily CSV rows onto a (time, latitude, longitude) float32 grid.

    Each row's lat/lon is snapped to its ERA5-Land grid index; cells with no row (ocean)
    stay NaN, exactly like the original NetCDF.
    """
    lat_axis, lon_axis = era5_axes()
    if bbox is not None:
        north, west, south, east = bbox
        lat_axis = lat_axis[(lat_axis <= north) & (lat_axis >= south)]
        lon_axis = lon_axis[(lon_axis >= west) & (lon_axis <= east)]
    days = pd.DatetimeIndex(np.sort(df["date"].unique()))
    ti = days.get_indexer(df["date"])
    yi, _ = nearest_grid_index(df["lat"].to_numpy(), lat_axis)
    xi, _ = nearest_grid_index(df["lon"].to_numpy(), lon_axis)
    shape = (len(days), len(lat_axis), len(lon_axis))
    data = {}
    for col in DAILY_COLS:
        grid = np.full(shape, np.nan, dtype="float32")
        grid[ti, yi, xi] = df[col].to_numpy(dtype="float32")
        data[col] = (("time", "latitude", "longitude"), grid)
    return xr.Dataset(data, coords={"time": days, "latitude": lat_axis, "longitude": lon_axis})


def load_daily_weather(first, last, bbox=None):
    """Daily ERA5-Land grid for months first..last (inclusive), read from the CSV files.

    Args:
        first, last: monthly Periods or "YYYY-MM" strings.
        bbox: optional (north, west, south, east) crop in degrees.
    """
    parts = []
    for p in pd.period_range(first, last, freq="M"):
        if not csv_path(p).exists():
            raise FileNotFoundError(f"{csv_path(p).name} is missing; download and convert it "
                                    f"with `python -m modeling convert --download {p}`")
        if bbox is None:
            parts.append(_cached_month_grid(p))
        else:
            parts.append(rows_to_grid(read_month_csv(p, bbox), bbox))
    return xr.concat(parts, dim="time") if len(parts) > 1 else parts[0]
