#!/usr/bin/env python3
"""
Download ERA5-Land weather for Canada from the Copernicus Climate Data Store (CDS)
and convert it to daily CSV files, one row per grid cell per day.

Output columns:
    date, lat, lon, temp_c, rh_pct, wind_kmh, soil_moisture, precip_mm

- temp_c, rh_pct, wind_kmh, soil_moisture: values at local-noon-ish (default 18:00 UTC),
  the time of day the Canadian Fire Weather Index (FWI) system uses.
- precip_mm: 24 h total for the UTC day.

One-time setup
--------------
1. Create a free account at https://cds.climate.copernicus.eu
2. Open the ERA5-Land hourly dataset page, go to the "Download" tab, and accept the licence.
3. Copy your API token from your CDS profile page into ~/.cdsapirc:
       url: https://cds.climate.copernicus.eu/api
       key: <YOUR-API-TOKEN>
4. pip install "cdsapi>=0.7.2" xarray netCDF4 pandas numpy

Usage
-----
    # Fire season 2023 for all of Canada
    python era5land_to_csv.py --start 2023-05 --end 2023-09

    # A smaller region (North, West, South, East), e.g. central British Columbia
    python era5land_to_csv.py --start 2023-05 --end 2023-09 --area 56 -128 50 -118
"""

import argparse
import calendar
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

DATASET = "reanalysis-era5-land"

# Bounding box around Canada: [North, West, South, East]. It also covers parts of the
# US and Greenland; clip to a Canada boundary later if you need to.
CANADA_AREA = [83.2, -141.1, 41.6, -52.5]

VARIABLES = [
    "2m_temperature",                 # t2m (K)
    "2m_dewpoint_temperature",        # d2m (K), used to compute relative humidity
    "10m_u_component_of_wind",        # u10 (m/s)
    "10m_v_component_of_wind",        # v10 (m/s)
    "total_precipitation",            # tp (m, accumulated since 00 UTC)
    "volumetric_soil_water_layer_1",  # swvl1 (m3/m3, top 7 cm of soil)
]


# --------------------------------------------------------------------------- download

def download_month(client, year, month, area, noon_hour, out_dir):
    """Download one month (2 time steps per day) to a NetCDF file. Skips existing files."""
    target = out_dir / f"era5land_{year}_{month:02d}.nc"
    if target.exists():
        print(f"  already downloaded: {target.name}")
        return target

    n_days = calendar.monthrange(year, month)[1]
    request = {
        "variable": VARIABLES,
        "year": str(year),
        "month": f"{month:02d}",
        "day": [f"{d:02d}" for d in range(1, n_days + 1)],
        # 00 UTC is needed for the daily precipitation total, noon_hour for everything else
        "time": ["00:00", f"{noon_hour:02d}:00"],
        "area": area,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }

    tmp = target.with_suffix(".part")
    print(f"  requesting {year}-{month:02d} from CDS (this can queue for a while)...")
    client.retrieve(DATASET, request, str(tmp))

    # The CDS sometimes returns a zip of several NetCDF files; merge them into one.
    if zipfile.is_zipfile(tmp):
        with tempfile.TemporaryDirectory() as d:
            with zipfile.ZipFile(tmp) as z:
                z.extractall(d)
            parts = [open_nc(p) for p in sorted(Path(d).glob("*.nc"))]
            xr.merge(parts).load().to_netcdf(target)
            for p in parts:
                p.close()
        tmp.unlink()
    else:
        shutil.move(tmp, target)

    print(f"  saved {target.name}")
    return target


# --------------------------------------------------------------------------- convert

def open_nc(path):
    """Open an ERA5-Land NetCDF and normalise coordinate names."""
    ds = xr.open_dataset(path)
    if "valid_time" in ds.variables:
        ds = ds.rename({"valid_time": "time"})
    return ds.drop_vars(["number", "expver"], errors="ignore")


def relative_humidity(temp_c, dew_c):
    """Relative humidity (%) from temperature and dew point (Magnus formula)."""
    a, b = 17.625, 243.04
    rh = 100 * np.exp(a * dew_c / (b + dew_c)) / np.exp(a * temp_c / (b + temp_c))
    return rh.clip(max=100)


def to_daily(ds, next_ds, noon_hour):
    """Turn one month of 2-per-day ERA5-Land data into a daily Dataset."""
    hour = ds.time.dt.hour
    noon = ds.sel(time=hour == noon_hour)

    temp_c = noon["t2m"] - 273.15
    dew_c = noon["d2m"] - 273.15
    daily = xr.Dataset({
        "temp_c": temp_c,
        "rh_pct": relative_humidity(temp_c, dew_c),
        "wind_kmh": np.sqrt(noon["u10"] ** 2 + noon["v10"] ** 2) * 3.6,
        "soil_moisture": noon["swvl1"],
    })
    daily = daily.assign_coords(time=daily.time.dt.floor("D"))

    # ERA5-Land precipitation accumulates from 00 UTC, so the value stamped 00 UTC on
    # day D+1 is the full total for day D. The last day of the month needs the first
    # 00 UTC value from the next month's file.
    tp00 = ds["tp"].sel(time=hour == 0)
    if next_ds is not None:
        nxt = next_ds["tp"].sel(time=next_ds.time.dt.hour == 0).isel(time=[0])
        tp00 = xr.concat([tp00, nxt], dim="time")
    tp_daily = tp00.assign_coords(
        time=(tp00.time - np.timedelta64(1, "D")).dt.floor("D")
    )
    # Keep only this month's days; the last day is NaN if the next month is missing.
    daily["precip_mm"] = (tp_daily * 1000).clip(min=0).reindex(time=daily.time)

    return daily


def daily_to_csv(daily, csv_path):
    df = daily.to_dataframe().reset_index()
    df = df.dropna(subset=["temp_c"])  # ERA5-Land is NaN over ocean
    df = df.rename(columns={"time": "date", "latitude": "lat", "longitude": "lon"})
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df[["date", "lat", "lon", "temp_c", "rh_pct", "wind_kmh",
             "soil_moisture", "precip_mm"]]
    df = df.round({"lat": 2, "lon": 2, "temp_c": 2, "rh_pct": 1, "wind_kmh": 2,
                   "soil_moisture": 4, "precip_mm": 2})
    df.to_csv(csv_path, index=False)
    return len(df)


# --------------------------------------------------------------------------- main

def month_range(start, end):
    return [(p.year, p.month) for p in pd.period_range(start, end, freq="M")]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True, help="first month, YYYY-MM")
    ap.add_argument("--end", required=True, help="last month, YYYY-MM")
    ap.add_argument("--area", nargs=4, type=float, default=CANADA_AREA,
                    metavar=("N", "W", "S", "E"), help="bounding box (default: Canada)")
    ap.add_argument("--noon-hour", type=int, default=18,
                    help="UTC hour used as local noon (default 18 = noon in UTC-6)")
    ap.add_argument("--out-dir", default="datasets/weather_era5land", help="output folder")
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / "netcdf").mkdir(parents=True, exist_ok=True)
    (out / "csv").mkdir(parents=True, exist_ok=True)

    months = month_range(args.start, args.end)
    # Download one extra month so the last day's precipitation total is complete.
    extra = (pd.Period(args.end, freq="M") + 1)
    download_list = months + [(extra.year, extra.month)]

    import cdsapi
    client = cdsapi.Client()

    files = {}
    print("Downloading...")
    for y, m in download_list:
        try:
            files[(y, m)] = download_month(client, y, m, args.area, args.noon_hour,
                                           out / "netcdf")
        except Exception as e:  # e.g. the extra month is in the future
            if (y, m) == (extra.year, extra.month):
                print(f"  could not get {y}-{m:02d} ({e}); last day's precip will be blank")
            else:
                raise

    print("Converting to CSV...")
    for i, (y, m) in enumerate(months):
        ds = open_nc(files[(y, m)])
        nxt_key = download_list[i + 1]
        next_ds = open_nc(files[nxt_key]) if nxt_key in files else None

        daily = to_daily(ds, next_ds, args.noon_hour)
        csv_path = out / "csv" / f"era5land_daily_{y}_{m:02d}.csv"
        rows = daily_to_csv(daily, csv_path)
        print(f"  {csv_path.name}: {rows:,} rows")

        ds.close()
        if next_ds is not None:
            next_ds.close()

    print("Done.")


if __name__ == "__main__":
    main()
