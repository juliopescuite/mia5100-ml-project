"""Dataset loading, cleaning and preparation: ERA5-Land, NFDB, CWFIS, SCANFI and the
sampled (cell, day) training table."""

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.neighbors import BallTree

from converters.era5land_to_csv import open_nc, to_daily
from modeling.common import (CWFIS_PARQUET, EARTH_KM, ERA5_DIR, FWI_COLS, LOOKBACK_DAYS,
                             NFDB_CSV, NOON_HOUR, ROOT, SCANFI_DIR, SCANFI_LAYERS,
                             STATIC_CACHE, grid_index)
from modeling.features import gather_weather


# --------------------------------------------------------------------------- ERA5-Land

def era5_path(period):
    """Path of the ERA5-Land NetCDF file for a month.

    Args:
        period: pandas monthly Period, e.g. pd.Period("2025-07", "M").
    """
    return ERA5_DIR / f"era5land_{period.year}_{period.month:02d}.nc"


def _crop(ds, bbox):
    """Crop a dataset to bbox = (north, west, south, east) in degrees; None keeps everything."""
    if bbox is None:
        return ds
    north, west, south, east = bbox
    lat, lon = ds.latitude.values, ds.longitude.values
    return ds.isel(latitude=np.nonzero((lat <= north) & (lat >= south))[0],
                   longitude=np.nonzero((lon >= west) & (lon <= east))[0])


def load_daily_weather(first, last, bbox=None):
    """Daily ERA5-Land grid (time, latitude, longitude) for months first..last.

    Args:
        first, last: first and last month (Period or "YYYY-MM"), inclusive.
        bbox: optional (north, west, south, east) crop in degrees.
    """
    parts = []
    for p in pd.period_range(first, last, freq="M"):
        if not era5_path(p).exists():
            raise FileNotFoundError(f"{era5_path(p)} is missing; download it with "
                                    f"converters/era5land_to_csv.py --start {p} --end {p}")
        ds = _crop(open_nc(era5_path(p)), bbox)
        nxt = _crop(open_nc(era5_path(p + 1)), bbox) if era5_path(p + 1).exists() else None
        parts.append(to_daily(ds, nxt, NOON_HOUR).load())
        ds.close()
        if nxt is not None:
            nxt.close()
    daily = xr.concat(parts, dim="time").transpose("time", "latitude", "longitude")
    return daily.astype("float32")


# --------------------------------------------------------------------------- other sources

def load_fires():
    """NFDB fire starts with a usable date and location; prescribed burns removed."""
    f = pd.read_csv(NFDB_CSV, low_memory=False,
                    usecols=["latitude", "longitude", "year", "month", "day", "prescribed"])
    f = f.rename(columns={"latitude": "lat", "longitude": "lon"})
    f = f[f["prescribed"].ne("PB")].drop(columns="prescribed")
    f = f.dropna(subset=["lat", "lon", "year"])
    f = f[f.lat.between(41, 84) & f.lon.between(-142, -52)]
    dated = f.month.between(1, 12) & f.day.between(1, 31)
    f["date"] = pd.to_datetime(
        pd.DataFrame({"year": f.year, "month": f.month.where(dated, 1),
                      "day": f.day.where(dated, 1)}), errors="coerce").where(dated)
    return f.drop_duplicates(subset=["lat", "lon", "date"]).reset_index(drop=True)


def load_cwfis(dates=None):
    """CWFIS station observations with a complete set of FWI indices, one row per station-day.

    Args:
        dates: optional list of days to keep; None keeps every day.
    """
    c = pd.read_parquet(CWFIS_PARQUET, columns=["rep_date", "lat", "lon", *FWI_COLS])
    c["date"] = pd.to_datetime(c.pop("rep_date")).dt.normalize()
    if dates is not None:
        c = c[c.date.isin(pd.DatetimeIndex(dates).normalize())]
    return c.dropna(subset=FWI_COLS).drop_duplicates(subset=["date", "lat", "lon"])


def load_static():
    """SCANFI fuel grid built by build_static(), or None if it has not been built yet."""
    if STATIC_CACHE.exists():
        return pd.read_parquet(STATIC_CACHE)
    print(f"  (no {STATIC_CACHE.relative_to(ROOT)}; run build-static for fuel features)")
    return None


def static_grids(static, lat, lon):
    """Static columns as 2-D arrays aligned with an ERA5 (lat, lon) grid.

    Args:
        static: fuel grid from load_static() (or None, which returns {}).
        lat, lon: 1-D ERA5 latitude and longitude axes.
    """
    if static is None:
        return {}
    s = static.set_index(["lat", "lon"])
    full = pd.MultiIndex.from_product([np.round(lat, 2), np.round(lon, 2)])
    return {c: s[c].reindex(full).to_numpy().reshape(len(lat), len(lon)) for c in s.columns}


# --------------------------------------------------------------------------- SCANFI fuel grid

def aggregate_raster(path, factor):
    """Average a 30 m SCANFI raster into blocks; return block-centre lat, lon and values.

    Args:
        path: SCANFI GeoTIFF.
        factor: 30 m pixels per block side (333 gives ~10 km blocks).
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import xy
    from rasterio.warp import transform

    with rasterio.open(path) as src:
        if not src.overviews(1):
            print(f"  note: {path.name} has no .ovr overview file next to it; this read "
                  f"decompresses the full 30 m raster and can take a long time")
        h, w = src.height // factor, src.width // factor
        data = src.read(1, out_shape=(h, w), resampling=Resampling.average, masked=True)
        tr = src.transform * src.transform.scale(src.width / w, src.height / h)
        crs = src.crs
    rows, cols = np.nonzero(~np.ma.getmaskarray(data))
    xs, ys = xy(tr, rows, cols)
    lon, lat = transform(crs, "EPSG:4326", xs, ys)
    return np.asarray(lat), np.asarray(lon), data[rows, cols].astype("float32").filled(np.nan)


def build_static(factor=333, max_km=15):
    """Put each SCANFI layer on the ERA5-Land grid and save it to STATIC_CACHE.

    Args:
        factor: 30 m pixels per aggregation block (see aggregate_raster).
        max_km: ERA5 cells farther than this from any SCANFI block get NaN (outside Canada).
    """
    any_nc = next(ERA5_DIR.glob("era5land_*.nc"))
    with open_nc(any_nc) as grid:
        lat, lon = grid.latitude.values, grid.longitude.values
    glat, glon = np.meshgrid(lat, lon, indexing="ij")
    df = pd.DataFrame({"lat": glat.ravel().round(2), "lon": glon.ravel().round(2)})
    query = np.radians(np.c_[glat.ravel(), glon.ravel()])

    for name, pattern in SCANFI_LAYERS.items():
        path = next(SCANFI_DIR.glob(pattern), None)
        if path is None:
            print(f"  skipping {name}: no file matching {pattern}")
            continue
        print(f"  aggregating {path.name} ...")
        plat, plon, vals = aggregate_raster(path, factor)
        tree = BallTree(np.radians(np.c_[plat, plon]), metric="haversine")
        d, j = tree.query(query, k=1)
        v = vals[j[:, 0]]
        v[d[:, 0] * EARTH_KM > max_km] = np.nan       # outside Canada / no SCANFI pixel
        df[name] = v

    df = df.dropna(subset=[c for c in SCANFI_LAYERS if c in df], how="all")
    STATIC_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(STATIC_CACHE, index=False)
    print(f"Saved {len(df):,} grid cells to {STATIC_CACHE.relative_to(ROOT)}")


# --------------------------------------------------------------------------- training table

def iter_month_windows(start, end):
    """Yield (month, daily weather incl. LOOKBACK_DAYS of history, days in month).

    Args:
        start, end: first and last month, "YYYY-MM", inclusive.
    """
    buffer = None
    first = pd.Period(start, freq="M")
    if era5_path(first - 1).exists():
        buffer = load_daily_weather(first - 1, first - 1).isel(time=slice(-LOOKBACK_DAYS, None))
    for p in pd.period_range(start, end, freq="M"):
        month = load_daily_weather(p, p)
        window = month if buffer is None else xr.concat([buffer, month], dim="time")
        yield p, window, month.sizes["time"]
        buffer = window.isel(time=slice(-LOOKBACK_DAYS, None))


def sample_month(window, n_days, fires, region, neg_rate, rng):
    """All fire cell-days in the month plus a random `neg_rate` share of no-fire cell-days.

    Args:
        window: daily weather from iter_month_windows (history days first, then the month).
        n_days: number of days in the month (the last n_days of window).
        fires: NFDB fire starts from load_fires().
        region: 2-D boolean mask of cells eligible for sampling.
        neg_rate: probability of keeping each no-fire cell-day.
        rng: numpy random Generator.

    Returns:
        DataFrame with date, lat, lon, fire (0/1) and the weather features.
    """
    lat, lon = window.latitude.values, window.longitude.values
    offset = window.sizes["time"] - n_days
    days = pd.DatetimeIndex(window.time.values[offset:])
    land = window.temp_c.isel(time=-1).notnull().values & region

    fm = fires[fires.date.isin(days)]
    yi, oky = grid_index(fm.lat, lat)
    xi, okx = grid_index(fm.lon, lon)
    ti = days.get_indexer(fm.date)
    keep = oky & okx & land[yi, xi]
    pos = np.unique(np.c_[ti, yi, xi][keep], axis=0)

    cy, cx = np.nonzero(land)
    nt, nc = np.nonzero(rng.random((n_days, len(cy))) < neg_rate)
    neg = np.c_[nt, cy[nc], cx[nc]]
    pos_keys = {tuple(r) for r in pos}
    neg = neg[[tuple(r) not in pos_keys for r in neg]]

    idx = np.concatenate([pos, neg]).astype(int)
    rows = pd.DataFrame({"date": days[idx[:, 0]], "lat": lat[idx[:, 1]], "lon": lon[idx[:, 2]],
                         "fire": np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype("int8")})
    print(f"    {len(fm)} fires in NFDB, {len(pos)} usable fire cell-days, {len(neg):,} negatives")
    return gather_weather(rows, window, offset + idx[:, 0], idx[:, 1], idx[:, 2])
