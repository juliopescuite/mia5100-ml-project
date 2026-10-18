#!/usr/bin/env python3
"""
Daily wildfire-ignition probability on a ~10 km grid with LightGBM.

The grid is the native ERA5-Land 0.1 deg grid (about 11 km north-south and 5-7 km
east-west at Canadian latitudes). Each row is one (grid cell, day) and the target is
"a fire from the NFDB started in this cell on this day".

Inputs (see README.md for sources and download links):
    datasets/weather_era5land/netcdf/era5land_YYYY_MM.nc  daily weather (via converters/era5land_to_csv.py)
    datasets/fire_occurrence_nfdb/NFDB_point_large_fires.csv       fire starts (target)
    datasets/fire_weather_index_cwfis/cwfis_fwi2020sv3.0_ll.parquet station FWI indices
    datasets/forest_fuel_scanfi/SCANFI_*.tif               fuel/forest attributes (static)

Usage (run from the project root):
    # 1. once: aggregate SCANFI rasters onto the ERA5-Land grid
    python -m modeling.wildfire_lgbm build-static

    # 2. train on the months you have ERA5-Land files for
    python -m modeling.wildfire_lgbm train --start 2025-04 --end 2025-08

    # 3. predict for every grid cell within a radius of a point on a given day
    python -m modeling.wildfire_lgbm predict --lat 55.0 --lon -115.0 --radius-km 50 --date 2025-07-15
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, log_loss, precision_recall_curve, roc_auc_score)
from sklearn.neighbors import BallTree

from converters.era5land_to_csv import open_nc, to_daily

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
LOOKBACK_DAYS = 30         # longest rolling window in weather_features()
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


# --------------------------------------------------------------------------- helpers

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def grid_index(values, axis):
    """Index of the nearest grid line for each value (works for ascending or descending axes)."""
    step = axis[1] - axis[0]
    idx = np.rint((np.asarray(values) - axis[0]) / step).astype(int)
    ok = (idx >= 0) & (idx < len(axis))
    return np.clip(idx, 0, len(axis) - 1), ok


def to_true_probability(p, neg_rate):
    """Undo negative down-sampling: true odds = model odds * sampling rate."""
    odds = p / (1 - p) * neg_rate
    return odds / (1 + odds)


# --------------------------------------------------------------------------- ERA5-Land

def era5_path(period):
    return ERA5_DIR / f"era5land_{period.year}_{period.month:02d}.nc"


def _crop(ds, bbox):
    if bbox is None:
        return ds
    north, west, south, east = bbox
    lat, lon = ds.latitude.values, ds.longitude.values
    return ds.isel(latitude=np.nonzero((lat <= north) & (lat >= south))[0],
                   longitude=np.nonzero((lon >= west) & (lon <= east))[0])


def load_daily_weather(first, last, bbox=None):
    """Daily ERA5-Land grid (time, latitude, longitude) for months first..last."""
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


def _roll_sum(da, n):
    # cumulative-sum trick: much lighter on memory than DataArray.rolling() without bottleneck
    c = da.fillna(0).cumsum("time")
    return c - c.shift(time=n, fill_value=0)


def _roll_mean(da, n):
    return _roll_sum(da, n) / _roll_sum(da.notnull().astype("float32"), n)


def weather_features(daily):
    """Yield (name, DataArray) for each weather feature. Windows only look back in time."""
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
    """Copy weather features at (time, lat, lon) indices into the rows DataFrame."""
    for name, da in weather_features(daily):
        rows[name] = da.transpose("time", "latitude", "longitude").values[ti, yi, xi]
    return rows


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
    """CWFIS station observations with a complete set of FWI indices, one row per station-day."""
    c = pd.read_parquet(CWFIS_PARQUET, columns=["rep_date", "lat", "lon", *FWI_COLS])
    c["date"] = pd.to_datetime(c.pop("rep_date")).dt.normalize()
    if dates is not None:
        c = c[c.date.isin(pd.DatetimeIndex(dates).normalize())]
    return c.dropna(subset=FWI_COLS).drop_duplicates(subset=["date", "lat", "lon"])


def load_static():
    if STATIC_CACHE.exists():
        return pd.read_parquet(STATIC_CACHE)
    print(f"  (no {STATIC_CACHE.relative_to(ROOT)}; run build-static for fuel features)")
    return None


def static_grids(static, lat, lon):
    """Static columns as 2-D arrays aligned with an ERA5 (lat, lon) grid."""
    if static is None:
        return {}
    s = static.set_index(["lat", "lon"])
    full = pd.MultiIndex.from_product([np.round(lat, 2), np.round(lon, 2)])
    return {c: s[c].reindex(full).to_numpy().reshape(len(lat), len(lon)) for c in s.columns}


def add_fwi_features(rows, cwfis, k=3, max_km=200):
    """Inverse-distance-weighted FWI indices from the k nearest stations reporting that day."""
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
    """Fires per year within radius_km, using only years before `before_year` (no leakage)."""
    past = fires[fires.year < before_year]
    if past.empty:
        return np.zeros(len(lat), dtype="float32")
    tree = BallTree(np.radians(past[["lat", "lon"]].to_numpy()), metric="haversine")
    counts = tree.query_radius(np.radians(np.c_[lat, lon]), r=radius_km / EARTH_KM,
                               count_only=True)
    return (counts / (before_year - past.year.min())).astype("float32")


def add_tabular_features(rows, cwfis, static, fires, hist_before_year):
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


# --------------------------------------------------------------------------- build-static

def aggregate_raster(path, factor):
    """Average a 30 m SCANFI raster into ~factor*30 m blocks; return centre lat/lon and values."""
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


def build_static(args):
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
        plat, plon, vals = aggregate_raster(path, args.factor)
        tree = BallTree(np.radians(np.c_[plat, plon]), metric="haversine")
        d, j = tree.query(query, k=1)
        v = vals[j[:, 0]]
        v[d[:, 0] * EARTH_KM > args.max_km] = np.nan       # outside Canada / no SCANFI pixel
        df[name] = v

    df = df.dropna(subset=[c for c in SCANFI_LAYERS if c in df], how="all")
    STATIC_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(STATIC_CACHE, index=False)
    print(f"Saved {len(df):,} grid cells to {STATIC_CACHE.relative_to(ROOT)}")


# --------------------------------------------------------------------------- train

def iter_month_windows(start, end):
    """Yield (month, daily weather incl. LOOKBACK_DAYS of history, days in month)."""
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
    """All fire cell-days in the month plus a random `neg_rate` share of no-fire cell-days."""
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


def evaluate(y, p_model, neg_rate, fwi=None):
    """Ranking, probability and threshold metrics on a (down-sampled) labelled set.

    Probability metrics use the model-scale probabilities, which match the sampled class
    balance. Calibration on the real, un-sampled population is checked by re-weighting
    each sampled negative by 1/neg_rate and comparing expected with observed fire counts.
    """
    y = np.asarray(y)
    base = y.mean()
    order = np.argsort(-p_model)

    # threshold that maximises F1 on this set
    prec, rec, thr = precision_recall_curve(y, p_model)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    best = int(np.argmax(f1[:-1]))
    pred = p_model >= thr[best]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    p_true = to_true_probability(p_model, neg_rate)
    weight = np.where(y == 1, 1.0, 1.0 / neg_rate)
    m = {"n": int(len(y)), "positives": int(y.sum()), "base_rate": float(base),
         "pr_auc": float(average_precision_score(y, p_model)),
         "roc_auc": float(roc_auc_score(y, p_model)),
         "log_loss": float(log_loss(y, p_model)),
         "brier": float(brier_score_loss(y, p_model)),
         "brier_skill": float(1 - brier_score_loss(y, p_model) / (base * (1 - base))),
         "accuracy_at_0.5": float(accuracy_score(y, p_model >= 0.5)),
         "accuracy_all_no_fire": float(1 - base),
         "best_f1_threshold": float(thr[best]),
         "precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1)),
         "f1": float(f1[best]), "accuracy": float((tp + tn) / len(y)),
         "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
         "expected_fires_population": float((weight * p_true).sum()),
         "observed_fires": int(y.sum())}
    for pct in (1, 5, 10):
        top = order[: max(1, len(y) * pct // 100)]
        m[f"recall_top_{pct}pct"] = float(y[top].sum() / y.sum())
        m[f"lift_top_{pct}pct"] = float(y[top].mean() / base)
    if fwi is not None:                       # baseline: rank cells by the FWI index alone
        score = np.nan_to_num(np.asarray(fwi, dtype=float), nan=-1.0)
        m["baseline_fwi_pr_auc"] = float(average_precision_score(y, score))
        m["baseline_fwi_roc_auc"] = float(roc_auc_score(y, score))
    return m


def train(args):
    rng = np.random.default_rng(args.seed)
    fires = load_fires()
    static = load_static()

    frames = []
    for p, window, n_days in iter_month_windows(args.start, args.end):
        print(f"  {p}: sampling cell-days")
        if p.month not in SEASON_MONTHS:
            print("    outside fire season (Apr-Oct), skipped")
            continue
        grids = static_grids(static, window.latitude.values, window.longitude.values)
        region = (np.isfinite(grids["biomass"]) if "biomass" in grids
                  else np.ones((window.sizes["latitude"], window.sizes["longitude"]), bool))
        frames.append(sample_month(window, n_days, fires, region, args.neg_rate, rng))
    data = pd.concat(frames, ignore_index=True)

    print("Adding FWI, fuel, fire-history and calendar features ...")
    hist_before = pd.Period(args.start, freq="M").year
    data = add_tabular_features(data, load_cwfis(data.date.unique()), static, fires, hist_before)

    # time-based split: never validate on days that come before training days
    cutoff = (pd.Timestamp(args.valid_from) if args.valid_from
              else data.date.drop_duplicates().quantile(0.75).normalize())
    tr, va = data[data.date < cutoff], data[data.date >= cutoff]
    print(f"Train: {len(tr):,} rows ({tr.fire.sum()} fires) before {cutoff:%Y-%m-%d}; "
          f"valid: {len(va):,} rows ({va.fire.sum()} fires)")
    if tr.fire.sum() == 0 or va.fire.sum() == 0:
        raise SystemExit("Need fires on both sides of the split; widen --start/--end or "
                         "set --valid-from.")

    params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  n_estimators=2000, random_state=args.seed, verbose=-1)
    model = lgb.LGBMClassifier(**params)
    t0 = time.perf_counter()
    model.fit(tr[FEATURES], tr.fire, eval_X=(va[FEATURES],), eval_y=(va.fire,),
              eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(100)])
    best = model.best_iteration_ or params["n_estimators"]
    fit_seconds = time.perf_counter() - t0
    train_metrics = evaluate(tr.fire.to_numpy(), model.predict_proba(tr[FEATURES])[:, 1],
                             args.neg_rate, tr.fwi)
    metrics = evaluate(va.fire.to_numpy(), model.predict_proba(va[FEATURES])[:, 1],
                       args.neg_rate, va.fwi)
    print(f"Fit: best iteration {best} of {params['n_estimators']}, {fit_seconds:.1f} s")
    print(f"Train metrics: {json.dumps(train_metrics, indent=2)}")
    print(f"Validation metrics: {json.dumps(metrics, indent=2)}")

    # refit on all sampled data with the number of trees chosen by early stopping
    final = lgb.LGBMClassifier(**{**params, "n_estimators": best}).fit(data[FEATURES], data.fire)
    gain = pd.Series(final.booster_.feature_importance("gain"), index=FEATURES)
    print("Top features by gain:\n" + (gain / gain.sum()).sort_values(ascending=False)
          .head(15).round(3).to_string())

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": FEATURES, "neg_rate": args.neg_rate,
                 "hist_before_year": hist_before, "trained_on": [args.start, args.end],
                 "valid_from": str(cutoff.date()), "metrics": metrics,
                 "train_metrics": train_metrics, "best_iteration": best}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH.relative_to(ROOT)}")


# --------------------------------------------------------------------------- predict

def predict(args):
    bundle = joblib.load(args.model)
    date = pd.Timestamp(args.date).normalize()
    month = date.to_period("M")
    if date.month not in SEASON_MONTHS:
        print("warning: the model was trained on Apr-Oct only; off-season output is unreliable")

    pad_lat = args.radius_km / 111 + 0.2
    pad_lon = args.radius_km / (111 * np.cos(np.radians(args.lat))) + 0.2
    bbox = (args.lat + pad_lat, args.lon - pad_lon, args.lat - pad_lat, args.lon + pad_lon)
    first = month - 1 if era5_path(month - 1).exists() else month
    daily = load_daily_weather(first, month, bbox)
    times = pd.DatetimeIndex(daily.time.values)
    if date not in times:
        raise SystemExit(f"No ERA5-Land data for {date:%Y-%m-%d}")
    ti = times.get_loc(date)

    glat, glon = np.meshgrid(daily.latitude.values, daily.longitude.values, indexing="ij")
    dist = haversine_km(args.lat, args.lon, glat, glon)
    land = daily.temp_c.isel(time=ti).notnull().values
    inside = land & (dist <= args.radius_km)
    if not inside.any():                       # radius smaller than a cell: use the nearest one
        inside = land & (dist == dist[land].min())
    yi, xi = np.nonzero(inside)

    rows = pd.DataFrame({"date": date, "lat": glat[yi, xi], "lon": glon[yi, xi],
                         "distance_km": dist[yi, xi]})
    rows = gather_weather(rows, daily, np.full(len(yi), ti), yi, xi)
    cwfis = load_cwfis([date])
    if cwfis.empty:
        print("warning: no CWFIS station data for this date; FWI features will be missing")
    rows = add_tabular_features(rows, cwfis, load_static(), load_fires(),
                                bundle["hist_before_year"])

    p_model = bundle["model"].predict_proba(rows[bundle["features"]])[:, 1]
    rows["p_fire"] = to_true_probability(p_model, bundle["neg_rate"])
    rows = rows.sort_values("p_fire", ascending=False)

    p_any = 1 - np.prod(1 - rows.p_fire.to_numpy())
    print(f"\n{len(rows)} grid cells within {args.radius_km} km of "
          f"({args.lat}, {args.lon}) on {date:%Y-%m-%d}")
    print(f"  mean cell probability     : {rows.p_fire.mean():.5f}")
    print(f"  max cell probability      : {rows.p_fire.max():.5f}")
    print(f"  P(at least one new fire)  : {p_any:.4f}")
    show = ["lat", "lon", "distance_km", "p_fire", "fwi", "temp_c", "rh_pct", "precip_7d"]
    print("\nHighest-risk cells:\n" + rows[show].head(10).round(4).to_string(index=False))

    PRED_DIR.mkdir(exist_ok=True)
    out = PRED_DIR / f"fire_risk_{date:%Y%m%d}_{args.lat}_{args.lon}_{args.radius_km}km.csv"
    rows.to_csv(out, index=False)
    print(f"\nSaved per-cell predictions to {out.relative_to(ROOT)}")


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("build-static", help="aggregate SCANFI rasters onto the ERA5-Land grid")
    s.add_argument("--factor", type=int, default=333, help="30 m pixels per block (333 = ~10 km)")
    s.add_argument("--max-km", type=float, default=15, help="max distance to a SCANFI block")
    s.set_defaults(func=build_static)

    t = sub.add_parser("train", help="train the LightGBM model")
    t.add_argument("--start", default="2025-04", help="first month, YYYY-MM")
    t.add_argument("--end", default="2025-08", help="last month, YYYY-MM")
    t.add_argument("--valid-from", help="first validation day, YYYY-MM-DD "
                                        "(default: last 25%% of sampled days)")
    t.add_argument("--neg-rate", type=float, default=0.003,
                   help="share of no-fire cell-days kept for training")
    t.add_argument("--seed", type=int, default=42)
    t.set_defaults(func=train)

    p = sub.add_parser("predict", help="fire probability for cells around a point on one day")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--radius-km", type=float, default=25)
    p.add_argument("--date", required=True, help="YYYY-MM-DD")
    p.add_argument("--model", default=MODEL_PATH)
    p.set_defaults(func=predict)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
