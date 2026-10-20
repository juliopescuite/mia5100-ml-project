"""Prediction: per-cell fire probability around a point on one day."""

import joblib
import numpy as np
import pandas as pd

from modeling.common import (MODEL_PATH, PRED_DIR, ROOT, SEASON_MONTHS, haversine_km,
                             to_true_probability)
from modeling.data_preparation import (era5_path, load_cwfis, load_daily_weather, load_fires,
                                       load_static)
from modeling.features import add_tabular_features, gather_weather


def predict_area(lat, lon, radius_km, date, bundle, fires, static, warn=print):
    """Per-cell fire probability for every land cell within radius_km of (lat, lon) on date.

    Args:
        lat, lon: centre point in degrees.
        radius_km: search radius; if no cell is inside it, the nearest land cell is used.
        date: day to predict ("YYYY-MM-DD" or Timestamp).
        bundle: trained model bundle loaded from the joblib file.
        fires: NFDB fire starts (for the fire-history feature).
        static: SCANFI fuel grid, or None.
        warn: callback for non-fatal warnings (default prints them).

    Returns:
        DataFrame of cells sorted by p_fire (highest first).

    Raises:
        ValueError: no ERA5-Land data for the date, or no land cells near the point.
    """
    date = pd.Timestamp(date).normalize()
    month = date.to_period("M")
    if date.month not in SEASON_MONTHS:
        warn("warning: the model was trained on Apr-Oct only; off-season output is unreliable")

    pad_lat = radius_km / 111 + 0.2
    pad_lon = radius_km / (111 * np.cos(np.radians(lat))) + 0.2
    bbox = (lat + pad_lat, lon - pad_lon, lat - pad_lat, lon + pad_lon)
    if not era5_path(month).exists():
        raise ValueError(f"No ERA5-Land data for {date:%Y-%m-%d}")
    first = month - 1 if era5_path(month - 1).exists() else month
    daily = load_daily_weather(first, month, bbox)
    times = pd.DatetimeIndex(daily.time.values)
    if date not in times:
        raise ValueError(f"No ERA5-Land data for {date:%Y-%m-%d}")
    ti = times.get_loc(date)

    glat, glon = np.meshgrid(daily.latitude.values, daily.longitude.values, indexing="ij")
    dist = haversine_km(lat, lon, glat, glon)
    land = daily.temp_c.isel(time=ti).notnull().values
    if not land.any():
        raise ValueError(f"No land grid cells near ({lat}, {lon})")
    inside = land & (dist <= radius_km)
    if not inside.any():                       # radius smaller than a cell: use the nearest one
        inside = land & (dist == dist[land].min())
    yi, xi = np.nonzero(inside)

    rows = pd.DataFrame({"date": date, "lat": glat[yi, xi], "lon": glon[yi, xi],
                         "distance_km": dist[yi, xi]})
    rows = gather_weather(rows, daily, np.full(len(yi), ti), yi, xi)
    cwfis = load_cwfis([date])
    if cwfis.empty:
        warn("warning: no CWFIS station data for this date; FWI features will be missing")
    rows = add_tabular_features(rows, cwfis, static, fires, bundle["hist_before_year"])

    p_model = bundle["model"].predict_proba(rows[bundle["features"]])[:, 1]
    rows["p_fire"] = to_true_probability(p_model, bundle["neg_rate"])
    return rows.sort_values("p_fire", ascending=False)


def prob_any_fire(p_cells):
    """P(at least one new fire) = 1 - prod(1 - p_cell), assuming independent cells."""
    return float(1 - np.prod(1 - np.asarray(p_cells)))


def predict(lat, lon, radius_km, date, model_path=MODEL_PATH):
    """Print a prediction report and save per-cell results to PRED_DIR as CSV.

    Args:
        lat, lon: centre point in degrees.
        radius_km: search radius in km.
        date: day to predict, "YYYY-MM-DD".
        model_path: trained joblib bundle.
    """
    date = pd.Timestamp(date).normalize()
    try:
        rows = predict_area(lat, lon, radius_km, date, joblib.load(model_path),
                            load_fires(), load_static())
    except ValueError as e:
        raise SystemExit(str(e))

    p_any = prob_any_fire(rows.p_fire)
    print(f"\n{len(rows)} grid cells within {radius_km} km of "
          f"({lat}, {lon}) on {date:%Y-%m-%d}")
    print(f"  mean cell probability     : {rows.p_fire.mean():.5f}")
    print(f"  max cell probability      : {rows.p_fire.max():.5f}")
    print(f"  P(at least one new fire)  : {p_any:.4f}")
    show = ["lat", "lon", "distance_km", "p_fire", "fwi", "temp_c", "rh_pct", "precip_7d"]
    print("\nHighest-risk cells:\n" + rows[show].head(10).round(4).to_string(index=False))

    PRED_DIR.mkdir(exist_ok=True)
    out = PRED_DIR / f"fire_risk_{date:%Y%m%d}_{lat}_{lon}_{radius_km}km.csv"
    rows.to_csv(out, index=False)
    print(f"\nSaved per-cell predictions to {out.relative_to(ROOT)}")
