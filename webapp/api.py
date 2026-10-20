"""Web API logic: loads the model once and turns predictions into JSON-ready dicts.

Kept free of HTTP code so it can be reused by another server or tested directly.
"""

import json
import threading

import joblib
import pandas as pd

from modeling.common import ERA5_DIR, MODEL_PATH, SEASON_MONTHS
from modeling.data_preparation import load_fires, load_static
from modeling.prediction import predict_area, prob_any_fire

CELL_COLS = ["lat", "lon", "distance_km", "p_fire", "fwi", "temp_c", "rh_pct", "wind_kmh",
             "precip_7d", "biomass", "hist_fires_50km"]
MAX_RADIUS_KM = 300
CANADA_BOUNDS = {"lat": (41, 84), "lon": (-142, -52)}


class WildfireAPI:
    """Holds the model and reference data in memory and answers info/predict requests."""

    def __init__(self, model_path=MODEL_PATH):
        """Load the model bundle, NFDB fire history and SCANFI fuel grid.

        Args:
            model_path: trained joblib bundle from `wildfire_lgbm train`.
        """
        self.bundle = joblib.load(model_path)
        self.fires = load_fires()
        self.static = load_static()
        # xarray/netCDF reads are not guaranteed to be thread-safe
        self._lock = threading.Lock()

    @staticmethod
    def info():
        """Date range covered by the ERA5-Land files, fire-season months and radius limit."""
        months = sorted(pd.Period(f"{p.stem[-7:-3]}-{p.stem[-2:]}", freq="M")
                        for p in ERA5_DIR.glob("era5land_????_??.nc"))
        first = months[0].start_time.date().isoformat() if months else None
        last = months[-1].end_time.date().isoformat() if months else None
        return {"first_date": first, "last_date": last,
                "season_months": list(SEASON_MONTHS), "max_radius_km": MAX_RADIUS_KM}

    def predict(self, lat, lon, radius_km, date):
        """Run a prediction and return query, summary, warnings and per-cell results.

        Args:
            lat, lon: centre point in degrees; must be inside Canada.
            radius_km: search radius, 0 < radius_km <= MAX_RADIUS_KM.
            date: day to predict, "YYYY-MM-DD".

        Raises:
            ValueError: invalid input or no data for the point/date.
        """
        lat, lon, radius_km = float(lat), float(lon), float(radius_km)
        date = pd.Timestamp(date).normalize()
        (lat_min, lat_max), (lon_min, lon_max) = CANADA_BOUNDS["lat"], CANADA_BOUNDS["lon"]
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            raise ValueError("Pick a point inside Canada")
        if not 0 < radius_km <= MAX_RADIUS_KM:
            raise ValueError(f"Radius must be between 0 and {MAX_RADIUS_KM} km")

        warnings = []
        with self._lock:
            rows = predict_area(lat, lon, radius_km, date, self.bundle, self.fires,
                                self.static, warn=warnings.append)
        cells = rows[[c for c in CELL_COLS if c in rows]].astype(float).round(6)
        return {
            "query": {"lat": lat, "lon": lon, "radius_km": radius_km,
                      "date": f"{date:%Y-%m-%d}"},
            "summary": {"n_cells": len(rows), "p_any": prob_any_fire(rows.p_fire),
                        "mean_p": float(rows.p_fire.mean()), "max_p": float(rows.p_fire.max())},
            "warnings": warnings,
            # to_json turns NaN into null; json.dumps would emit invalid NaN
            "cells": json.loads(cells.to_json(orient="records")),
        }
