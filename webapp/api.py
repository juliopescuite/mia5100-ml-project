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

"""Web API logic: loads the model once and turns predictions into JSON-ready dicts.

Kept free of HTTP code so it can be reused by another server or tested directly.
"""

import json
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from modeling.config import (CANADA_BOUNDS, FIRE_SEASON_MONTHS, FIRST_TRAINING_YEAR, MODEL_PATH,
                             NEXT_7_DAYS_MODEL_PATH)
from modeling.geo_utils import haversine_km, prob_at_least_one
from modeling.step1_data_preparation import cwfis, era5land, nfdb
from modeling.step2_feature_engineering.snowpack import SNOW_COVER_MM
from modeling.step4_model_prediction.predict import (USUAL_WEATHER_COLS, predict_day,
                                                     predict_month, usual_weather)

# per-cell values sent to the map: risk, the main drivers and the snow/fuel layers
CELL_COLS = ["lat", "lon", "distance_km", "p_fire", "fwi", "temp_c", "rh_pct", "wind_kmh",
             "precip_7d", "precip_month_mm", "snow_swe_mm", "snow_cover_pct", "biomass",
             "forest_cover_pct", "black_spruce_pct", "observed_fires_per_year"]
MAX_RADIUS_KM = 300
STATION_MARGIN_KM = 50      # also show stations just outside the circle (they feed the IDW)
FIRE_COLS = ["lat", "lon", "date", "size_ha", "cause", "firename", "src_agency", "distance_km"]


def to_records(df):
    """DataFrame -> list of dicts with NaN as null (json.dumps would emit invalid NaN)."""
    return json.loads(df.to_json(orient="records", double_precision=6))


def finite_or_none(values):
    """Replace NaN/inf in a flat dict of numbers by None (valid JSON null)."""
    if values is None:
        return None
    return {k: (float(v) if v is not None and np.isfinite(v) else None) for k, v in values.items()}


class WildfireAPI:
    """Holds the models in memory and answers info/predict requests."""

    def __init__(self, model_path=MODEL_PATH, next_7_days_model_path=NEXT_7_DAYS_MODEL_PATH):
        """Load the daily model (`python -m modeling train`) and, if it exists, the 7-day
        model (`python -m modeling train --next-7-days`)."""
        self.bundles = {1: joblib.load(model_path)}
        if next_7_days_model_path and Path(next_7_days_model_path).exists():
            bundle = joblib.load(next_7_days_model_path)
            self.bundles[bundle.get("forecast_days", 7)] = bundle
        self.stations = cwfis.station_list()
        # xarray/pandas caches are filled lazily; serialise requests that may fill them
        self._lock = threading.Lock()

    def info(self):
        """Data coverage shown in the page: weather dates, FWI end date and limits."""
        # the record is continuous from FIRST_TRAINING_YEAR (an isolated 2020-01 file is ignored)
        months = [p for p in era5land.available_months() if p.year >= FIRST_TRAINING_YEAR]
        return {"first_date": months[0].start_time.date().isoformat() if months else None,
                "last_date": months[-1].end_time.date().isoformat() if months else None,
                "fwi_last_date": cwfis.last_observation_date().date().isoformat(),
                "season_months": list(FIRE_SEASON_MONTHS), "max_radius_km": MAX_RADIUS_KM,
                "forecast_days": sorted(self.bundles)}

    def stations_near(self, lat, lon, radius_km, date=None):
        """CWFIS weather stations within the circle (+ margin), with that day's FWI codes."""
        st = self.stations
        st = st.assign(distance_km=haversine_km(lat, lon, st.lat.to_numpy(), st.lon.to_numpy()))
        st = st[st.distance_km <= radius_km + STATION_MARGIN_KM]
        if date is not None:
            obs = cwfis.load_observations([date])[["aes", "ffmc", "dmc", "dc", "fwi"]]
            st = st.merge(obs, on="aes", how="left")
            st = st[st.last_date >= date - pd.Timedelta(days=365)]   # active stations only
        else:
            st = st[st.last_date >= cwfis.last_observation_date() - pd.Timedelta(days=365)]
        st = st.assign(first_date=st.first_date.dt.strftime("%Y-%m-%d"),
                       last_date=st.last_date.dt.strftime("%Y-%m-%d"))
        return to_records(st.drop(columns="distance_km").round(3))

    def fires_near(self, lat, lon, radius_km, date=None, month=None, days=1):
        """NFDB large fires (>= 200 ha) that started inside the circle in the selected period.

        Day: fires starting that day. Next 7 days: fires starting on days d+1 .. d+7 (the
        window the 7-day model covers). Month: fires starting in that calendar month from
        FIRST_TRAINING_YEAR on (the years behind the "usual" climatology). Largest first.
        """
        f = nfdb.load_fires().dropna(subset=["date"])
        if date is not None:
            start = date + pd.Timedelta(days=1 if days > 1 else 0)
            f = f[f.date.between(start, start + pd.Timedelta(days=days - 1))]
        else:
            f = f[(f.date.dt.month == month) & (f.year >= FIRST_TRAINING_YEAR)]
        f = f.assign(distance_km=haversine_km(lat, lon, f.lat.to_numpy(), f.lon.to_numpy()))
        f = f[f.distance_km <= radius_km].sort_values("size_ha", ascending=False)
        f = f.assign(date=f.date.dt.strftime("%Y-%m-%d"))
        return to_records(f[FIRE_COLS].round({"distance_km": 1, "size_ha": 1}))

    def predict(self, lat, lon, radius_km, date=None, month=None, days=1):
        """Forecast for one day (`date`) or a typical calendar month (`month` 1-12).

        With a date, `days` picks the model: 1 = a fire starts on that day, 7 = a fire starts
        in the 7 days after it. The month view always uses the daily climatology.

        Returns query, summary, warnings, usual weather (and the day's actual weather),
        per-cell results, nearby stations and the observed large fires.

        Raises:
            ValueError: invalid input or no data for the point/date.
        """
        lat, lon, radius_km = float(lat), float(lon), float(radius_km)
        (lat_min, lat_max), (lon_min, lon_max) = CANADA_BOUNDS["lat"], CANADA_BOUNDS["lon"]
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            raise ValueError("Pick a point inside Canada")
        if not 0 < radius_km <= MAX_RADIUS_KM:
            raise ValueError(f"Radius must be between 0 and {MAX_RADIUS_KM} km")
        if (date is None) == (month is None):
            raise ValueError("Give either a date or a month")
        days = int(days) if date is not None else 1
        if days not in self.bundles:
            raise ValueError(f"No {days}-day model loaded (available: {sorted(self.bundles)})")
        bundle = self.bundles[days]

        warnings = []
        with self._lock:
            if date is not None:
                date = pd.Timestamp(date).normalize()
                month = date.month
                rows = predict_day(lat, lon, radius_km, date, bundle, warn=warnings.append)
                actual = {c: float(rows[c].mean()) for c in USUAL_WEATHER_COLS}
                actual["snow_cover_pct"] = float(100 * (rows.snow_swe_mm > SNOW_COVER_MM).mean())
            else:
                month = int(month)
                if not 1 <= month <= 12:
                    raise ValueError("Month must be between 1 and 12")
                rows = predict_month(lat, lon, radius_km, month, warn=warnings.append)
                actual = None
            usual = usual_weather(lat, lon, radius_km, month)
            stations = self.stations_near(lat, lon, radius_km, date)
            fires = self.fires_near(lat, lon, radius_km, date, month, days)

        p = rows.p_fire.dropna()
        cells = rows[[c for c in CELL_COLS if c in rows]].astype(float).round(6)
        return {
            "query": {"lat": lat, "lon": lon, "radius_km": radius_km, "month": month,
                      "date": None if date is None else f"{date:%Y-%m-%d}",
                      "mode": "day" if date is not None else "month",
                      "forecast_days": bundle.get("forecast_days", 0) if date is not None else 0},
            "summary": {"n_cells": len(rows), "p_any": prob_at_least_one(p) if len(p) else None,
                        "mean_p": float(p.mean()) if len(p) else None,
                        "max_p": float(p.max()) if len(p) else None,
                        "snow_cells": int((rows.snow_swe_mm > SNOW_COVER_MM).sum()),
                        "mean_biomass": float(np.nanmean(rows.biomass))},
            "usual_weather": finite_or_none(usual),
            "actual_weather": finite_or_none(actual),
            "warnings": warnings,
            "cells": to_records(cells),
            "stations": stations,
            "fires": fires,
        }
