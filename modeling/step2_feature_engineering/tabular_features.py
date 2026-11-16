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

"""Per-row features that do not come from the weather grid: interpolated FWI codes,
SCANFI fuel, NFDB fire history and the cyclic day of year."""

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from modeling.config import EARTH_RADIUS_KM, FIRST_TRAINING_YEAR, FUEL_COLS
from modeling.step1_data_preparation import cwfis, nfdb, scanfi

STATION_NEIGHBOURS = 3      # stations blended per cell
STATION_MAX_KM = 200        # stations farther than this get zero weight
HISTORY_RADIUS_KM = 50


def add_fwi_features(rows, observations):
    """Inverse-distance-weighted FWI codes from the nearest stations reporting that day.

    For a cell with station distances d_i and values v_i:
        w_i = 1 / max(d_i, 1 km)^2   (0 beyond STATION_MAX_KM),   value = sum(w_i v_i) / sum(w_i)
    `fwi_station_km` keeps the distance to the closest station so the model can learn how
    far an interpolated value can be trusted.
    """
    out = np.full((len(rows), len(cwfis.INDEX_COLS)), np.nan, dtype="float32")
    nearest = np.full(len(rows), np.nan, dtype="float32")
    by_date = dict(tuple(observations.groupby("date")))
    coords = np.radians(rows[["lat", "lon"]].to_numpy())
    for date, idx in rows.groupby("date").indices.items():
        stations = by_date.get(date)
        if stations is None or stations.empty:
            continue
        # haversine BallTree works on (lat, lon) in radians; distances come back in radians
        tree = BallTree(np.radians(stations[["lat", "lon"]].to_numpy()), metric="haversine")
        dist, j = tree.query(coords[idx], k=min(STATION_NEIGHBOURS, len(stations)))
        dist *= EARTH_RADIUS_KM
        w = 1 / np.maximum(dist, 1.0) ** 2
        w[dist > STATION_MAX_KM] = 0
        values = stations[cwfis.INDEX_COLS].to_numpy()[j]             # (cells, k, codes)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[idx] = (values * w[..., None]).sum(1) / w.sum(1)[:, None]  # NaN if all w = 0
        nearest[idx] = dist[:, 0]
    rows[cwfis.INDEX_COLS] = out
    rows["fwi_station_km"] = nearest
    return rows


def fire_history(lat, lon, before_year=FIRST_TRAINING_YEAR, radius_km=HISTORY_RADIUS_KM):
    """Average large fires per year within radius_km, counting only years < before_year.

    Using only years before the first training year means no training or validation
    label is ever part of its own feature (no leakage).
    """
    fires = nfdb.load_fires()
    past = fires[fires["year"] < before_year]
    tree = BallTree(np.radians(past[["lat", "lon"]].to_numpy()), metric="haversine")
    counts = tree.query_radius(np.radians(np.c_[lat, lon]), r=radius_km / EARTH_RADIUS_KM,
                               count_only=True)
    return (counts / (before_year - past["year"].min())).astype("float32")


def add_fuel_features(rows):
    """SCANFI fuel columns looked up by the cell's (lat, lon) (NaN outside Canada)."""
    fuel = scanfi.load_fuel_grid()
    key = pd.MultiIndex.from_arrays([rows["lat"].round(2), rows["lon"].round(2)])
    for col in FUEL_COLS:
        rows[col] = fuel[col].reindex(key).to_numpy()
    return rows


def add_calendar_features(rows):
    """Day of year as a point on a circle, so 31 Dec and 1 Jan are neighbours:
    doy_sin = sin(2 pi doy / 365.25), doy_cos = cos(2 pi doy / 365.25)."""
    doy = pd.DatetimeIndex(rows["date"]).dayofyear.to_numpy()
    rows["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    rows["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return rows


def add_tabular_features(rows, observations=None, history=None):
    """Add FWI, fuel, fire-history and calendar features to cell-day rows.

    Args:
        rows: DataFrame with date, lat, lon.
        observations: CWFIS station-days for the dates in rows (loaded if None).
        history: optional precomputed fire-history values aligned with rows.
    """
    if observations is None:
        observations = cwfis.load_observations(rows["date"].unique())
    rows = add_fwi_features(rows, observations)
    rows = add_fuel_features(rows)
    rows["hist_fires_50km"] = (history if history is not None
                               else fire_history(rows["lat"].to_numpy(), rows["lon"].to_numpy()))
    return add_calendar_features(rows)
