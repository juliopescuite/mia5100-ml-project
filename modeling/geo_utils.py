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

"""Small geometry and probability helpers shared by every pipeline step."""

import numpy as np

from modeling.config import EARTH_RADIUS_KM, GRID_NORTH, GRID_SOUTH, GRID_STEP, GRID_EAST, GRID_WEST


def era5_axes():
    """Latitude (north to south) and longitude (west to east) axes of the ERA5-Land grid."""
    n_lat = int(round((GRID_NORTH - GRID_SOUTH) / GRID_STEP)) + 1
    n_lon = int(round((GRID_EAST - GRID_WEST) / GRID_STEP)) + 1
    lat = np.round(GRID_NORTH - GRID_STEP * np.arange(n_lat), 2)
    lon = np.round(GRID_WEST + GRID_STEP * np.arange(n_lon), 2)
    return lat, lon


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between points given in degrees (broadcastable arrays).

    Haversine formula: d = 2R * asin( sqrt( sin^2(dlat/2) + cos(lat1) cos(lat2) sin^2(dlon/2) ) )
    """
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def nearest_grid_index(values, axis):
    """Index of the nearest grid line for each coordinate on an evenly spaced axis.

    The index is (value - first) / step rounded to the nearest integer; it works for
    ascending and descending axes because `step` keeps its sign.

    Returns:
        (idx, inside): indices clipped to the axis, and a mask of values that fall on it.
    """
    step = axis[1] - axis[0]
    idx = np.rint((np.asarray(values, dtype=float) - axis[0]) / step).astype(int)
    inside = (idx >= 0) & (idx < len(axis))
    return np.clip(idx, 0, len(axis) - 1), inside


def undo_negative_sampling(p, neg_rate):
    """Convert a probability learnt on down-sampled data back to the real population.

    Keeping only `neg_rate` of the negatives multiplies the odds of a fire by 1/neg_rate,
    so the true odds are  odds_true = p / (1 - p) * neg_rate  and  p_true = odds / (1 + odds).
    """
    odds = p / (1 - p) * neg_rate
    return odds / (1 + odds)


def population_probability(p, slope=1.0, intercept=None, neg_rate=None):
    """Map sampled-data probabilities to the real population with a logistic recalibration.

    logit(p_true) = slope * logit(p) + intercept.  With slope = 1 and intercept = ln(neg_rate)
    this is exactly undo_negative_sampling(); a fitted (slope, intercept) also fixes any
    systematic over/under-confidence of the model (Platt scaling).
    """
    if intercept is None:
        intercept = np.log(neg_rate)
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    z = slope * np.log(p / (1 - p)) + intercept
    return 1 / (1 + np.exp(-z))


def prob_at_least_one(p_cells):
    """P(at least one fire) = 1 - prod(1 - p_i), assuming the cells are independent."""
    return float(1 - np.prod(1 - np.asarray(p_cells, dtype=float)))
