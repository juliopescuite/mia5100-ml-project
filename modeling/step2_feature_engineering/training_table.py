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

"""Build (grid cell, day) feature tables: a down-sampled training table and full-grid
tables (every Canadian cell, every day) used for evaluation and the monthly climatology."""

import numpy as np
import pandas as pd

from modeling.config import FIRE_SEASON_MONTHS, PROCESSED_DIR
from modeling.geo_utils import nearest_grid_index
from modeling.step1_data_preparation import cwfis, era5land, nfdb, scanfi
from modeling.step2_feature_engineering.tabular_features import add_tabular_features, fire_history
from modeling.step2_feature_engineering.weather_features import gather_weather, load_feature_window

TRAINING_TABLE_CSV = PROCESSED_DIR / "training_table.csv"


def canada_mask(lat_axis, lon_axis):
    """Cells covered by SCANFI (Canada's forest inventory footprint) on the given axes."""
    return np.isfinite(scanfi.fuel_grids(lat_axis, lon_axis)["biomass"])


def season_months():
    """Fire-season months that have ERA5-Land data and NFDB labels (year <= last NFDB year)."""
    last_year = nfdb.last_fire_year()
    return [p for p in era5land.available_months()
            if p.month in FIRE_SEASON_MONTHS and p.year <= last_year]


def fire_cell_days(daily, n_days, cells):
    """Unique (day, lat index, lon index) of NFDB fire starts that fall on `cells`."""
    lat, lon = daily.latitude.values, daily.longitude.values
    days = pd.DatetimeIndex(daily.time.values[-n_days:])
    fires = nfdb.load_fires()
    fires = fires[fires["date"].isin(days)]
    yi, ok_y = nearest_grid_index(fires["lat"], lat)          # snap each fire to its cell
    xi, ok_x = nearest_grid_index(fires["lon"], lon)
    ti = days.get_indexer(fires["date"])
    keep = ok_y & ok_x & cells[yi, xi]
    # several fires in one cell on one day become one positive ("at least one new fire")
    return np.unique(np.c_[ti, yi, xi][keep], axis=0).reshape(-1, 3)


def sample_month(daily, n_days, cells, neg_rate, rng):
    """All fire cell-days of the month plus a random `neg_rate` share of the others.

    Fire cell-days are ~1 in 100,000, so keeping every negative would give a table of
    ~150 million rows that is >99.99 % "no fire". Negatives are sampled instead and the
    probabilities are corrected later with geo_utils.undo_negative_sampling().
    """
    lat, lon = daily.latitude.values, daily.longitude.values
    offset = daily.sizes["time"] - n_days
    pos = fire_cell_days(daily, n_days, cells)
    cy, cx = np.nonzero(cells)
    nt, nc = np.nonzero(rng.random((n_days, len(cy))) < neg_rate)   # Bernoulli(neg_rate) draw
    neg = np.c_[nt, cy[nc], cx[nc]]
    pos_keys = {tuple(r) for r in pos}
    neg = neg[[tuple(r) not in pos_keys for r in neg]]
    idx = np.concatenate([pos, neg]).astype(int)
    days = pd.DatetimeIndex(daily.time.values)
    rows = pd.DataFrame({"date": days[offset + idx[:, 0]], "lat": lat[idx[:, 1]],
                         "lon": lon[idx[:, 2]],
                         "fire": np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype("int8")})
    return gather_weather(rows, daily, offset + idx[:, 0], idx[:, 1], idx[:, 2])


def build_training_table(months=None, neg_rate=0.003, seed=42, save=True):
    """Sample every fire-season month and add all candidate features.

    Args:
        months: monthly Periods to use (default: season_months()).
        neg_rate: share of no-fire cell-days kept.
        seed: random seed of the negative sampling.
        save: also write the table to TRAINING_TABLE_CSV.
    """
    rng = np.random.default_rng(seed)
    frames = []
    for period in months or season_months():
        daily, n_days = load_feature_window(period)
        cells = canada_mask(daily.latitude.values, daily.longitude.values)
        cells &= daily.temp_c.isel(time=-1).notnull().values           # land cells only
        month_rows = sample_month(daily, n_days, cells, neg_rate, rng)
        print(f"  {period}: {int(month_rows.fire.sum())} fire cell-days, "
              f"{int((month_rows.fire == 0).sum()):,} sampled negatives")
        frames.append(month_rows)
    table = pd.concat(frames, ignore_index=True)
    table = add_tabular_features(table, cwfis.load_observations(table["date"].unique()))
    table["year"] = pd.DatetimeIndex(table["date"]).year
    if save:
        TRAINING_TABLE_CSV.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(TRAINING_TABLE_CSV, index=False, float_format="%.5g")
    return table


def load_training_table():
    """Read the saved training table back."""
    return pd.read_csv(TRAINING_TABLE_CSV, parse_dates=["date"], engine="pyarrow")


def full_grid_month(period, bbox=None, observations=None):
    """Every Canadian land cell on every day of `period`, with all features and labels.

    Used to score the model on the real (un-sampled) population and to build the
    monthly climatology. Roughly 4.5 million rows for a whole-Canada month.
    """
    daily, n_days = load_feature_window(period, bbox)
    lat, lon = daily.latitude.values, daily.longitude.values
    cells = canada_mask(lat, lon) & daily.temp_c.isel(time=-1).notnull().values
    cy, cx = np.nonzero(cells)
    offset = daily.sizes["time"] - n_days
    ti = np.repeat(np.arange(n_days), len(cy))                      # day-major ordering
    yi, xi = np.tile(cy, n_days), np.tile(cx, n_days)
    days = pd.DatetimeIndex(daily.time.values)
    rows = pd.DataFrame({"date": days[offset + ti], "lat": lat[yi], "lon": lon[xi]})
    rows = gather_weather(rows, daily, offset + ti, yi, xi)
    history = np.tile(fire_history(lat[cy], lon[cx]), n_days)       # static: computed once
    if observations is None:
        observations = cwfis.load_observations(days[offset:])
    rows = add_tabular_features(rows, observations, history)
    label = np.zeros((n_days, len(lat), len(lon)), dtype="int8")
    pos = fire_cell_days(daily, n_days, cells)
    label[pos[:, 0], pos[:, 1], pos[:, 2]] = 1
    rows["fire"] = label[ti, yi, xi]
    return rows
