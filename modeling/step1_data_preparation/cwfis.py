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

"""CWFIS fire-weather station observations: Fire Weather Index (FWI) codes per station-day.

Source: https://cwfis.cfs.nrcan.gc.ca/downloads/fwi_obs/ (2020s file, 2020-01-01 .. 2025-08-31).
"""

from functools import lru_cache

import pandas as pd

from modeling.config import CWFIS_CSV, CWFIS_DIR

# Fire Weather Index system codes kept from the file. DSR (daily severity rating) is only
# kept to reproduce the previous model; it is a fixed transform of FWI (0.0272 * FWI^1.77).
INDEX_COLS = ["ffmc", "dmc", "dc", "isi", "bui", "fwi", "dsr"]
# physically possible ranges; values outside them are treated as missing
VALID_RANGES = {"ffmc": (0, 101), "dmc": (0, None), "dc": (0, None), "isi": (0, None),
                "bui": (0, None), "fwi": (0, None), "dsr": (0, None)}


def convert_parquet_to_csv(delete_source=False):
    """Write the station parquet file as CSV (same columns) and optionally delete the parquet."""
    source = next(CWFIS_DIR.glob("*.parquet"))
    df = pd.read_parquet(source)
    df.to_csv(CWFIS_CSV, index=False)
    check = pd.read_csv(CWFIS_CSV, usecols=["lat", "lon", "fwi"], engine="pyarrow")
    if len(check) != len(df) or not check["fwi"].equals(df["fwi"]):
        raise ValueError("CWFIS CSV does not match the parquet file; parquet kept")
    if delete_source:
        source.unlink()
    return CWFIS_CSV


@lru_cache(maxsize=1)
def _read_csv():
    """Raw station table (read once per process; it has ~3.5 M rows)."""
    cols = ["rep_date", "aes", "name", "lat", "lon", "elev", *INDEX_COLS]
    df = pd.read_csv(CWFIS_CSV, usecols=cols, engine="pyarrow")
    df["date"] = pd.to_datetime(df.pop("rep_date")).dt.normalize()
    df["name"] = df["name"].str.strip().str.replace("+", " ")   # file pads names, "+" = space
    df["aes"] = df["aes"].astype(str)
    return df


def load_observations(dates=None):
    """Station-days with a complete, physically valid set of FWI codes.

    Missing codes are NOT filled with 0 (0 means "no fire danger"); the row is dropped and
    nearby stations fill the gap during interpolation.

    Args:
        dates: optional iterable of days to keep; None keeps all days.
    """
    obs = _read_csv()
    if dates is not None:
        obs = obs[obs["date"].isin(pd.DatetimeIndex(dates).normalize())]
    obs = obs.copy()
    for col, (low, high) in VALID_RANGES.items():
        obs.loc[~obs[col].between(low, high if high is not None else float("inf")), col] = None
    obs = obs.dropna(subset=INDEX_COLS)
    return obs.drop_duplicates(subset=["date", "lat", "lon"]).reset_index(drop=True)


def last_observation_date():
    """Last day covered by the station file."""
    return _read_csv()["date"].max()


def station_list():
    """One row per station id: latest name/location/elevation and first/last report date."""
    obs = _read_csv().sort_values("date")
    return (obs.groupby("aes", as_index=False)
               .agg(name=("name", "last"), lat=("lat", "last"), lon=("lon", "last"),
                    elev=("elev", "last"), first_date=("date", "min"),
                    last_date=("date", "max")))
