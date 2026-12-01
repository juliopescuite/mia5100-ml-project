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

"""Canadian National Fire Database (NFDB) large-fire points: the training target.

Source: https://cwfis.cfs.nrcan.gc.ca/ha/nfdb (large fires >= 200 ha, 1970-2025).
"""

from functools import lru_cache

import pandas as pd

from modeling.config import CANADA_BOUNDS, NFDB_CSV


@lru_cache(maxsize=1)
def load_fires():
    """Fire starts with a valid location; `date` is NaT when the month/day is unknown.

    Cleaning: prescribed burns (planned, not wildfires) are removed, points outside the
    Canada box are dropped and duplicate reports (same place and day) are merged.
    Undated fires are kept because the fire-history feature only needs the year.
    """
    f = pd.read_csv(NFDB_CSV, low_memory=False,
                    usecols=["latitude", "longitude", "year", "month", "day", "size_ha",
                             "cause", "prescribed", "firename", "src_agency"])
    f = f.rename(columns={"latitude": "lat", "longitude": "lon"})
    f = f[f["prescribed"].ne("PB")].drop(columns="prescribed")
    f = f.dropna(subset=["lat", "lon", "year"])
    (lat_min, lat_max), (lon_min, lon_max) = CANADA_BOUNDS["lat"], CANADA_BOUNDS["lon"]
    f = f[f["lat"].between(lat_min, lat_max) & f["lon"].between(lon_min, lon_max)]
    # NFDB stores unknown month/day as 0; build a date only when both are valid
    dated = f["month"].between(1, 12) & f["day"].between(1, 31)
    parts = pd.DataFrame({"year": f["year"], "month": f["month"].where(dated, 1),
                          "day": f["day"].where(dated, 1)})
    f["date"] = pd.to_datetime(parts, errors="coerce").where(dated)
    f = f.drop_duplicates(subset=["lat", "lon", "date"]).reset_index(drop=True)
    return f.astype({"year": int})


def last_fire_year():
    """Most recent year present in the NFDB file (labels after it are unknown)."""
    return int(load_fires()["year"].max())
