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

"""Convert every raw dataset to human-readable CSV, verify the result and (optionally)
delete the raw source files.

    ERA5-Land  netcdf/era5land_YYYY_MM.nc          -> csv/era5land_daily_YYYY_MM.csv
    CWFIS      cwfis_fwi2020sv3.0_ll.parquet       -> cwfis_fwi2020sv3.0_ll.csv
    SCANFI     SCANFI_*.tif (+ .tif.ovr, 30 m)     -> scanfi_fuel_grid_era5land.csv
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from modeling.config import ERA5_NETCDF_DIR, ROOT
from modeling.step1_data_preparation import cwfis, era5land, scanfi


def _convert_and_verify_month(period):
    """Worker: write one month's CSV, then read it back and compare with the NetCDF.

    Returns (period, rows, worst) where `worst` is the largest round-trip error divided by
    the column's rounding tolerance (half of its last kept decimal). worst <= 1 means the
    only difference is the CSV rounding, so deleting the NetCDF loses nothing else.
    """
    period, n_rows = era5land.convert_month_to_csv(period)
    ds = era5land.open_netcdf(era5land.netcdf_path(period))
    nxt_path = era5land.netcdf_path(period + 1)
    nxt = era5land.open_netcdf(nxt_path) if nxt_path.exists() else None
    reference = era5land.netcdf_to_daily(ds, nxt).load()
    roundtrip = era5land.rows_to_grid(era5land.read_month_csv(period))
    worst = 0.0
    for col in era5land.DAILY_COLS:
        a, b = reference[col].values, roundtrip[col].values
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            raise ValueError(f"{period} {col}: land/ocean mask differs after conversion")
        tolerance = 0.5 * 10.0 ** -era5land.CSV_DECIMALS[col] + 1e-4
        worst = max(worst, float(np.nanmax(np.abs(a - b))) / tolerance)
    ds.close()
    if nxt is not None:
        nxt.close()
    return period, n_rows, worst


def convert_era5(workers=6, delete_source=False):
    """Convert all ERA5-Land NetCDF months to CSV in parallel; delete NetCDF if verified."""
    months = sorted(pd.Period(f"{p.stem[-7:-3]}-{p.stem[-2:]}", freq="M")
                    for p in ERA5_NETCDF_DIR.glob("era5land_????_??.nc"))
    print(f"ERA5-Land: converting {len(months)} monthly NetCDF files with {workers} workers")
    verified = []
    with ProcessPoolExecutor(workers) as pool:
        for period, n_rows, worst in pool.map(_convert_and_verify_month, months):
            ok = worst <= 1.0
            print(f"  {period}: {n_rows:,} rows, round-trip error {worst:.2f} x tolerance"
                  f"{'' if ok else '  <-- NOT VERIFIED'}")
            if ok:
                verified.append(period)
    if delete_source:
        # every month is read twice (as itself and for the previous month's last-day rain),
        # so only delete once the whole batch has been converted
        for period in verified:
            era5land.netcdf_path(period).unlink()
        for leftover in ERA5_NETCDF_DIR.glob("*.part"):      # interrupted CDS downloads
            leftover.unlink()
        if not any(ERA5_NETCDF_DIR.iterdir()):
            ERA5_NETCDF_DIR.rmdir()
        print(f"  deleted {len(verified)} verified NetCDF files")


def main(datasets=("era5", "cwfis", "scanfi"), workers=6, delete_source=False):
    """Convert the selected datasets (any of era5, cwfis, scanfi) to CSV."""
    if "era5" in datasets:
        convert_era5(workers, delete_source)
    if "cwfis" in datasets:
        out = cwfis.convert_parquet_to_csv(delete_source)
        print(f"CWFIS: wrote {out.relative_to(ROOT)}")
    if "scanfi" in datasets:
        out = scanfi.build_fuel_grid_csv(delete_source)
        print(f"SCANFI: wrote {out.relative_to(ROOT)}")
