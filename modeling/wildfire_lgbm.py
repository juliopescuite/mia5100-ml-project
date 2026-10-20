#!/usr/bin/env python3
"""
Daily wildfire-ignition probability on a ~10 km grid with LightGBM.

The grid is the native ERA5-Land 0.1 deg grid (about 11 km north-south and 5-7 km
east-west at Canadian latitudes). Each row is one (grid cell, day) and the target is
"a fire from the NFDB started in this cell on this day".

Code layout:
    common.py            paths, constants, shared helpers
    data_preparation.py  dataset loading/cleaning, SCANFI fuel grid, training-table sampling
    features.py          weather, FWI, fuel, fire-history and calendar features
    training.py          model fit and evaluation
    prediction.py        per-cell probabilities around a point
    wildfire_lgbm.py     this command-line entry point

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

from modeling.common import MODEL_PATH


def main():
    """Parse the command line and run build-static, train or predict."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("build-static", help="aggregate SCANFI rasters onto the ERA5-Land grid")
    s.add_argument("--factor", type=int, default=333, help="30 m pixels per block (333 = ~10 km)")
    s.add_argument("--max-km", type=float, default=15, help="max distance to a SCANFI block")

    t = sub.add_parser("train", help="train the LightGBM model")
    t.add_argument("--start", default="2025-04", help="first month, YYYY-MM")
    t.add_argument("--end", default="2025-08", help="last month, YYYY-MM")
    t.add_argument("--valid-from", help="first validation day, YYYY-MM-DD "
                                        "(default: last 25%% of sampled days)")
    t.add_argument("--neg-rate", type=float, default=0.003,
                   help="share of no-fire cell-days kept for training")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--model", default=MODEL_PATH, help="output model file")

    p = sub.add_parser("predict", help="fire probability for cells around a point on one day")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--radius-km", type=float, default=25)
    p.add_argument("--date", required=True, help="YYYY-MM-DD")
    p.add_argument("--model", default=MODEL_PATH)

    args = ap.parse_args()
    # imported here so each command only loads the libraries it needs
    if args.command == "build-static":
        from modeling.data_preparation import build_static
        build_static(args.factor, args.max_km)
    elif args.command == "train":
        from modeling.training import train
        train(args.start, args.end, args.valid_from, args.neg_rate, args.seed, args.model)
    else:
        from modeling.prediction import predict
        predict(args.lat, args.lon, args.radius_km, args.date, args.model)


if __name__ == "__main__":
    main()
