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

"""Command-line entry point of the wildfire pipeline (run from the project root).

    python -m modeling convert                 # 1. raw datasets -> CSV (add --delete-source)
    python -m modeling download 2026-09        # 1. fetch + convert more ERA5-Land months
    python -m modeling build-snowpack          # 2. month-start snow states for the snow proxy
    python -m modeling build-next-7-days       # 2. seven-day training table
    python -m modeling train                   # 3. CV, holdout test, comparison, final model
    python -m modeling score-grid              # 4. climatology + per-area evaluation
    python -m modeling predict-areas           # 4. forecasts for the evaluation areas
    python -m modeling predict --lat 55 --lon -115 --radius-km 50 --date 2025-07-15
    python -m modeling predict --lat 55 --lon -115 --radius-km 50 --month 7
"""

import argparse


def main():
    """Parse the command line and run the selected pipeline step."""
    ap = argparse.ArgumentParser(prog="python -m modeling", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    c = sub.add_parser("convert", help="convert raw datasets to CSV")
    c.add_argument("--datasets", nargs="+", default=["era5", "cwfis", "scanfi"],
                   choices=["era5", "cwfis", "scanfi"])
    c.add_argument("--workers", type=int, default=6, help="parallel ERA5 conversions")
    c.add_argument("--delete-source", action="store_true",
                   help="delete each raw file once its CSV has been verified")

    d = sub.add_parser("download", help="download ERA5-Land months from the CDS and convert")
    d.add_argument("months", nargs="+", help="months as YYYY-MM")

    sub.add_parser("build-snowpack", help="save month-start snowpack states")
    sub.add_parser("build-next-7-days", help="build the seven-day training table")

    t = sub.add_parser("train", help="train, evaluate and save the models")
    t.add_argument("--neg-rate", type=float, default=0.003,
                   help="share of no-fire cell-days kept in the training table")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--rebuild-table", action="store_true", help="re-sample the training table")
    t.add_argument("--next-7-days", action="store_true", help="train and evaluate the seven-day target")

    sub.add_parser("score-grid", help="score every cell-day: climatology + area evaluation")
    sub.add_parser("predict-areas", help="day forecasts for every evaluation area")

    p = sub.add_parser("predict", help="fire probability for the cells around a point")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--radius-km", type=float, default=25)
    when = p.add_mutually_exclusive_group(required=True)
    when.add_argument("--date", help="a specific day, YYYY-MM-DD (actual weather)")
    when.add_argument("--month", type=int, choices=range(1, 13),
                      help="a calendar month 1-12 (typical 2021-2025 conditions)")

    args = ap.parse_args()
    # imports are local so each command only loads the libraries it needs
    if args.command == "convert":
        from modeling.step1_data_preparation.convert_datasets import main as convert
        convert(args.datasets, args.workers, args.delete_source)
    elif args.command == "download":
        import cdsapi
        import pandas as pd

        from modeling.step1_data_preparation import era5land
        client = cdsapi.Client()
        periods = [pd.Period(m, freq="M") for m in args.months]
        for p in periods + [periods[-1] + 1]:     # next month completes the last day's rain
            era5land.download_month(client, p)
        for p in periods:
            print(f"  {p}: {era5land.convert_month_to_csv(p)[1]:,} rows")
    elif args.command == "build-snowpack":
        from modeling.config import FIRST_TRAINING_YEAR
        from modeling.geo_utils import era5_axes
        from modeling.step1_data_preparation import era5land
        from modeling.step2_feature_engineering import snowpack
        from modeling.step2_feature_engineering.training_table import canada_mask
        # the record is continuous from January of the first training year
        months = [p for p in era5land.available_months() if p.year >= FIRST_TRAINING_YEAR]
        print(f"  {snowpack.build_month_start_states(months, canada_mask(*era5_axes()))}")
    elif args.command == "build-next-7-days":
        from modeling.step2_feature_engineering.training_table import (
            FUTURE_TRAINING_TABLE_CSV, build_training_table,
        )
        table = build_training_table(next_7_days=True)
        print(f"Saved {len(table):,} rows to {FUTURE_TRAINING_TABLE_CSV}")
    elif args.command == "train":
        from modeling.step3_model_training.train import train
        train(args.neg_rate, args.seed, args.rebuild_table, next_7_days=args.next_7_days)
    elif args.command == "score-grid":
        from modeling.step4_model_prediction.full_grid_scoring import score_grid
        score_grid()
    elif args.command == "predict-areas":
        from modeling.config import PRED_DIR
        from modeling.step4_model_prediction.area_predictions import predict_areas
        PRED_DIR.mkdir(exist_ok=True)
        predict_areas()
    else:
        from modeling.step4_model_prediction.predict import predict_cli
        predict_cli(args.lat, args.lon, args.radius_km, args.date, args.month)


if __name__ == "__main__":
    main()
