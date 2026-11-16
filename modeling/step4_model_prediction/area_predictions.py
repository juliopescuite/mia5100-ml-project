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

"""Run the day forecast for every evaluation area on several dates and compare it with
the large fires that actually started there (a quick, readable sanity check)."""

import joblib
import pandas as pd

from modeling.config import MODEL_PATH, PRED_DIR, ROOT
from modeling.geo_utils import haversine_km, prob_at_least_one
from modeling.step1_data_preparation import nfdb
from modeling.step4_model_prediction.full_grid_scoring import AREA_RADIUS_KM, AREAS
from modeling.step4_model_prediction.predict import predict_day

DATES = ["2025-05-15", "2025-06-15", "2025-07-15", "2025-08-15"]


def predict_areas(dates=DATES, radius_km=AREA_RADIUS_KM, model_path=MODEL_PATH):
    """Forecast each area on each date; save per-cell CSVs and one summary CSV."""
    bundle = joblib.load(model_path)
    fires = nfdb.load_fires().dropna(subset=["date"])
    summary = []
    for name, (lat, lon) in AREAS.items():
        near = fires[haversine_km(lat, lon, fires.lat.to_numpy(), fires.lon.to_numpy())
                     <= radius_km]
        for date in pd.to_datetime(dates):
            rows = predict_day(lat, lon, radius_km, date, bundle, warn=lambda _: None)
            slug = name.split(",")[0].lower().replace(" ", "_")
            rows.to_csv(PRED_DIR / f"area_{slug}_{date:%Y%m%d}.csv", index=False,
                        float_format="%.6g")
            # fires observed within +-3 days, to put the one-day probability in context
            week = near[(near.date - date).abs() <= pd.Timedelta(days=3)]
            summary.append({"area": name, "date": f"{date:%Y-%m-%d}", "cells": len(rows),
                            "p_any_fire": round(prob_at_least_one(rows.p_fire), 4),
                            "max_cell_p": float(rows.p_fire.max()),
                            "mean_fwi": round(float(rows.fwi.mean()), 1),
                            "mean_temp_c": round(float(rows.temp_c.mean()), 1),
                            "snow_cells": int((rows.snow_swe_mm > 5).sum()),
                            "fires_that_day": int((near.date == date).sum()),
                            "fires_within_3_days": len(week)})
            print(f"  {name:20s} {date:%Y-%m-%d}: P(any) {summary[-1]['p_any_fire']:.3f}, "
                  f"fires that day {summary[-1]['fires_that_day']}")
    out = PRED_DIR / "area_predictions_summary.csv"
    pd.DataFrame(summary).to_csv(out, index=False)
    print(f"Saved {out.relative_to(ROOT)}")
    return summary
