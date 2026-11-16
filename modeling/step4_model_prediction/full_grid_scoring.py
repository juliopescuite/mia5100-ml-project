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

"""Score every Canadian grid cell on every day of 2021-2025 and summarise the result.

One pass over the full (un-sampled) grid produces:
  * monthly_climatology.csv - per cell and calendar month: usual weather, snow, fuel,
    observed fires and the mean daily fire probability of the final model (used by the
    "typical month" mode of the web app);
  * area_evaluation.json - real-population metrics of the holdout model (trained on
    2021-2024) inside several fire-prone areas, in-sample (2021-2024) versus out-of-sample
    (2025): ranking quality, calibration (expected / observed fires) and over-fitting gap.
"""

import json

import joblib
import numpy as np
import pandas as pd

from modeling.config import (CLIMATOLOGY_CSV, FIRE_SEASON_MONTHS, HOLDOUT_MODEL_PATH,
                             MODEL_PATH, REPORT_DIR)
from modeling.geo_utils import era5_axes, haversine_km, population_probability
from modeling.step1_data_preparation import era5land, scanfi
from modeling.step2_feature_engineering.snowpack import SNOW_COVER_MM
from modeling.step2_feature_engineering.training_table import (canada_mask, fire_cell_days,
                                                               full_grid_month)
from modeling.step2_feature_engineering.weather_features import load_feature_window

CLIMATOLOGY_YEARS = range(2021, 2026)
HOLDOUT_YEAR = 2025
AREA_RADIUS_KM = 150
# fire-prone places across the provinces/territories (lat, lon of the town centre)
AREAS = {
    "Whitehorse, YT": (60.72, -135.06), "Prince George, BC": (53.92, -122.75),
    "Kelowna, BC": (49.89, -119.50), "Yellowknife, NT": (62.45, -114.37),
    "Fort McMurray, AB": (56.73, -111.38), "La Ronge, SK": (55.10, -105.28),
    "Thompson, MB": (55.74, -97.86), "Red Lake, ON": (51.02, -93.83),
    "Chibougamau, QC": (49.91, -74.37), "Labrador City, NL": (52.94, -66.91),
    "Halifax, NS": (44.65, -63.58),
}
P_BINS = np.logspace(-10, 0, 4001)      # log-spaced probability bins for the ROC/PR curves
WEATHER_MEANS = ["temp_c", "rh_pct", "wind_kmh", "precip_mm", "snow_swe_mm"]


class AreaScore:
    """Streaming metrics for one area/period: label counts per probability bin and sums.

    Storing histograms instead of every prediction lets ~800 million cell-days be scored
    in constant memory. ROC-AUC and average precision are computed from the bins.
    """

    def __init__(self):
        self.pos = np.zeros(len(P_BINS) + 1)
        self.neg = np.zeros(len(P_BINS) + 1)
        self.sum_p = self.sum_sq = 0.0

    def add(self, y, p):
        """Accumulate one batch of labels and population-scale probabilities."""
        b = np.searchsorted(P_BINS, p)
        self.pos += np.bincount(b[y == 1], minlength=self.pos.size)
        self.neg += np.bincount(b[y == 0], minlength=self.neg.size)
        self.sum_p += float(p.sum())
        self.sum_sq += float(((p - y) ** 2).sum())          # Brier numerator

    def summary(self):
        """Metrics for the accumulated population."""
        n_pos, n_neg = self.pos.sum(), self.neg.sum()
        n = n_pos + n_neg
        if n_pos == 0:
            return {"cell_days": int(n), "fires": 0, "expected_fires": self.sum_p}
        # ROC-AUC = P(score of a fire > score of a non-fire), ties counted as 1/2
        neg_below = np.cumsum(self.neg) - self.neg
        auc = float(((neg_below + 0.5 * self.neg) * self.pos).sum() / (n_pos * n_neg))
        # average precision: sum over thresholds (high -> low) of precision * recall gain
        tp, fp = np.cumsum(self.pos[::-1]), np.cumsum(self.neg[::-1])
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        ap = float((precision * self.pos[::-1]).sum() / n_pos)
        base = n_pos / n
        brier = self.sum_sq / n
        top = np.cumsum(self.pos[::-1] + self.neg[::-1]) <= 0.01 * n   # riskiest 1 % of days
        return {"cell_days": int(n), "fires": int(n_pos), "expected_fires": round(self.sum_p, 1),
                "calibration_ratio": round(self.sum_p / n_pos, 3), "roc_auc": round(auc, 4),
                "pr_auc": round(ap, 5), "pr_auc_no_skill": round(base, 7),
                "pr_auc_lift": round(ap / base, 1),
                "brier_skill": round(1 - brier / (base * (1 - base)), 5),
                "recall_top_1pct": round(float(self.pos[::-1][top].sum() / n_pos), 3)}


def area_cell_masks(lat_axis, lon_axis):
    """{area name: 2-D mask of grid cells within AREA_RADIUS_KM}, plus all of Canada."""
    glat, glon = np.meshgrid(lat_axis, lon_axis, indexing="ij")
    masks = {name: haversine_km(lat, lon, glat, glon) <= AREA_RADIUS_KM
             for name, (lat, lon) in AREAS.items()}
    masks["All of Canada"] = np.ones_like(glat, dtype=bool)
    return masks


def score_grid():
    """Run the full-grid pass and write the climatology CSV and the area evaluation."""
    final, holdout = joblib.load(MODEL_PATH), joblib.load(HOLDOUT_MODEL_PATH)
    lat_axis, lon_axis = era5_axes()
    n_cells = len(lat_axis) * len(lon_axis)
    masks = {k: v.ravel() for k, v in area_cell_masks(lat_axis, lon_axis).items()}
    scores = {(area, split): AreaScore() for area in masks for split in ("in_sample", "holdout")}
    # climatology accumulators: per calendar month, per flat cell index -> sums and counts
    sums = {m: {} for m in range(1, 13)}
    counts = {m: np.zeros(n_cells) for m in range(1, 13)}
    years_seen = {m: set() for m in range(1, 13)}

    def accumulate(month, name, flat_cell, values):
        sums[month].setdefault(name, np.zeros(n_cells))
        sums[month][name] += np.bincount(flat_cell, weights=np.nan_to_num(values),
                                         minlength=n_cells)

    months = [p for p in era5land.available_months() if p.year in CLIMATOLOGY_YEARS]
    for period in months:
        m = period.month
        years_seen[m].add(period.year)
        if m in FIRE_SEASON_MONTHS:
            rows = full_grid_month(period)
            flat = (np.rint((lat_axis[0] - rows.lat.to_numpy()) / 0.1).astype(int) * len(lon_axis)
                    + np.rint((rows.lon.to_numpy() - lon_axis[0]) / 0.1).astype(int))
            y = rows.fire.to_numpy()
            p_final = population_probability(final["model"].predict_proba(
                rows[final["features"]])[:, 1], **final["calibration"])
            p_hold = population_probability(holdout["model"].predict_proba(
                rows[holdout["features"]])[:, 1], **holdout["calibration"])
            split = "holdout" if period.year == HOLDOUT_YEAR else "in_sample"
            for area, mask in masks.items():
                keep = mask[flat]
                scores[(area, split)].add(y[keep], p_hold[keep])
            counts[m] += np.bincount(flat, minlength=n_cells)
            accumulate(m, "p_fire", flat, p_final)
            accumulate(m, "fire", flat, y)
            accumulate(m, "fwi", flat, rows.fwi.to_numpy())
            accumulate(m, "fwi_n", flat, rows.fwi.notnull().to_numpy())
            for col in WEATHER_MEANS:
                accumulate(m, col, flat, rows[col].to_numpy())
            accumulate(m, "snow_days", flat, rows.snow_swe_mm.to_numpy() > SNOW_COVER_MM)
            print(f"  {period}: {len(rows):,} cell-days, {int(y.sum())} fires, "
                  f"expected {p_hold.sum():.0f} (holdout model)")
        else:                                   # off-season: usual weather only
            daily, n_days = load_feature_window(period)
            cells = canada_mask(lat_axis, lon_axis) & daily.temp_c.isel(time=-1).notnull().values
            month_days = daily.isel(time=slice(-n_days, None))
            flat = np.flatnonzero(cells)
            counts[m] += n_days * cells.ravel()
            for col in WEATHER_MEANS:
                grid = month_days[col].values.reshape(n_days, -1)[:, flat].sum(0)
                accumulate(m, col, flat, grid)
            snow = (month_days.snow_swe_mm.values.reshape(n_days, -1)[:, flat] > SNOW_COVER_MM)
            accumulate(m, "snow_days", flat, snow.sum(0))
            pos = fire_cell_days(daily, n_days, cells)
            accumulate(m, "fire", pos[:, 1] * len(lon_axis) + pos[:, 2], np.ones(len(pos)))
            print(f"  {period}: off-season, weather climatology only")

    write_climatology(sums, counts, years_seen, lat_axis, lon_axis)
    report = {"radius_km": AREA_RADIUS_KM, "model": HOLDOUT_MODEL_PATH.name,
              "in_sample_years": f"{min(CLIMATOLOGY_YEARS)}-{HOLDOUT_YEAR - 1}",
              "holdout_year": HOLDOUT_YEAR,
              "areas": {area: {split: scores[(area, split)].summary()
                               for split in ("in_sample", "holdout")} for area in masks}}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "area_evaluation.json").write_text(json.dumps(report, indent=2))
    return report


def write_climatology(sums, counts, years_seen, lat_axis, lon_axis):
    """Turn the per-month sums into means and save one row per (month, Canadian cell)."""
    glat, glon = np.meshgrid(lat_axis, lon_axis, indexing="ij")
    fuel = scanfi.load_fuel_grid()
    frames = []
    for m in range(1, 13):
        n = counts[m]
        cells = np.flatnonzero(n > 0)
        if len(cells) == 0:
            continue
        s = {k: v[cells] for k, v in sums[m].items()}
        n_years = len(years_seen[m])
        df = pd.DataFrame({"month": m, "lat": glat.ravel()[cells], "lon": glon.ravel()[cells]})
        for col in WEATHER_MEANS:
            df[col] = s[col] / n[cells]                               # mean daily value
        df["precip_month_mm"] = s["precip_mm"] / n_years              # mean monthly total
        df["snow_cover_pct"] = 100 * s["snow_days"] / n[cells]       # % of days with snow
        df["fwi"] = (np.divide(s["fwi"], s["fwi_n"], out=np.full(len(cells), np.nan),
                               where=s["fwi_n"] > 0) if "fwi" in s else np.nan)
        df["p_fire"] = s["p_fire"] / n[cells] if "p_fire" in s else np.nan
        df["observed_fires_per_year"] = s["fire"] / n_years
        frames.append(df)
    clim = pd.concat(frames, ignore_index=True)
    key = pd.MultiIndex.from_arrays([clim.lat.round(2), clim.lon.round(2)])
    for col in ["biomass", "black_spruce_pct", "forest_cover_pct"]:
        clim[col] = fuel[col].reindex(key).to_numpy()
    clim = clim.round({"temp_c": 2, "rh_pct": 1, "wind_kmh": 2, "precip_mm": 2,
                       "precip_month_mm": 1, "snow_swe_mm": 1, "snow_cover_pct": 1, "fwi": 2,
                       "observed_fires_per_year": 3})
    clim.to_csv(CLIMATOLOGY_CSV, index=False, float_format="%.6g")
