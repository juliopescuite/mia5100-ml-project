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

"""Train the LightGBM wildfire-ignition classifier on every fire season available.

Procedure (all splits are by time, never random, because neighbouring days are correlated):
 1. Model selection - leave-one-year-out cross-validation (LOYO) on 2021-2024 for a small
    grid of feature sets x hyper-parameters.
 2. Holdout test   - the selected configuration is trained on 2021-2024 and scored on the
    unseen 2025 season (training scores are kept to measure over-fitting).
 3. Comparison     - the previous model's setup (one season, 27 features) is re-trained
    exactly as before and scored on the same 2025-07-24..08-31 rows as the new model.
 4. Final model    - refit on 2021-2025 with the selected settings and saved.
"""

import json
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from modeling.config import (EXTENDED_FEATURES, FEATURES, HOLDOUT_MODEL_PATH, MODEL_PATH, PREVIOUS_MODEL_PATH,
                             NEXT_7_DAYS_MODEL_PATH, REPORT_DIR)
from modeling.geo_utils import population_probability
from modeling.step2_feature_engineering.training_table import (FORECAST_DAYS, FUTURE_TARGET,
                                                               FUTURE_TRAINING_TABLE_CSV, TRAINING_TABLE_CSV,
                                                               build_training_table,
                                                               load_training_table)
from modeling.step3_model_training.metrics import bootstrap_ci, evaluate

HOLDOUT_YEAR = 2025
# validation window of the previous model (2025-07-24 .. 2025-08-31): reused for comparison
PREVIOUS_VALID_FROM, PREVIOUS_VALID_TO = pd.Timestamp("2025-07-24"), pd.Timestamp("2025-08-31")
PREVIOUS_FEATURES = FEATURES          # the previous model used the same 27 inputs
FEATURE_SETS = {
    "selected_27": FEATURES,
    "extended": EXTENDED_FEATURES,
    "extended_without_latlon": [f for f in EXTENDED_FEATURES if f not in ("lat", "lon")],
}
_COMMON = dict(objective="binary", metric="average_precision", learning_rate=0.03,
               subsample=0.8, subsample_freq=1, n_estimators=3000, verbose=-1)
PARAM_SETS = {
    # previous model: deep leaves, little regularisation
    "previous": dict(_COMMON, num_leaves=31, min_child_samples=40, colsample_bytree=0.8,
                     reg_lambda=1.0),
    # fewer, larger leaves: each split must be supported by many rows
    "regularised": dict(_COMMON, num_leaves=15, min_child_samples=200, colsample_bytree=0.7,
                        reg_lambda=5.0),
    "strong": dict(_COMMON, num_leaves=7, min_child_samples=400, colsample_bytree=0.7,
                   reg_lambda=10.0),
}
EARLY_STOPPING_ROUNDS = 150
CV_SEEDS = (42, 7, 2024)


def fit_lgbm(train, features, params, valid=None, n_estimators=None, seed=42):
    """Fit one LightGBM model; with `valid`, stop when its PR-AUC stops improving."""
    params = dict(params, random_state=seed)
    if n_estimators:
        params["n_estimators"] = n_estimators
    model = lgb.LGBMClassifier(**params)
    if valid is None:
        return model.fit(train[features], train["fire"])
    return model.fit(train[features], train["fire"], eval_X=(valid[features],),
                     eval_y=(valid["fire"],),
                     callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])


def predict(model, rows, features):
    """Model probability on the sampled class balance."""
    return model.predict_proba(rows[features])[:, 1]


def leave_one_year_out(table, features, params, years, seeds=CV_SEEDS, *, forward=False):
    """LOYO CV: for each year, train on the other years and score the held-out one.

    Each fold is repeated with several random seeds and averaged, because LightGBM's
    row/column sub-sampling alone moves PR-AUC by about +-0.01 between runs, which is as
    large as the differences between the configurations being compared.
    """
    folds = []
    for year in years[1:] if forward else years:
        train, test = table[table.year.isin(years) & (table.year != year)], table[table.year == year]
        if forward:
            train = train[train.date + pd.Timedelta(days=FORECAST_DAYS) < test.date.min()]
        runs = [fit_lgbm(train, features, params, valid=test, seed=seed) for seed in seeds]
        folds.append({"year": int(year),
                      "best_iteration": int(np.median([m.best_iteration_ for m in runs])),
                      "pr_auc": float(np.mean([m.best_score_["valid_0"]["average_precision"]
                                               for m in runs])),
                      "positives": int(test.fire.sum())})
    return folds


def sampling_calibration(neg_rate):
    """Population-scale mapping used by every model: logit(p_true) = logit(p) + ln(neg_rate).

    A fitted Platt scaling was also tried (see README); it over-predicted the 2025 holdout
    5x because the 1/neg_rate weights make it chase a handful of extreme negatives, while
    this exact sampling correction predicted 510 fires for 521 observed.
    """
    return {"slope": 1.0, "intercept": float(np.log(neg_rate))}


def score(model, rows, features, neg_rate, calibration):
    """evaluate() for one model on one labelled set."""
    p = predict(model, rows, features)
    return evaluate(rows.fire.to_numpy(), p, population_probability(p, **calibration),
                    neg_rate, rows.fwi)


def select_configuration(table, years, *, forward=False, seed=42):
    """Run the LOYO grid and return (results, best feature-set name, best param-set name)."""
    results = []
    feature_sets = {"selected_27": FEATURES} if forward else FEATURE_SETS
    for fs_name, features in feature_sets.items():
        for ps_name, params in PARAM_SETS.items():
            t0 = time.perf_counter()
            folds = leave_one_year_out(table, features, params, years,
                                       seeds=(seed,) if forward else CV_SEEDS, forward=forward)
            mean_pr = float(np.mean([f["pr_auc"] for f in folds]))
            results.append({"features": fs_name, "params": ps_name, "mean_pr_auc": mean_pr,
                            "folds": folds, "seconds": round(time.perf_counter() - t0, 1)})
            print(f"  {fs_name:16s} {ps_name:12s} mean CV PR-AUC {mean_pr:.4f}  "
                  f"({', '.join(f'{f['year']}: {f['pr_auc']:.3f}' for f in folds)})")
    best = max(results, key=lambda r: r["mean_pr_auc"])
    return results, best["features"], best["params"]


def compare_with_previous(table, features, params, n_trees, neg_rate):
    """Score the previous setup and the new one on the same 2025-07-24..08-31 rows.

    previous: 27 features, old hyper-parameters, trained on 2025-04-01..07-23 only (as before).
    new:      selected setup trained on everything before 2025-07-24 (2021-2024 + early 2025).
    """
    window = table[table.date.between(PREVIOUS_VALID_FROM, PREVIOUS_VALID_TO)]
    before = table[table.date < PREVIOUS_VALID_FROM]
    season_2025 = before[before.year == HOLDOUT_YEAR]
    sampling = sampling_calibration(neg_rate)

    prev = fit_lgbm(season_2025, PREVIOUS_FEATURES, PARAM_SETS["previous"], valid=window)
    new = fit_lgbm(before, features, params, n_estimators=n_trees)
    out = {}
    for name, model, feats, train in (("previous", prev, PREVIOUS_FEATURES, season_2025),
                                      ("new", new, features, before)):
        out[name] = {"train": score(model, train, feats, neg_rate, sampling),
                     "valid": score(model, window, feats, neg_rate, sampling),
                     "n_trees": int(model.best_iteration_ or model.n_estimators),
                     "valid_pr_auc_ci95": bootstrap_ci(window.fire.to_numpy(),
                                                       predict(model, window, feats))}
    if PREVIOUS_MODEL_PATH.exists():          # metrics stored in the original v1 bundle
        v1 = joblib.load(PREVIOUS_MODEL_PATH)
        out["previous_original_bundle"] = {"valid": v1["metrics"], "train": v1["train_metrics"]}
    return out


def save_bundle(path, model, features, neg_rate, calibration, trained_on, extra=None):
    """Write the model and everything prediction needs into one joblib file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features, "neg_rate": neg_rate,
                 "calibration": calibration, "trained_on": trained_on, **(extra or {})}, path)


def train(neg_rate=0.003, seed=42, rebuild_table=False, *, next_7_days=False):
    """Run the whole training procedure described in the module docstring."""
    table_path = FUTURE_TRAINING_TABLE_CSV if next_7_days else TRAINING_TABLE_CSV
    model_path = NEXT_7_DAYS_MODEL_PATH if next_7_days else MODEL_PATH
    holdout_path = (HOLDOUT_MODEL_PATH.with_stem(HOLDOUT_MODEL_PATH.stem + "_next_7_days")
                    if next_7_days else HOLDOUT_MODEL_PATH)
    if rebuild_table or not table_path.exists():
        print("Building the training table (all fire-season months) ...")
        build_training_table(neg_rate=neg_rate, seed=seed, next_7_days=next_7_days)
    elif next_7_days and neg_rate != 0.003:
        raise ValueError("Use --rebuild-table to change the seven-day negative sampling rate.")
    table = (pd.read_csv(table_path, parse_dates=["date"], engine="pyarrow").rename(columns={FUTURE_TARGET: "fire"})
             if next_7_days else load_training_table())
    years = sorted(table.year.unique())
    cv_years = [y for y in years if y < HOLDOUT_YEAR]
    print(f"Training table: {len(table):,} rows, {int(table.fire.sum())} fire cell-days, "
          f"years {years}")

    cv_method = "forward validation" if next_7_days else "leave-one-year-out"
    print(f"1. Model selection ({cv_method} on {', '.join(map(str, cv_years))})")
    grid, fs_name, ps_name = select_configuration(table, cv_years, forward=next_7_days, seed=seed)
    features, params = FEATURE_SETS[fs_name], PARAM_SETS[ps_name]
    best = next(r for r in grid if r["features"] == fs_name and r["params"] == ps_name)
    n_trees = int(np.median([f["best_iteration"] for f in best["folds"]]))
    print(f"   selected: features={fs_name}, params={ps_name}, {n_trees} trees")

    print(f"2. Holdout test on {HOLDOUT_YEAR}")
    dev, test = table[table.year < HOLDOUT_YEAR], table[table.year == HOLDOUT_YEAR]
    if next_7_days:
        dev = dev[dev.date + pd.Timedelta(days=FORECAST_DAYS) < test.date.min()]
    calibration = sampling_calibration(neg_rate)
    holdout = fit_lgbm(dev, features, params, n_estimators=n_trees, seed=seed)
    holdout_report = {"train": score(holdout, dev, features, neg_rate, calibration),
                      "test": score(holdout, test, features, neg_rate, calibration),
                      "calibration": calibration}
    if not next_7_days:
        holdout_report["test_pr_auc_ci95"] = bootstrap_ci(test.fire.to_numpy(),
                                                         predict(holdout, test, features))
    target_metadata = {"target": FUTURE_TARGET, "forecast_days": FORECAST_DAYS} if next_7_days else {}
    save_bundle(holdout_path, holdout, features, neg_rate, calibration,
                [str(min(years)), str(HOLDOUT_YEAR - 1)], target_metadata)
    print(f"   test PR-AUC {holdout_report['test']['pr_auc']:.4f}, "
          f"ROC-AUC {holdout_report['test']['roc_auc']:.4f}")

    if not next_7_days:
        print("3. Comparison with the previous model on 2025-07-24..08-31")
        comparison = compare_with_previous(table, features, params, n_trees, neg_rate)
        for name in ("previous", "new"):
            v = comparison[name]["valid"]
            print(f"   {name:8s} PR-AUC {v['pr_auc']:.4f}  ROC-AUC {v['roc_auc']:.4f}")

    print(f"{3 if next_7_days else 4}. Final model on all years")
    final = fit_lgbm(table, features, params, n_estimators=n_trees, seed=seed)
    gain = pd.Series(final.booster_.feature_importance("gain"), index=features)
    importance = (gain / gain.sum()).sort_values(ascending=False).round(4)
    save_bundle(model_path, final, features, neg_rate, calibration,
                [str(min(years)), str(max(years))],
                {"feature_set": fs_name, "param_set": ps_name, "n_trees": n_trees,
                 "holdout": holdout_report, **target_metadata})
    print("   top features:\n" + importance.head(10).to_string())

    report = {"table": {"rows": len(table), "fires": int(table.fire.sum()),
                        "fires_per_year": table.groupby("year").fire.sum().astype(int).to_dict(),
                        "neg_rate": neg_rate},
              "model_selection": grid, "selected": {"features": fs_name, "params": ps_name,
                                                    "n_trees": n_trees},
              "holdout": holdout_report, "feature_importance": importance.to_dict()}
    if next_7_days:
        report.update(target_metadata, validation=cv_method,
                      holdout_dates=[test.date.min().date().isoformat(), test.date.max().date().isoformat()])
    else:
        report["comparison"] = comparison
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / ("training_report_next_7_days.json" if next_7_days else "training_report.json")
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"Saved {model_path.name}, {holdout_path.name} and {out.name}")
    return report
