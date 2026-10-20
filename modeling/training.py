"""Model training and evaluation for the LightGBM wildfire-ignition classifier."""

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, log_loss, precision_recall_curve, roc_auc_score)

from modeling.common import FEATURES, MODEL_PATH, SEASON_MONTHS, to_true_probability
from modeling.data_preparation import (iter_month_windows, load_cwfis, load_fires, load_static,
                                       sample_month, static_grids)
from modeling.features import add_tabular_features


def evaluate(y, p_model, neg_rate, fwi=None):
    """Ranking, probability and threshold metrics on a (down-sampled) labelled set.

    Probability metrics use the model-scale probabilities, which match the sampled class
    balance. Calibration on the real, un-sampled population is checked by re-weighting
    each sampled negative by 1/neg_rate and comparing expected with observed fire counts.

    Args:
        y: true labels (1 = fire).
        p_model: model probabilities for the same rows.
        neg_rate: share of no-fire rows kept when sampling.
        fwi: optional FWI values, used as a baseline ranking score.

    Returns:
        dict of metric name -> value.
    """
    y = np.asarray(y)
    base = y.mean()
    order = np.argsort(-p_model)

    # threshold that maximises F1 on this set
    prec, rec, thr = precision_recall_curve(y, p_model)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    best = int(np.argmax(f1[:-1]))
    pred = p_model >= thr[best]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    p_true = to_true_probability(p_model, neg_rate)
    weight = np.where(y == 1, 1.0, 1.0 / neg_rate)
    m = {"n": int(len(y)), "positives": int(y.sum()), "base_rate": float(base),
         "pr_auc": float(average_precision_score(y, p_model)),
         "roc_auc": float(roc_auc_score(y, p_model)),
         "log_loss": float(log_loss(y, p_model)),
         "brier": float(brier_score_loss(y, p_model)),
         "brier_skill": float(1 - brier_score_loss(y, p_model) / (base * (1 - base))),
         "accuracy_at_0.5": float(accuracy_score(y, p_model >= 0.5)),
         "accuracy_all_no_fire": float(1 - base),
         "best_f1_threshold": float(thr[best]),
         "precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1)),
         "f1": float(f1[best]), "accuracy": float((tp + tn) / len(y)),
         "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
         "expected_fires_population": float((weight * p_true).sum()),
         "observed_fires": int(y.sum())}
    for pct in (1, 5, 10):
        top = order[: max(1, len(y) * pct // 100)]
        m[f"recall_top_{pct}pct"] = float(y[top].sum() / y.sum())
        m[f"lift_top_{pct}pct"] = float(y[top].mean() / base)
    if fwi is not None:                       # baseline: rank cells by the FWI index alone
        score = np.nan_to_num(np.asarray(fwi, dtype=float), nan=-1.0)
        m["baseline_fwi_pr_auc"] = float(average_precision_score(y, score))
        m["baseline_fwi_roc_auc"] = float(roc_auc_score(y, score))
    return m


def build_training_table(start, end, neg_rate, rng, fires, static):
    """Sample cell-days for every fire-season month and add all features.

    Args:
        start, end: first and last month, "YYYY-MM".
        neg_rate: share of no-fire cell-days to keep.
        rng: numpy random Generator.
        fires: NFDB fire starts.
        static: SCANFI fuel grid, or None.

    Returns:
        (data, hist_before): the feature table and the fire-history cut-off year.
    """
    frames = []
    for p, window, n_days in iter_month_windows(start, end):
        print(f"  {p}: sampling cell-days")
        if p.month not in SEASON_MONTHS:
            print("    outside fire season (Apr-Oct), skipped")
            continue
        grids = static_grids(static, window.latitude.values, window.longitude.values)
        region = (np.isfinite(grids["biomass"]) if "biomass" in grids
                  else np.ones((window.sizes["latitude"], window.sizes["longitude"]), bool))
        frames.append(sample_month(window, n_days, fires, region, neg_rate, rng))
    data = pd.concat(frames, ignore_index=True)

    print("Adding FWI, fuel, fire-history and calendar features ...")
    hist_before = pd.Period(start, freq="M").year
    data = add_tabular_features(data, load_cwfis(data.date.unique()), static, fires, hist_before)
    return data, hist_before


def train(start="2025-04", end="2025-08", valid_from=None, neg_rate=0.003, seed=42,
          model_path=MODEL_PATH):
    """Train the model, print metrics and save the bundle to model_path.

    Args:
        start, end: first and last training month, "YYYY-MM".
        valid_from: first validation day "YYYY-MM-DD"; None uses the last 25% of days.
        neg_rate: share of no-fire cell-days kept for training.
        seed: random seed for sampling and LightGBM.
        model_path: where to write the joblib bundle.
    """
    rng = np.random.default_rng(seed)
    fires = load_fires()
    static = load_static()
    data, hist_before = build_training_table(start, end, neg_rate, rng, fires, static)

    # time-based split: never validate on days that come before training days
    cutoff = (pd.Timestamp(valid_from) if valid_from
              else data.date.drop_duplicates().quantile(0.75).normalize())
    tr, va = data[data.date < cutoff], data[data.date >= cutoff]
    print(f"Train: {len(tr):,} rows ({tr.fire.sum()} fires) before {cutoff:%Y-%m-%d}; "
          f"valid: {len(va):,} rows ({va.fire.sum()} fires)")
    if tr.fire.sum() == 0 or va.fire.sum() == 0:
        raise SystemExit("Need fires on both sides of the split; widen --start/--end or "
                         "set --valid-from.")

    params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  n_estimators=2000, random_state=seed, verbose=-1)
    model = lgb.LGBMClassifier(**params)
    t0 = time.perf_counter()
    model.fit(tr[FEATURES], tr.fire, eval_X=(va[FEATURES],), eval_y=(va.fire,),
              eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(100)])
    best = model.best_iteration_ or params["n_estimators"]
    fit_seconds = time.perf_counter() - t0
    train_metrics = evaluate(tr.fire.to_numpy(), model.predict_proba(tr[FEATURES])[:, 1],
                             neg_rate, tr.fwi)
    metrics = evaluate(va.fire.to_numpy(), model.predict_proba(va[FEATURES])[:, 1],
                       neg_rate, va.fwi)
    print(f"Fit: best iteration {best} of {params['n_estimators']}, {fit_seconds:.1f} s")
    print(f"Train metrics: {json.dumps(train_metrics, indent=2)}")
    print(f"Validation metrics: {json.dumps(metrics, indent=2)}")

    # refit on all sampled data with the number of trees chosen by early stopping
    final = lgb.LGBMClassifier(**{**params, "n_estimators": best}).fit(data[FEATURES], data.fire)
    gain = pd.Series(final.booster_.feature_importance("gain"), index=FEATURES)
    print("Top features by gain:\n" + (gain / gain.sum()).sort_values(ascending=False)
          .head(15).round(3).to_string())

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": FEATURES, "neg_rate": neg_rate,
                 "hist_before_year": hist_before, "trained_on": [start, end],
                 "valid_from": str(cutoff.date()), "metrics": metrics,
                 "train_metrics": train_metrics, "best_iteration": best}, model_path)
    print(f"Saved model to {model_path}")
