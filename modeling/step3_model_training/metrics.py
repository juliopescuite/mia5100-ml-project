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

"""Evaluation metrics for a rare-event classifier trained on down-sampled data."""

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             log_loss, precision_recall_curve, roc_auc_score)


def ranking_metrics(y, score):
    """PR-AUC (average precision) and ROC-AUC; both only depend on the ranking of scores."""
    return {"pr_auc": float(average_precision_score(y, score)),
            "roc_auc": float(roc_auc_score(y, score))}


def top_k_recall(y, score, pcts=(1, 5, 10)):
    """Share of fires captured in the top-ranked p % of rows, and the lift over random.

    Lift = fire rate in the top p % / overall fire rate (1 = no better than random).
    """
    y = np.asarray(y)
    order = np.argsort(-np.asarray(score))
    out = {}
    for pct in pcts:
        top = order[: max(1, len(y) * pct // 100)]
        out[f"recall_top_{pct}pct"] = float(y[top].sum() / y.sum())
        out[f"lift_top_{pct}pct"] = float(y[top].mean() / y.mean())
    return out


def evaluate(y, p_sampled, p_population, neg_rate, fwi=None):
    """All metrics reported for a down-sampled labelled set.

    Args:
        y: true labels (1 = at least one fire started in the cell that day).
        p_sampled: model probabilities on the sampled class balance (used for ranking,
            log loss, Brier and the F1-optimal threshold).
        p_population: probabilities on the real population scale (after the sampling
            correction / calibration), used for the expected number of fires.
        neg_rate: share of negatives kept; each sampled negative stands for 1/neg_rate.
        fwi: optional FWI values, scored as the operational baseline ranking.
    """
    y = np.asarray(y)
    p = np.asarray(p_sampled)
    base = y.mean()
    m = {"n": int(len(y)), "positives": int(y.sum()), "base_rate": float(base)}
    m.update(ranking_metrics(y, p))
    m["log_loss"] = float(log_loss(y, p, labels=[0, 1]))
    m["brier"] = float(brier_score_loss(y, p))
    # Brier skill = 1 - Brier / Brier of always predicting the base rate, base * (1 - base)
    m["brier_skill"] = float(1 - m["brier"] / (base * (1 - base)))

    # F1-optimal threshold: F1 = 2 PR / (P + R) evaluated on every possible cut-off
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    best = int(np.argmax(f1[:-1]))
    tn, fp, fn, tp = confusion_matrix(y, p >= thr[best], labels=[0, 1]).ravel()
    m.update({"best_f1_threshold": float(thr[best]), "f1": float(f1[best]),
              "precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1)),
              "accuracy": float((tp + tn) / len(y)), "accuracy_all_no_fire": float(1 - base),
              "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}})
    m.update(top_k_recall(y, p))

    # calibration on the real population: every sampled negative represents 1/neg_rate cells
    weight = np.where(y == 1, 1.0, 1.0 / neg_rate)
    m["expected_fires"] = float((weight * np.asarray(p_population)).sum())
    m["observed_fires"] = int(y.sum())
    m["calibration_ratio"] = m["expected_fires"] / max(m["observed_fires"], 1)
    if fwi is not None:
        score = np.nan_to_num(np.asarray(fwi, dtype=float), nan=-1.0)
        m["baseline_fwi"] = ranking_metrics(y, score)
    return m


def bootstrap_ci(y, score, metric="pr_auc", n_boot=1000, seed=0):
    """95 % bootstrap confidence interval of a ranking metric (resampling rows)."""
    y, score = np.asarray(y), np.asarray(score)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        values.append(ranking_metrics(y[i], score[i])[metric])
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
