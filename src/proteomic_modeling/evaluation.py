import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.inspection import permutation_importance

from .modeling import baseline, folds, scores, select_model


def summarize(rows, classification):
    y, p = rows.actual, rows.predicted
    if not classification:
        return {
            "mae": metrics.mean_absolute_error(y, p),
            "rmse": metrics.root_mean_squared_error(y, p),
            "r2": metrics.r2_score(y, p),
        }
    return {
        "balanced_accuracy": metrics.balanced_accuracy_score(y, p),
        "sensitivity": metrics.recall_score(y, p),
        "specificity": metrics.recall_score(y, p, pos_label=0),
        "precision": metrics.precision_score(y, p, zero_division=0),
        "f1": metrics.f1_score(y, p, zero_division=0),
        "roc_auc": metrics.roc_auc_score(y, rows.score),
        "average_precision": metrics.average_precision_score(y, rows.score),
        "confusion": metrics.confusion_matrix(y, p).tolist(),
    }


def interval(rows, classification, seed):
    """Bootstrap fixed out-of-fold predictions by mouse."""
    rng = np.random.default_rng(seed)
    groups = list(rows.groupby("mouse_id").indices.values())
    estimates = []
    for _ in range(500):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        subset = rows.iloc[idx]
        if classification and subset.actual.nunique() < 2:
            continue
        metric = (
            metrics.balanced_accuracy_score if classification else metrics.mean_absolute_error
        )
        estimates.append(metric(subset.actual, subset.predicted))
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def evaluate(
    x: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    classification: bool,
    seed: int,
    boost: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return out-of-fold predictions, fold importance and pooled metrics."""
    if (
        not x.index.is_unique
        or not x.index.equals(y.index)
        or not x.index.equals(groups.index)
    ):
        raise ValueError("Expected aligned sample IDs")
    predictions = []
    importance = []
    for fold, (train, test) in enumerate(folds(x, y, groups, classification, seed)):
        model = select_model(
            x.iloc[train], y.iloc[train], groups.iloc[train], classification, seed, boost
        )
        held = x.iloc[test]
        dummy = baseline(classification).fit(x.iloc[train], y.iloc[train])
        rows = pd.DataFrame(
            {
                "mouse_id": groups.iloc[test],
                "actual": y.iloc[test],
                "predicted": model.predict(held),
                "baseline": dummy.predict(held),
                "fold": fold,
                "model": type(model[-1]).__name__,
            }
        )
        if classification:
            rows["score"] = scores(model, held)
        else:
            rows["residual"] = rows.actual - rows.predicted
        predictions.append(rows)
        metric = "balanced_accuracy" if classification else "neg_mean_absolute_error"
        result = permutation_importance(
            model, held, y.iloc[test], scoring=metric, n_repeats=5, random_state=seed
        )
        importance.append(
            pd.Series(result.importances_mean, index=model.feature_names_in_, name=fold)
        )
    rows = pd.concat(predictions).loc[x.index]
    report = summarize(rows, classification)
    report["primary_interval"] = interval(rows, classification, seed)
    report["baseline"] = (
        metrics.balanced_accuracy_score if classification else metrics.mean_absolute_error
    )(rows.actual, rows.baseline)
    if not classification:
        report["mae_by_month"] = rows.residual.abs().groupby(rows.actual).mean().to_dict()
    return rows, pd.concat(importance, axis=1), report
