"""Model selection with mouse-level splits."""

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR

from .preprocessing import pipeline


def folds(x, y, groups, classification, seed):
    """Use the largest feasible fold count up to five."""
    for count in range(min(5, groups.nunique()), 1, -1):
        if classification and y.value_counts().min() < count:
            continue
        splitter = (StratifiedGroupKFold if classification else GroupKFold)(
            count, shuffle=True, random_state=seed
        )
        splits = list(splitter.split(x, y, groups))
        if classification and any(
            y.iloc[idx].nunique() != 2 for split in splits for idx in split
        ):
            continue
        if any(x.iloc[train].isna().all().any() for train, _ in splits):
            continue
        return splits
    raise ValueError("Insufficient independent groups, class coverage or protein coverage")


def baseline(classification):
    return (
        DummyClassifier(strategy="prior")
        if classification
        else DummyRegressor(strategy="median")
    )


def select_model(x, y, groups, classification, seed, boost=False):
    splits = folds(x, y, groups, classification, seed)
    if classification:
        candidates = [LogisticRegression(C=c, max_iter=2000) for c in (0.1, 1)]
        candidates.extend(
            [
                SVC(probability=True, random_state=seed),
                KNeighborsClassifier(3),
                RandomForestClassifier(n_estimators=50, random_state=seed),
            ]
        )
        metric = "balanced_accuracy"
    else:
        candidates = [
            LinearRegression(),
            Ridge(alpha=10),
            ElasticNet(alpha=0.1, max_iter=10000),
            SVR(),
            KNeighborsRegressor(3),
            RandomForestRegressor(n_estimators=50, random_state=seed),
        ]
        metric = "neg_mean_absolute_error"
    if min(len(train) for train, _ in splits) < 3:
        candidates.pop(-2)
    if boost:
        from xgboost import XGBClassifier, XGBRegressor

        candidates.append(
            (XGBClassifier if classification else XGBRegressor)(
                max_depth=2, n_estimators=50, random_state=seed, n_jobs=1
            )
        )
    search = GridSearchCV(
        pipeline(candidates[0]),
        {"model": candidates},
        cv=splits,
        scoring=metric,
        error_score="raise",
    )
    return search.fit(x, y).best_estimator_


def scores(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)
