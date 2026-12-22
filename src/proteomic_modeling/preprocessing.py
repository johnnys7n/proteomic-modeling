from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def pipeline(model=None) -> Pipeline:
    """Learn imputation and scaling from each training fold."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("model", model),
        ]
    )


def missingness(values):
    return values.isna().mean(), values.isna().mean(axis=1), values.notna().all(axis=1).mean()
