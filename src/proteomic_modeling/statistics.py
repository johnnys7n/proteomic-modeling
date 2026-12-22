import pandas as pd
from scipy.stats import false_discovery_control, pearsonr, shapiro


def associations(proteins: pd.DataFrame, age: pd.Series) -> pd.DataFrame:
    """Exploratory Pearson correlations for independent mice, one panel per family."""
    if not proteins.index.equals(age.index):
        raise ValueError("Mismatched samples")
    rows = []
    for name, x in proteins.items():
        keep = x.notna() & age.notna()
        if keep.sum() < 4 or x[keep].nunique() < 2 or age[keep].nunique() < 2:
            continue
        result = pearsonr(x[keep], age[keep])
        rows.append(
            (name, keep.sum(), result.statistic, *result.confidence_interval(), result.pvalue)
        )
    table = pd.DataFrame(rows, columns=["protein", "n", "r", "low", "high", "p"]).set_index(
        "protein"
    )
    table["q"] = false_discovery_control(table.p) if len(table) else []
    return table


def test_normality(proteins: pd.DataFrame) -> pd.Series:
    """Return Shapiro-Wilk p-values where the sample supports the test."""
    return proteins.apply(
        lambda x: (
            shapiro(x.dropna()).pvalue if x.count() >= 3 and x.nunique() > 1 else float("nan")
        )
    )


def get_iqr_bounds(values):
    low = values.quantile(0.25)
    high = values.quantile(0.75)
    return low - 1.5 * (high - low), high + 1.5 * (high - low)
