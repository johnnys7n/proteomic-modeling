import numpy as np
import pandas as pd

from .data import panel


def age_data(samples: pd.DataFrame, task: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return protein measurements, age targets and mouse IDs indexed by sample."""
    names, _ = panel(task)
    ids = ["sample_id", "mouse_id"]
    if not samples.columns.is_unique or set(names + ids + ["age_months"]) - set(samples):
        raise ValueError("Check panel and sample columns")
    for key in ids:
        if samples[key].isna().any() or samples[key].astype(str).str.strip().eq("").any():
            raise ValueError("Missing sample or mouse ID")
    rows = samples.set_index("sample_id")
    if rows.empty or not rows.index.is_unique:
        raise ValueError("Expected unique sample IDs and at least one row")
    proteins = rows[names].astype(float)
    age = rows.age_months.astype(float)
    if not np.isfinite(age).all() or (age < 0).any():
        raise ValueError("Expected chronological age in months")
    if (
        np.isinf(proteins).any().any()
        or proteins.isna().all(axis=1).any()
        or proteins.isna().all().any()
    ):
        raise ValueError("Infinite value or empty sample or protein")
    if task == "classification":
        age = age.map({3: 0, 11: 0, 18: 1, 22: 1, 24: 1}).rename("age_group")
        if age.isna().any():
            raise ValueError("Age outside the defined cohorts")
    return proteins, age, rows.mouse_id
