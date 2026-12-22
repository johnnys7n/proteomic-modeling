"""Read panel definitions and sample tables."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd


def panel(task: str) -> tuple[list[str], int]:
    if task not in ("regression", "classification"):
        raise ValueError("Unknown age task")
    path = Path(__file__).with_name(f"age_{task}.toml")
    config = tomllib.loads(path.read_text())
    return [f"protein_{n}" for n in config["proteins"]], config["seed"]


def synthetic(task: str = "regression", size: int = 60) -> pd.DataFrame:
    """Create arbitrary measurements for software checks only."""
    names, seed = panel(task)
    rng = np.random.default_rng(seed)
    age = np.resize([3, 11, 18, 22, 24], size)
    values = rng.lognormal(age[:, None] / 50, 0.6, (size, len(names)))
    values[::7, 0] = np.nan
    return pd.DataFrame(values, columns=names).assign(
        sample_id=[f"s{i}" for i in range(size)],
        mouse_id=[f"m{i}" for i in range(size)],
        age_months=age,
    )


def read_table(path: str | Path, ids: list[str]) -> pd.DataFrame:
    path = Path(path)
    read = {".csv": pd.read_csv, ".xlsx": pd.read_excel}.get(path.suffix.lower())
    if read is None:
        raise ValueError("Expected CSV or XLSX")
    return read(path, dtype=dict.fromkeys(ids, "string"))


def join_samples(
    samples: pd.DataFrame, metadata: pd.DataFrame, left: str, right: str
) -> pd.DataFrame:
    """Keep sample order and flag missing metadata."""
    for frame, key in [(samples, left), (metadata, right)]:
        if (
            key not in frame
            or frame[key].isna().any()
            or frame[key].astype(str).str.strip().eq("").any()
        ):
            raise ValueError("Missing join key")
    if metadata[right].duplicated().any():
        raise ValueError("Duplicate metadata IDs")
    return samples.merge(
        metadata,
        left_on=left,
        right_on=right,
        how="left",
        validate="many_to_one",
        indicator="match",
        suffixes=(False, False),
    )
