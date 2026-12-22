"""Run a local research demonstration with a trusted regression pipeline."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import is_regressor


def predict_age(model, values):
    names = model.feature_names_in_
    if set(values) != set(names):
        raise ValueError("Check protein names")
    row = pd.DataFrame([values], columns=names, dtype=float)
    if not np.isfinite(row).all().all():
        raise ValueError("Enter a finite value for every protein")
    return float(model.predict(row)[0])


def build_app(path):
    import gradio as gr

    model = joblib.load(path)
    if not is_regressor(model):
        raise ValueError("Expected an age regressor")
    names = model.feature_names_in_

    def predict(*values):
        return predict_age(model, dict(zip(names, values, strict=True)))

    return gr.Interface(
        predict,
        [gr.Number(label=name) for name in names],
        gr.Number(label="Estimated mouse age (months)"),
        title="Mouse plasma age research demo",
        description=f"Model folder {path.parent.name}. Use the same assay units as the training data. For software testing and research only.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[1]
        / "models/synthetic_regression/pipeline.joblib",
    )
    build_app(parser.parse_args().path).launch(share=False)
