import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from apps.age_predictor import predict_age
from apps.sample_joiner import join_files
from proteomic_modeling.clustering import cluster_proteins
from proteomic_modeling.data import synthetic
from proteomic_modeling.evaluation import evaluate
from proteomic_modeling.plotting import plot_distributions
from proteomic_modeling.preprocessing import pipeline
from proteomic_modeling.statistics import associations
from proteomic_modeling.validation import age_data


def test_alignment():
    samples = synthetic().drop(37)
    samples["batch"] = 9
    x, y, _g = age_data(samples, "regression")
    assert len(x.columns) == 13 and "batch" not in x
    points, _, _ = cluster_proteins(x)
    assert points.index.equals(y.index) and points.join(y).notna().all().all()
    assert len(plot_distributions(x).axes) == 13


def test_input():
    samples = synthetic()
    samples["protein_1"] = np.nan
    with pytest.raises(ValueError):
        age_data(samples, "regression")


def test_training_and_prediction():
    x, y, _ = age_data(synthetic(), "regression")
    model = pipeline(Ridge()).fit(x.iloc[:40], y.iloc[:40])
    np.testing.assert_allclose(model[0].statistics_, x.iloc[:40].median())
    row = x.iloc[[41]]
    assert predict_age(model, row.iloc[0][::-1].to_dict()) == pytest.approx(
        model.predict(row)[0]
    )
    with pytest.raises(ValueError):
        predict_age(model, x.iloc[0].to_dict())


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_evaluation(task):
    samples = synthetic(task)
    samples["mouse_id"] = samples.index % 30
    x, y, g = age_data(samples, task)
    rows, importance, report = evaluate(x, y, g, task == "classification", 42)
    assert rows.groupby("mouse_id").fold.nunique().max() == 1
    assert rows.index.equals(x.index) and importance.index.equals(x.columns)
    assert np.isfinite(report["primary_interval"]).all()


def test_stats():
    x = pd.DataFrame({"a": range(10), "b": range(9, -1, -1)})
    result = associations(x, x.a)
    np.testing.assert_allclose(result.r, [1, -1])
    assert (result.q >= result.p).all()


def test_join(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("id\n01\n02\n")
    b.write_text("key,value\n01,3\n")
    out, count = join_files(a, "id", b, "key")
    assert count == 1 and len(pd.read_csv(out)) == 2
    b.write_text("key,value\n01,3\n01,4\n")
    with pytest.raises(ValueError):
        join_files(a, "id", b, "key")


def test_duplicate_samples():
    samples = synthetic()
    samples.loc[1, "sample_id"] = "s0"
    with pytest.raises(ValueError):
        age_data(samples, "regression")


def test_notebooks():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import nbformat

    for path in Path("notebooks").rglob("*.ipynb"):
        doc = nbformat.read(path, as_version=4)
        nbformat.validate(doc)
        scope = {}
        for cell in doc.cells:
            if cell.cell_type == "code":
                exec(compile(cell.source, str(path), "exec"), scope)  # noqa: S102 - run checked-in notebook cells in order
        plt.close("all")
