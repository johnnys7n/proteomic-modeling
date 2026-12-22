# Modeling chronological age from plasma protein profiles in mouse models of aging and neurodegeneration

## Research question

How accurately can a plasma protein panel estimate chronological age in a previously unseen mouse from the same study population? A secondary analysis asks whether protein profiles distinguish two prespecified age groups. The two tasks use different panels and samples. Their scores answer different questions.

![Overview of age prediction from plasma proteins](docs/figures/age_diagram.png)

The motivation comes from work on [plasma proteins and aging](https://doi.org/10.7554/eLife.61073) and [chronic inflammation in aging](https://doi.org/10.1038/s41574-018-0059-4). This project evaluates prediction. Establishing a mechanism of neurodegeneration or a measure of biological aging would require separate experiments.

## Study design and results

The original notebooks pooled mouse plasma measurements from aging and neurodegeneration experiments. Counts below refer to rows in saved outputs. The number of independent mice remains unverified.

| Historical analysis | Rows | Proteins | Target |
| --- | ---: | ---: | --- |
| Classification | 55 after one exclusion | 25 | 3 and 11 months versus 18, 22 and 24 months |
| Regression | 155 | 13 | Age in months |

The original regression notebook reported a tuned random forest R² of 0.74 on 31 held-out rows. Imputation used the full dataset and test scores informed model choice. This exploratory result needs independent reassessment. **The revised workflow has only been tested with synthetic data.** The original analyses remain in Git at revision `c72e1b4`.

## Reproduce the software checks

From the repository root with uv and Python 3.12, run

```sh
uv sync --locked --extra apps
uv run --locked --extra apps python -m pytest -q
uv run --locked python -m scripts.evaluate_age_model
uv run --locked python -m scripts.evaluate_age_model --task classification
uv run --locked python -m scripts.train_age_model
```

With no input file these commands generate arbitrary measurements in memory. Evaluation writes predictions, fold assignments, permutation importance and metrics to `results/synthetic_<task>/`. Training independently selects and fits a pipeline under `models/synthetic_<task>/`. Repeated runs replace outputs for the same task and source category. Archive each study run privately before rerunning.

For authorized data, review the [input requirements](data/README.md) first. Supply the same `--task` and `--data data/raw/panel.csv` to evaluation and training. Review evaluation before training a final model. To include XGBoost, add `--extra boost` to uv run and `--boost` to both scripts.

## Analyses and local applications

```sh
uv run --extra notebooks jupyter lab notebooks
uv run --extra apps python -m apps.age_predictor
uv run --extra apps python -m apps.sample_joiner
```

Run each command separately. The age demo uses the synthetic regression pipeline created above. Provide a trusted regression pipeline path as a positional argument to change it. The joiner accepts CSV and XLSX tables. Review unmatched samples before analysis and remove downloaded and temporary copies according to the study's data policy.

The numbered notebooks cover quality control, clustering, classification and regression. The separate [glioma example](notebooks/examples/glioma_classification.ipynb) compares classifiers on a synthetic example or a supplied numeric export of the [UCI clinical and mutation dataset](https://archive.ics.uci.edu/dataset/759/glioma+grading+clinical+and+mutation+features+dataset). It has a distinct population and outcome.

See [methods](docs/methods.md), [limitations](docs/limitations.md) and [model provenance](models/README.md). The shared code and panel definitions live in `src/proteomic_modeling/`. Run `uv run ruff check .` and `uv run ruff format --check .` before submitting changes.
