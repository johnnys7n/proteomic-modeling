import json
from importlib.metadata import version
from pathlib import Path

import joblib

from proteomic_modeling.modeling import select_model

from .evaluate_age_model import inputs


def main():
    name, args = inputs()
    model = select_model(**args)
    folder = Path("models") / name
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "pipeline.joblib")
    deps = ["numpy", "pandas", "scikit-learn", "joblib"] + (
        ["xgboost"] if args["boost"] else []
    )
    metadata = {
        "name": name,
        "features": model.feature_names_in_.tolist(),
        "seed": args["seed"],
        "boost": args["boost"],
        "estimator": type(model[-1]).__name__,
        "parameters": model[-1].get_params(),
        "versions": {lib: version(lib) for lib in deps},
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))


if __name__ == "__main__":
    main()
