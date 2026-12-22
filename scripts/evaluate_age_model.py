import argparse
import json
from pathlib import Path

from proteomic_modeling.data import panel, read_table, synthetic
from proteomic_modeling.evaluation import evaluate
from proteomic_modeling.validation import age_data


def inputs():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task", choices=["classification", "regression"], default="regression"
    )
    parser.add_argument("--data", type=Path)
    parser.add_argument("--boost", action="store_true")
    args = parser.parse_args()
    samples = (
        read_table(args.data, ["sample_id", "mouse_id"]) if args.data else synthetic(args.task)
    )
    kind = "study" if args.data else "synthetic"
    name = f"{kind}_{args.task}"
    proteins, target, mice = age_data(samples, args.task)
    return name, {
        "x": proteins,
        "y": target,
        "groups": mice,
        "classification": args.task == "classification",
        "seed": panel(args.task)[1],
        "boost": args.boost,
    }


def main():
    name, args = inputs()
    rows, importance, report = evaluate(**args)
    folder = Path("results") / name
    folder.mkdir(parents=True, exist_ok=True)
    rows.to_csv(folder / "predictions.csv")
    importance.to_csv(folder / "importance.csv")
    (folder / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(folder, report)


if __name__ == "__main__":
    main()
