"""Summarize the regression experiments: one selected model per backbone.

Every backbone was trained once per fold. Reads *.metrics.json (and the matching
*.predictions.csv) written by train_regression.py and, for each backbone, selects the
fold whose model has the lowest VALIDATION MAE (ties go to the lower fold number). The
TEST MAE of that one model is what goes into the table.

Writes

    regression_summary.csv      one row per backbone: the selected fold, its validation
                                and test MAE, and the mean and std of the validation MAE
                                over all folds (how stable the training is)
    regression_folds.csv        one row per trained model (all folds)
    regression_predictions.csv  the test predictions of the selected models only

Usage: python scripts/summarize_regression.py --n-folds 5 --out-dir . *.metrics.json *.predictions.csv
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-folds", required=True, type=int)
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()

    metrics = [Path(p) for p in args.files if p.endswith(".metrics.json")]
    predictions = {Path(p).name: Path(p) for p in args.files if p.endswith(".predictions.csv")}

    folds = pd.DataFrame([json.loads(p.read_text()) for p in metrics]).sort_values(["backbone", "fold"]).reset_index(drop=True)
    counts = folds.groupby("backbone")["fold"].nunique()
    incomplete = counts[counts != args.n_folds]
    if not incomplete.empty:
        raise SystemExit(f"these backbones do not have all {args.n_folds} folds:\n{incomplete}")

    rows, chosen_predictions = [], []
    for backbone, group in folds.groupby("backbone"):
        chosen = group.sort_values(["val_mae", "fold"]).iloc[0]
        rows.append({
            "backbone": backbone, "selected_fold": int(chosen["fold"]),
            "val_mae": chosen["val_mae"], "test_mae": chosen["test_mae"],
            "val_mae_mean_all_folds": group["val_mae"].mean(), "val_mae_std_all_folds": group["val_mae"].std(),
        })
        chosen_predictions.append(pd.read_csv(predictions[f"{backbone}_fold{int(chosen['fold'])}.predictions.csv"]))
    summary = pd.DataFrame(rows).sort_values("test_mae").reset_index(drop=True)

    out = Path(args.out_dir)
    folds.to_csv(out / "regression_folds.csv", index=False)
    summary.to_csv(out / "regression_summary.csv", index=False)
    pd.concat(chosen_predictions, ignore_index=True).to_csv(out / "regression_predictions.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
