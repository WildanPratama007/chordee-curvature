"""Choose the model of each segmentation configuration, and the best configuration.

Every (architecture, backbone) was trained once per fold. Reads all *.metrics.json
written by train_segmentation.py and

1. for each configuration, selects the fold whose model has the best VALIDATION IoU
   (ties go to the lower fold number), and takes the TEST scores of that one model;
2. ranks the configurations; the winner is the one with the best validation IoU
   (--select-by val, the default, so the test set is only reported) or the best test
   IoU (--select-by test).

Writes

    segmentation_summary.csv   one row per configuration: the selected fold, its
                               validation and test scores, and the mean and std of the
                               validation IoU over all folds (how stable the training is)
    segmentation_folds.csv     one row per trained model (all folds)
    best_segmentation.json     the winner
    best_segmentation.txt      the winner as "<arch> <backbone> <fold>", read by the
                               workflow to pick the model for inference

Usage: python scripts/select_best.py --n-folds 5 --select-by val *.metrics.json
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-folds", required=True, type=int)
    parser.add_argument("--select-by", default="val", choices=["val", "test"])
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("metrics", nargs="+", help="*.metrics.json files")
    args = parser.parse_args()

    folds = pd.DataFrame([json.loads(Path(p).read_text()) for p in args.metrics])
    folds = folds.sort_values(["arch", "backbone", "fold"]).reset_index(drop=True)

    counts = folds.groupby(["arch", "backbone"])["fold"].nunique()
    incomplete = counts[counts != args.n_folds]
    if not incomplete.empty:
        raise SystemExit(f"these configurations do not have all {args.n_folds} folds:\n{incomplete}")

    rows = []
    for (arch, backbone), group in folds.groupby(["arch", "backbone"]):
        chosen = group.sort_values(["val_iou", "fold"], ascending=[False, True]).iloc[0]
        rows.append({
            "arch": arch, "backbone": backbone, "selected_fold": int(chosen["fold"]),
            "val_iou": chosen["val_iou"], "val_dice": chosen["val_dice"],
            "test_iou": chosen["test_iou"], "test_dice": chosen["test_dice"],
            "test_accuracy": chosen["test_accuracy"], "test_loss": chosen["test_loss"],
            "val_iou_mean_all_folds": group["val_iou"].mean(), "val_iou_std_all_folds": group["val_iou"].std(),
        })
    summary = pd.DataFrame(rows).sort_values(f"{args.select_by}_iou", ascending=False).reset_index(drop=True)

    out = Path(args.out_dir)
    folds.to_csv(out / "segmentation_folds.csv", index=False)
    summary.to_csv(out / "segmentation_summary.csv", index=False)

    best = summary.iloc[0]
    (out / "best_segmentation.json").write_text(
        json.dumps({"arch": best["arch"], "backbone": best["backbone"], "fold": int(best["selected_fold"]),
                    "val_iou": float(best["val_iou"]), "test_iou": float(best["test_iou"]),
                    "configuration_chosen_by": f"best {args.select_by} IoU",
                    "fold_chosen_by": "best validation IoU"}, indent=2) + "\n"
    )
    (out / "best_segmentation.txt").write_text(f"{best['arch']} {best['backbone']} {int(best['selected_fold'])}\n")
    print(summary.round(4).to_string(index=False))
    print(f"best: {best['arch']} {best['backbone']} (fold {int(best['selected_fold'])})")


if __name__ == "__main__":
    main()
