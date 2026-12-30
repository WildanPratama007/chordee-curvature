"""Make the data split used by both the segmentation and the regression experiments.

Protocol:

1. An independent TEST set is set aside first (test_fraction of the images, seeded).
   It is never used for training or for choosing a model.
2. The rest (train + validation) is cut into n_folds folds with
   KFold(n_folds, shuffle=True, random_state=seed). In fold k, one part is the
   VALIDATION set and the other n_folds - 1 parts are the TRAIN set.
3. Each configuration is trained once per fold. The fold whose model has the best
   validation score is the selected model, and only that model's test score goes into
   the results table (see select_best.py and summarize_regression.py).

File names are sorted first, so the split does not depend on the order in which the
file system lists files.

Writes one table in long format: fold, role (train / val / test), namafile, anotasi.
The test rows are the same in every fold.

Usage: python scripts/make_splits.py --data-dir data/raw --out splits.csv
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from common import read_table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--max-images", type=int, default=0, help="use a seeded random subset (for quick tests); 0 = all")
    args = parser.parse_args()

    table = read_table(args.data_dir)
    if args.max_images:
        table = table.sample(n=min(args.max_images, len(table)), random_state=args.seed).sort_values("namafile").reset_index(drop=True)
        print(f"using a random subset of {len(table)} images")

    everything = np.arange(len(table))
    train_val_idx, test_idx = train_test_split(everything, test_size=args.test_fraction, random_state=args.seed)
    train_val_idx = np.sort(train_val_idx)
    test_idx = np.sort(test_idx)
    print(f"independent test set: {len(test_idx)} images; train + validation: {len(train_val_idx)} images")

    folds = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    parts, val_seen = [], []
    for fold, (tr, va) in enumerate(folds.split(train_val_idx), 1):
        train_idx, val_idx = train_val_idx[tr], train_val_idx[va]
        val_seen.extend(val_idx.tolist())
        for role, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
            part = table.iloc[idx][["namafile", "anotasi"]].copy()
            part.insert(0, "role", role)
            part.insert(0, "fold", fold)
            parts.append(part)
        print(f"fold {fold}: train {len(train_idx)}, val {len(val_idx)}, test {len(test_idx)}")

    # checks: every train/validation image is validated exactly once; the test set is disjoint
    assert sorted(val_seen) == train_val_idx.tolist(), "each train/validation image must be in the validation part of exactly one fold"
    assert not set(test_idx) & set(train_val_idx), "the test set must not overlap train or validation"

    splits = pd.concat(parts, ignore_index=True)
    splits.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(splits)} rows)")


if __name__ == "__main__":
    main()
