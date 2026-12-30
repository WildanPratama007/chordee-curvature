"""Check that the project is set up correctly before a long run.

    python scripts/check_setup.py          # settings and data tables (no TensorFlow needed)
    python scripts/check_setup.py --gpu    # also: TensorFlow sees a GPU and the libraries import

Exits with 1 if anything is wrong, so it can be used in CI.
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
problems = []


def check(condition, message):
    print(("ok   " if condition else "FAIL ") + message)
    if not condition:
        problems.append(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", action="store_true", help="also check TensorFlow and the GPU")
    args = parser.parse_args()

    for name in ("config/config.yaml", "config/smoke.yaml"):
        cfg = yaml.safe_load((ROOT / name).read_text())
        check(isinstance(cfg.get("seed"), int), f"{name}: seed is set ({cfg.get('seed')})")
        check(bool(cfg.get("seg_backbones")) and bool(cfg.get("reg_backbones")), f"{name}: backbones are listed")
        check(cfg.get("n_folds", 0) >= 2, f"{name}: n_folds = {cfg.get('n_folds')}")

    raw = ROOT / "data" / "raw"
    if (raw / "masks_data.csv").exists():
        table = pd.read_csv(raw / "masks_data.csv")
        check(list(table.columns) == ["namafile", "anotasi"], "masks_data.csv has the columns namafile, anotasi")
        check(table["namafile"].is_unique, f"{len(table)} unique file names")
        check(table["anotasi"].notna().all(), "no missing curvature values")
        for folder in ("images", "masks"):
            present = {p.name for p in (raw / folder).glob("*.png")}
            check(present == set(table["namafile"]), f"data/raw/{folder}/ matches masks_data.csv ({len(present)} files)")
    else:
        print("skip data checks: data/raw/masks_data.csv not found (run `pixi run download`)")

    if args.gpu:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        os.environ["SM_FRAMEWORK"] = "tf.keras"
        import tensorflow as tf

        check(tf.__version__.startswith("2.15"), f"TensorFlow {tf.__version__}")
        gpus = tf.config.list_physical_devices("GPU")
        check(len(gpus) > 0, f"GPU visible to TensorFlow: {[g.name for g in gpus]}")
        import segmentation_models  # noqa: F401
        import cv2  # noqa: F401

        check(True, "segmentation_models and OpenCV import")

    if problems:
        sys.exit(f"{len(problems)} problem(s)")
    print("all checks passed")


if __name__ == "__main__":
    main()
