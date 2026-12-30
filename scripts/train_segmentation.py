"""Train one segmentation model on one fold (notebook 1 of the paper).

U-Net or FPN, with an ImageNet-pretrained encoder (the backbone). Images and
masks are scaled to 0..1; masks have two channels (mask, 255 - mask).
Loss: BCE + Jaccard. The checkpoint with the best validation IoU is kept.

The model is scored on the validation images of the fold (this is what select_best.py
uses to choose a model) and on the independent test images (this is only reported:
it is never used to choose a model).

Writes <arch>_<backbone>_fold<N>.h5 (the model, no optimizer state) and
<arch>_<backbone>_fold<N>.metrics.json.

Usage:
    python scripts/train_segmentation.py --arch unet --backbone vgg16 --fold 1 \
        --data-dir data/raw --splits splits.csv --out-dir .
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ["SM_FRAMEWORK"] = "tf.keras"  # must be set before segmentation_models is imported

from common import init_tensorflow, load_color, load_efficientnet_encoder_weights, load_segmentation_masks, read_split


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", required=True, choices=["unet", "fpn"])
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--fold", required=True, type=int)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--deterministic", action="store_true", help="repeatable GPU kernels (slower)")
    args = parser.parse_args()

    tf = init_tensorflow(args.seed, args.deterministic)
    import segmentation_models as sm
    from segmentation_models.losses import bce_jaccard_loss
    from segmentation_models.metrics import iou_score

    def dice_coefficient(y_true, y_pred, smooth=1):
        y_true_f = tf.keras.backend.flatten(y_true)
        y_pred_f = tf.keras.backend.flatten(y_pred)
        intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
        return (2.0 * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)

    data_dir = Path(args.data_dir)
    split = read_split(args.splits, args.fold)
    x, y = {}, {}
    for role, names in split.items():
        x[role] = load_color(data_dir / "images", names) / 255.0
        y[role] = load_segmentation_masks(data_dir / "masks", names) / 255.0
    print({role: len(names) for role, names in split.items()}, flush=True)

    builder = {"unet": sm.Unet, "fpn": sm.FPN}[args.arch]
    if args.backbone.startswith("efficientnet"):
        # the default download location of these weights is gone: see common.py
        model = builder(args.backbone, classes=2, activation="sigmoid", input_shape=(256, 256, 3), encoder_weights=None)
        weights_source = load_efficientnet_encoder_weights(tf, model, args.backbone)
    else:
        model = builder(args.backbone, classes=2, activation="sigmoid", input_shape=(256, 256, 3))
        weights_source = "imagenet (downloaded by segmentation_models / Keras)"
    print(f"encoder weights: {weights_source}", flush=True)
    model.compile(optimizer="adam", loss=bce_jaccard_loss, metrics=[iou_score, dice_coefficient, "accuracy"])

    stem = f"{args.arch}_{args.backbone}_fold{args.fold}"
    out_dir = Path(args.out_dir)
    best_weights = out_dir / f"{stem}.best.weights.h5"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_iou_score", patience=args.patience, mode="max", verbose=1, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(best_weights), monitor="val_iou_score", mode="max", save_best_only=True, save_weights_only=True, verbose=1),
    ]

    start = time.time()
    history = model.fit(
        x["train"], y["train"],
        batch_size=args.batch_size, epochs=args.epochs,
        validation_data=(x["val"], y["val"]),
        callbacks=callbacks, verbose=2,
    )
    seconds = time.time() - start

    model.load_weights(str(best_weights))  # the best checkpoint, as in the paper
    # the same batch size as in training: no new tensor shapes to compile on a busy GPU
    scores = {}
    for role in ("val", "test"):
        loss, iou, dsc, accuracy = model.evaluate(x[role], y[role], batch_size=args.batch_size, verbose=0)
        scores[role] = {"loss": float(loss), "iou": float(iou), "dice": float(dsc), "accuracy": float(accuracy)}
    print(f"{stem}: val IoU {scores['val']['iou']:.4f} | test IoU {scores['test']['iou']:.4f}", flush=True)

    model.save(out_dir / f"{stem}.h5", include_optimizer=False)  # HDF5: the .keras format cannot drop the Adam state
    best_weights.unlink()
    metrics = {
        "arch": args.arch, "backbone": args.backbone, "fold": args.fold,
        **{f"val_{k}": v for k, v in scores["val"].items()},
        **{f"test_{k}": v for k, v in scores["test"].items()},
        "epochs_run": len(history.history["loss"]),
        "n_train": len(split["train"]), "n_val": len(split["val"]), "n_test": len(split["test"]),
        "seed": args.seed, "deterministic": args.deterministic,
        "encoder_weights": weights_source,
        "tensorflow": tf.__version__, "train_seconds": round(seconds, 1),
    }
    (out_dir / f"{stem}.metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
