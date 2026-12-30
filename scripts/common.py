"""Helpers shared by the pipeline scripts.

All paths are relative to the folder you launch from (the project folder),
never absolute (lesson 02).
"""

import faulthandler
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

IMG_SIZE = 256


def init_tensorflow(seed, deterministic=False, stack_dump_minutes=20):
    """Import TensorFlow, let the GPU grow its memory use, and fix every random seed.

    GPU arithmetic is not always bit-for-bit repeatable (lesson 01a). With
    deterministic=True TensorFlow uses repeatable GPU kernels (slower; a few
    operations then refuse to run).

    If the job is still running after stack_dump_minutes, the Python stack is
    written to standard error (and again every stack_dump_minutes), so a stalled job
    shows where it is stuck.
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    faulthandler.enable()
    faulthandler.dump_traceback_later(stack_dump_minutes * 60, repeat=True, file=sys.stderr)
    import tensorflow as tf

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.utils.set_random_seed(seed)  # python, numpy and tensorflow seeds
    if deterministic:
        tf.config.experimental.enable_op_determinism()
    return tf


# segmentation_models downloads its EfficientNet encoder weights from
# github.com/Callidior/keras-applications, which no longer exists (HTTP 404, checked
# 2026-12-29). The same architecture's standard ImageNet weights are still published in the
# qubvel/efficientnet release v0.0.1; we load those, and check the file's SHA-256.
# They are NOT the "autoaugment" weights the paper's run downloaded.
EFFICIENTNET_WEIGHTS = {
    "efficientnetb0": {
        "file": "efficientnet-b0_imagenet_1000_notop.h5",
        "url": "https://github.com/qubvel/efficientnet/releases/download/v0.0.1/efficientnet-b0_imagenet_1000_notop.h5",
        "sha256": "946a1e93418fbdda9fe6647a04265c0ec8d137131446fd5478b055b478293736",
    },
}


def load_efficientnet_encoder_weights(tf, model, backbone):
    """Put the ImageNet weights into the EfficientNet encoder of a U-Net or FPN.

    The model must have been built with encoder_weights=None. The encoder layers come
    first in the model; they are matched one by one with the layers of a plain
    EfficientNet that holds the weights, and every pair must have identical shapes.
    Returns a short text describing where the weights came from.
    """
    from efficientnet.tfkeras import EfficientNetB0

    spec = EFFICIENTNET_WEIGHTS.get(backbone)
    if spec is None:
        raise SystemExit(f"no weights source is known for backbone {backbone!r}")
    path = tf.keras.utils.get_file(spec["file"], spec["url"], cache_subdir="datasets",
                                   file_hash=spec["sha256"], hash_algorithm="sha256")
    reference = EfficientNetB0(include_top=False, weights=None, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    reference.load_weights(path)
    source = [layer for layer in reference.layers if layer.get_weights()]
    target = [layer for layer in model.layers if layer.get_weights()][: len(source)]
    if len(target) != len(source):
        raise SystemExit("the model has fewer weighted layers than the EfficientNet encoder")
    for src, dst in zip(source, target):
        src_w, dst_w = src.get_weights(), dst.get_weights()
        if [w.shape for w in src_w] != [w.shape for w in dst_w]:
            raise SystemExit(f"encoder layer mismatch: {src.name} {[w.shape for w in src_w]} vs {dst.name} {[w.shape for w in dst_w]}")
        dst.set_weights(src_w)
    return f"qubvel/efficientnet v0.0.1 {spec['file']} sha256 {spec['sha256'][:12]}"


def read_table(data_dir):
    """The label table (namafile, anotasi), sorted by file name.

    Sorting makes everything downstream independent of the order in which the
    file system lists files (os.listdir order is not defined).
    """
    table = pd.read_csv(Path(data_dir) / "masks_data.csv")
    return table.sort_values("namafile").reset_index(drop=True)


def read_split(splits_csv, fold):
    """Return {'train': [...], 'val': [...], 'test': [...]} file names of one fold."""
    splits = pd.read_csv(splits_csv)
    part = splits[splits["fold"] == fold]
    if part.empty:
        raise SystemExit(f"fold {fold} not found in {splits_csv}")
    return {role: part.loc[part["role"] == role, "namafile"].tolist() for role in ("train", "val", "test")}


def load_color(folder, names):
    """Read images (BGR, as OpenCV reads them) resized to IMG_SIZE x IMG_SIZE, uint8."""
    import cv2

    out = []
    for name in names:
        img = cv2.imread(str(Path(folder) / name))
        if img is None:
            raise FileNotFoundError(f"cannot read image {Path(folder) / name}")
        out.append(cv2.resize(img, (IMG_SIZE, IMG_SIZE)))
    return np.stack(out)


def load_segmentation_masks(folder, names):
    """Ground-truth masks as two channels (mask, 255 - mask), uint8, as in the paper."""
    import cv2

    out = []
    for name in names:
        mask = cv2.imread(str(Path(folder) / name), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"cannot read mask {Path(folder) / name}")
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
        out.append(np.stack([mask, 255 - mask], axis=-1))
    return np.stack(out)
