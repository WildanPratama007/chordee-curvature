# notebooks

`original/` holds the two notebooks the paper's code came from, kept as a record of
where the pipeline scripts originate:

| Notebook | Became |
|----------|--------|
| `01-segmentation-original.ipynb` | `scripts/train_segmentation.py` |
| `02-regression-original.ipynb` | `scripts/train_regression.py` |

They were run on Google Colab and are **not** the way to reproduce the results: they
contain Colab/Drive paths and did not record which software versions they ran with.
Their outputs are cleared, and two cells that predicted on images that are not part of this
project (`Real/ttd/Data-Chordee-13.jpg` and a hand-cropped mask) were removed
(`scripts/clean_notebook.py`). Notebook 1 read its data from a folder named after the
AccuCurve repository; the pipeline now downloads that data itself (see `metadata/README.md`).
Use `pixi run run`.
