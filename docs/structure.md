# Project structure

| Folder or file | What goes in it | In Git? |
|----------------|-----------------|---------|
| `data/raw/` | Raw data: `images/` and `masks/` downloaded from the AccuCurve repository, `masks_data.csv` copied from `metadata/` (all by `scripts/download_data.py`) | No (read-only, checksummed) |
| `data/processed/` | Reserved for derived data (empty) | No |
| `metadata/` | `sources.tsv` (pinned download links), `checksums.sha256`, `masks_data.csv` (the labels), description of the data and its license situation | Yes |
| `scripts/` | The code of every pipeline step, one script per step | Yes |
| `workflow/` | `main.nf` (the pipeline) and `nextflow.config` | Yes |
| `config/` | `config.yaml` (full run) and `smoke.yaml` (quick test) | Yes |
| `reports/` | Quarto report source | Source yes, HTML no |
| `notebooks/original/` | The two original notebooks, outputs cleared: where the code came from | Yes |
| `results/` | Models, masks, metrics, tables: everything the pipeline makes | No (empty skeleton only) |
| `containers/` | `Dockerfile` built from `pixi.lock` | Yes |
| `docs/` | This file and the decision log | Yes |
| `.github/workflows/` | Checks that run on every push | Yes |
| `pixi.toml`, `pixi.lock` | The software: what is asked for, and exactly what was installed | Yes (together) |

```
data/raw ──► MAKE_SPLITS ──► TRAIN_SEG (x50) ──► SELECT_BEST ──► INFER_MASKS ──► TRAIN_REG (x35) ──► SUMMARIZE_REG ──► report
 images        splits.csv      U-Net/FPN x 5        best arch +      masks_ai/        7 backbones x       MAE per
 masks                         backbones x 5 folds  backbone                          5 folds             backbone
 csv
```
