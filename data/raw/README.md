# data/raw

Raw data. Read-only, never edited, **not committed to Git**.

Download and verify it with:

```bash
pixi run download
```

The images and masks come from the AccuCurve repository (see `metadata/README.md` for the
exact source, the missing license, and what that means); the label table comes from
`metadata/masks_data.csv`.

Layout after the download:

```
data/raw/
├── images/          913 RGB images (256 x 256 PNG)
├── masks/           913 ground-truth segmentation masks (grayscale PNG), same file names as images/
└── masks_data.csv   913 rows: namafile, anotasi (curvature in degrees)
```
