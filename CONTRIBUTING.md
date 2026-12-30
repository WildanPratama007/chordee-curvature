# Contributing

Thank you for helping. This is a small research project, so the process is simple:

1. Open an issue that describes the problem or idea before larger changes.
2. Fork the repository and make a branch.
3. Check your change: `pixi run lint` and `pixi run check`. If you changed anything in
   the pipeline, also run `pixi run run-smoke` (a few minutes, needs a GPU and WSL2 or Linux).
4. Open a pull request. The *Reproduce* check must pass before merging.

Please keep raw data and results out of Git (`data/raw/` comes from
`scripts/download_data.py`; `results/` is rebuilt by the pipeline), commit `pixi.toml` and
`pixi.lock` together, and record analysis decisions in `docs/decisions.md`.
