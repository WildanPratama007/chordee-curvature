"""Copy a notebook for publication: clear all outputs and drop cells that touch real patient images.

Outputs are cleared because they can contain images and long logs; cells are dropped
when their source mentions one of the --drop-if patterns (default: real-patient files).

Usage:
    python scripts/clean_notebook.py INPUT.ipynb OUTPUT.ipynb [--drop-if PATTERN ...]

Only the Python standard library is used. Prints the index of every dropped cell.
"""

import argparse
import json
from pathlib import Path

DEFAULT_PATTERNS = ["/Real/", "Data-Chordee-", "cropped_masks_manually"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--drop-if", nargs="*", default=DEFAULT_PATTERNS)
    args = parser.parse_args()

    nb = json.loads(Path(args.input).read_text(encoding="utf-8"))
    kept, dropped = [], []
    for i, cell in enumerate(nb["cells"]):
        source = "".join(cell.get("source", []))
        if any(p in source for p in args.drop_if):
            dropped.append(i)
            continue
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        cell.get("metadata", {}).pop("colab", None)
        kept.append(cell)
    nb["cells"] = kept
    nb["metadata"].pop("widgets", None)
    nb["metadata"].pop("colab", None)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{args.input}: kept {len(kept)} cells, dropped {len(dropped)} {dropped}")


if __name__ == "__main__":
    main()
