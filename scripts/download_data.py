"""Get the raw data and check that it is exactly what the project expects.

Where the data comes from (see metadata/README.md):

  images/ and masks/   the AccuCurve repository of Mohamed E. Abdelmoniem
                       (https://github.com/mohamed-ma1707821/AccuCurve), downloaded at a
                       fixed commit. We do not copy or redistribute these files.
  masks_data.csv       the curvature labels, kept in this repository (metadata/masks_data.csv)
                       and copied to data/raw/ so that the pipeline finds all inputs in one place.

Reads   metadata/sources.tsv        the download links (pinned to a commit) and their md5
Checks  metadata/checksums.sha256   SHA-256 of every raw file
Writes  data/raw/images/, data/raw/masks/, data/raw/masks_data.csv (read-only)

Usage (from the project folder):

    python scripts/download_data.py                    # download what is missing or wrong
    python scripts/download_data.py --verify-only      # only check
    python scripts/download_data.py --from-local DIR   # import from a folder that has
                                                       # images/, masks/ and masks_data.csv

Run it again at any time: files that are present and correct are not fetched again.
Only the Python standard library is used.
"""

import argparse
import csv
import hashlib
import os
import shutil
import stat
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "metadata" / "sources.tsv"
CHECKSUMS = ROOT / "metadata" / "checksums.sha256"
LABELS_IN_REPO = ROOT / "metadata" / "masks_data.csv"
LABELS_IN_RAW = "data/raw/masks_data.csv"


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_sha256():
    expected = {}
    for line in CHECKSUMS.read_text().splitlines():
        if line.strip():
            value, name = line.split(maxsplit=1)
            expected[name.strip().lstrip("*")] = value
    return expected


def verify(expected):
    """Return the files that are missing or have the wrong checksum."""
    bad = []
    for name, value in expected.items():
        path = ROOT / name
        if not path.exists():
            bad.append((name, "missing"))
        elif digest(path, "sha256") != value:
            bad.append((name, "checksum differs"))
    return bad


def download(url, dest, attempts=3):
    print(f"  downloading {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "chordee-curvature download_data.py"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response, open(dest, "wb") as out:
                total = int(response.headers.get("Content-Length") or 0)
                done, shown = 0, -1
                while chunk := response.read(1 << 20):
                    out.write(chunk)
                    done += len(chunk)
                    if total and done * 10 // total > shown:
                        shown = done * 10 // total
                        print(f"  {done / 1e6:.0f} of {total / 1e6:.0f} MB", flush=True)
            return
        except OSError as err:
            if attempt == attempts:
                raise
            print(f"  attempt {attempt} failed ({err}); retrying in {5 * attempt} s")
            time.sleep(5 * attempt)


def make_writable_and_remove(names):
    """Remove existing raw files (they may be read-only) before they are replaced."""
    for name in names:
        path = ROOT / name
        if path.exists():
            os.chmod(path, stat.S_IWUSR | stat.S_IRUSR)
            path.unlink()


def fetch_source(source, expected):
    """Download one zip, check its md5, and unpack it into data/raw/."""
    with tempfile.TemporaryDirectory(dir=ROOT / "data") as tmp:
        archive = Path(tmp) / "package.zip"
        download(source["url"], archive)
        md5 = digest(archive, "md5")
        if md5 != source["md5"]:
            sys.exit(f"ERROR {source['name']}: md5 {md5} does not match the expected {source['md5']}")
        print(f"  md5 matches ({md5})", flush=True)
        make_writable_and_remove(n for n in expected if n.startswith(source["provides"]))
        dest = ROOT / source["dest"]
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                if member.filename.startswith("/") or ".." in Path(member.filename).parts:
                    sys.exit(f"ERROR: unsafe path in the archive: {member.filename}")
            zf.extractall(dest)


def place_labels():
    """Copy the label table from metadata/ to data/raw/ (the pipeline reads it there)."""
    target = ROOT / LABELS_IN_RAW
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        os.chmod(target, stat.S_IWUSR | stat.S_IRUSR)
    shutil.copyfile(LABELS_IN_REPO, target)


def import_local(folder, expected):
    folder = Path(folder)
    make_writable_and_remove(expected)
    for name in expected:
        rel = Path(name).relative_to("data/raw")
        src = folder / rel
        if not src.exists():
            sys.exit(f"ERROR: {src} not found")
        target = ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)


def make_read_only(expected):
    for name in expected:
        path = ROOT / name
        os.chmod(path, path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify-only", action="store_true", help="only check the files")
    parser.add_argument("--from-local", metavar="DIR", help="copy from a folder with images/, masks/, masks_data.csv")
    args = parser.parse_args()

    expected = expected_sha256()
    bad = verify(expected)
    if bad and not args.verify_only:
        if args.from_local:
            print(f"importing {len(bad)} file(s) from {args.from_local}", flush=True)
            import_local(args.from_local, expected)
        else:
            if any(name == LABELS_IN_RAW for name, _ in bad):
                print("labels: copying metadata/masks_data.csv to data/raw/", flush=True)
                place_labels()
            with open(SOURCES, newline="") as fh:
                sources = list(csv.DictReader(fh, delimiter="\t"))
            for source in sources:
                needed = [n for n, _ in bad if n.startswith(source["provides"])]
                if needed:
                    print(f"{source['name']}: {len(needed)} file(s) to fetch", flush=True)
                    fetch_source(source, expected)
        bad = verify(expected)

    for name, problem in bad[:20]:
        print(f"FAILED {name}: {problem}")
    if bad:
        sys.exit(f"{len(bad)} of {len(expected)} raw files are missing or changed")
    make_read_only(expected)
    print(f"OK: all {len(expected)} raw files present, sha256 verified, read-only")


if __name__ == "__main__":
    main()
