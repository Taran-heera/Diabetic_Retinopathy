"""Download only explicitly selected public Kaggle datasets.

Gated datasets are intentionally not bypassed. Credentials must be configured
through Kaggle's standard user profile or environment variables.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


DATASETS = {
    "aptos": "aptos2019-blindness-detection",
    "eyepacs": "diabetic-retinopathy-detection",
    "eyepacs_resized": "tanlikesmath/diabetic-retinopathy-resized",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output", default="data/raw")
    args = parser.parse_args()
    if not args.dataset and not args.all:
        parser.error("Choose --dataset or --all; downloads are never implicit.")
    if shutil.which("kaggle") is None:
        raise SystemExit("Kaggle CLI is missing. Install it with `python -m pip install kaggle`.")
    selected = list(DATASETS) if args.all else [args.dataset]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name in selected:
        target = output / name
        target.mkdir(exist_ok=True)
        slug = DATASETS[name]
        print(f"Downloading {name} ({slug}) into {target}")
        if name == "eyepacs_resized":
            command = ["kaggle", "datasets", "download", "-d", slug, "-p", str(target), "--unzip"]
        else:
            command = ["kaggle", "competitions", "download", "-c", slug, "-p", str(target)]
        subprocess.run(command, check=True)
    print("Gated datasets such as BRSET and Messidor-2 require manual approval and are not downloaded automatically.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
