"""Build a transparent image manifest and count original local images."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}


def image_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Count original images and write a dataset manifest.")
    parser.add_argument("--root", default="data", help="Root containing dataset folders.")
    parser.add_argument("--output", default="data/manifests/master_manifest.csv")
    args = parser.parse_args()
    root = Path(args.root)
    paths = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    duplicates = 0
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "source", "sha256", "duplicate"])
        writer.writeheader()
        for path in paths:
            digest = image_hash(path)
            duplicate = digest in seen
            duplicates += int(duplicate)
            seen.add(digest)
            relative = path.relative_to(root)
            writer.writerow({
                "path": str(relative),
                "source": relative.parts[0] if relative.parts else "unknown",
                "sha256": digest,
                "duplicate": str(duplicate).lower(),
            })
    print(f"Original image files found: {len(paths)}")
    print(f"Unique image files: {len(seen)}")
    print(f"Exact duplicates: {duplicates}")
    print(f"Manifest: {output}")
    if len(seen) < 25_000:
        print(f"Target remaining: {25_000 - len(seen)} images")
    else:
        print("25,000-image target reached by unique file count; validate labels and patient splits before training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
