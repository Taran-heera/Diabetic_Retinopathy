"""Dataset registry, patient-level split, preprocessing cache and resumable sampling."""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import v2

from .preprocess import CACHE_SIZE, MEAN, MODEL_SIZE, STD, load_rgb, preprocess_array

ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = ROOT / "data" / "cache" / str(CACHE_SIZE)
MANIFEST = ROOT / "data" / "cache" / f"manifest_{CACHE_SIZE}.csv"
SPLIT_FRACTIONS = {"train": 0.85, "val": 0.075, "calib": 0.075}


@dataclass
class Record:
    source_path: Path
    label: int
    source: str
    patient: str
    split: str
    cache_path: Path


def _bucket(patient: str, seed: int = 2026) -> str:
    value = int(hashlib.md5(f"{seed}:{patient}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if value < SPLIT_FRACTIONS["train"]:
        return "train"
    if value < SPLIT_FRACTIONS["train"] + SPLIT_FRACTIONS["val"]:
        return "val"
    return "calib"


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def discover_records() -> list[Record]:
    records: list[Record] = []

    def add(path: Path, label: int, source: str, patient: str, split: str | None = None):
        if path.is_file():
            records.append(Record(path, label, source, patient, split or _bucket(patient),
                                  CACHE_ROOT / source / f"{path.stem}.jpg"))

    eye_root = ROOT / "data" / "raw" / "eyepacs_resized"
    eye_dir = eye_root / "resized_train" / "resized_train"
    if not eye_dir.is_dir():
        eye_dir = eye_root / "resized_train"
    labels = eye_root / "trainLabels.csv"
    if labels.is_file():
        for row in _read_csv(labels):
            add(eye_dir / f"{row['image']}.jpeg", int(row["level"]), "eyepacs", "eyepacs-" + row["image"].split("_")[0])

    for csv_name, folder in (("train_1.csv", "train_images"), ("valid.csv", "val_images")):
        csv_path = ROOT / csv_name
        if csv_path.is_file():
            for row in _read_csv(csv_path):
                add(ROOT / folder / folder / f"{row['id_code']}.png", int(row["diagnosis"]), "aptos", "aptos-" + row["id_code"])

    # APTOS test images are an untouched, held-out test split.
    test_csv = ROOT / "test.csv"
    if test_csv.is_file():
        for row in _read_csv(test_csv):
            add(ROOT / "test_images" / "test_images" / f"{row['id_code']}.png", int(row["diagnosis"]),
                "aptos_test", "aptostest-" + row["id_code"], split="test")
    return records


def _cache_one(args) -> tuple[str, str | None]:
    source, target = args
    target = Path(target)
    if target.is_file() and target.stat().st_size > 0:
        return str(target), None
    try:
        rgb = preprocess_array(load_rgb(source), CACHE_SIZE)
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError("encode failed")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        encoded.tofile(str(tmp))
        tmp.replace(target)
        return str(target), None
    except Exception as error:  # corrupt source
        return str(target), f"{source}: {error}"


def write_manifest(records: list[Record], failed: set[str]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cache_path", "label", "source", "patient", "split", "source_path"])
        for r in records:
            if str(r.cache_path) in failed or not r.cache_path.is_file():
                continue
            writer.writerow([r.cache_path.relative_to(ROOT).as_posix(), r.label, r.source, r.patient, r.split,
                             r.source_path.relative_to(ROOT).as_posix()])


def read_manifest() -> list[dict]:
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"{MANIFEST} missing. Run: py -3.12 -m dr_pipeline.build_cache")
    rows = _read_csv(MANIFEST)
    for row in rows:
        row["label"] = int(row["label"])
        row["path"] = ROOT / row["cache_path"]
    return rows


def train_transform():
    return v2.Compose([
        v2.RandomResizedCrop(MODEL_SIZE, scale=(0.80, 1.0), ratio=(0.92, 1.08), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.RandomRotation(180),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.12, hue=0.02),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ])


def eval_transform():
    return v2.Compose([
        v2.Resize(MODEL_SIZE, antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ])


class CachedFundus(Dataset):
    def __init__(self, rows: list[dict], transform):
        self.paths = [str(r["path"]) for r in rows]
        self.labels = [r["label"] for r in rows]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        bgr = cv2.imdecode(np.fromfile(self.paths[index], dtype=np.uint8), cv2.IMREAD_COLOR)
        tensor = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).contiguous()
        return self.transform(tensor), self.labels[index]


class ResumableSampler(Sampler[int]):
    """Deterministic per-epoch permutation that can start part-way through.

    Resuming at sample `start` replays the exact same order the interrupted
    epoch would have used, without loading the skipped images.
    """

    def __init__(self, size: int, seed: int):
        self.size = size
        self.seed = seed
        self.epoch = 0
        self.start = 0

    def set_epoch(self, epoch: int, start: int = 0):
        self.epoch, self.start = epoch, start

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.size, generator=generator).tolist()
        return iter(order[self.start:])

    def __len__(self):
        return self.size - self.start
