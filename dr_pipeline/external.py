"""External datasets (never used to train the DR model) and one-pass model outputs.

    py -3.12 -m dr_pipeline.external            # cache images + run the model once

Datasets (set DR_EXTERNAL_ROOT, default %LOCALAPPDATA%/dr_external):
  IDRiD disease grading  (India, Kowa VX-10a, 4288x2848)   516 images, DR grade + DME risk 0-2
      <root>/B. Disease Grading/...                         CC-BY-4.0
  Messidor-2             (France, Topcon TRC NW6)          1744 images, adjudicated DR grade,
      <root>/messidor2/messidor_data.csv                    adjudicated DME, gradability
      <root>/messidor2/messidor-2/messidor-2/preprocess/*

Writes
  data/cache/384/external/<source>/*.jpg      preprocessed exactly like training
  data/cache/external_manifest.csv
  runs/<run>/eval_outputs.pt                  logits / ordinal logits / pooled features / labels
                                              for calib A+B, val, test, IDRiD train+test, Messidor-2
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.amp import autocast

from .data import CACHE_ROOT, ROOT, eval_transform, read_manifest
from .model import RetinaGradeNet
from .preprocess import load_rgb, preprocess_array

EXTERNAL_ROOT = Path(os.environ.get("DR_EXTERNAL_ROOT", Path(os.environ.get("LOCALAPPDATA", ROOT)) / "dr_external"))
MANIFEST = ROOT / "data" / "cache" / "external_manifest.csv"
FIELDS = ["path", "label", "dme", "source", "split", "patient", "image_id", "quality"]


def register() -> list[dict]:
    rows: list[dict] = []
    idrid = EXTERNAL_ROOT / "B. Disease Grading"
    for split, folder, labels in (
        ("idrid_train", "a. Training Set", "a. IDRiD_Disease Grading_Training Labels.csv"),
        ("idrid_test", "b. Testing Set", "b. IDRiD_Disease Grading_Testing Labels.csv"),
    ):
        label_path = idrid / "2. Groundtruths" / labels
        if not label_path.is_file():
            continue
        with label_path.open(newline="", encoding="utf-8-sig") as stream:
            for rec in csv.reader(stream):
                if not rec or not rec[0].startswith("IDRiD_"):
                    continue
                image = idrid / "1. Original Images" / folder / f"{rec[0]}.jpg"
                rows.append({"source_path": image, "label": int(rec[1]), "dme": int(rec[2]), "source": "idrid",
                             "split": split, "patient": f"{split}:{rec[0]}", "image_id": f"{split}_{rec[0]}"})
    m2 = EXTERNAL_ROOT / "messidor2"
    if (m2 / "messidor_data.csv").is_file():
        with (m2 / "messidor_data.csv").open(newline="", encoding="utf-8-sig") as stream:
            for rec in csv.DictReader(stream):
                if rec.get("adjudicated_gradable", "1") != "1":
                    continue
                image = m2 / "messidor-2" / "messidor-2" / "preprocess" / rec["id_code"]
                rows.append({"source_path": image, "label": int(rec["diagnosis"]), "dme": int(rec["adjudicated_dme"]),
                             "source": "messidor2", "split": "messidor2", "patient": rec["id_code"],
                             "image_id": Path(rec["id_code"]).stem})
    return [r for r in rows if Path(r["source_path"]).is_file()]


def build_cache(rows: list[dict]) -> list[dict]:
    sys.path.insert(0, str(ROOT))
    from PIL import Image
    from backend.app.quality import quality_score

    out = []
    for i, r in enumerate(rows):
        target = CACHE_ROOT / "external" / r["source"] / f"{r['image_id']}.jpg"
        rgb = load_rgb(r["source_path"])
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(preprocess_array(rgb), cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 95])
            buf.tofile(str(target))
        quality = quality_score(Image.fromarray(rgb))["score"]
        out.append({**{k: r[k] for k in FIELDS if k in r}, "path": str(target), "quality": quality})
        if (i + 1) % 200 == 0:
            print(f"  cached {i + 1}/{len(rows)}", flush=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out)
    return out


def read_external() -> list[dict]:
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        r["label"], r["dme"], r["quality"] = int(r["label"]), int(r["dme"]), float(r["quality"])
    return rows


@torch.no_grad()
def model_outputs(model, rows, device, batch_size=32) -> dict:
    """Flip-TTA logits, ordinal logits and GeM-pooled features (as calibrated/deployed)."""
    from .train import make_loader
    loader = make_loader(rows, eval_transform(), batch_size, 2)
    logits, ords, feats = [], [], []
    for images, _ in loader:
        images = images.to(device)
        acc_l = acc_o = acc_f = 0
        for view in (images, torch.flip(images, dims=[3])):
            with autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                fmap = model.feature_map(view)
                pooled = model.pool(fmap).flatten(1).float()
                lg, og = model.heads(fmap)
            acc_l, acc_o, acc_f = acc_l + lg.float(), acc_o + og.float(), acc_f + pooled
        logits.append((acc_l / 2).cpu()); ords.append((acc_o / 2).cpu()); feats.append((acc_f / 2).cpu())
    return {"logits": torch.cat(logits), "ord": torch.cat(ords), "features": torch.cat(feats),
            "labels": torch.tensor([int(r["label"]) for r in rows])}


def calib_halves(calib: list[dict]) -> tuple[list[dict], list[dict]]:
    """Same patient-disjoint halves as dr_pipeline.calibrate."""
    patients = sorted({r["patient"] for r in calib})
    a = set(patients[0::2])
    return [r for r in calib if r["patient"] in a], [r for r in calib if r["patient"] not in a]


def run(run_name: str = "retinagrade_b3") -> Path:
    rows = register()
    print(f"registered {len(rows)} external images from {EXTERNAL_ROOT}")
    ext = build_cache(rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ROOT / "models" / f"{run_name}.pt", map_location="cpu", weights_only=False)
    model = RetinaGradeNet(pretrained=False)
    model.load_state_dict(checkpoint["ema_state_dict"])
    model = model.to(device).eval()

    internal = read_manifest()
    by = {s: [r for r in internal if r["split"] == s] for s in ("val", "calib", "test")}
    calib_a, calib_b = calib_halves(by["calib"])
    groups = {"calib_a": calib_a, "calib_b": calib_b, "val": by["val"], "test": by["test"]}
    for split in ("idrid_train", "idrid_test", "messidor2"):
        groups[split] = [r for r in ext if r["split"] == split]
    outputs = {}
    for name, group in groups.items():
        if not group:
            continue
        print(f"  model pass: {name} ({len(group)})", flush=True)
        out = model_outputs(model, group, device)
        out["dme"] = torch.tensor([int(r.get("dme", -1)) for r in group])
        out["quality"] = torch.tensor([float(r.get("quality", float("nan"))) for r in group])
        out["ids"] = [str(r.get("image_id") or Path(str(r["path"])).stem) for r in group]
        outputs[name] = out
    target = ROOT / "runs" / run_name / "eval_outputs.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"outputs": outputs, "calibration": checkpoint.get("calibration", {})}, target)
    print(f"wrote {target}")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="retinagrade_b3")
    run(parser.parse_args().run)
