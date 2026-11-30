"""Check the image-quality gate on external images and on controlled degradations.

    py -3.12 -m dr_pipeline.quality_check

No dataset with human "ungradable" labels is available locally (Messidor-2's adjudicated
set contains gradable images only), so the gate is checked two ways:
  1. false rejections: share of gradable external images sent to Recapture/Reject
  2. detection: the same images degraded the way bad captures look (defocus, under/over
     exposure, off-centre framing, haze) - share flagged Recapture/Reject
Writes reports/quality_validation.json.
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
from PIL import Image

from .data import ROOT
from .external import register
from .preprocess import load_rgb

sys.path.insert(0, str(ROOT))
from backend.app.quality import quality_score  # noqa: E402

FLAGGED = {"Recapture", "Reject"}


def degrade(rgb: np.ndarray, kind: str, level: str) -> np.ndarray:
    strength = {"mild": 0, "severe": 1}[level]
    img = rgb.astype(np.float32)
    if kind == "defocus":
        sigma = (3, 8)[strength] * max(rgb.shape[:2]) / 512
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    elif kind == "underexposed":
        img = img * (0.45, 0.2)[strength]
    elif kind == "overexposed":
        img = np.clip(img * (1.7, 2.6)[strength] + (10, 40)[strength], 0, 255)
    elif kind == "off_centre":
        h, w = img.shape[:2]
        shift = int((0.3, 0.5)[strength] * w)
        out = np.zeros_like(img)
        out[:, shift:] = img[:, : w - shift]
        img = out
    elif kind == "haze":  # media opacity / cataract-like veiling glare
        k = (0.45, 0.7)[strength]
        img = img * (1 - k) + cv2.GaussianBlur(img, (0, 0), 25) * k * 0.6 + 60 * k
    return np.clip(img, 0, 255).astype(np.uint8)


def main(per_source: int = 150, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    rows = register()
    picked = []
    for source in ("idrid", "messidor2"):
        group = [r for r in rows if r["source"] == source]
        picked += [group[i] for i in rng.choice(len(group), min(per_source, len(group)), replace=False)]
    kinds = ["defocus", "underexposed", "overexposed", "off_centre", "haze"]
    results = {"n_images": len(picked), "original": {}, "degraded": {}}
    labels = {"original": []}
    for r in picked:
        rgb = load_rgb(r["source_path"])
        scale = 768 / max(rgb.shape[:2])
        if scale < 1:
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        labels["original"].append(quality_score(Image.fromarray(rgb))["label"])
        for kind in kinds:
            for level in ("mild", "severe"):
                labels.setdefault(f"{kind}/{level}", []).append(
                    quality_score(Image.fromarray(degrade(rgb, kind, level)))["label"])
    # Real-world check: raw EyePACS screening photos from the validation split (a public
    # screening programme; includes genuinely poor captures, so some flags are expected).
    from .data import discover_records
    eye = [r for r in discover_records() if r.source == "eyepacs" and r.split == "val"]
    labels["eyepacs_real"] = [quality_score(Image.fromarray(load_rgb(eye[i].source_path)))["label"]
                              for i in rng.choice(len(eye), min(300, len(eye)), replace=False)]
    for key, labs in labels.items():
        entry = {"flagged_rate": float(np.mean([l in FLAGGED for l in labs])),
                 "counts": {k: labs.count(k) for k in ("Good", "Usable", "Recapture", "Reject")}}
        if key in ("original", "eyepacs_real"):
            results[key] = entry
        else:
            results["degraded"][key] = entry
        print(f"{key:22s} flagged {entry['flagged_rate']:.0%}  {entry['counts']}")
    out = ROOT / "reports" / "quality_validation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return results


if __name__ == "__main__":
    main()
