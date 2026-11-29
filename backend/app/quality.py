"""Explainable fundus image-quality gate (runs before any grading)."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from dr_pipeline.preprocess import fov_mask


def quality_score(image: Image.Image) -> dict[str, Any]:
    rgb = np.asarray(image.convert("RGB"))
    if rgb.size == 0:
        return {"score": 0.0, "label": "Reject", "reasons": ["The image contains no pixels."], "components": {}}
    scale = 512 / max(rgb.shape[:2])
    if scale < 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mask = fov_mask(rgb)
    coverage = float(mask.mean())
    retina = gray[mask] if mask.sum() > 100 else gray.ravel()

    # Field of view: a well-framed fundus fills ~45-80% of the frame.
    fov = float(np.clip(coverage / 0.45, 0, 1)) if coverage < 0.9 else 0.7
    # Sharpness: Laplacian variance inside the retina.
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    sharp_raw = float(lap[mask].var()) if mask.sum() > 100 else float(lap.var())
    sharpness = float(np.clip(np.log1p(sharp_raw) / np.log1p(120.0), 0, 1))
    # Exposure: mean brightness of retinal pixels.
    mean = float(retina.mean())
    exposure = float(np.clip(1 - abs(mean - 110) / 95, 0, 1))
    # Illumination uniformity: coefficient of variation of heavily blurred retina.
    blurred = cv2.GaussianBlur(gray, (0, 0), 25)
    vals = blurred[mask] if mask.sum() > 100 else blurred.ravel()
    uniformity = float(np.clip(1 - (vals.std() / max(vals.mean(), 1)) / 0.6, 0, 1))
    contrast = float(np.clip(retina.std() / 32, 0, 1))

    components = {"field_of_view": fov, "sharpness": sharpness, "exposure": exposure,
                  "uniformity": uniformity, "contrast": contrast}
    weights = {"field_of_view": 0.2, "sharpness": 0.3, "exposure": 0.2, "uniformity": 0.15, "contrast": 0.15}
    score = float(sum(components[k] * w for k, w in weights.items()))
    label = "Good" if score >= 0.72 else "Usable" if score >= 0.52 else "Recapture" if score >= 0.35 else "Reject"
    reasons = []
    if fov < 0.6:
        reasons.append("Retina is not fully in frame - centre the optic disc and macula.")
    if sharpness < 0.45:
        reasons.append("Image is blurred - refocus and ask the patient to fixate.")
    if exposure < 0.5:
        reasons.append("Over- or under-exposed - adjust flash intensity.")
    if uniformity < 0.45:
        reasons.append("Uneven illumination or eyelash/pupil shadow detected.")
    if contrast < 0.4:
        reasons.append("Low contrast - check for media opacity or small pupil.")
    if not reasons:
        reasons.append("No quality failure detected.")
    return {"score": round(score, 3), "label": label, "reasons": reasons,
            "components": {k: round(v, 3) for k, v in components.items()}}
