"""Explainable fundus image-quality gate (runs before any grading).

v2 (Dec 2026). Any single hard failure sends the image to Recapture, so one fatal defect
can no longer be averaged away by four good components (v1 flagged only 10% of
severely defocused images). Measures are taken at 512 px inside an eroded field of view
so the bright rim of the fundus does not masquerade as sharpness. Thresholds were set
from 200 gradable IDRiD/Messidor-2 images versus synthetic defocus / exposure /
framing / haze degradations, and checked on EyePACS (dr_pipeline/quality_check.py).
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from dr_pipeline.preprocess import fov_mask

# Hard-failure limits (gradable images: sharpness p5 0.042, offset p95 0.12, saturation p95 0.07-0.14).
MIN_SHARPNESS = 0.028      # Laplacian std / mean green inside the retina
MIN_BRIGHTNESS = 35.0      # mean retinal luminance (0-255)
MAX_DARK_FRACTION = 0.25   # retinal pixels darker than 25
MAX_SATURATED = 0.25       # retinal pixels with a channel >= 250
MAX_OFFSET = 0.25          # field-of-view centroid offset / half image size
MIN_COVERAGE = 0.30        # retina share of the frame
MAX_COVERAGE = 0.98        # no dark surround at all = flare / veiling glare


def _ramp(value: float, bad: float, good: float) -> float:
    return float(np.clip((value - bad) / (good - bad), 0, 1))


def quality_score(image: Image.Image) -> dict[str, Any]:
    rgb = np.asarray(image.convert("RGB"))
    if rgb.size == 0:
        return {"score": 0.0, "label": "Reject", "reasons": ["The image contains no pixels."], "components": {}}
    scale = 512 / max(rgb.shape[:2])
    if scale < 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    green = rgb[:, :, 1].astype(np.float32)
    mask = fov_mask(rgb)
    coverage = float(mask.mean())
    inner = cv2.erode(mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    if inner.sum() < 500:
        inner = mask if mask.sum() > 500 else np.ones_like(mask, dtype=bool)

    ys, xs = np.nonzero(mask) if mask.sum() > 100 else (np.array([h / 2]), np.array([w / 2]))
    offset = float(np.hypot(xs.mean() - w / 2, ys.mean() - h / 2) / (min(h, w) / 2))
    green_mean = max(float(green[inner].mean()), 1.0)
    sharp_raw = float(cv2.Laplacian(green, cv2.CV_32F)[inner].std() / green_mean)
    local_raw = float((green - cv2.GaussianBlur(green, (0, 0), 8))[inner].std() / green_mean)
    brightness = float(gray[inner].mean())
    saturated = float((rgb[inner].max(1) >= 250).mean())
    dark = float((gray[inner] < 25).mean())
    blurred = cv2.GaussianBlur(gray, (0, 0), 25)[inner]
    illumination_cv = float(blurred.std() / max(blurred.mean(), 1))

    components = {
        "field_of_view": min(_ramp(-offset, -0.40, -0.12), _ramp(coverage, 0.15, 0.45),
                             1.0 if coverage < MAX_COVERAGE else 0.3),
        "sharpness": _ramp(sharp_raw, 0.015, 0.050),
        "exposure": min(_ramp(brightness, 20, 60), _ramp(-saturated, -0.40, -0.10), _ramp(-dark, -0.40, -0.05)),
        "uniformity": float(np.clip(1 - illumination_cv / 0.6, 0, 1)),
        "contrast": _ramp(local_raw, 0.020, 0.060),
    }
    weights = {"field_of_view": 0.2, "sharpness": 0.3, "exposure": 0.2, "uniformity": 0.15, "contrast": 0.15}
    score = float(sum(components[k] * w for k, w in weights.items()))

    failures = []
    if sharp_raw < MIN_SHARPNESS:
        failures.append("Image is blurred - refocus and ask the patient to fixate.")
    if brightness < MIN_BRIGHTNESS or dark > MAX_DARK_FRACTION:
        failures.append("Under-exposed - increase flash intensity or check pupil size.")
    if saturated > MAX_SATURATED:
        failures.append("Over-exposed - large areas are washed out; reduce flash intensity.")
    if offset > MAX_OFFSET or coverage < MIN_COVERAGE:
        failures.append("Retina is not centred in frame - centre the optic disc and macula.")
    if coverage >= MAX_COVERAGE:
        failures.append("No dark surround around the retina - likely flare, haze or a non-fundus image.")

    if failures:
        label = "Reject" if len(failures) >= 2 or score < 0.35 else "Recapture"
        score = min(score, 0.5)  # a hard failure can never read as Usable
        reasons = failures
    else:
        label = "Good" if score >= 0.72 else "Usable"
        reasons = []
        if components["uniformity"] < 0.45:
            reasons.append("Uneven illumination or eyelash/pupil shadow detected.")
        if components["contrast"] < 0.4:
            reasons.append("Low contrast - check for media opacity or small pupil.")
        if not reasons:
            reasons.append("No quality failure detected.")
    return {"score": round(score, 3), "label": label, "reasons": reasons,
            "components": {k: round(v, 3) for k, v in components.items()},
            "measures": {"sharpness": round(sharp_raw, 4), "brightness": round(brightness, 1),
                         "saturated_fraction": round(saturated, 3), "dark_fraction": round(dark, 3),
                         "centre_offset": round(offset, 3), "coverage": round(coverage, 3)},
            "version": "v2"}
