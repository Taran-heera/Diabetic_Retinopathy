"""Fundus preprocessing: field-of-view crop, square pad, CLAHE.

The same function is used to build the training cache and at inference time.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

CACHE_SIZE = 384
MODEL_SIZE = 320
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def fov_mask(rgb: np.ndarray, threshold: int = 12) -> np.ndarray:
    """Boolean mask of the circular retinal field of view (non-black pixels)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > threshold
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    return mask


def crop_to_fov(rgb: np.ndarray) -> np.ndarray:
    """Crop to the retina bounding box and pad to a centred square."""
    mask = fov_mask(rgb)
    ys, xs = np.where(mask)
    if len(xs) < 0.05 * mask.size:  # nearly black image; keep it whole
        cropped = rgb
    else:
        cropped = rgb[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = cropped.shape[:2]
    side = max(h, w)
    square = np.zeros((side, side, 3), dtype=np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    square[y0: y0 + h, x0: x0 + w] = cropped
    return square


def clahe_lab(rgb: np.ndarray, clip: float = 2.0) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess_array(rgb: np.ndarray, size: int = CACHE_SIZE) -> np.ndarray:
    """Full deterministic preprocessing: FOV crop -> resize -> CLAHE."""
    square = crop_to_fov(rgb)
    interpolation = cv2.INTER_AREA if square.shape[0] > size else cv2.INTER_CUBIC
    resized = cv2.resize(square, (size, size), interpolation=interpolation)
    return clahe_lab(resized)


def preprocess_image(image: Image.Image, size: int = CACHE_SIZE) -> Image.Image:
    return Image.fromarray(preprocess_array(np.asarray(image.convert("RGB")), size))


def load_rgb(path) -> np.ndarray:
    """Decode with OpenCV (handles non-ASCII Windows paths via np.fromfile)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
