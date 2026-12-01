"""Model loading, calibrated inference, conformal sets and Grad-CAM.

Prefers the calibrated RetinaGrade-B3 deployment (models/retinagrade_b3.pt).
Falls back to the legacy torchvision ensemble while the new model trains.
"""
from __future__ import annotations

import base64
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

from dr_pipeline import CLASS_NAMES, GRADE_CODES, REFERABLE_GRADE
from dr_pipeline.model import RetinaGradeNet, severity_index
from dr_pipeline.preprocess import MEAN, MODEL_SIZE, STD, clahe_lab, preprocess_image

ROOT = Path(__file__).resolve().parents[2]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Engine:
    kind: str  # "retinagrade" | "legacy"
    name: str
    version: str
    members: list[tuple[str, nn.Module, float]]
    calibration: dict[str, Any] = field(default_factory=dict)
    card: dict[str, Any] = field(default_factory=dict)

    @property
    def calibrated(self) -> bool:
        return "temperature" in self.calibration


# --------------------------------------------------------------------------- loading
def _legacy_model(name: str) -> nn.Module:
    if name == "efficientnet_b3":
        model = models.efficientnet_b3(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)
    elif name == "densenet121":
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, 5)
    elif name == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, 5)
    elif name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 5)
    else:
        raise ValueError(name)
    return model


def load_engine(prefer_new: bool = True) -> Engine:
    """Load RetinaGrade-B3 when published (and allowed), else the legacy ensemble."""
    deploy = ROOT / "models" / "retinagrade_b3.pt"
    if prefer_new and deploy.is_file():
        checkpoint = torch.load(deploy, map_location="cpu", weights_only=False)
        model = RetinaGradeNet(pretrained=False)
        model.load_state_dict(checkpoint["ema_state_dict"])
        model.to(DEVICE).eval()
        card_path = ROOT / "models" / "retinagrade_b3_card.json"
        card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.is_file() else {}
        return Engine("retinagrade", "RetinaGrade-B3", card.get("version", checkpoint.get("created", "")),
                      [("retinagrade_b3", model, 1.0)], checkpoint.get("calibration", {}), card)

    specs = [
        ("efficientnet_b3", ROOT / "ensemble_results" / "efficientnet_b3.pt", 0.45),
        ("densenet121", ROOT / "ensemble_results" / "densenet121.pt", 0.30),
        ("convnext_tiny", ROOT / "ensemble_results" / "convnext_tiny.pt", 0.25),
    ]
    members = []
    for name, path, weight in specs:
        if path.is_file():
            model = _legacy_model(name)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"])
            members.append((name, model.to(DEVICE).eval(), weight))
    if not members and (ROOT / "drNet_resnet18.pt").is_file():
        model = _legacy_model("resnet18")
        model.load_state_dict(torch.load(ROOT / "drNet_resnet18.pt", map_location="cpu", weights_only=False)["model_state_dict"])
        members.append(("resnet18", model.to(DEVICE).eval(), 1.0))
    if not members:
        raise RuntimeError("No trained checkpoint available. Train with .\\train_models.ps1")
    return Engine("legacy", "Legacy ensemble (APTOS 2.9k)", "2025.11", members)


# --------------------------------------------------------------------------- helpers
def encode_png(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _tensor(image: Image.Image, size: int) -> torch.Tensor:
    return transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])(image).unsqueeze(0)


def prepare(engine: Engine, image: Image.Image) -> tuple[Image.Image, torch.Tensor]:
    if engine.kind == "retinagrade":
        base = preprocess_image(image)  # FOV crop + CLAHE at 384 (identical to training)
        return base, _tensor(base, MODEL_SIZE)
    # Legacy ensemble was trained on plain 128x128 resizes (train_ensemble.py, no CLAHE).
    # The original app fed it 224 px CLAHE images, which dropped held-out accuracy from
    # 68% to 13%. Match its training transform; keep a 384 px view for the heatmap display.
    rgb = image.convert("RGB")
    return rgb.resize((384, 384)), _tensor(rgb, 128)


# --------------------------------------------------------------------------- classify
@torch.inference_mode()
def classify(engine: Engine, tensor: torch.Tensor) -> dict[str, Any]:
    tensor = tensor.to(DEVICE)
    severity = None
    if engine.kind == "retinagrade":
        _, model, _ = engine.members[0]
        # Views run one at a time: identical outputs, about a third of the activation memory
        # (the free 512 MB host ran out of memory when all three went through as one batch).
        outs, pooled_views = [], []
        for view in (tensor, torch.flip(tensor, [3]), torch.flip(tensor, [2])):
            fmap = model.feature_map(view)
            outs.append(model.heads(fmap))
            pooled_views.append(model.pool(fmap).flatten(1).float())
            del fmap
        logits = torch.cat([o[0] for o in outs])
        ord_logits = torch.cat([o[1] for o in outs])
        pooled = torch.cat(pooled_views)[:2].mean(0).cpu()  # same TTA as calibrated
        temperature = float(engine.calibration.get("temperature", 1.0))
        view_probs = torch.softmax(logits.float() / temperature, 1).cpu()
        probs = torch.softmax(logits[:2].float().mean(0) / temperature, 0).cpu()  # TTA as calibrated
        severity = float(severity_index(ord_logits[:2].mean(0, keepdim=True))[0])
        dme = _dme(engine.calibration.get("dme_head"), pooled)
    else:
        dme = None
        rows = [torch.softmax(m(tensor), 1)[0].cpu() for _, m, _ in engine.members]
        weights = torch.tensor([w for *_, w in engine.members])
        weights = weights / weights.sum()
        view_probs = torch.stack(rows)
        probs = (view_probs * weights[:, None]).sum(0)
    probs = probs / probs.sum()
    bias = engine.calibration.get("grade_bias")
    grade = int((probs.clamp_min(1e-12).log() + torch.tensor(bias)).argmax()) if bias else int(probs.argmax())
    entropy = float(-(probs * probs.clamp_min(1e-8).log()).sum())
    disagreement = float(view_probs.var(0).mean()) if len(view_probs) > 1 else 0.0
    referable_probability = float(probs[REFERABLE_GRADE:].sum())
    referable_threshold = float(engine.calibration.get("referable_threshold", 0.5))

    qhat = engine.calibration.get("conformal_qhat")
    if qhat is not None:
        prediction_set = [k for k in range(5) if float(probs[k]) >= 1 - qhat] or [grade]
    else:  # uncalibrated fallback: smallest set covering 90% probability mass
        order = probs.argsort(descending=True).tolist()
        prediction_set, mass = [], 0.0
        for k in order:
            prediction_set.append(k); mass += float(probs[k])
            if mass >= 0.9:
                break
    prediction_set.sort()
    return {
        "grade": grade, "label": CLASS_NAMES[grade], "code": GRADE_CODES[grade],
        "confidence": float(probs[grade]), "entropy": entropy, "normalized_entropy": entropy / math.log(5),
        "ensemble_disagreement": disagreement,
        "probabilities": [{"label": CLASS_NAMES[k], "code": GRADE_CODES[k], "value": float(probs[k])} for k in range(5)],
        "severity_index": severity,
        "referable_probability": referable_probability, "referable_threshold": referable_threshold,
        "referable": referable_probability >= referable_threshold or bool(dme and dme["flag"]),
        "referable_dr": referable_probability >= referable_threshold,
        "dme": dme,
        "prediction_set": [CLASS_NAMES[k] for k in prediction_set], "prediction_set_grades": prediction_set,
        "set_coverage": 1 - float(engine.calibration.get("conformal_alpha", 0.1)),
        "set_guaranteed": qhat is not None, "calibrated": engine.calibrated,
        "models": [name for name, *_ in engine.members],
    }


def _dme(head: dict[str, Any] | None, pooled: torch.Tensor) -> dict[str, Any] | None:
    """Diabetic macular oedema flag from the frozen RetinaGrade features (decision layer v2)."""
    if not head:
        return None
    if "_tensors" not in head:  # cache tensors on first use
        head["_tensors"] = tuple(torch.tensor(head[k], dtype=torch.float32) for k in ("mean", "std", "coef"))
    mean, std, coef = head["_tensors"]
    probability = float(torch.sigmoid(((pooled - mean) / std) @ coef + head["intercept"]))
    return {"probability": probability, "threshold": float(head["threshold"]),
            "flag": probability >= float(head["threshold"]),
            "label": "Possible macular oedema" if probability >= float(head["threshold"]) else "No macular oedema detected",
            "note": "Screening flag from fundus appearance (exudates near the macula); confirm with OCT."}


# --------------------------------------------------------------------------- explain
def _cam_layer(engine: Engine, name: str, model: nn.Module) -> tuple[nn.Module, str]:
    if engine.kind == "retinagrade":
        return model.cbam, "CBAM-refined EfficientNet-B3 stage 8"
    if name == "resnet18":
        return model.layer4[-1], "ResNet18 layer4"
    return model.features[-1], f"{name} final feature block"


def _fundus_peak(cam: np.ndarray, fov: np.ndarray) -> tuple[int, int]:
    """Peak attention restricted to the circular fundus, never the black background.

    The brightness mask alone lets corner noise, JPEG ringing and the camera notch through, so the
    fundus is estimated as a disc (mask centroid, radius from mask area) shrunk by 4 %.
    """
    h, w = cam.shape
    ys, xs = np.nonzero(fov)
    if len(xs) < 50:
        cy, cx, radius = h / 2, w / 2, min(h, w) / 2
    else:
        cy, cx = ys.mean(), xs.mean()
        radius = min(np.sqrt(len(xs) / np.pi), min(h, w) / 2)
    yy, xx = np.ogrid[:h, :w]
    disc = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (radius * 0.96) ** 2
    masked = np.where(disc, cam, -np.inf)
    if not np.isfinite(masked).any():
        return int(round(cy)), int(round(cx))
    return np.unravel_index(int(masked.argmax()), cam.shape)


def gradcam(engine: Engine, base: Image.Image, tensor: torch.Tensor, grade: int) -> dict[str, Any]:
    name, model, _ = engine.members[0]
    layer, layer_name = _cam_layer(engine, name, model)
    store: dict[str, torch.Tensor] = {}

    # Only the CAM layer's gradient is needed, so the backbone runs without autograd and graph
    # tracking starts at the hooked layer. Identical CAM, a fraction of the memory (fits 512 MB hosts).
    def forward_hook(_, __, output):
        act = output.detach().requires_grad_(True)
        store["act"] = act
        torch.set_grad_enabled(True)
        return act

    handle = layer.register_forward_hook(forward_hook)
    try:
        with torch.no_grad():
            output = model(tensor.to(DEVICE))
            logits = output[0] if isinstance(output, tuple) else output
            act = store["act"]
            (grad,) = torch.autograd.grad(logits[0, grade], act)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(1, keepdim=True)).detach()
    finally:
        handle.remove()
    cam = torch.nn.functional.interpolate(cam.float().cpu(), size=base.size[::-1], mode="bilinear", align_corners=False)[0, 0].numpy()
    cam -= cam.min()
    cam /= max(float(cam.max()), 1e-8)

    rgb = np.asarray(base.convert("RGB"), dtype=np.float32)
    # Restrict attention to the retinal field of view.
    fov = (rgb.max(2) > 12).astype(np.float32)
    cam = cam * fov

    # Perceptual "inferno-like" ramp for the transparent overlay layer.
    stops = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], dtype=np.float32)
    position = cam * (len(stops) - 1)
    low = np.floor(position).astype(int).clip(0, len(stops) - 2)
    t = (position - low)[..., None]
    heat = stops[low] * (1 - t) + stops[low + 1] * t
    alpha = np.clip((cam - 0.15) / 0.85, 0, 1) * 235
    overlay_rgba = Image.fromarray(np.dstack([heat, alpha]).astype(np.uint8), "RGBA")
    blended = Image.alpha_composite(base.convert("RGBA"), overlay_rgba).convert("RGB")

    gray = np.repeat(np.dot(rgb, [0.299, 0.587, 0.114])[..., None], 3, 2)
    contour = (cam >= 0.6).astype(np.uint8)
    edge = np.zeros_like(contour)
    edge[1:-1, 1:-1] = contour[1:-1, 1:-1] & ~(contour[:-2, 1:-1] & contour[2:, 1:-1] & contour[1:-1, :-2] & contour[1:-1, 2:])
    outline = rgb.copy()
    outline[edge.astype(bool)] = [56, 220, 200]
    variants = {
        "heatmap": encode_png(blended),
        "contour": encode_png(Image.fromarray(outline.astype(np.uint8))),
        "grayscale": encode_png(Image.fromarray(np.clip(gray * 0.55 + heat * (cam[..., None] * 0.8), 0, 255).astype(np.uint8))),
    }

    hot = cam >= 0.6
    attention_percent = round(float(hot.sum() / max(fov.sum(), 1)) * 100, 1)
    ys, xs = np.where(hot)
    focus = None
    if len(xs):
        focus = {"left": round(xs.min() / base.width, 3), "top": round(ys.min() / base.height, 3),
                 "right": round(xs.max() / base.width, 3), "bottom": round(ys.max() / base.height, 3)}
    h, w = cam.shape
    total = max(float(cam.sum()), 1e-8)
    quadrants = {
        "upper_left": float(cam[: h // 2, : w // 2].sum() / total), "upper_right": float(cam[: h // 2, w // 2:].sum() / total),
        "lower_left": float(cam[h // 2:, : w // 2].sum() / total), "lower_right": float(cam[h // 2:, w // 2:].sum() / total),
    }
    centre = cam[int(h * 0.35): int(h * 0.65), int(w * 0.35): int(w * 0.65)].sum() / total
    peak_y, peak_x = _fundus_peak(cam, fov)
    return {
        "heatmap": variants["heatmap"], "variants": variants,
        "base_image": encode_png(base.convert("RGB")), "overlay": encode_png(overlay_rgba),
        "method": f"Grad-CAM on {layer_name} for '{CLASS_NAMES[grade]}'.",
        "target_class": CLASS_NAMES[grade], "target_layer": layer_name,
        "attention_percent": attention_percent, "activation_strength": round(float(cam[fov > 0].mean()), 3),
        "focus_region": focus, "quadrants": {k: round(v, 3) for k, v in quadrants.items()},
        "central_share": round(float(centre), 3),
        "peak": {"x": round(peak_x / w, 3), "y": round(peak_y / h, 3)},
        "focus_summary": (f"High-attention regions cover {attention_percent:.1f}% of the retina; "
                          f"{centre * 100:.0f}% of the evidence lies in the central (macular-region) window."),
        "interpretation": "Highlighted regions most increased the score for the predicted grade. In DR these often align with "
                          "haemorrhages, exudates or neovascular tufts, but they can also reflect vessels, the optic disc or artefacts.",
        "limitations": "Grad-CAM is coarse (about 10x10 cells upsampled). It is model evidence, not lesion segmentation "
                       "or a clinical measurement.",
    }
