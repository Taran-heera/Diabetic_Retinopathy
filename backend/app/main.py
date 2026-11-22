from __future__ import annotations

import base64
import io
import json
import random
import shutil
import time
import os
from xml.sax.saxutils import escape
from uuid import uuid4
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image as ReportImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from torch import nn
from torchvision import models, transforms
from .database import initialize, list_screenings, save_screening, save_simulation


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "triage.yaml"
CLASS_NAMES = ["Level 0", "Level 1", "Level 2", "Level 3", "Level 4"]
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
DATABASE_PATH = ROOT / "data" / "screening_app.db"
initialize(DATABASE_PATH)


def apply_clahe(image: Image.Image) -> Image.Image:
    """Apply LAB-channel CLAHE before 224px inference/visualization preprocessing."""
    rgb = np.asarray(image.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return Image.fromarray(enhanced)


class HealthResponse(BaseModel):
    status: str
    model: str
    models_loaded: int
    device: str
    dataset_images: int
    research_status: dict[str, str]


class TriageDecision(BaseModel):
    outcome: str
    reason: list[str]
    requires_human_review: bool


class SimulationRequest(BaseModel):
    patients_per_hour: float = Field(default=12, gt=0, le=240)
    hours: float = Field(default=8, gt=0, le=24)
    cameras: int = Field(default=2, gt=0, le=50)
    specialists: int = Field(default=1, gt=0, le=50)
    capture_seconds: float = Field(default=120, gt=0, le=3600)
    ai_enabled: bool = True
    ai_seconds: float = Field(default=8, ge=0, le=3600)
    specialist_seconds: float = Field(default=300, gt=0, le=7200)
    network_seconds: float = Field(default=2, ge=0, le=3600)
    referral_rate: float = Field(default=0.18, ge=0, le=1)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


class SimulationResponse(BaseModel):
    implementation: str
    patients: int
    average_completion_seconds: float
    average_specialist_wait_seconds: float
    throughput_per_hour: float
    referral_rate: float
    camera_utilization: float
    specialist_utilization: float
    bottleneck: str
    seed: int


class ReportRequest(BaseModel):
    result: dict[str, Any]
    context: dict[str, str] = Field(default_factory=dict)


def build_report_pdf(request: ReportRequest) -> bytes:
    result = request.result
    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=20, textColor=colors.HexColor("#075b63"), spaceAfter=5))
    styles.add(ParagraphStyle(name="ReportSub", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#557276"), leading=13))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#075b63"), spaceBefore=12, spaceAfter=6))
    styles.add(ParagraphStyle(name="Small", parent=styles["Normal"], fontSize=8, textColor=colors.HexColor("#557276"), leading=11))
    styles.add(ParagraphStyle(name="TableText", parent=styles["Normal"], fontSize=8.5, textColor=colors.HexColor("#183943"), leading=11))
    styles.add(ParagraphStyle(name="TableLabel", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.5, textColor=colors.HexColor("#075b63"), leading=11))
    prediction = result.get("prediction", {})
    quality = result.get("quality", {})
    triage = result.get("triage", {})
    explainability = result.get("explainability", {})
    story: list[Any] = [
        Paragraph("Diabetic Retinopathy Screening", styles["ReportTitle"]),
        Paragraph("Sri Ramakrishna Engineering College", styles["ReportSub"]),
        Paragraph("Done by Students - Kartheepan S, Shrijith A, Taran Pal Singh Heera", styles["ReportSub"]),
        Spacer(1, 8),
        Paragraph(f"Generated: {time.strftime('%d %B %Y, %H:%M')}", styles["Small"]),
        Paragraph("Research decision-support report. This document is not a diagnosis.", styles["Small"]),
        Paragraph("Screening summary", styles["Section"]),
    ]
    summary = [
        [Paragraph("Model estimate", styles["TableLabel"]), Paragraph(escape(str(prediction.get("label", "Unavailable"))), styles["TableText"]), Paragraph(f"{float(prediction.get('confidence', 0)) * 100:.1f}% confidence", styles["TableText"])],
        [Paragraph("Quality gate", styles["TableLabel"]), Paragraph(escape(str(quality.get("label", "Unavailable"))), styles["TableText"]), Paragraph(f"{float(quality.get('score', 0)) * 100:.1f}% score", styles["TableText"])],
        [Paragraph("Recommended pathway", styles["TableLabel"]), Paragraph(escape(str(triage.get("outcome", "Unavailable")).replace("_", " ")), styles["TableText"]), Paragraph("Qualified clinician review required", styles["TableText"])],
    ]
    table = Table(summary, colWidths=[42 * mm, 60 * mm, 70 * mm])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e7f4f1")), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c6deda")), ("FONTNAME", (0, 0), (-1, -1), "Helvetica"), ("FONTSIZE", (0, 0), (-1, -1), 9), ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#183943")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BOTTOMPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 8)]))
    story.append(table)
    story.append(Paragraph("Explainable AI evidence", styles["Section"]))
    story.append(Paragraph(str(explainability.get("method", "Grad-CAM unavailable")), styles["Small"]))
    story.append(Paragraph(f"Target class: {explainability.get('target_class', 'Unavailable')} | Target layer: {explainability.get('target_layer', 'Unavailable')} | Activation strength: {explainability.get('activation_strength', 'Unavailable')}", styles["Small"]))
    story.append(Paragraph(f"Attention concentration: {float(explainability.get('attention_percent', 0)):.1f}% of pixels above the visualization threshold.", styles["Small"]))
    story.append(Paragraph(str(explainability.get("focus_summary", "")), styles["Small"]))
    story.append(Paragraph(str(explainability.get("interpretation", "")), styles["Small"]))
    story.append(Paragraph(str(explainability.get("limitations", "")), styles["Small"]))
    variants = explainability.get("variants", {})
    image_data = variants.get("amber") or explainability.get("heatmap")
    if isinstance(image_data, str) and image_data.startswith("data:image"):
        image_bytes = base64.b64decode(image_data.split(",", 1)[1])
        image_path = io.BytesIO(image_bytes)
        story.append(Spacer(1, 5))
        story.append(ReportImage(image_path, width=92 * mm, height=70 * mm))
    story.append(Paragraph("Context provided", styles["Section"]))
    context_rows = [[Paragraph(escape(key.replace("_", " ").title()), styles["TableLabel"]), Paragraph(escape(str(value)), styles["TableText"])] for key, value in request.context.items() if value]
    if context_rows:
        context_table = Table(context_rows, colWidths=[52 * mm, 120 * mm])
        context_table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d5e5e1")), ("FONTSIZE", (0, 0), (-1, -1), 8), ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#557276")), ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 6)]))
        story.append(context_table)
    story.append(Paragraph("Safety guidance", styles["Section"]))
    story.append(Paragraph("This result cannot determine the cause of an eye finding. Arrange an appointment with a qualified eye-care professional, especially for urgent referral or reduced vision.", styles["Small"]))
    guidance = [
        [Paragraph("DO", styles["TableLabel"]), Paragraph("Arrange an eye-care appointment, bring prior reports, medication information, and recent glucose or blood-pressure records.", styles["TableText"])],
        [Paragraph("DO", styles["TableLabel"]), Paragraph("Seek urgent medical care for sudden vision loss, new flashes, many floaters, pain, or a curtain-like shadow.", styles["TableText"])],
        [Paragraph("DO NOT", styles["TableLabel"]), Paragraph("Self-prescribe treatment or delay professional assessment because of this prototype result.", styles["TableText"])],
        [Paragraph("DO NOT", styles["TableLabel"]), Paragraph("Treat the Grad-CAM highlight as a confirmed lesion, measurement, or explanation of cause.", styles["TableText"])],
    ]
    guidance_table = Table(guidance, colWidths=[28 * mm, 144 * mm])
    guidance_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 1), colors.HexColor("#e7f4f1")), ("BACKGROUND", (0, 2), (0, 3), colors.HexColor("#fff0ed")), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d5e5e1")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 7)]))
    story.append(guidance_table)
    story.append(Spacer(1, 12))
    story.append(Paragraph(str(result.get("disclaimer", "")), styles["Small"]))
    document.build(story)
    return buffer.getvalue()


def run_simulation(parameters: SimulationRequest) -> SimulationResponse:
    rng = random.Random(parameters.seed)
    patient_count = max(1, round(parameters.patients_per_hour * parameters.hours))
    arrivals = [index * 3600 / parameters.patients_per_hour for index in range(patient_count)]
    camera_available = [0.0] * parameters.cameras
    specialist_available = [0.0] * parameters.specialists
    completion: list[float] = []
    specialist_wait: list[float] = []
    camera_busy = 0.0
    specialist_busy = 0.0
    for arrival in arrivals:
        camera_start = min(camera_available)
        camera_index = camera_available.index(camera_start)
        capture_start = max(camera_start, arrival)
        camera_end = capture_start + parameters.capture_seconds
        camera_available[camera_index] = camera_end
        camera_busy += parameters.capture_seconds
        if parameters.ai_enabled:
            ai_end = camera_end + parameters.ai_seconds + parameters.network_seconds
            if rng.random() < parameters.referral_rate:
                available = min(specialist_available)
                specialist_index = specialist_available.index(available)
                specialist_start = max(available, ai_end)
                specialist_end = specialist_start + parameters.specialist_seconds
                specialist_available[specialist_index] = specialist_end
                specialist_busy += parameters.specialist_seconds
                specialist_wait.append(specialist_start - ai_end)
                completion.append(specialist_end)
            else:
                completion.append(ai_end)
        else:
            available = min(specialist_available)
            specialist_index = specialist_available.index(available)
            specialist_start = max(available, camera_end)
            specialist_end = specialist_start + parameters.specialist_seconds
            specialist_available[specialist_index] = specialist_end
            specialist_busy += parameters.specialist_seconds
            specialist_wait.append(specialist_start - camera_end)
            completion.append(specialist_end)
    total_seconds = parameters.hours * 3600
    camera_utilization = min(1.0, camera_busy / max(parameters.cameras * total_seconds, 1))
    specialist_utilization = min(1.0, specialist_busy / max(parameters.specialists * total_seconds, 1))
    bottleneck = "Cameras" if camera_utilization > specialist_utilization + 0.08 else "Specialists" if specialist_utilization > camera_utilization + 0.08 else "Balanced"
    return SimulationResponse(
        implementation="Python deterministic fallback (MATLAB contract compatible)",
        patients=patient_count,
        average_completion_seconds=round(sum(end - start for end, start in zip(completion, arrivals)) / patient_count, 2),
        average_specialist_wait_seconds=round(sum(specialist_wait) / len(specialist_wait), 2) if specialist_wait else 0.0,
        throughput_per_hour=round(patient_count / parameters.hours, 2),
        referral_rate=parameters.referral_rate,
        camera_utilization=round(camera_utilization, 4),
        specialist_utilization=round(specialist_utilization, 4),
        bottleneck=bottleneck,
        seed=parameters.seed,
    )


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        return {}
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def dataset_image_count() -> int:
        """Return nominal labelled originals, counting one EyePACS image variant."""
        eyepacs_labels = ROOT / "data" / "raw" / "eyepacs_resized" / "trainLabels.csv"
        eyepacs_count = sum(1 for _ in eyepacs_labels.open(encoding="utf-8-sig")) - 1 if eyepacs_labels.is_file() else 0
        suffixes = {".png", ".jpg", ".jpeg", ".webp"}
        local_roots = [ROOT / "train_images", ROOT / "val_images", ROOT / "test_images"]
        local_count = sum(
            sum(1 for path in root.rglob("*") if path.is_file() and path.suffix.lower() in suffixes)
            for root in local_roots if root.is_dir()
        )
        return max(0, eyepacs_count + local_count)


def build_model(name: str) -> nn.Module:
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
        raise ValueError(f"Unsupported model architecture: {name}")
    return model


def load_models() -> list[tuple[str, nn.Module, float]]:
    specs = [
        ("efficientnet_b3", ROOT / "ensemble_results" / "efficientnet_b3.pt", 0.45),
        ("densenet121", ROOT / "ensemble_results" / "densenet121.pt", 0.30),
        ("convnext_tiny", ROOT / "ensemble_results" / "convnext_tiny.pt", 0.25),
        ("resnet18", ROOT / "drNet_resnet18.pt", 1.0),
    ]
    ensemble: list[tuple[str, nn.Module, float]] = []
    for name, path, weight in specs:
        if ensemble and name == "resnet18":
            continue
        if not path.is_file():
            continue
        model = build_model(name)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        ensemble.append((name, model, weight))
        if name != "resnet18" and len(ensemble) == 3:
            break
    if not ensemble:
        raise RuntimeError("No trained checkpoint is available. Add a model checkpoint before starting the API.")
    metrics_path = ROOT / "ensemble_results" / "metrics.json"
    if len(ensemble) > 1 and metrics_path.is_file():
        with metrics_path.open(encoding="utf-8") as stream:
            metrics = json.load(stream)
        individual = metrics.get("models", {})
        ensemble_accuracy = float(metrics.get("ensemble", {}).get("accuracy", 0.0))
        best_name, best_metrics = max(individual.items(), key=lambda item: float(item[1].get("accuracy", 0.0)), default=(None, {}))
        best_accuracy = float(best_metrics.get("accuracy", 0.0))
        if best_name and best_accuracy > ensemble_accuracy:
            selected = next((item for item in ensemble if item[0] == best_name), None)
            if selected is not None:
                return [(selected[0], selected[1], 1.0)]
    if len(ensemble) == 1 and ensemble[0][0] == "resnet18":
        return ensemble
    return ensemble


def quality_score(image: Image.Image) -> dict[str, Any]:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if gray.size == 0:
        return {"score": 0.0, "label": "Reject", "reasons": ["The image contains no pixels."]}
    contrast = float(np.clip(gray.std() / 64.0, 0.0, 1.0))
    brightness = float(np.clip(1.0 - abs(float(gray.mean()) - 128.0) / 128.0, 0.0, 1.0))
    gradient = np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean()
    sharpness = float(np.clip(gradient / 60.0, 0.0, 1.0))
    score = float(np.clip(0.45 * contrast + 0.30 * sharpness + 0.25 * brightness, 0.0, 1.0))
    if score >= 0.75:
        label = "Good"
    elif score >= 0.55:
        label = "Usable"
    elif score >= 0.35:
        label = "Recapture"
    else:
        label = "Reject"
    reasons = []
    if contrast < 0.4:
        reasons.append("Low contrast; use even illumination.")
    if brightness < 0.5:
        reasons.append("Uneven or extreme illumination detected.")
    if sharpness < 0.35:
        reasons.append("Image detail is weak; hold the camera steady.")
    if not reasons:
        reasons.append("No basic quality failure was detected.")
    return {"score": round(score, 3), "label": label, "reasons": reasons}


async def image_quality(image: UploadFile = File(...)) -> dict[str, Any]:
    content = await image.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 12 MB.")
    try:
        source = Image.open(io.BytesIO(content)).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="The uploaded file is not a readable image.") from error
    return quality_score(source)


def encode_image(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def gradcam_layer(model: nn.Module, name: str) -> nn.Module:
    if name == "resnet18":
        return model.layer4[-1]
    if name == "densenet121":
        return model.features[-1]
    if name == "efficientnet_b3":
        return model.features[-1]
    return model.features[-1]


def gradcam_overlay(image: Image.Image, models_loaded: list[tuple[str, nn.Module, float]], grade: int) -> dict[str, Any]:
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    image = apply_clahe(image)
    model_name, model, _ = models_loaded[0]
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    layer = gradcam_layer(model, model_name)
    forward_handle = layer.register_forward_hook(lambda _, __, output: activations.append(output))
    backward_handle = layer.register_full_backward_hook(lambda _, __, grad_output: gradients.append(grad_output[0]))
    try:
        tensor = preprocess(image).unsqueeze(0)
        model.zero_grad(set_to_none=True)
        logits = model(tensor)
        logits[0, grade].backward()
        if not activations or not gradients or activations[0].ndim != 4:
            raise RuntimeError("The selected checkpoint did not expose a convolutional feature map.")
        activation = activations[0].detach()
        gradient = gradients[0].detach()
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=image.size[::-1], mode="bilinear", align_corners=False)[0, 0].numpy()
        cam -= cam.min()
        cam /= max(float(cam.max()), 1e-8)
    finally:
        forward_handle.remove()
        backward_handle.remove()
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    gray = np.dot(rgb[..., :3], [0.299, 0.587, 0.114])
    gray_rgb = np.repeat(gray[..., None], 3, axis=2)
    tone_maps = {
        "grayscale": np.repeat((cam * 255).astype(np.uint8)[..., None], 3, axis=2),
        "amber": np.stack([np.full_like(cam, 255), cam * 190 + 45, np.zeros_like(cam) + 35], axis=2),
        "plasma": np.stack([cam * 255, np.clip(160 - cam * 100, 25, 160), 255 - cam * 210], axis=2),
    }
    overlays: dict[str, str] = {}
    for tone, heat_rgb in tone_maps.items():
        base = gray_rgb if tone == "grayscale" else rgb
        alpha = (0.16 + 0.56 * cam)[..., None]
        overlays[tone] = encode_image(Image.fromarray(np.clip(base * (1 - alpha) + heat_rgb * alpha, 0, 255).astype(np.uint8)))
    threshold = cam >= 0.65
    attention_percent = round(float(threshold.mean()) * 100, 1)
    ys, xs = np.where(threshold)
    focus_region = None
    if len(xs):
        focus_region = {"left": round(float(xs.min() / image.width), 3), "top": round(float(ys.min() / image.height), 3), "right": round(float(xs.max() / image.width), 3), "bottom": round(float(ys.max() / image.height), 3)}
    return {
        "heatmap": overlays["amber"],
        "variants": overlays,
        "method": f"Grad-CAM on {model_name} target layer for {CLASS_NAMES[grade]}.",
        "attention_percent": attention_percent,
        "focus_region": focus_region,
        "target_class": CLASS_NAMES[grade],
        "target_layer": f"{model_name} feature layer",
        "activation_strength": round(float(cam.mean()), 3),
        "focus_summary": (
            f"The strongest activation covers {attention_percent:.1f}% of the image"
            + (f", concentrated between {focus_region['left']:.0%}-{focus_region['right']:.0%} horizontally and "
               f"{focus_region['top']:.0%}-{focus_region['bottom']:.0%} vertically."
               if focus_region else ".")
        ),
        "interpretation": "The map shows image regions that most influenced the selected class score. It may reflect vessels, illumination, borders, or retinal structures; it does not identify a confirmed lesion or establish a cause.",
        "limitations": "Grad-CAM has coarse spatial resolution and is model evidence, not a segmentation mask, clinical measurement, or diagnosis.",
    }


def triage(quality: dict[str, Any], grade: int | None, confidence: float, entropy: float, attempts: int) -> TriageDecision:
    config = load_config().get("triage", {})
    if quality["label"] in {"Reject", "Recapture"}:
        if attempts >= int(config.get("max_recapture_attempts", 2)):
            return TriageDecision(outcome="SPECIALIST_REVIEW", reason=["Quality failed after the configured recapture limit."], requires_human_review=True)
        return TriageDecision(outcome="RECAPTURE", reason=quality["reasons"], requires_human_review=False)
    reasons = []
    if grade is not None and grade >= 2:
        reasons.append("The predicted grade is referable (Level 2 or above).")
    if confidence < float(config.get("confidence_review_threshold", 0.70)):
        reasons.append("Calibrated confidence is below the research review threshold.")
    if entropy > float(config.get("entropy_review_threshold", 1.0)):
        reasons.append("Predictive entropy indicates substantial uncertainty.")
    if grade is not None and grade >= 3:
        return TriageDecision(outcome="URGENT_REFERRAL", reason=reasons or ["High-severity grade requires priority review."], requires_human_review=True)
    if reasons:
        return TriageDecision(outcome="SPECIALIST_REVIEW", reason=reasons, requires_human_review=True)
    return TriageDecision(outcome="ROUTINE_RESCREEN", reason=["Quality is acceptable and no configured escalation rule was triggered."], requires_human_review=False)


def classify(image: Image.Image, models_loaded: list[tuple[str, nn.Module, float]]) -> dict[str, Any]:
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    image = apply_clahe(image)
    tensor = preprocess(image).unsqueeze(0)
    model_probabilities = []
    model_names = []
    with torch.inference_mode():
        for name, model, _ in models_loaded:
            model_probabilities.append(torch.softmax(model(tensor), dim=1)[0])
            model_names.append(name)
    weights = torch.tensor([weight for _, _, weight in models_loaded], dtype=torch.float32)
    weights = weights / weights.sum()
    probabilities = torch.stack(model_probabilities)
    ensemble = (probabilities * weights[:, None]).sum(dim=0)
    ensemble = ensemble / ensemble.sum().clamp_min(1e-8)
    grade = int(ensemble.argmax().item())
    confidence = float(ensemble[grade])
    entropy = float(-(ensemble * ensemble.clamp_min(1e-8).log()).sum())
    disagreement = float(probabilities.var(dim=0).mean()) if len(model_probabilities) > 1 else 0.0
    return {
        "grade": grade,
        "label": CLASS_NAMES[grade],
        "confidence": confidence,
        "entropy": entropy,
        "ensemble_disagreement": disagreement,
        "probabilities": [{"label": label, "value": float(value)} for label, value in zip(CLASS_NAMES, ensemble)],
        "models": model_names,
    }


app = FastAPI(title="Diabetic Retinopathy Research API", version="1.0.0")
app.add_api_route("/api/v1/images/quality", image_quality, methods=["POST"])
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "ALLOWED_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,"
            "https://dr-screening-dheepu-jith-taran.netlify.app",
        ).split(",")
        if origin.strip()
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)
try:
    MODELS = load_models()
    MODEL_ERROR = None
except (FileNotFoundError, RuntimeError, KeyError) as error:
    MODELS = []
    MODEL_ERROR = str(error)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if MODELS else "degraded",
        model="Weighted ensemble" if len(MODELS) > 1 else (MODELS[0][0] if MODELS else "unavailable"),
        models_loaded=len(MODELS),
        device="cuda" if torch.cuda.is_available() else "cpu",
        dataset_images=dataset_image_count(),
        research_status={
            "quality_model": "heuristic baseline; trained model pending",
            "lesion_segmentation": "not available without IDRiD/FGADR checkpoints",
            "calibration": "temperature scaling artifact pending",
            "simulation": "Python deterministic fallback active; MATLAB/Simulink optional",
        },
    )


@app.get("/api/v1/simulation/status")
def simulation_status() -> dict[str, Any]:
    matlab = shutil.which("matlab")
    return {
        "active_implementation": "matlab" if matlab else "python",
        "matlab_available": bool(matlab),
        "simulink_available": False,
        "message": "MATLAB executable detected; configure engine bridge." if matlab else "MATLAB unavailable; deterministic Python fallback is active.",
    }


@app.post("/api/v1/simulation/run", response_model=SimulationResponse)
def simulation(parameters: SimulationRequest) -> SimulationResponse:
    result = run_simulation(parameters)
    save_simulation(DATABASE_PATH, result.model_dump())
    return result


@app.get("/api/v1/screenings")
def screenings(limit: int = 50) -> list[dict[str, Any]]:
    return list_screenings(DATABASE_PATH, max(1, min(limit, 100)))


@app.post("/api/v1/reports/pdf")
def report_pdf(request: ReportRequest) -> Response:
    try:
        pdf = build_report_pdf(request)
    except (KeyError, ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=f"Could not build report: {error}") from error
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="diabetic-retinopathy-screening-report.pdf"'},
    )


@app.post("/api/v1/screenings/analyze")
async def analyze(
    image: UploadFile = File(...),
    capture_mode: str = Form("fundus"),
    recapture_attempts: int = Form(0),
) -> dict[str, Any]:
    if capture_mode != "fundus":
        raise HTTPException(status_code=400, detail="Only fundus images are accepted for diagnostic screening.")
    content = await image.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 12 MB.")
    try:
        source = Image.open(io.BytesIO(content)).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="The uploaded file is not a readable fundus image.") from error
    quality = quality_score(source)
    if not MODELS:
        raise HTTPException(status_code=503, detail=MODEL_ERROR or "No model is available.")
    started = time.perf_counter()
    prediction = classify(source, MODELS)
    inference_ms = round((time.perf_counter() - started) * 1000, 2)
    decision = triage(quality, prediction["grade"], prediction["confidence"], prediction["entropy"], recapture_attempts)
    try:
        explainability = gradcam_overlay(source, MODELS, prediction["grade"])
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=500, detail=f"Grad-CAM generation failed: {error}") from error
    response = {
        "id": str(uuid4()),
        "quality": quality,
        "prediction": prediction,
        "triage": decision.model_dump(),
        "inference_ms": inference_ms,
        "explainability": explainability,
        "disclaimer": "Research decision-support prototype; not an autonomous diagnosis or replacement for ophthalmologist assessment.",
    }
    save_screening(DATABASE_PATH, response["id"], image.filename or "unnamed-image", response)
    return response
