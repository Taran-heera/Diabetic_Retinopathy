"""Post-training calibration, conformal prediction and held-out evaluation.

    py -3.12 -m dr_pipeline.calibrate [--run retinagrade_b3]

Calibration split is divided in two halves (patient-disjoint by construction):
  A: temperature scaling + referable-DR operating threshold (>= 90% sensitivity)
  B: split-conformal quantile for 90%-coverage prediction sets
The APTOS test split is never touched during training or calibration.
Outputs:
  models/<run>.pt          deployable EMA weights + calibration
  models/<run>_card.json   model card with all metrics
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.amp import autocast

from . import CLASS_NAMES, REFERABLE_GRADE
from .data import ROOT, eval_transform, read_manifest
from .model import RetinaGradeNet, severity_index

MODELS_DIR = ROOT / "models"
ALPHA = 0.10


@torch.no_grad()
def collect_logits(model, rows, device, batch_size=32):
    from .train import make_loader
    loader = make_loader(rows, eval_transform(), batch_size, 2)
    logits_all, ord_all, labels = [], [], []
    for images, y in loader:
        images = images.to(device)
        with autocast("cuda", dtype=torch.float16):
            a, oa = model(images)
            b, ob = model(torch.flip(images, dims=[3]))  # horizontal-flip TTA
        logits_all.append(((a.float() + b.float()) / 2).cpu())
        ord_all.append(((oa.float() + ob.float()) / 2).cpu())
        labels.append(y)
    return torch.cat(logits_all), torch.cat(ord_all), torch.cat(labels)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.detach().exp().clamp(0.3, 10.0))


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    confidence = probs.max(1)
    correct = probs.argmax(1) == labels
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def referable_threshold(probs: np.ndarray, labels: np.ndarray, target_sensitivity: float = 0.90) -> float:
    score = probs[:, REFERABLE_GRADE:].sum(1)
    positives = np.sort(score[labels >= REFERABLE_GRADE])
    if len(positives) == 0:
        return 0.5
    index = int(np.floor((1 - target_sensitivity) * len(positives)))
    return float(positives[min(index, len(positives) - 1)])


def conformal_qhat(probs: np.ndarray, labels: np.ndarray, alpha: float = ALPHA) -> float:
    """LAC split-conformal: nonconformity = 1 - p(true class)."""
    scores = 1.0 - probs[np.arange(len(labels)), labels]
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def prediction_sets(probs: np.ndarray, qhat: float) -> list[list[int]]:
    sets = []
    for row in probs:
        members = [k for k in range(len(row)) if row[k] >= 1.0 - qhat]
        sets.append(members or [int(row.argmax())])
    return sets


def evaluate_split(logits, ord_logits, labels, temperature, ref_threshold, qhat) -> dict:
    from .train import compute_metrics
    probs = torch.softmax(logits / temperature, 1).numpy()
    sev = severity_index(ord_logits).numpy()
    y = labels.numpy()
    metrics = compute_metrics(probs, sev, y)
    ref_score = probs[:, REFERABLE_GRADE:].sum(1)
    ref_pred = ref_score >= ref_threshold
    ref_true = y >= REFERABLE_GRADE
    metrics["referable_sensitivity_at_op"] = float((ref_pred & ref_true).sum() / max(1, ref_true.sum()))
    metrics["referable_specificity_at_op"] = float((~ref_pred & ~ref_true).sum() / max(1, (~ref_true).sum()))
    sets = prediction_sets(probs, qhat)
    metrics["conformal_coverage"] = float(np.mean([t in s for t, s in zip(y, sets)]))
    metrics["conformal_avg_set_size"] = float(np.mean([len(s) for s in sets]))
    metrics["ece"] = expected_calibration_error(probs, y)
    metrics["ece_uncalibrated"] = expected_calibration_error(torch.softmax(logits, 1).numpy(), y)
    return metrics


def calibrate_run(run: str = "retinagrade_b3") -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = ROOT / "runs" / run
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model = RetinaGradeNet(pretrained=False)
    model.load_state_dict(checkpoint["ema_state_dict"])
    model = model.to(device).eval()

    rows = read_manifest()
    by_split = {s: [r for r in rows if r["split"] == s] for s in ("val", "calib", "test")}
    calib = by_split["calib"]
    # Split by patient (two eyes per EyePACS patient) so halves stay disjoint.
    patients = sorted({r["patient"] for r in calib})
    patients_a = set(patients[0::2])
    half_a = [r for r in calib if r["patient"] in patients_a]
    half_b = [r for r in calib if r["patient"] not in patients_a]

    la, oa, ya = collect_logits(model, half_a, device)
    temperature = fit_temperature(la, ya)
    probs_a = torch.softmax(la / temperature, 1).numpy()
    ref_thr = referable_threshold(probs_a, ya.numpy())
    lb, ob, yb = collect_logits(model, half_b, device)
    qhat = conformal_qhat(torch.softmax(lb / temperature, 1).numpy(), yb.numpy())

    evaluations = {}
    for split in ("val", "test"):
        if by_split[split]:
            lg, og, yy = collect_logits(model, by_split[split], device)
            evaluations[split] = evaluate_split(lg, og, yy, temperature, ref_thr, qhat)
    evaluations["calib_b"] = evaluate_split(lb, ob, yb, temperature, ref_thr, qhat)

    calibration = {"temperature": temperature, "referable_threshold": ref_thr, "conformal_qhat": qhat,
                   "conformal_alpha": ALPHA, "tta": "horizontal flip", "calib_sizes": [len(half_a), len(half_b)]}
    MODELS_DIR.mkdir(exist_ok=True)
    meta = checkpoint.get("meta", {})
    deploy = {"ema_state_dict": checkpoint["ema_state_dict"], "calibration": calibration, "meta": meta,
              "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    # Atomic writes, weights first and card last: the API hot-swaps when the card
    # appears, so it never sees a half-written model.
    weights_tmp = MODELS_DIR / f"{run}.pt.tmp"
    torch.save(deploy, weights_tmp)
    os.replace(weights_tmp, MODELS_DIR / f"{run}.pt")
    card = {
        "model": "RetinaGrade-B3", "version": time.strftime("%Y.%m.%d"), "architecture": meta.get("architecture"),
        "intended_use": "Decision support for diabetic retinopathy screening of colour fundus photographs, "
                        "under qualified clinician oversight. Not an autonomous diagnostic device.",
        "classes": CLASS_NAMES, "training": meta.get("dataset"), "args": meta.get("args"),
        "best_val_during_training": checkpoint.get("val_metrics"), "calibration": calibration,
        "evaluation": evaluations,
        "limitations": [
            "Trained on EyePACS (resized Kaggle mirror) and APTOS 2019; external validity for other cameras/populations is not established.",
            "EyePACS labels contain known grader noise; per-grade accuracy for Mild NPDR is the least reliable.",
            "The APTOS test split shares acquisition conditions with APTOS training images.",
            "Does not detect non-DR pathology (glaucoma, AMD, vein occlusion) and must not be used to rule them out.",
        ],
    }
    card_tmp = MODELS_DIR / f"{run}_card.json.tmp"
    card_tmp.write_text(json.dumps(card, indent=2), encoding="utf-8")
    os.replace(card_tmp, MODELS_DIR / f"{run}_card.json")
    print(json.dumps({"calibration": calibration, "test": evaluations.get("test", {}).get("qwk"),
                      "val": evaluations.get("val", {}).get("qwk")}, indent=2))
    return {"calibration": calibration, "evaluation": {k: {m: v for m, v in e.items() if m != "confusion_matrix"}
                                                         for k, e in evaluations.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="retinagrade_b3")
    calibrate_run(parser.parse_args().run)
