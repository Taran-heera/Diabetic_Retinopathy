from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
import yaml
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from dr_pipeline import CLASS_NAMES, REFERABLE_GRADE

from . import database as db
from .consensus import agreement, can_adjudicate, required_reads, resolve
from .inference import DEVICE, classify, gradcam, load_engine, prepare
from .quality import quality_score
from .report import build_report_pdf
from .simulation import SimulationRequest, matlab_status, run_matlab, run_simulation

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "triage.yaml"
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
DATABASE_PATH = Path(os.getenv("SCREENING_DB", str(ROOT / "data" / "screening_app.db")))
RUN_NAME = os.getenv("TRAINING_RUN", "retinagrade_b3")
RUN_DIR = ROOT / "runs" / RUN_NAME
db.initialize(DATABASE_PATH)

app = FastAPI(title="RetinaGuard DR Screening API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,https://dr-screening-dheepu-jith-taran.netlify.app",
    ).split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------------------------------- model deployment
# The new model is published by dr_pipeline.calibrate (weights first, card last, both atomic).
# The API hot-swaps to it when the card appears, but only if it passes a held-out quality gate.
DEPLOY_CARD = ROOT / "models" / "retinagrade_b3_card.json"
GATE_MIN_REFERABLE_AUC = 0.85
GATE_MIN_QWK = 0.60
_SWAP_LOCK = threading.Lock()
_last_check = 0.0


def deployment_gate(card: dict[str, Any]) -> tuple[bool, str]:
    evaluation = card.get("evaluation", {})
    held_out = evaluation.get("test") or evaluation.get("val") or {}
    auc, qwk = held_out.get("referable_auc"), held_out.get("qwk")
    if auc is None or qwk is None:
        return False, "Model card has no held-out metrics."
    summary = f"held-out referable AUC {auc:.3f}, QWK {qwk:.3f}"
    if auc < GATE_MIN_REFERABLE_AUC or qwk < GATE_MIN_QWK:
        return False, f"Rejected: {summary} is below the gate (AUC >= {GATE_MIN_REFERABLE_AUC}, QWK >= {GATE_MIN_QWK})."
    return True, f"Passed deployment gate: {summary}."


def _initial_engine() -> tuple[Any, str | None, dict[str, Any], float | None]:
    mtime = DEPLOY_CARD.stat().st_mtime if DEPLOY_CARD.is_file() else None
    status: dict[str, Any] = {"state": "waiting", "reason": "RetinaGrade-B3 not published yet; legacy ensemble active."}
    prefer_new = True
    if mtime is not None:
        try:
            ok, reason = deployment_gate(json.loads(DEPLOY_CARD.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as error:
            ok, reason = False, f"Unreadable model card: {error}"
        prefer_new = ok
        status = {"state": "deployed" if ok else "rejected", "reason": reason}
    try:
        return load_engine(prefer_new), None, status, mtime
    except (FileNotFoundError, RuntimeError, KeyError) as error:
        return None, str(error), status, mtime


ENGINE, MODEL_ERROR, DEPLOYMENT, _card_mtime = _initial_engine()


def refresh_engine() -> None:
    """Hot-swap to a newly published model (checked at most every 10 s)."""
    global ENGINE, MODEL_ERROR, DEPLOYMENT, _card_mtime, _last_check
    now = time.time()
    if now - _last_check < 10 or not DEPLOY_CARD.is_file():
        return
    _last_check = now
    mtime = DEPLOY_CARD.stat().st_mtime
    if mtime == _card_mtime:
        return
    with _SWAP_LOCK:
        if mtime == _card_mtime:
            return
        _card_mtime = mtime
        try:
            ok, reason = deployment_gate(json.loads(DEPLOY_CARD.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as error:
            ok, reason = False, f"Unreadable model card: {error}"
        if not ok:
            DEPLOYMENT = {"state": "rejected", "reason": reason, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
            db.audit(DATABASE_PATH, "model.rejected", "deployment-gate", None, {"reason": reason})
            return
        previous = ENGINE.name if ENGINE else None
        try:
            new_engine = load_engine(prefer_new=True)
        except Exception as error:  # keep serving the previous model
            DEPLOYMENT = {"state": "failed", "reason": f"Load failed, kept {previous}: {error}"}
            return
        ENGINE, MODEL_ERROR = new_engine, None
        DEPLOYMENT = {"state": "deployed", "reason": reason, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "previous": previous}
        db.audit(DATABASE_PATH, "model.deployed", "deployment-gate", None,
                 {"model": new_engine.name, "version": new_engine.version, "previous": previous, "reason": reason})


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        return {}
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def dataset_summary() -> dict[str, Any]:
    path = ROOT / "data" / "cache" / "summary.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def triage(quality: dict[str, Any], prediction: dict[str, Any], attempts: int) -> dict[str, Any]:
    config = load_config().get("triage", {})
    if quality["label"] in {"Reject", "Recapture"}:
        if attempts >= int(config.get("max_recapture_attempts", 2)):
            return {"outcome": "SPECIALIST_REVIEW", "reason": ["Quality failed after the recapture limit; a human must grade."],
                    "requires_human_review": True}
        return {"outcome": "RECAPTURE", "reason": quality["reasons"], "requires_human_review": False}
    grade = prediction["grade"]
    reasons = []
    if prediction.get("referable_dr", prediction["referable"]):
        reasons.append(f"Referable-DR probability {prediction['referable_probability']:.0%} is above the operating "
                       f"threshold {prediction['referable_threshold']:.0%}.")
    dme = prediction.get("dme")
    if dme and dme["flag"]:
        reasons.append(f"Possible diabetic macular oedema (probability {dme['probability']:.0%}, threshold "
                       f"{dme['threshold']:.0%}) - refer for OCT.")
    if grade >= REFERABLE_GRADE:
        reasons.append(f"Predicted grade is {CLASS_NAMES[grade]} (referable).")
    if prediction["confidence"] < float(config.get("confidence_review_threshold", 0.70)):
        reasons.append("Calibrated confidence is below the review threshold.")
    if len(prediction["prediction_set_grades"]) > 1:
        reasons.append(f"Conformal set contains {len(prediction['prediction_set_grades'])} grades - the model cannot "
                       f"single out one grade at {prediction['set_coverage']:.0%} coverage.")
    if prediction["ensemble_disagreement"] > float(config.get("disagreement_review_threshold", 0.01)):
        reasons.append("Augmented views disagree - prediction is unstable.")
    if grade >= 3:
        return {"outcome": "URGENT_REFERRAL", "reason": reasons or ["Severe or proliferative DR suspected."],
                "requires_human_review": True}
    if reasons:
        return {"outcome": "SPECIALIST_REVIEW", "reason": reasons, "requires_human_review": True}
    return {"outcome": "ROUTINE_RESCREEN", "reason": ["Image quality acceptable; no escalation rule triggered. Rescreen in 12 months."],
            "requires_human_review": False}


def actor(request: Request) -> str:
    return request.headers.get("x-reviewer-name") or "anonymous"


# --------------------------------------------------------------------------- health / meta
@app.get("/health")
def health() -> dict[str, Any]:
    refresh_engine()
    summary = dataset_summary()
    return {
        "status": "ok" if ENGINE else "degraded",
        "model": ENGINE.name if ENGINE else "unavailable",
        "model_kind": ENGINE.kind if ENGINE else None,
        "model_version": ENGINE.version if ENGINE else None,
        "calibrated": bool(ENGINE and ENGINE.calibrated),
        "models_loaded": len(ENGINE.members) if ENGINE else 0,
        "device": DEVICE.type,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "dataset_images": summary.get("usable", 0),
        "error": MODEL_ERROR,
        "deployment": DEPLOYMENT,
    }


@app.get("/api/v1/model/card")
def model_card() -> dict[str, Any]:
    refresh_engine()
    if ENGINE and ENGINE.card:
        return {"available": True, **ENGINE.card}
    legacy = ROOT / "ensemble_results" / "metrics.json"
    return {"available": False, "model": ENGINE.name if ENGINE else None,
            "legacy_metrics": json.loads(legacy.read_text()) if legacy.is_file() else None,
            "message": "RetinaGrade-B3 has not finished training; showing the legacy ensemble."}


@app.get("/api/v1/dataset")
def dataset() -> dict[str, Any]:
    return dataset_summary()


@app.get("/api/v1/config")
def config() -> dict[str, Any]:
    return load_config()


# --------------------------------------------------------------------------- screening
@app.post("/api/v1/images/quality")
async def image_quality(image: UploadFile = File(...)) -> dict[str, Any]:
    return quality_score(await _read_image(image))


async def _read_image(image: UploadFile) -> Image.Image:
    content = await image.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 12 MB.")
    try:
        return Image.open(io.BytesIO(content)).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="The uploaded file is not a readable fundus image.") from error


@app.post("/api/v1/screenings/analyze")
async def analyze(
    request: Request,
    image: UploadFile = File(...),
    capture_mode: str = Form("fundus"),
    recapture_attempts: int = Form(0),
    patient_ref: str = Form(""),
    eye: str = Form(""),
) -> dict[str, Any]:
    if capture_mode != "fundus":
        raise HTTPException(status_code=400, detail="Only fundus images are accepted.")
    source = await _read_image(image)
    refresh_engine()
    engine = ENGINE  # pin one model for the whole request (hot-swap safe)
    if engine is None:
        raise HTTPException(status_code=503, detail=MODEL_ERROR or "No model is available.")
    quality = quality_score(source)
    started = time.perf_counter()
    base, tensor = prepare(engine, source)
    prediction = classify(engine, tensor)
    inference_ms = round((time.perf_counter() - started) * 1000, 1)
    decision = triage(quality, prediction, recapture_attempts)
    try:
        explainability = gradcam(engine, base, tensor, prediction["grade"])
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=500, detail=f"Grad-CAM failed: {error}") from error
    reads, priority = required_reads(decision["outcome"], prediction)
    screening_id = str(uuid4())
    response = {
        "id": screening_id, "quality": quality, "prediction": prediction, "triage": decision,
        "inference_ms": inference_ms, "explainability": explainability,
        "model": {"name": engine.name, "kind": engine.kind, "version": engine.version, "calibrated": engine.calibrated},
        "workflow": {"required_reads": reads, "priority": priority, "status": "recapture" if reads == 0 else "awaiting_review"},
        "patient_ref": patient_ref.strip()[:64], "eye": eye if eye in {"OD", "OS"} else "",
        "disclaimer": "Decision-support output. Not an autonomous diagnosis; a qualified clinician must confirm every result.",
    }
    stored = {k: v for k, v in response.items() if k != "explainability"}
    # Keep the base image + transparent overlay so later readers can grade the
    # actual fundus and toggle the evidence layer; drop the derived variants.
    stored["explainability"] = {k: v for k, v in explainability.items() if k != "variants"}
    db.save_screening(DATABASE_PATH, screening_id, image.filename or "unnamed-image", stored, required_reads=reads,
                      priority=priority, patient_ref=response["patient_ref"], eye=response["eye"])
    db.audit(DATABASE_PATH, "screening.created", actor(request), screening_id,
             {"model": engine.name, "grade": prediction["grade"], "outcome": decision["outcome"], "quality": quality["label"]})
    return response


@app.get("/api/v1/screenings")
def screenings(limit: int = 50, status: str | None = None) -> list[dict[str, Any]]:
    return db.list_screenings(DATABASE_PATH, max(1, min(limit, 500)), status)


@app.get("/api/v1/screenings/{screening_id}")
def screening_detail(screening_id: str) -> dict[str, Any]:
    case = db.get_screening(DATABASE_PATH, screening_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Screening not found.")
    return case


class ReviewRequest(BaseModel):
    reviewer_id: str = Field(min_length=1, max_length=64)
    reviewer_name: str = Field(min_length=1, max_length=80)
    role: str = Field(default="Ophthalmologist", max_length=40)
    grade: int = Field(ge=0, le=4)
    image_gradable: bool = True
    notes: str = Field(default="", max_length=2000)
    adjudication: bool = False


@app.post("/api/v1/screenings/{screening_id}/reviews")
def submit_review(screening_id: str, body: ReviewRequest) -> dict[str, Any]:
    case = db.get_screening(DATABASE_PATH, screening_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Screening not found.")
    if body.adjudication and not can_adjudicate(body.role):
        raise HTTPException(status_code=403, detail=f"Adjudication requires a senior role (Ophthalmologist, Retina specialist or Senior grader); '{body.role}' cannot adjudicate.")
    if body.adjudication and case["status"] != "adjudication":
        raise HTTPException(status_code=409, detail="This case does not require adjudication.")
    if case["status"] == "finalised":
        raise HTTPException(status_code=409, detail="Case is already finalised.")
    if case["status"] == "adjudication" and not body.adjudication:
        raise HTTPException(status_code=409, detail="Readers disagreed; this case now needs an adjudication read.")
    db.upsert_reviewer(DATABASE_PATH, body.reviewer_id, body.reviewer_name, body.role)
    db.add_review(DATABASE_PATH, screening_id, {
        "reviewer_id": body.reviewer_id, "reviewer_name": body.reviewer_name, "role": body.role, "grade": body.grade,
        "referable": int(body.grade >= REFERABLE_GRADE), "agrees_with_ai": int(body.grade == case["ai_grade"]),
        "image_gradable": int(body.image_gradable), "is_adjudication": int(body.adjudication), "notes": body.notes.strip(),
    })
    updated = db.get_screening(DATABASE_PATH, screening_id)
    status, final_grade, explanation = resolve(updated["reviews"], updated["required_reads"])
    db.set_status(DATABASE_PATH, screening_id, status, final_grade)
    db.audit(DATABASE_PATH, "review.adjudicated" if body.adjudication else "review.submitted", body.reviewer_name, screening_id,
             {"grade": body.grade, "gradable": body.image_gradable, "status": status, "final_grade": final_grade})
    if status == "finalised":
        db.audit(DATABASE_PATH, "case.finalised", "consensus-engine", screening_id, {"final_grade": final_grade, "why": explanation})
    return {**db.get_screening(DATABASE_PATH, screening_id), "explanation": explanation}


@app.get("/api/v1/reviewers")
def reviewers() -> list[dict[str, Any]]:
    return db.list_reviewers(DATABASE_PATH)


@app.get("/api/v1/stats")
def stats() -> dict[str, Any]:
    return {**db.screening_stats(DATABASE_PATH), "agreement": agreement(db.all_reviews(DATABASE_PATH))}


@app.get("/api/v1/audit")
def audit_log(limit: int = 100) -> list[dict[str, Any]]:
    return db.recent_audit(DATABASE_PATH, max(1, min(limit, 500)))


class ReportRequest(BaseModel):
    result: dict[str, Any]
    context: dict[str, str] = Field(default_factory=dict)
    reviews: list[dict[str, Any]] = Field(default_factory=list)


@app.post("/api/v1/reports/pdf")
def report_pdf(body: ReportRequest) -> Response:
    try:
        pdf = build_report_pdf(body.result, body.context, body.reviews)
    except (KeyError, ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=f"Could not build report: {error}") from error
    return Response(content=pdf, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="dr-screening-report.pdf"'})


# --------------------------------------------------------------------------- training control
def _read_status() -> dict[str, Any]:
    path = RUN_DIR / "status.json"
    if not path.is_file():
        return {"phase": "not_started", "run": RUN_NAME}
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"phase": "unknown", "run": RUN_NAME}
    age = time.time() - float(status.get("heartbeat", 0))
    status["heartbeat_age_seconds"] = round(age)
    if status.get("phase") in {"training", "validating"} and age > 240:
        status["phase"] = "interrupted"  # process died without a graceful pause
    status["checkpoint_available"] = (RUN_DIR / "last.pt").is_file()
    return status


@app.get("/api/v1/training/status")
def training_status() -> dict[str, Any]:
    return _read_status()


def _local_only(request: Request) -> None:
    host = request.client.host if request.client else ""
    if host not in {"127.0.0.1", "::1", "localhost"}:
        raise HTTPException(status_code=403, detail="Training control is only available from the training machine.")


@app.post("/api/v1/training/pause")
def training_pause(request: Request) -> dict[str, Any]:
    _local_only(request)
    status = _read_status()
    if status.get("phase") not in {"training", "validating"}:
        raise HTTPException(status_code=409, detail="Training is not running.")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "PAUSE").touch()
    db.audit(DATABASE_PATH, "training.pause_requested", actor(request), None, {"run": RUN_NAME})
    return {"ok": True, "message": "Pause requested; the trainer will checkpoint after the current step."}


@app.post("/api/v1/training/resume")
def training_resume(request: Request) -> dict[str, Any]:
    _local_only(request)
    status = _read_status()
    if status.get("phase") in {"training", "validating", "calibrating"}:
        raise HTTPException(status_code=409, detail="Training is already running.")
    if status.get("phase") == "complete":
        raise HTTPException(status_code=409, detail="Training already complete.")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    python = os.getenv("TRAINING_PYTHON") or ("py" if sys.platform == "win32" else sys.executable)
    args = [python] + (["-3.12"] if python == "py" else []) + ["-m", "dr_pipeline.train", "--run", RUN_NAME]
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    log = open(RUN_DIR / "train.log", "a", encoding="utf-8")
    process = subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=flags,
                               env={**os.environ, "PYTHONUNBUFFERED": "1"})
    db.audit(DATABASE_PATH, "training.resumed", actor(request), None, {"run": RUN_NAME, "pid": process.pid})
    return {"ok": True, "pid": process.pid, "message": "Training resumed from the last checkpoint."}


# --------------------------------------------------------------------------- simulation
@app.get("/api/v1/simulation/status")
def simulation_status() -> dict[str, Any]:
    return matlab_status()


@app.post("/api/v1/simulation/run")
def simulation(parameters: SimulationRequest, engine: str = "auto") -> dict[str, Any]:
    result = None
    if engine in {"auto", "matlab"} and matlab_status()["engine_available"]:
        native = run_matlab(parameters)
        if native:
            result = {**run_simulation(parameters), "matlab": native,
                      "implementation": "MATLAB Engine (native) with Python DES cross-check"}
    if result is None:
        result = run_simulation(parameters)
    db.save_simulation(DATABASE_PATH, result)
    return result
