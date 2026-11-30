"""Stochastic discrete-event simulation of an AI-assisted DR screening pathway.

Mirrors simulation/main_simulation.m (MATLAB) so results can be cross-checked.
Model:
  Poisson arrivals -> camera capture (c servers) -> quality gate (recapture loop)
  -> AI grading -> triage:
       routine  : 1 human read only for an audit sample, else discharged
       flagged  : 1-2 independent reads (dual read when AI is uncertain)
       urgent   : priority queue to graders, 2 reads
  Without AI every patient needs a human read (counterfactual).
Service times are lognormal with configurable coefficient of variation.
"""
from __future__ import annotations

import heapq
import math
import random
import shutil
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class SimulationRequest(BaseModel):
    patients_per_hour: float = Field(default=12, gt=0, le=240)
    hours: float = Field(default=8, gt=0, le=24)
    cameras: int = Field(default=2, gt=0, le=50)
    specialists: int = Field(default=1, gt=0, le=50)
    capture_seconds: float = Field(default=120, gt=0, le=3600)
    ai_enabled: bool = True
    ai_seconds: float = Field(default=4, ge=0, le=3600)
    specialist_seconds: float = Field(default=240, gt=0, le=7200)
    network_seconds: float = Field(default=2, ge=0, le=3600)
    referral_rate: float = Field(default=0.22, ge=0, le=1)
    urgent_rate: float = Field(default=0.05, ge=0, le=1)
    recapture_rate: float = Field(default=0.08, ge=0, le=1)
    dual_read_rate: float = Field(default=0.35, ge=0, le=1, description="share of flagged cases needing a second read")
    audit_rate: float = Field(default=0.05, ge=0, le=1, description="share of AI-routine cases sampled for human QA")
    service_cv: float = Field(default=0.35, ge=0, le=2)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


def _lognormal(rng: random.Random, mean: float, cv: float) -> float:
    if cv <= 0 or mean <= 0:
        return mean
    sigma2 = math.log(1 + cv * cv)
    return rng.lognormvariate(math.log(mean) - sigma2 / 2, math.sqrt(sigma2))


def _simulate(p: SimulationRequest, ai_enabled: bool) -> dict[str, Any]:
    rng = random.Random(p.seed)
    horizon = p.hours * 3600
    # Poisson arrivals over the session.
    arrivals, t = [], 0.0
    while True:
        t += rng.expovariate(p.patients_per_hour / 3600)
        if t > horizon:
            break
        arrivals.append(t)
    if not arrivals:
        arrivals = [0.0]

    cameras = [0.0] * p.cameras
    camera_busy = 0.0
    jobs = []  # (ready_time, priority, patient_index, reads_needed)
    patients = []
    for i, arrival in enumerate(arrivals):
        # Capture with possible recapture loops (max 2 retries).
        ready = arrival
        attempts = 0
        while True:
            k = min(range(p.cameras), key=cameras.__getitem__)
            start = max(cameras[k], ready)
            duration = _lognormal(rng, p.capture_seconds, p.service_cv)
            cameras[k] = start + duration
            camera_busy += duration
            ready = cameras[k]
            attempts += 1
            if attempts >= 3 or rng.random() >= p.recapture_rate:
                break
        u = rng.random()
        if ai_enabled:
            ready += p.ai_seconds + p.network_seconds
            if u < p.urgent_rate:
                category, reads, priority = "urgent", 2, 0
            elif u < p.referral_rate:
                category, priority = "flagged", 1
                reads = 2 if rng.random() < p.dual_read_rate else 1
            else:
                category, priority = "routine", 2
                reads = 1 if rng.random() < p.audit_rate else 0
        else:
            category = "urgent" if u < p.urgent_rate else "flagged" if u < p.referral_rate else "routine"
            reads, priority = 1, 1  # every image graded by a human, FIFO
        patients.append({"arrival": arrival, "captured": ready, "category": category, "attempts": attempts,
                         "reads": reads, "done": ready, "wait": 0.0})
        for _ in range(reads):
            jobs.append((ready, priority, i))

    # Grader pool: non-preemptive priority queue (urgent first, then FIFO).
    jobs.sort()
    graders = [0.0] * p.specialists
    grader_busy = 0.0
    queue: list[tuple[int, float, int]] = []
    j = 0
    clock = 0.0
    while j < len(jobs) or queue:
        free_at = min(graders)
        k = graders.index(free_at)
        clock = max(clock, free_at)
        while j < len(jobs) and jobs[j][0] <= clock:
            heapq.heappush(queue, (jobs[j][1], jobs[j][0], jobs[j][2])); j += 1
        if not queue:
            clock = jobs[j][0]
            continue
        _, ready, i = heapq.heappop(queue)
        start = max(clock, ready)
        duration = _lognormal(rng, p.specialist_seconds, p.service_cv)
        graders[k] = start + duration
        grader_busy += duration
        patients[i]["wait"] = max(patients[i]["wait"], start - ready)
        patients[i]["done"] = max(patients[i]["done"], graders[k])

    end = max(x["done"] for x in patients)
    span = max(horizon, end)
    turnaround = sorted(x["done"] - x["arrival"] for x in patients)
    def mean(values):
        return sum(values) / len(values) if values else 0.0
    urgent = [x for x in patients if x["category"] == "urgent"]
    read_patients = [x for x in patients if x["reads"]]
    timeline = []
    for hour in range(int(math.ceil(span / 3600))):
        lo, hi = hour * 3600, (hour + 1) * 3600
        timeline.append({
            "hour": hour + 1,
            "arrivals": sum(lo <= x["arrival"] < hi for x in patients),
            "completed": sum(lo <= x["done"] < hi for x in patients),
            "in_system": sum(x["arrival"] < hi and x["done"] >= hi for x in patients),
        })
    camera_util = min(1.0, camera_busy / (p.cameras * span))
    grader_util = min(1.0, grader_busy / (p.specialists * span))
    bottleneck = ("Graders" if grader_util > camera_util + 0.08 else
                  "Cameras" if camera_util > grader_util + 0.08 else "Balanced")
    return {
        "patients": len(patients),
        "average_completion_seconds": round(mean(turnaround), 1),
        "p90_completion_seconds": round(turnaround[int(0.9 * (len(turnaround) - 1))], 1),
        "average_specialist_wait_seconds": round(mean([x["wait"] for x in read_patients]), 1),
        "urgent_wait_seconds": round(mean([x["wait"] for x in urgent]), 1),
        "throughput_per_hour": round(len(patients) / (span / 3600), 2),
        "human_reads": len(jobs), "reads_per_patient": round(len(jobs) / len(patients), 3),
        "recaptures": sum(x["attempts"] - 1 for x in patients),
        "camera_utilization": round(camera_util, 4), "specialist_utilization": round(grader_util, 4),
        "overrun_minutes": round(max(0.0, end - horizon) / 60, 1),
        "bottleneck": bottleneck, "timeline": timeline,
    }


def run_simulation(p: SimulationRequest) -> dict[str, Any]:
    primary = _simulate(p, p.ai_enabled)
    counterfactual = _simulate(p, not p.ai_enabled)
    with_ai, without_ai = (primary, counterfactual) if p.ai_enabled else (counterfactual, primary)
    saved = without_ai["human_reads"] - with_ai["human_reads"]
    return {
        "implementation": "Python stochastic DES (MATLAB main_simulation.m contract)",
        **primary, "referral_rate": p.referral_rate, "seed": p.seed, "ai_enabled": p.ai_enabled,
        "comparison": {
            "with_ai": {k: v for k, v in with_ai.items() if k != "timeline"},
            "without_ai": {k: v for k, v in without_ai.items() if k != "timeline"},
            "grader_hours_saved": round(saved * p.specialist_seconds / 3600, 2),
            "turnaround_change_pct": round(100 * (with_ai["average_completion_seconds"] - without_ai["average_completion_seconds"])
                                           / max(without_ai["average_completion_seconds"], 1), 1),
        },
    }


def matlab_status() -> dict[str, Any]:
    executable = shutil.which("matlab")
    engine = False
    try:  # MATLAB Engine API for Python
        import matlab.engine  # type: ignore  # noqa: F401
        engine = True
    except Exception:
        pass
    active = "matlab" if engine else "python"
    message = ("MATLAB Engine for Python detected - native runs available." if engine else
               "MATLAB executable found; install the MATLAB Engine API for Python to enable native runs." if executable else
               "MATLAB not installed - Python stochastic DES (same contract) is active.")
    return {"active_implementation": active, "matlab_available": bool(executable or engine),
            "engine_available": engine, "simulink_available": engine, "message": message}


_MATLAB_ENGINE = None
_MATLAB_LOCK = threading.Lock()


def _matlab_engine():
    """Start MATLAB once (15-30 s) and reuse it; reconnect if it died."""
    global _MATLAB_ENGINE
    import matlab.engine  # type: ignore
    if _MATLAB_ENGINE is not None:
        try:
            _MATLAB_ENGINE.eval("1;", nargout=0)
            return _MATLAB_ENGINE
        except Exception:
            _MATLAB_ENGINE = None
    shared = matlab.engine.find_matlab()  # reuse a desktop session after matlab.engine.shareEngine
    eng = matlab.engine.connect_matlab(shared[0]) if shared else matlab.engine.start_matlab("-nodesktop")
    eng.addpath(str(Path(__file__).resolve().parents[2] / "simulation"), nargout=0)
    _MATLAB_ENGINE = eng
    return eng


def run_matlab(p: SimulationRequest) -> dict[str, Any] | None:
    """Run simulation/main_simulation.m through the MATLAB Engine if available."""
    try:
        import matlab.engine  # type: ignore  # noqa: F401
    except Exception:
        return None
    params = {
        "patientsPerHour": float(p.patients_per_hour), "hours": float(p.hours), "cameras": float(p.cameras),
        "specialists": float(p.specialists), "captureSeconds": float(p.capture_seconds), "aiEnabled": bool(p.ai_enabled),
        "aiSeconds": float(p.ai_seconds), "specialistSeconds": float(p.specialist_seconds),
        "networkSeconds": float(p.network_seconds), "referralRate": float(p.referral_rate),
        "urgentRate": float(p.urgent_rate), "recaptureRate": float(p.recapture_rate),
        "dualReadRate": float(p.dual_read_rate), "auditRate": float(p.audit_rate),
        "serviceCV": float(p.service_cv), "seed": float(p.seed),
    }
    with _MATLAB_LOCK:
        result = _matlab_engine().main_simulation(params, nargout=1)

    def plain(v: Any) -> Any:
        if isinstance(v, (bool, int, float, str)):
            return v
        try:  # matlab.double / matlab.logical 1x1 arrays
            return plain(v[0][0])
        except Exception:
            return str(v)

    return {k: plain(v) for k, v in dict(result).items()}
