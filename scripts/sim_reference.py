"""Write Python reference statistics for the MATLAB cross-validation (simulation/cross_validate.m).

Runs backend.app.simulation._simulate over many seeds for a fixed set of scenarios and
stores the mean and standard deviation of each KPI. The two languages use different
random generators, so single runs never match; their distributions must.

    .venv\\Scripts\\python.exe scripts\\sim_reference.py [--seeds 200]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.simulation import SimulationRequest, _simulate  # noqa: E402

# camelCase names = MATLAB field names; values = Python result keys.
METRICS = {
    "patients": "patients",
    "averageCompletionSeconds": "average_completion_seconds",
    "averageSpecialistWaitSeconds": "average_specialist_wait_seconds",
    "urgentWaitSeconds": "urgent_wait_seconds",
    "readsPerPatient": "reads_per_patient",
    "recaptures": "recaptures",
    "cameraUtilization": "camera_utilization",
    "specialistUtilization": "specialist_utilization",
}

# MATLAB parameter names (camelCase). Anything omitted uses the shared defaults.
SCENARIOS = {
    "default": {},
    "busy_two_graders": {"patientsPerHour": 20, "specialists": 2},
    "no_ai": {"aiEnabled": False},
    "poor_images": {"recaptureRate": 0.3, "cameras": 1},
    "retinagrade_b3_rates": {"referralRate": 0.361, "urgentRate": 0.0542, "dualReadRate": 0.3095},  # load_model_rates() on val
}


def to_snake(name: str) -> str:
    out = "".join("_" + c.lower() if c.isupper() else c for c in name)
    return out.replace("c_v", "cv")  # serviceCV -> service_cv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "simulation" / "reference" / "python_reference.json"))
    args = ap.parse_args()

    report = {"seeds": args.seeds, "metrics": list(METRICS), "scenarios": {}}
    for name, overrides in SCENARIOS.items():
        runs = {m: [] for m in METRICS}
        for seed in range(1, args.seeds + 1):
            params = SimulationRequest(**{to_snake(k): v for k, v in overrides.items()}, seed=seed)
            result = _simulate(params, params.ai_enabled)
            for m, key in METRICS.items():
                runs[m].append(float(result[key]))
        report["scenarios"][name] = {
            "parameters": overrides,
            "mean": {m: statistics.fmean(v) for m, v in runs.items()},
            "std": {m: statistics.stdev(v) for m, v in runs.items()},
        }
        s = report["scenarios"][name]["mean"]
        print(f"{name:18s} turnaround {s['averageCompletionSeconds']:7.0f}s  wait {s['averageSpecialistWaitSeconds']:7.0f}s  "
              f"reads/pt {s['readsPerPatient']:.3f}  grader util {s['specialistUtilization']:.3f}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
