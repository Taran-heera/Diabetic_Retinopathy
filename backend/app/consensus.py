"""Multi-reader consensus workflow and inter-reader agreement statistics."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any

import numpy as np

from dr_pipeline import REFERABLE_GRADE


# Reviewer roles. Roles are self-declared by the reader (there is no login), so these rules are a
# workflow safeguard for honest users, not an access-control boundary.
ROLES = ("Ophthalmologist", "Retina specialist", "Optometrist", "Senior grader", "Trainee grader")
ADJUDICATOR_ROLES = frozenset({"ophthalmologist", "retina specialist", "senior grader"})
TRAINEE_ROLES = frozenset({"trainee grader"})


def can_adjudicate(role: str) -> bool:
    return role.strip().lower() in ADJUDICATOR_ROLES


def is_trainee(role: str) -> bool:
    return role.strip().lower() in TRAINEE_ROLES


def required_reads(triage_outcome: str, prediction: dict[str, Any]) -> tuple[int, int]:
    """Return (required independent reads, priority 0-3)."""
    if triage_outcome == "RECAPTURE":
        return 0, 0
    uncertain = len(prediction.get("prediction_set_grades", [])) > 1
    if triage_outcome == "URGENT_REFERRAL":
        return 2, 3
    if triage_outcome == "SPECIALIST_REVIEW" or uncertain:
        return 2, 2 if prediction.get("referable") else 1
    return 1, 0


def resolve(reviews: list[dict[str, Any]], required: int) -> tuple[str, int | None, str]:
    """Derive case status from its reviews -> (status, final_grade, explanation)."""
    adjudications = [r for r in reviews if r["is_adjudication"]]
    if adjudications:
        final = adjudications[-1]
        return "finalised", final["grade"], f"Adjudicated by {final['reviewer_name']}."
    reads = [r for r in reviews if not r["is_adjudication"]]
    if not reads:
        return "awaiting_review", None, "No reads yet."
    # A trainee's read never closes a case on its own: at least one qualified (non-trainee) read is required.
    if not any(not is_trainee(r.get("role", "")) for r in reads):
        return "awaiting_second_read", None, "Trainee read recorded - a qualified grader must read this case before it can close."
    ungradable = [r for r in reads if not r["image_gradable"]]
    if len(ungradable) * 2 > len(reads):
        return "recapture", None, "Readers judged the image ungradable."
    if len(reads) < max(1, required):
        return "awaiting_second_read", None, f"{len(reads)} of {required} independent reads complete."
    grades = [r["grade"] for r in reads]
    referable = {bool(r["referable"]) for r in reads}
    if len(referable) > 1 or max(grades) - min(grades) > 1:
        return "adjudication", None, "Readers disagree on referability or by more than one grade - senior adjudication required."
    # Conservative consensus: adjacent-grade disagreement resolves to the higher grade.
    return "finalised", max(grades), "Readers agree" + (" (adjacent grades; higher grade adopted)." if len(set(grades)) > 1 else ".")


def _kappa(a: list[int], b: list[int]) -> float | None:
    if len(a) < 2 or len(set(a) | set(b)) < 2:
        return None
    return quadratic_kappa(a, b)


def quadratic_kappa(a: list[int], b: list[int], k: int = 5) -> float | None:
    """Quadratic weighted Cohen's kappa (numpy, no sklearn dependency)."""
    observed = np.zeros((k, k))
    for x, y in zip(a, b):
        observed[x, y] += 1
    weights = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    expected = np.outer(observed.sum(1), observed.sum(0)) / observed.sum()
    denominator = (weights * expected).sum()
    if denominator == 0:
        return None
    return round(float(1 - (weights * observed).sum() / denominator), 3)


def agreement(reviews: list[dict[str, Any]]) -> dict[str, Any]:
    reads = [r for r in reviews if not r["is_adjudication"] and r["image_gradable"] and r["ai_grade"] is not None]
    ai = [r["ai_grade"] for r in reads]
    human = [r["grade"] for r in reads]
    per_reviewer: dict[str, dict[str, Any]] = {}
    grouped = defaultdict(list)
    for r in reads:
        grouped[(r["reviewer_id"], r["reviewer_name"], r["role"])].append(r)
    for (rid, name, role), rows in grouped.items():
        exact = sum(r["grade"] == r["ai_grade"] for r in rows)
        ref = sum((r["grade"] >= REFERABLE_GRADE) == (r["ai_grade"] >= REFERABLE_GRADE) for r in rows)
        per_reviewer[rid] = {"name": name, "role": role, "reads": len(rows),
                             "exact_agreement": round(exact / len(rows), 3),
                             "referable_agreement": round(ref / len(rows), 3),
                             "kappa_vs_ai": _kappa([r["ai_grade"] for r in rows], [r["grade"] for r in rows])}
    by_case = defaultdict(list)
    for r in reads:
        by_case[r["screening_id"]].append(r)
    pair_a, pair_b = [], []
    for rows in by_case.values():
        for x, y in combinations(rows, 2):
            pair_a.append(x["grade"]); pair_b.append(y["grade"])
    return {
        "reads": len(reads),
        "ai_vs_human_kappa": _kappa(ai, human),
        "ai_exact_agreement": round(sum(a == h for a, h in zip(ai, human)) / len(reads), 3) if reads else None,
        "ai_referable_agreement": round(sum((a >= REFERABLE_GRADE) == (h >= REFERABLE_GRADE) for a, h in zip(ai, human)) / len(reads), 3) if reads else None,
        "inter_reader_kappa": _kappa(pair_a, pair_b), "inter_reader_pairs": len(pair_a),
        "per_reviewer": list(per_reviewer.values()),
    }
