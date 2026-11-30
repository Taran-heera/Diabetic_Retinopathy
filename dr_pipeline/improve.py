"""Decision-layer v2 and external validation (no retraining of the DR network).

    py -3.12 -m dr_pipeline.improve            # fit v2, evaluate v1 vs v2, write report json
    py -3.12 -m dr_pipeline.improve --deploy   # also publish v2 into models/ (hot-swapped by the API)

Everything here is fitted on data the DR network never trained on, and never on the
evaluation sets:
  * grade decoding     - per-grade logit offsets fitted on calibration half A, chosen
                         over plain argmax on calibration half B (pre-declared rule below)
  * referral threshold - lowest threshold whose one-sided 95% Clopper-Pearson lower bound
                         on sensitivity is >= 90% on the full calibration split
  * prediction sets    - split-conformal on half B with a 2-point margin (alpha 0.08)
  * DME detector       - L2 logistic regression on the frozen RetinaGrade features, trained on
                         IDRiD training images only (DME risk >= 1), C chosen by 5-fold CV,
                         threshold at 90% sensitivity on out-of-fold predictions
External validation: IDRiD (India) and Messidor-2 (France), never seen by the network.
Confidence intervals: 2000-sample percentile bootstrap over images.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import numpy as np
import torch
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import REFERABLE_GRADE
from .calibrate import expected_calibration_error
from .data import ROOT

RUN = "retinagrade_b3"
ALPHA_V2 = 0.08
TARGET_SENS = 0.90
REPORT = ROOT / "reports" / "external_validation.json"


# --------------------------------------------------------------------------- helpers
def softmax(logits: torch.Tensor, t: float) -> np.ndarray:
    return torch.softmax(logits.float() / t, 1).numpy()


def qwk(y, p) -> float:
    return float(cohen_kappa_score(y, p, weights="quadratic"))


def decode(probs: np.ndarray, bias: np.ndarray | None) -> np.ndarray:
    if bias is None:
        return probs.argmax(1)
    return (np.log(np.clip(probs, 1e-12, 1)) + bias).argmax(1)


def fit_grade_bias(probs: np.ndarray, y: np.ndarray, max_qwk_drop: float = 0.005) -> np.ndarray:
    """Coordinate ascent on per-grade log-prob offsets: maximise macro-F1 with QWK held."""
    base_qwk = qwk(y, probs.argmax(1))
    bias = np.zeros(5)

    def objective(b):
        pred = decode(probs, b)
        if qwk(y, pred) < base_qwk - max_qwk_drop:
            return -1.0
        return f1_score(y, pred, average="macro", zero_division=0)

    best = objective(bias)
    grid = np.round(np.arange(-2.0, 2.01, 0.1), 2)
    for _ in range(4):
        for k in range(1, 5):  # grade 0 is the reference
            for v in grid:
                trial = bias.copy(); trial[k] = v
                score = objective(trial)
                if score > best + 1e-9:
                    best, bias = score, trial
    return bias


def clopper_pearson_lower(k: int, n: int, conf: float = 0.95) -> float:
    return 0.0 if k == 0 else float(beta.ppf(1 - conf, k, n - k + 1))


def safe_threshold(score: np.ndarray, positive: np.ndarray, target: float = TARGET_SENS) -> float:
    """Highest threshold whose 95% lower confidence bound on sensitivity is >= target."""
    pos = np.sort(score[positive])[::-1]
    n = len(pos)
    for k in range(1, n + 1):  # threshold = k-th highest positive score -> k detected
        if clopper_pearson_lower(k, n) >= target:
            return float(pos[k - 1])
    return float(pos[-1])


def conformal_qhat(probs: np.ndarray, y: np.ndarray, alpha: float) -> float:
    scores = 1.0 - probs[np.arange(len(y)), y]
    n = len(scores)
    return float(np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"))


def fit_dme(features: np.ndarray, dme: np.ndarray) -> dict:
    y = (dme >= 1).astype(int)
    mu, sd = features.mean(0), features.std(0) + 1e-6
    x = (features - mu) / sd
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    best = None
    for c in (0.001, 0.003, 0.01, 0.03, 0.1):
        # Scaling inside each fold so the cross-validated AUC is not optimistic.
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000, class_weight="balanced"))
        oof = cross_val_predict(clf, features, y, cv=cv, method="predict_proba")[:, 1]
        auc = roc_auc_score(y, oof)
        if best is None or auc > best[1]:
            best = (c, auc, oof)
    c, cv_auc, oof = best
    clf = LogisticRegression(C=c, max_iter=5000, class_weight="balanced").fit(x, y)
    pos = np.sort(oof[y == 1])
    threshold = float(pos[int(np.floor((1 - TARGET_SENS) * len(pos)))])
    return {"mean": mu.tolist(), "std": sd.tolist(), "coef": clf.coef_[0].tolist(),
            "intercept": float(clf.intercept_[0]), "threshold": threshold, "C": c, "cv_auc": float(cv_auc),
            "trained_on": f"IDRiD training set (n={len(y)}, DME risk >= 1 positive: {int(y.sum())})"}


def dme_probability(features: np.ndarray, head: dict) -> np.ndarray:
    x = (features - np.asarray(head["mean"])) / np.asarray(head["std"])
    z = x @ np.asarray(head["coef"]) + head["intercept"]
    return 1 / (1 + np.exp(-z))


# --------------------------------------------------------------------------- metrics
def point_metrics(probs, y, grade_pred, ref_thr, qhat, dme_true=None, dme_prob=None, dme_thr=None) -> dict:
    ref_score = probs[:, REFERABLE_GRADE:].sum(1)
    ref_true = y >= REFERABLE_GRADE
    ref_pred = ref_score >= ref_thr
    sets = probs >= (1 - qhat)
    sets[np.arange(len(y)), probs.argmax(1)] |= ~sets.any(1)
    cm = confusion_matrix(y, grade_pred, labels=range(5))
    m = {
        "n": int(len(y)),
        "accuracy": float((grade_pred == y).mean()),
        "qwk": qwk(y, grade_pred),
        "f1_macro": float(f1_score(y, grade_pred, average="macro", zero_division=0)),
        "within_one_grade": float((np.abs(grade_pred - y) <= 1).mean()),
        "referable_auc": float(roc_auc_score(ref_true, ref_score)) if 0 < ref_true.sum() < len(y) else None,
        "referable_sensitivity": float(ref_pred[ref_true].mean()) if ref_true.any() else None,
        "referable_specificity": float((~ref_pred[~ref_true]).mean()) if (~ref_true).any() else None,
        "referral_rate": float(ref_pred.mean()),
        "conformal_coverage": float(sets[np.arange(len(y)), y].mean()),
        "conformal_avg_set_size": float(sets.sum(1).mean()),
        "ece": expected_calibration_error(probs, y),
        "per_class_recall": [float(cm[i, i] / max(1, cm[i].sum())) for i in range(5)],
        "per_class_n": [int(v) for v in cm.sum(1)],
        # Safety view per true grade: share referred, and share whose plausible-grade set
        # contains the true grade (what the reviewing doctor is shown).
        "per_class_referred": [float(ref_pred[y == g].mean()) if (y == g).any() else None for g in range(5)],
        "per_class_in_set": [float(sets[y == g, g].mean()) if (y == g).any() else None for g in range(5)],
        "confusion_matrix": cm.tolist(),
    }
    if dme_true is not None and dme_prob is not None and (dme_true >= 0).all():
        d_true = dme_true >= 1
        d_pred = dme_prob >= dme_thr
        m["dme_prevalence"] = float(d_true.mean())
        m["dme_auc"] = float(roc_auc_score(d_true, dme_prob)) if 0 < d_true.sum() < len(y) else None
        m["dme_sensitivity"] = float(d_pred[d_true].mean()) if d_true.any() else None
        m["dme_specificity"] = float((~d_pred[~d_true]).mean()) if (~d_true).any() else None
        # Clinical referable = moderate NPDR or worse, OR macular oedema.
        clin_true = ref_true | d_true
        clin_pred = ref_pred | d_pred
        m["clinical_referable_prevalence"] = float(clin_true.mean())
        m["clinical_referable_sensitivity_dr_only"] = float(ref_pred[clin_true].mean())
        m["clinical_referable_sensitivity"] = float(clin_pred[clin_true].mean())
        m["clinical_referable_specificity"] = float((~clin_pred[~clin_true]).mean())
        m["clinical_referral_rate"] = float(clin_pred.mean())
    return m


CI_KEYS = ["accuracy", "qwk", "referable_auc", "referable_sensitivity", "referable_specificity",
           "conformal_coverage", "dme_auc", "dme_sensitivity", "dme_specificity",
           "clinical_referable_sensitivity", "clinical_referable_specificity"]


def with_ci(fn, n: int, reps: int = 2000, seed: int = 0) -> dict:
    """fn(index array) -> metric dict; adds 95% percentile-bootstrap intervals."""
    point = fn(np.arange(n))
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in CI_KEYS if point.get(k) is not None}
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        try:
            m = fn(idx)
        except ValueError:
            continue
        for k in draws:
            if m.get(k) is not None:
                draws[k].append(m[k])
    point["ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                     for k, v in draws.items() if len(v) > 50}
    return point


# --------------------------------------------------------------------------- main
def main(deploy: bool = False, reps: int = 2000) -> dict:
    blob = torch.load(ROOT / "runs" / RUN / "eval_outputs.pt", weights_only=False)
    out, v1 = blob["outputs"], blob["calibration"]
    t = float(v1["temperature"])
    probs = {k: softmax(v["logits"], t) for k, v in out.items()}
    ys = {k: v["labels"].numpy() for k, v in out.items()}

    # ---- fit v2 on calibration data only -----------------------------------------
    bias_a = fit_grade_bias(probs["calib_a"], ys["calib_a"])
    pb, yb = probs["calib_b"], ys["calib_b"]
    argmax_b, bias_pred_b = pb.argmax(1), decode(pb, bias_a)
    # Pre-declared selection rule on held-out half B: adopt the offsets only if macro-F1
    # improves AND QWK does not drop by more than 0.01.
    gain_f1 = f1_score(yb, bias_pred_b, average="macro") - f1_score(yb, argmax_b, average="macro")
    drop_qwk = qwk(yb, argmax_b) - qwk(yb, bias_pred_b)
    use_bias = gain_f1 > 0 and drop_qwk <= 0.01
    selection = {"calib_b_macro_f1_gain": float(gain_f1), "calib_b_qwk_change": float(-drop_qwk),
                 "adopted": bool(use_bias)}
    if use_bias:  # refit on the whole calibration split for the deployed rule
        bias = fit_grade_bias(np.concatenate([probs["calib_a"], pb]), np.concatenate([ys["calib_a"], yb]))
    else:
        bias = None

    calib_probs = np.concatenate([probs["calib_a"], pb])
    calib_y = np.concatenate([ys["calib_a"], yb])
    thr_v2 = safe_threshold(calib_probs[:, REFERABLE_GRADE:].sum(1), calib_y >= REFERABLE_GRADE)
    qhat_v2 = conformal_qhat(pb, yb, ALPHA_V2)
    dme_head = fit_dme(out["idrid_train"]["features"].numpy(), out["idrid_train"]["dme"].numpy())

    v2 = {**{k: v1[k] for k in ("temperature", "tta", "calib_sizes") if k in v1},
          "referable_threshold": thr_v2, "referable_threshold_rule": "95% lower confidence bound on calibration sensitivity >= 90%",
          "conformal_qhat": qhat_v2, "conformal_alpha": ALPHA_V2, "conformal_nominal_coverage": 0.90,
          "grade_bias": bias.tolist() if bias is not None else None, "grade_bias_selection": selection,
          "dme_head": dme_head, "decision_layer": "v2", "previous": {k: v1.get(k) for k in
                                                                     ("referable_threshold", "conformal_qhat", "conformal_alpha")}}

    # ---- evaluate v1 vs v2 ---------------------------------------------------------
    eval_sets = {"val": ["val"], "test": ["test"], "idrid": ["idrid_train", "idrid_test"],
                 "idrid_test": ["idrid_test"], "messidor2": ["messidor2"]}
    results = {}
    for name, parts in eval_sets.items():
        p = np.concatenate([probs[s] for s in parts]); y = np.concatenate([ys[s] for s in parts])
        feats = np.concatenate([out[s]["features"].numpy() for s in parts])
        dme = np.concatenate([out[s]["dme"].numpy() for s in parts])
        quality = np.concatenate([out[s]["quality"].numpy() for s in parts])
        dme_ok = name in ("idrid_test", "messidor2")  # IDRiD train was used to fit the DME head
        dprob = dme_probability(feats, dme_head) if dme_ok else None

        def m_v1(idx, p=p, y=y):
            return point_metrics(p[idx], y[idx], p[idx].argmax(1), v1["referable_threshold"], v1["conformal_qhat"])

        def m_v2(idx, p=p, y=y, dme=dme, dprob=dprob):
            return point_metrics(p[idx], y[idx], decode(p[idx], bias), thr_v2, qhat_v2,
                                 dme[idx] if dprob is not None else None,
                                 dprob[idx] if dprob is not None else None, dme_head["threshold"])

        results[name] = {"v1": with_ci(m_v1, len(y), reps), "v2": with_ci(m_v2, len(y), reps)}
        if not np.isnan(quality).all():
            results[name]["quality"] = {
                "flagged_recapture_or_reject": float((quality < 0.52).mean()),
                "mean_score": float(np.nanmean(quality)), "min_score": float(np.nanmin(quality)),
                "label_counts": {lab: int(((quality >= lo) & (quality < hi)).sum()) for lab, lo, hi in
                                 (("Reject", 0, .35), ("Recapture", .35, .52), ("Usable", .52, .72), ("Good", .72, 1.01))}}
        print(f"{name:11s} v1 acc {results[name]['v1']['accuracy']:.3f} qwk {results[name]['v1']['qwk']:.3f} "
              f"sens {results[name]['v1']['referable_sensitivity']:.3f} cov {results[name]['v1']['conformal_coverage']:.3f} | "
              f"v2 acc {results[name]['v2']['accuracy']:.3f} qwk {results[name]['v2']['qwk']:.3f} "
              f"sens {results[name]['v2']['referable_sensitivity']:.3f} spec {results[name]['v2']['referable_specificity']:.3f} "
              f"cov {results[name]['v2']['conformal_coverage']:.3f} severe {results[name]['v2']['per_class_recall'][3]:.2f}"
              + (f" | DME auc {results[name]['v2']['dme_auc']:.3f}" if results[name]['v2'].get('dme_auc') else ""))

    report = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": RUN, "decision_layer_v1": v1,
              "decision_layer_v2": {k: v for k, v in v2.items() if k != "dme_head"},
              "dme_head_summary": {k: v for k, v in dme_head.items() if k not in ("mean", "std", "coef")},
              "results": results,
              "datasets": {
                  "val": "Internal validation: EyePACS + APTOS, patient-disjoint from training",
                  "test": "Internal test: APTOS 2019 held-out (same clinics as APTOS training images)",
                  "idrid": "External: IDRiD disease grading, all 516 images (India, Kowa VX-10 alpha); never used for DR training",
                  "idrid_test": "External: IDRiD official test split (103); used for DME evaluation",
                  "messidor2": "External: Messidor-2, 1744 gradable images with adjudicated DR/DME grades (France, Topcon TRC NW6)",
              }}
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {REPORT}")
    if deploy:
        publish(v2, results)
    return report


def publish(v2: dict, results: dict) -> None:
    """Write v2 calibration into models/<run>.pt and the card (atomic; API hot-swaps on card change)."""
    models = ROOT / "models"
    backup = models / "backup_v1"
    backup.mkdir(exist_ok=True)
    for name in (f"{RUN}.pt", f"{RUN}_card.json"):
        if not (backup / name).exists():
            shutil.copy2(models / name, backup / name)
    checkpoint = torch.load(models / f"{RUN}.pt", map_location="cpu", weights_only=False)
    checkpoint["calibration"] = v2
    tmp = models / f"{RUN}.pt.tmp"
    torch.save(checkpoint, tmp)
    os.replace(tmp, models / f"{RUN}.pt")

    card = json.loads((models / f"{RUN}_card.json").read_text(encoding="utf-8"))
    card["version"] = time.strftime("%Y.%m.%d") + "-v2"
    card["calibration"] = {k: v for k, v in v2.items() if k != "dme_head"}
    card["dme_detector"] = {k: v for k, v in v2["dme_head"].items() if k not in ("mean", "std", "coef")}
    strip = lambda m: {k: v for k, v in m.items()}
    card["evaluation"] = {"val": strip(results["val"]["v2"]), "test": strip(results["test"]["v2"])}
    card["evaluation_v1"] = {"val": results["val"]["v1"], "test": results["test"]["v1"]}
    card["external_validation"] = {k: results[k]["v2"] for k in ("idrid", "idrid_test", "messidor2")}
    card["limitations"] = [
        "Trained on EyePACS and APTOS 2019. Externally validated on IDRiD (India) and Messidor-2 (France) only; "
        "performance on other cameras and populations is not established.",
        "Prediction-set coverage is calibrated on EyePACS/APTOS and falls below the nominal 90% on external data.",
        "The DME detector was trained on 413 IDRiD images; treat it as a screening flag, not a measurement of "
        "macular thickness (OCT remains the reference standard).",
        "Severe NPDR is the least reliable grade; most errors place it in an adjacent referable grade.",
        "Does not detect non-DR pathology (glaucoma, AMD, vein occlusion) and must not be used to rule them out.",
    ]
    tmp = models / f"{RUN}_card.json.tmp"
    tmp.write_text(json.dumps(card, indent=2), encoding="utf-8")
    os.replace(tmp, models / f"{RUN}_card.json")
    print(f"published decision layer v2 to {models} (v1 backed up in {backup})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy", action="store_true")
    parser.add_argument("--reps", type=int, default=2000)
    args = parser.parse_args()
    main(args.deploy, args.reps)
