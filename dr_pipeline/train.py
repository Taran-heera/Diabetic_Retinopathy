"""Pause/resume-safe trainer for RetinaGrade-B3 on the 38k fundus pool (RTX 4050).

Start or resume (auto-detects last checkpoint):
    py -3.12 -m dr_pipeline.train
Pause gracefully (any of):
    * Ctrl+C in the training console
    * create the file runs/<run>/PAUSE   (scripts\\pause_training.ps1 or the UI)
The trainer finishes the current optimizer step, writes an atomic checkpoint and
exits.  Running the start command again continues from the exact batch.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import signal
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from . import CLASS_NAMES, REFERABLE_GRADE
from .data import CachedFundus, ResumableSampler, ROOT, eval_transform, read_manifest, train_transform
from .model import DualLoss, RetinaGradeNet, severity_index

RUNS = ROOT / "runs"
STOP_REQUESTED = False


def _request_stop(*_):
    global STOP_REQUESTED
    if not STOP_REQUESTED:
        print("\n[pause] Stop requested - finishing current step and checkpointing...", flush=True)
    STOP_REQUESTED = True


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int):
        decay = min(self.decay, (1 + step) / (10 + step))  # warm-up the EMA
        ema_state = self.module.state_dict()
        for key, value in model.state_dict().items():
            target = ema_state[key]
            if value.dtype.is_floating_point:
                target.mul_(decay).add_(value.detach(), alpha=1 - decay)
            else:
                target.copy_(value)


def lr_factor(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress))


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    probs, sev, labels = [], [], []
    for images, y in loader:
        images = images.to(device, non_blocking=True)
        with autocast("cuda", dtype=torch.float16):
            logits, ord_logits = model(images)
        probs.append(torch.softmax(logits.float(), 1).cpu())
        sev.append(severity_index(ord_logits).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(sev).numpy(), torch.cat(labels).numpy()


def compute_metrics(probs: np.ndarray, sev: np.ndarray, labels: np.ndarray) -> dict:
    pred = probs.argmax(1)
    sev_pred = np.clip(np.rint(sev), 0, 4).astype(int)
    referable_true = labels >= REFERABLE_GRADE
    referable_score = probs[:, REFERABLE_GRADE:].sum(1)
    referable_pred = referable_score >= 0.5
    matrix = confusion_matrix(labels, pred, labels=list(range(5)))
    tp = int((referable_pred & referable_true).sum())
    tn = int((~referable_pred & ~referable_true).sum())
    try:
        ref_auc = float(roc_auc_score(referable_true, referable_score))
    except ValueError:
        ref_auc = None
    return {
        "n": int(len(labels)),
        "accuracy": float((pred == labels).mean()),
        "qwk": float(cohen_kappa_score(labels, pred, weights="quadratic")),
        "qwk_ordinal": float(cohen_kappa_score(labels, sev_pred, weights="quadratic")),
        "f1_macro": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "referable_auc": ref_auc,
        "referable_sensitivity": tp / max(1, int(referable_true.sum())),
        "referable_specificity": tn / max(1, int((~referable_true).sum())),
        "per_class_recall": [float(matrix[i, i] / max(1, matrix[i].sum())) for i in range(5)],
        "confusion_matrix": matrix.tolist(),
    }


def _worker_init(_):
    # Avoid CPU oversubscription: 1 OpenCV / torch thread per loader worker.
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def make_loader(rows, transform, batch_size, workers, sampler=None, shuffle=False):
    # On Windows each worker maps the CUDA DLLs (~1.9 GB commit), so keep the
    # worker count modest on a 16 GB laptop; persistent workers avoid re-spawning.
    return DataLoader(
        CachedFundus(rows, transform), batch_size=batch_size, sampler=sampler, shuffle=shuffle,
        num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
        prefetch_factor=2 if workers else None, drop_last=sampler is not None, worker_init_fn=_worker_init,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="retinagrade_b3")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4, help="backbone LR; heads use 5x")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=300, help="optimizer steps")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-train", type=int, default=0, help="debug: cap training images")
    parser.add_argument("--fresh", action="store_true", help="ignore existing checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        sys.exit("CUDA GPU not available. Use the CUDA build of PyTorch (py -3.12) on the RTX 4050.")
    device = torch.device("cuda")
    # NOTE: cudnn.benchmark and channels_last are both much slower for
    # EfficientNet depthwise convs on the RTX 4050 laptop driver (measured 5x).
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    run_dir = RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    status_path, pause_flag = run_dir / "status.json", run_dir / "PAUSE"
    pause_flag.unlink(missing_ok=True)
    signal.signal(signal.SIGINT, _request_stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _request_stop)

    rows = read_manifest()
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    if args.max_train:
        train_rows = train_rows[: args.max_train]
        val_rows = val_rows[: max(64, args.max_train // 8)]
    counts = Counter(r["label"] for r in train_rows)
    freq = torch.tensor([counts.get(k, 1) for k in range(5)], dtype=torch.float)
    class_weights = (freq.sum() / (5 * freq)).sqrt()
    class_weights = class_weights / class_weights.mean()

    sampler = ResumableSampler(len(train_rows), args.seed)
    train_loader = make_loader(train_rows, train_transform(), args.batch_size, args.workers, sampler=sampler)
    val_loader = make_loader(val_rows, eval_transform(), args.batch_size * 2, 2)

    model = RetinaGradeNet(pretrained=True).to(device)
    head_params = [p for n, p in model.named_parameters() if not n.startswith("features.")]
    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": args.lr},
        {"params": head_params, "lr": args.lr * 5},
    ], weight_decay=args.weight_decay)
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    criterion = DualLoss(class_weights.to(device))
    scaler = GradScaler("cuda")
    ema = EMA(model, args.ema)

    steps_per_epoch = len(train_rows) // (args.batch_size * args.accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = min(1000, steps_per_epoch)
    state = {"epoch": 0, "sample_offset": 0, "global_step": 0, "best_qwk": -1.0, "history": [],
             "no_improve": 0, "train_seconds": 0.0, "sessions": 0}

    if last_path.is_file() and not args.fresh:
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        ema.module.load_state_dict(ckpt["ema_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        state.update(ckpt["state"])
        random.setstate(ckpt["rng"]["python"])
        np.random.set_state(ckpt["rng"]["numpy"])
        torch.set_rng_state(ckpt["rng"]["torch"])
        print(f"[resume] epoch {state['epoch'] + 1}, sample {state['sample_offset']}/{len(train_rows)}, "
              f"step {state['global_step']}, best QWK {state['best_qwk']:.4f}", flush=True)
    else:
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        print(f"[start] fresh run '{args.run}'", flush=True)
    state["sessions"] += 1

    meta = {
        "run": args.run, "architecture": RetinaGradeNet.architecture, "class_names": CLASS_NAMES,
        "args": vars(args), "gpu": torch.cuda.get_device_name(0),
        "dataset": {"train": len(train_rows), "val": len(val_rows), "train_grade_counts": {str(k): counts[k] for k in range(5)},
                    "class_weights": [round(float(w), 4) for w in class_weights]},
        "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
    }
    print(json.dumps(meta["dataset"]), flush=True)

    def save_last():
        atomic_save({
            "model_state_dict": model.state_dict(), "ema_state_dict": ema.module.state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "state": state, "meta": meta,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()},
        }, last_path)

    session_started = time.time()
    seconds_at_session_start = state["train_seconds"]
    window = {"t": time.perf_counter(), "n": 0, "loss": 0.0, "ce": 0.0, "ord": 0.0, "count": 0}
    throughput = 0.0

    def write_status(phase: str, extra: dict | None = None):
        done = state["global_step"]
        remaining = max(0, total_steps - done)
        eta = remaining * args.batch_size * args.accum / throughput if throughput else None
        atomic_json({
            "phase": phase, "run": args.run, "pid": os.getpid(), "heartbeat": time.time(),
            "epoch": state["epoch"] + 1, "epochs": args.epochs, "global_step": done, "total_steps": total_steps,
            "progress": done / max(1, total_steps), "epoch_progress": state["sample_offset"] / max(1, len(train_rows)),
            "images_per_second": round(throughput, 1), "eta_seconds": round(eta) if eta else None,
            "best_qwk": state["best_qwk"], "history": state["history"], "sessions": state["sessions"],
            "train_seconds": round(state["train_seconds"]), "lr": optimizer.param_groups[0]["lr"],
            "gpu_mem_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 2), "dataset": meta["dataset"],
            "architecture": meta["architecture"], "gpu": meta["gpu"], **(extra or {}),
        }, status_path)

    write_status("training")
    finished = False
    while state["epoch"] < args.epochs:
        model.train()
        sampler.set_epoch(state["epoch"], state["sample_offset"])
        micro = 0
        optimizer.zero_grad(set_to_none=True)
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with autocast("cuda", dtype=torch.float16):
                logits, ord_logits = model(images)
            loss, ce, ordl = criterion(logits, ord_logits, labels)
            scaler.scale(loss / args.accum).backward()
            micro += 1
            state["sample_offset"] += labels.size(0)
            window["n"] += labels.size(0); window["loss"] += loss.item(); window["ce"] += ce.item()
            window["ord"] += ordl.item(); window["count"] += 1
            if micro % args.accum:
                continue
            factor = lr_factor(state["global_step"], warmup, total_steps)
            for group, base in zip(optimizer.param_groups, base_lrs):
                group["lr"] = base * factor
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model, state["global_step"])
            state["global_step"] += 1
            state["train_seconds"] = seconds_at_session_start + (time.time() - session_started)

            if state["global_step"] % 50 == 0:
                elapsed = time.perf_counter() - window["t"]
                throughput = window["n"] / elapsed if elapsed else 0.0
                c = max(1, window["count"])
                state["last_loss"] = {"total": window["loss"] / c, "ce": window["ce"] / c, "ordinal": window["ord"] / c}
                print(f"ep {state['epoch'] + 1}/{args.epochs} step {state['global_step']}/{total_steps} "
                      f"loss {window['loss'] / c:.4f} (ce {window['ce'] / c:.3f} ord {window['ord'] / c:.3f}) "
                      f"{throughput:.0f} img/s lr {optimizer.param_groups[0]['lr']:.2e}", flush=True)
                write_status("training", {"loss": state["last_loss"]})
                window = {"t": time.perf_counter(), "n": 0, "loss": 0.0, "ce": 0.0, "ord": 0.0, "count": 0}
            if state["global_step"] % args.checkpoint_every == 0:
                save_last()
            if STOP_REQUESTED or pause_flag.exists():
                break

        if STOP_REQUESTED or pause_flag.exists():
            save_last()
            pause_flag.unlink(missing_ok=True)
            write_status("paused")
            print(f"[pause] Checkpoint saved at epoch {state['epoch'] + 1}, sample {state['sample_offset']}. "
                  f"Run the same command to resume.", flush=True)
            return 0

        # ---- end of epoch: validate EMA weights ----
        write_status("validating")
        probs, sev, labels = predict(ema.module, val_loader, device)
        metrics = compute_metrics(probs, sev, labels)
        metrics.update({"epoch": state["epoch"] + 1, "step": state["global_step"],
                        "train_loss": state.get("last_loss", {}).get("total")})
        state["history"].append(metrics)
        improved = metrics["qwk"] > state["best_qwk"]
        print(f"[val] epoch {state['epoch'] + 1}: QWK {metrics['qwk']:.4f} acc {metrics['accuracy']:.4f} "
              f"F1 {metrics['f1_macro']:.4f} refAUC {metrics['referable_auc']:.4f} "
              f"sens {metrics['referable_sensitivity']:.3f} spec {metrics['referable_specificity']:.3f}"
              + ("  * new best" if improved else ""), flush=True)
        if improved:
            state["best_qwk"], state["no_improve"] = metrics["qwk"], 0
            atomic_save({"ema_state_dict": ema.module.state_dict(), "meta": meta, "val_metrics": metrics}, best_path)
        else:
            state["no_improve"] += 1
        state["epoch"] += 1
        state["sample_offset"] = 0
        save_last()
        if state["no_improve"] >= args.patience:
            print("[stop] Early stopping: validation QWK has not improved.", flush=True)
            break
    finished = True

    if finished:
        del train_loader, val_loader  # release persistent workers before calibration
        torch.cuda.empty_cache()
        write_status("calibrating")
        from .calibrate import calibrate_run
        report = calibrate_run(args.run)
        write_status("complete", {"final_report": report})
        print("[done] Training and calibration complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
