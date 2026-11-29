import argparse
import csv
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_recall_curve,
    roc_auc_score,
)
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms


CLASS_NAMES = ["Level 0", "Level 1", "Level 2", "Level 3", "Level 4"]


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, features):
        return features * torch.sigmoid(self.mlp(self.pool(features)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, features):
        pooled = torch.cat((features.amax(dim=1, keepdim=True), features.mean(dim=1, keepdim=True)), dim=1)
        return features * torch.sigmoid(self.conv(pooled))


class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel = ChannelAttention(channels)
        self.spatial = SpatialAttention()

    def forward(self, features):
        return self.spatial(self.channel(features))


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        ce = nn.functional.cross_entropy(
            logits, targets, reduction="none", label_smoothing=self.label_smoothing
        )
        probabilities = torch.softmax(logits, dim=1)
        true_probability = probabilities.gather(1, targets.unsqueeze(1)).squeeze(1)
        loss = ((1.0 - true_probability).pow(self.gamma) * ce)
        if self.alpha is not None:
            loss = loss * self.alpha.to(logits.device).gather(0, targets)
        return loss.mean()


class DrEfficientNetCBAM(nn.Module):
    def __init__(self, num_classes=5, dropout=0.3):
        super().__init__()
        backbone = models.efficientnet_b3(
            weights=models.EfficientNet_B3_Weights.DEFAULT
        )
        self.features = backbone.features
        channels = backbone.classifier[1].in_features
        self.cbam = CBAM(channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels, num_classes),
        )

    def forward(self, images):
        features = self.features(images)
        features = self.cbam(features)
        features = self.pool(features)
        return self.classifier(features)


class FundusDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, label = self.records[index]
        try:
            with Image.open(path) as source:
                rgb = np.asarray(source.convert("RGB"))
        except Exception:
            # Corrupt entries are removed before this dataset is built.
            rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.createCLAHE(
            clipLimit=2.0, tileGridSize=(8, 8)
        ).apply(lab[:, :, 0])
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        image = Image.fromarray(rgb)
        image = ImageOps.fit(image, (224, 224), method=Image.Resampling.BILINEAR)
        return self.transform(image), label


def patient_key(path):
    name = path.stem.lower()
    for suffix in ("_left", "_right"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def remove_corrupt(records):
    clean = []
    removed = 0
    for path, label in records:
        try:
            with Image.open(path) as image:
                image.verify()
            clean.append((path, label))
        except Exception:
            removed += 1
    return clean, removed


def load_records(local_limit=None):
    records = []
    root = Path(__file__).resolve().parent

    # APTOS local train split.
    local_dir = root / "train_images" / "train_images"
    with (root / "train_1.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
        for row in rows[: local_limit or len(rows)]:
            path = local_dir / f"{row['id_code']}.png"
            if path.is_file():
                records.append((path, int(row["diagnosis"])))

    # One EyePACS resized variant only; the cropped variant is excluded.
    eye_root = root / "data" / "raw" / "eyepacs_resized" / "resized_train"
    nested = eye_root / "resized_train"
    eye_dir = nested if nested.is_dir() else eye_root
    label_file = root / "data" / "raw" / "eyepacs_resized" / "trainLabels.csv"
    with label_file.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            path = eye_dir / f"{row['image']}.jpeg"
            if path.is_file():
                records.append((path, int(row["level"])))

    records, removed = remove_corrupt(records)
    return records, removed


def patient_split(records, seed=42):
    groups = {}
    for record in records:
        groups.setdefault(patient_key(record[0]), []).append(record)
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    train_keys = set(keys[: int(len(keys) * 0.8)])
    train = [record for key in keys if key in train_keys for record in groups[key]]
    validation = [record for key in keys if key not in train_keys for record in groups[key]]
    random.shuffle(train)
    random.shuffle(validation)
    return train, validation


def calculate_metrics(labels, predictions, probabilities):
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=list(range(5)), zero_division=0
    )
    per_class_accuracy = []
    matrix = confusion_matrix(labels, predictions, labels=list(range(5)))
    for index in range(5):
        per_class_accuracy.append(
            float(matrix[index, index] / matrix[index].sum())
            if matrix[index].sum()
            else 0.0
        )
    try:
        labels_matrix = np.eye(5)[labels]
        auc_value = float(roc_auc_score(labels_matrix, probabilities, multi_class="ovr", average="macro"))
    except ValueError:
        auc_value = None
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(np.mean(f1)),
        "auc_macro_ovr": auc_value,
        "confusion_matrix": matrix.tolist(),
        "per_class_accuracy": per_class_accuracy,
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "per_class_support": support.tolist(),
    }


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    probability_rows = []
    labels = []
    with autocast(device.type, enabled=device.type == "cuda"):
        for images, batch_labels in loader:
            logits = model(images.to(device, non_blocking=True))
            probability_rows.append(torch.softmax(logits, dim=1).float().cpu())
            labels.extend(batch_labels.tolist())
    probabilities = torch.cat(probability_rows).numpy()
    predictions = probabilities.argmax(axis=1).tolist()
    return calculate_metrics(labels, predictions, probabilities)


def main():
    parser = argparse.ArgumentParser(description="Train EfficientNet-B3 + CBAM for DR")
    parser.add_argument("--epochs-phase1", type=int, default=5)
    parser.add_argument("--epochs-phase2", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--phase1-lr", type=float, default=0.001)
    parser.add_argument("--phase2-lr", type=float, default=0.00001)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output", default="efficientnet_b3_cbam_focal.pt")
    parser.add_argument("--local-limit", type=int, default=0)
    args = parser.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required. RTX 4050 was not detected.")

    records, removed = load_records(args.local_limit or None)
    train_records, validation_records = patient_split(records)
    normalize = transforms.Normalize(
        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    )
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        normalize,
    ])
    validation_transform = transforms.Compose([transforms.ToTensor(), normalize])
    train_dataset = FundusDataset(train_records, train_transform)
    validation_dataset = FundusDataset(validation_records, validation_transform)

    counts = torch.bincount(
        torch.tensor([label for _, label in train_records]), minlength=5
    ).float()
    alpha = counts.sum() / counts.clamp_min(1)
    sample_weights = torch.tensor(
        [alpha[label].item() for _, label in train_records], dtype=torch.float
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True),
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    model = DrEfficientNetCBAM().to(device)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    criterion = FocalLoss(gamma=2.0, alpha=alpha / alpha.sum())
    scaler = GradScaler("cuda", enabled=True)
    started = time.perf_counter()
    best_accuracy = -1.0
    best_metrics = None
    phase = 1
    optimizer = torch.optim.AdamW(
        list(model.cbam.parameters()) + list(model.classifier.parameters()),
        lr=args.phase1_lr,
        weight_decay=1e-4,
    )
    no_improve = 0

    total_epochs = args.epochs_phase1 + args.epochs_phase2
    for epoch in range(total_epochs):
        if epoch == args.epochs_phase1:
            phase = 2
            trainable = list(model.features.children())[-20:]
            for block in trainable:
                for parameter in block.parameters():
                    parameter.requires_grad = True
            optimizer = torch.optim.AdamW(
                filter(lambda parameter: parameter.requires_grad, model.parameters()),
                lr=args.phase2_lr,
                weight_decay=1e-4,
            )

        model.train()
        correct = total = 0
        batch_seconds = 0.0
        for images, labels in train_loader:
            step_started = time.perf_counter()
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=True):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
            torch.cuda.synchronize()
            batch_seconds += time.perf_counter() - step_started

        metrics = evaluate(model, validation_loader, device)
        elapsed = time.perf_counter() - started
        throughput = total / batch_seconds if batch_seconds else 0.0
        print(
            f"Phase {phase} Epoch {epoch + 1}/{total_epochs} "
            f"train_acc={correct / total:.4f} val_acc={metrics['accuracy']:.4f} "
            f"throughput={throughput:.1f} img/s elapsed={elapsed / 60:.1f} min "
            f"gpu_mem={torch.cuda.memory_reserved() / 1024**3:.2f} GiB",
            flush=True,
        )
        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_metrics = metrics
            no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "architecture": "EfficientNet-B3 + CBAM",
                    "loss": "FocalLoss",
                    "mixed_precision": True,
                    "metrics": best_metrics,
                },
                args.output,
            )
        else:
            no_improve += 1
            if no_improve >= 3:
                print("Early stopping triggered.")
                break

    elapsed = time.perf_counter() - started
    result = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0),
        "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        "architecture": "CLAHE -> EfficientNet-B3 -> CBAM -> GAP -> Dense",
        "dataset": {
            "nominal_records": len(records),
            "training_records": len(train_records),
            "validation_records": len(validation_records),
            "corrupt_removed": removed,
            "patient_level_split": True,
        },
        "training": {
            "phase1_epochs": args.epochs_phase1,
            "phase2_epochs": args.epochs_phase2,
            "batch_size": args.batch_size,
            "phase1_lr": args.phase1_lr,
            "phase2_lr": args.phase2_lr,
            "dropout": 0.3,
            "mixed_precision": "FP16",
        },
        "training_seconds": round(elapsed, 2),
        "training_minutes": round(elapsed / 60, 2),
        "best_metrics": best_metrics,
        "best_hyperparameters": {
            "optimizer": "AdamW",
            "focal_gamma": 2.0,
            "weight_decay": 1e-4,
        },
    }
    Path("efficientnet_b3_cbam_training.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
