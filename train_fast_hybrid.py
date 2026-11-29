"""Fast all-image transfer-learning benchmark for the local RTX 4050."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

CLASSES = 5
MODEL_NAMES = ("efficientnet_b0", "mobilenet_v3_large", "resnet18")


class EyePacsDataset(Dataset):
    def __init__(self, records, root, transform):
        self.records = records
        self.root = Path(root)
        self.transform = transform
        self.paths = {
            path.stem: path
            for path in self.root.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        }

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        image_id, label = self.records[index]
        path = self.paths[image_id]
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image), label


def build_model(name):
    if name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, CLASSES)
        head = model.classifier
    elif name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, CLASSES)
        head = model.classifier
    else:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, CLASSES)
        head = model.fc
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in head.parameters():
        parameter.requires_grad = True
    return model


def read_records(label_file, image_root):
    available = {path.stem for path in Path(image_root).iterdir() if path.is_file()}
    with open(label_file, newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        records = [(row["image"], int(row["level"])) for row in rows if row["image"] in available]
    if len(records) < 30_000 or {label for _, label in records} != set(range(CLASSES)):
        raise ValueError(f"Expected the complete five-class EyePACS set, found {len(records)} records.")
    return records


def split(records, seed=42):
    rng = random.Random(seed)
    groups = {label: [] for label in range(CLASSES)}
    for record in records:
        groups[record[1]].append(record)
    train, validation = [], []
    for group in groups.values():
        rng.shuffle(group)
        cut = max(1, round(len(group) * 0.2))
        validation.extend(group[:cut])
        train.extend(group[cut:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def run_model(name, train_loader, validation_loader, device, epochs):
    model = build_model(name).to(device)
    counts = torch.bincount(torch.tensor([label for _, label in train_loader.dataset.records]), minlength=CLASSES).float()
    criterion = nn.CrossEntropyLoss(weight=(counts.sum() / counts.clamp_min(1)).to(device))
    optimizer = torch.optim.AdamW(filter(lambda parameter: parameter.requires_grad, model.parameters()), lr=2e-3)
    scaler = GradScaler("cuda", enabled=device.type == "cuda")
    best_accuracy = 0.0
    best_state = None
    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device.type, enabled=device.type == "cuda"):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        model.eval()
        correct = total = 0
        probabilities = []
        labels_seen = []
        with torch.inference_mode():
            for images, labels in validation_loader:
                with autocast(device.type, enabled=device.type == "cuda"):
                    output = model(images.to(device, non_blocking=True))
                probability = torch.softmax(output.float(), dim=1).cpu()
                probabilities.append(probability)
                labels_seen.extend(labels.tolist())
                correct += (probability.argmax(1) == labels).sum().item()
                total += labels.numel()
        accuracy = correct / max(total, 1)
        print(f"{name} epoch {epoch + 1}/{epochs}: validation accuracy={accuracy:.4f}", flush=True)
        if accuracy >= best_accuracy:
            best_accuracy = accuracy
            best_state = model.state_dict()
    return model, best_accuracy, torch.cat(probabilities), labels_seen, best_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", default="data/raw/eyepacs_resized/resized_train/resized_train")
    parser.add_argument("--label-file", default="data/raw/eyepacs_resized/trainLabels.csv")
    parser.add_argument("--output-dir", default="eyepacs_fast_hybrid")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("CUDA is required for this fast-track run.")
    records = read_records(args.label_file, args.image_dir)
    train_records, validation_records = split(records)
    transform = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    train_dataset = EyePacsDataset(train_records, args.image_dir, transform)
    validation_dataset = EyePacsDataset(validation_records, args.image_dir, transform)
    counts = torch.bincount(torch.tensor([label for _, label in train_records]), minlength=CLASSES).float()
    weights = counts.sum() / counts.clamp_min(1)
    sampler = WeightedRandomSampler(torch.tensor([weights[label] for _, label in train_records], dtype=torch.double), len(train_records), replacement=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=0, pin_memory=True)
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    all_probabilities = []
    result = {"device": torch.cuda.get_device_name(0), "records": len(records), "training_records": len(train_records), "validation_records": len(validation_records), "models": {}}
    for name in MODEL_NAMES:
        model, accuracy, probabilities, labels, state = run_model(name, train_loader, validation_loader, device, args.epochs)
        torch.save({"model_state_dict": state, "model": name, "class_names": [f"Level {index}" for index in range(CLASSES)], "records": len(records)}, output / f"{name}.pt")
        all_probabilities.append(probabilities)
        result["models"][name] = {"accuracy": accuracy}
        del model
        torch.cuda.empty_cache()
    ensemble = sum(all_probabilities) / len(all_probabilities)
    result["ensemble"] = {"accuracy": float((ensemble.argmax(1) == torch.tensor(labels)).float().mean())}
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
