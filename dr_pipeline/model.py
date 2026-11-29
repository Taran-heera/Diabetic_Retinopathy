"""RetinaGrade-B3: EfficientNet-B3 + CBAM + GeM with dual (nominal + ordinal) heads.

Novelty points
--------------
* CBAM attention on the final feature map (lesion-focused re-weighting).
* GeM pooling, which emphasises small bright/dark lesions better than mean pooling.
* Dual heads: a 5-way softmax head and a CORAL-style ordinal head that
  respects the natural order of DR grades.  The ordinal head yields a
  continuous severity index (0-4) used for quadratic-kappa thresholds and for
  a smooth "progression" readout in the UI.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

NUM_CLASSES = 5


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x):
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        pooled = torch.cat((x.amax(dim=1, keepdim=True), x.mean(dim=1, keepdim=True)), dim=1)
        return x * torch.sigmoid(self.conv(pooled))


class CBAM(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channel = ChannelAttention(channels)
        self.spatial = SpatialAttention()

    def forward(self, x):
        return self.spatial(self.channel(x))


class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        p = self.p.clamp(1.0, 6.0)
        return F.adaptive_avg_pool2d(x.float().clamp(min=self.eps).pow(p), 1).pow(1.0 / p)


class RetinaGradeNet(nn.Module):
    architecture = "RetinaGrade-B3 (EfficientNet-B3 + CBAM + GeM, dual nominal/ordinal heads)"

    def __init__(self, pretrained: bool = True, dropout: float = 0.35):
        super().__init__()
        weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b3(weights=weights)
        self.features = backbone.features
        channels = backbone.classifier[1].in_features  # 1536
        self.cbam = CBAM(channels)
        self.pool = GeM()
        self.dropout = nn.Dropout(dropout)
        self.cls_head = nn.Linear(channels, NUM_CLASSES)
        # CORAL: shared weight vector, K-1 independent biases.
        self.ord_fc = nn.Linear(channels, 1, bias=False)
        self.ord_bias = nn.Parameter(torch.linspace(1.5, -1.5, NUM_CLASSES - 1))

    def feature_map(self, images):
        return self.cbam(self.features(images))

    def heads(self, fmap):
        pooled = self.dropout(self.pool(fmap).flatten(1).to(fmap.dtype))
        logits = self.cls_head(pooled)
        ord_logits = self.ord_fc(pooled) + self.ord_bias
        return logits, ord_logits

    def forward(self, images):
        return self.heads(self.feature_map(images))


def ordinal_targets(labels: torch.Tensor) -> torch.Tensor:
    """Grade g -> [1]*g + [0]*(K-1-g)  (P(grade > k))."""
    thresholds = torch.arange(NUM_CLASSES - 1, device=labels.device)
    return (labels.unsqueeze(1) > thresholds).float()


def severity_index(ord_logits: torch.Tensor) -> torch.Tensor:
    """Expected grade from ordinal head: sum_k P(grade > k), in [0, 4]."""
    return torch.sigmoid(ord_logits.float()).sum(dim=1)


class DualLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor, ordinal_weight: float = 0.5, smoothing: float = 0.05):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.ordinal_weight = ordinal_weight
        self.smoothing = smoothing

    def forward(self, logits, ord_logits, labels):
        ce = F.cross_entropy(logits.float(), labels, weight=self.class_weights, label_smoothing=self.smoothing)
        ordl = F.binary_cross_entropy_with_logits(ord_logits.float(), ordinal_targets(labels))
        return ce + self.ordinal_weight * ordl, ce.detach(), ordl.detach()


def load_checkpoint(path, map_location="cpu") -> tuple[RetinaGradeNet, dict]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model = RetinaGradeNet(pretrained=False)
    state = checkpoint.get("ema_state_dict") or checkpoint["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model, checkpoint
