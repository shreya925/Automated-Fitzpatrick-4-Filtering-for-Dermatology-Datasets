"""
fitzpatrick_classifier/models/inception_skin.py
-------------------------------------------------
Inception-v3 backbone fine-tuned for lesion-robust Fitzpatrick I–VI
classification.

Freezing strategy (justified):
  - Stem (Conv2d_1a → Mixed_5d): frozen – learn low-level edges, colour blobs
    irrelevant to skin tone; ~2.8M params frozen.
  - Mixed_6a – Mixed_6e: partially trainable – mid-level texture; these
    Inception-C blocks capture spatial frequency cues correlated with ITA.
  - Mixed_7a – Mixed_7c + FC head: fully trained – high-level semantic
    features + skin tone classification.

Inception-v3 justification for ~10K sample regime:
  - Multi-scale parallel convolutions (1×1, 3×3, 5×5 factorised) capture both
    fine-grained texture AND global chrominance simultaneously.
  - AuxLogits can provide gradient signal for mid-layer features, improving
    convergence with limited data.
  - ImageNet pre-training already encodes colour/texture priors; fine-tuning
    the later mixed layers re-specialises these priors for skin tone.

Architecture modifications:
  - Replace fc (1000-class softmax) with:
      Dropout(0.4) → Linear(2048 → 512) → ReLU → Dropout(0.3) → Linear(512 → 6)
  - Replace AuxLogits fc with Linear(768 → 6) for auxiliary supervision.
  - Optional: channel-attention gate on Mixed_7c output to suppress
    inflammation-correlated feature maps.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import inception_v3, Inception_V3_Weights
from typing import Tuple, Optional


# ─────────────────────────────────────────────
# Channel Attention (SE-style) – optional lesion suppression
# ─────────────────────────────────────────────

class ChannelAttentionGate(nn.Module):
    """
    Squeeze-and-Excitation gate applied on feature maps of Mixed_7c.
    Allows the model to down-weight feature channels activated by redness/
    inflammation that leak through colour-space preprocessing.

    Parameters
    ----------
    channels   : number of input feature channels (2048 for Mixed_7c)
    reduction  : bottleneck ratio
    """
    def __init__(self, channels: int = 2048, reduction: int = 16):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),      # global average pooling
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.gate(x).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        return x * w


# ─────────────────────────────────────────────
# Classification Head
# ─────────────────────────────────────────────

class SkinToneHead(nn.Module):
    """
    Two-layer MLP classification head with dropout regularisation.
    Replaces Inception's default single fc layer.
    """
    def __init__(
        self,
        in_features: int = 2048,
        hidden: int = 512,
        num_classes: int = 6,
        dropout_1: float = 0.4,
        dropout_2: float = 0.3,
    ):
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(p=dropout_1),
            nn.Linear(in_features, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_2),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


# ─────────────────────────────────────────────
# Main model
# ─────────────────────────────────────────────

class LesionRobustInceptionV3(nn.Module):
    """
    Lesion-robust Fitzpatrick I–VI skin tone classifier.

    Parameters
    ----------
    num_classes        : output classes (6)
    pretrained         : use ImageNet weights
    freeze_stem        : freeze layers up to Mixed_5d inclusive
    freeze_mixed_6     : freeze Mixed_6a–6e (mid-level blocks)
    use_attention_gate : add channel attention gate on Mixed_7c features
    aux_weight         : weight for auxiliary classifier loss (0 = disabled)
    dropout_1/2        : head dropout rates
    """

    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        freeze_stem: bool = True,
        freeze_mixed_6: bool = False,
        use_attention_gate: bool = True,
        aux_weight: float = 0.3,
        dropout_1: float = 0.4,
        dropout_2: float = 0.3,
    ):
        super().__init__()
        self.aux_weight = aux_weight
        self.num_classes = num_classes

        # ── Load base model ──────────────────────────────────────────────
        weights = Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None
        self.base = inception_v3(weights=weights, aux_logits=True)

        # ── Modify classification head ───────────────────────────────────
        in_features = self.base.fc.in_features  # 2048
        self.base.fc = SkinToneHead(in_features, 512, num_classes, dropout_1, dropout_2)

        # ── Modify aux head ──────────────────────────────────────────────
        if self.base.AuxLogits is not None:
            aux_in = self.base.AuxLogits.fc.in_features  # 768
            self.base.AuxLogits.fc = nn.Linear(aux_in, num_classes)

        # ── Channel attention gate (post Mixed_7c) ───────────────────────
        self.use_attention_gate = use_attention_gate
        if use_attention_gate:
            self.attn_gate = ChannelAttentionGate(channels=2048, reduction=16)

        # ── Freeze strategy ──────────────────────────────────────────────
        if freeze_stem:
            self._freeze_stem()
        if freeze_mixed_6:
            self._freeze_mixed_6()

        # Always train the classification head and attention gate
        for p in self.base.fc.parameters():
            p.requires_grad = True
        if self.base.AuxLogits:
            for p in self.base.AuxLogits.fc.parameters():
                p.requires_grad = True

    # ── Freezing helpers ─────────────────────────────────────────────────

    def _freeze_stem(self):
        """Freeze Conv2d_1a through Mixed_5d (stem + early Inception blocks)."""
        stem_layers = [
            "Conv2d_1a_3x3", "Conv2d_2a_3x3", "Conv2d_2b_3x3",
            "Conv2d_3b_1x1", "Conv2d_4a_3x3",
            "Mixed_5b", "Mixed_5c", "Mixed_5d",
        ]
        for name in stem_layers:
            layer = getattr(self.base, name, None)
            if layer is not None:
                for p in layer.parameters():
                    p.requires_grad = False

    def _freeze_mixed_6(self):
        """Freeze Mixed_6a–6e (mid-level blocks)."""
        mid_layers = ["Mixed_6a", "Mixed_6b", "Mixed_6c", "Mixed_6d", "Mixed_6e"]
        for name in mid_layers:
            layer = getattr(self.base, name, None)
            if layer is not None:
                for p in layer.parameters():
                    p.requires_grad = False

    def unfreeze_mixed_6(self):
        """Progressively unfreeze mid-level blocks (for curriculum fine-tuning)."""
        for name in ["Mixed_6a", "Mixed_6b", "Mixed_6c", "Mixed_6d", "Mixed_6e"]:
            layer = getattr(self.base, name, None)
            if layer is not None:
                for p in layer.parameters():
                    p.requires_grad = True

    def unfreeze_all(self):
        for p in self.base.parameters():
            p.requires_grad = True

    # ── Forward ──────────────────────────────────────────────────────────

    def _forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Run Inception-v3 up through Mixed_7c, then apply attention gate.
        We partially replicate torchvision's Inception forward to inject the
        attention gate at the right point.
        """
        b = self.base
        x = b.Conv2d_1a_3x3(x)
        x = b.Conv2d_2a_3x3(x)
        x = b.Conv2d_2b_3x3(x)
        x = b.maxpool1(x)
        x = b.Conv2d_3b_1x1(x)
        x = b.Conv2d_4a_3x3(x)
        x = b.maxpool2(x)
        x = b.Mixed_5b(x)
        x = b.Mixed_5c(x)
        x = b.Mixed_5d(x)
        x = b.Mixed_6a(x)
        x = b.Mixed_6b(x)
        x = b.Mixed_6c(x)
        x = b.Mixed_6d(x)
        x = b.Mixed_6e(x)

        aux = None
        if b.AuxLogits is not None and self.training:
            aux = b.AuxLogits(x)

        x = b.Mixed_7a(x)
        x = b.Mixed_7b(x)
        x = b.Mixed_7c(x)

        # Channel attention gate: suppress inflammation-correlated channels
        if self.use_attention_gate:
            x = self.attn_gate(x)

        x = b.avgpool(x)
        x = b.dropout(x)
        x = torch.flatten(x, 1)
        return x, aux

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Returns
        -------
        logits     : (B, num_classes)
        aux_logits : (B, num_classes) during training, None during eval
        """
        features, aux = self._forward_features(x)
        logits = self.base.fc(features)
        return logits, aux

    # ── Utilities ────────────────────────────────────────────────────────

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def print_freeze_status(self):
        print(f"\n{'Layer':<40} {'Trainable':>10}")
        print("-" * 52)
        for name, module in self.base.named_modules():
            if hasattr(module, 'weight') and isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
                trainable = any(p.requires_grad for p in module.parameters())
                print(f"  {name:<38} {'✓' if trainable else '✗':>10}")
        print(f"\nTrainable params: {self.count_trainable_params():,}")
        print(f"Total params:     {self.count_total_params():,}\n")


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def build_model(config: dict) -> LesionRobustInceptionV3:
    """
    Construct model from config dict.

    Example config:
    {
        "num_classes": 6,
        "pretrained": true,
        "freeze_stem": true,
        "freeze_mixed_6": false,
        "use_attention_gate": true,
        "aux_weight": 0.3,
        "dropout_1": 0.4,
        "dropout_2": 0.3
    }
    """
    return LesionRobustInceptionV3(**config)
