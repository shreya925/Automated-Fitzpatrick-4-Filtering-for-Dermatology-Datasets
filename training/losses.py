"""
fitzpatrick_classifier/training/losses.py
------------------------------------------
Loss functions for lesion-robust skin tone classification.

  1. WeightedCrossEntropyLoss  – class-frequency-weighted CE for imbalance.
  2. LabelSmoothingLoss        – soft targets to handle Fitzpatrick label noise.
  3. InceptionLoss             – combines primary + auxiliary logits.
  4. OrdinalCrossEntropyLoss   – treats Fitzpatrick I–VI as ordinal (optional).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class WeightedCrossEntropyLoss(nn.Module):
    """
    Standard CE with per-class weights to handle class imbalance in
    Fitzpatrick datasets (typically over-represented FST I–III).

    Parameters
    ----------
    class_weights : (num_classes,) tensor of weights, or None for uniform
    label_smoothing : smoothing factor ε ∈ [0, 0.2]; 0 = standard CE
    """
    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.1,
    ):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits  : (B, C) unnormalised
        targets : (B,) int64 class indices
        """
        return F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing,
        )


class OrdinalCrossEntropyLoss(nn.Module):
    """
    Ordinal regression loss for Fitzpatrick I–VI.

    Fitzpatrick scale is strictly ordered; treating it as unordered CE
    penalises predicting FST II for an FST I identically to predicting FST VI.
    This loss encodes the ordinal constraint via cumulative log-odds.

    Implementation: coral-style extended binary CE over K-1 thresholds.
    Reference: Cao et al. (2020) – Rank Consistent Ordinal Regression.

    Parameters
    ----------
    num_classes    : K = 6
    class_weights  : optional (K,) tensor
    """
    def __init__(
        self,
        num_classes: int = 6,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.register_buffer("class_weights", class_weights)
        # Learnable bias per threshold
        self.bias = nn.Parameter(torch.zeros(num_classes - 1))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : (B, K) – treat as single score for ordinal regression
        targets : (B,) int64
        We project logits to a single rank score then apply CORAL.
        """
        # Collapse to single rank score via weighted sum
        K = self.num_classes
        rank_weights = torch.arange(K, dtype=torch.float32, device=logits.device)
        score = (F.softmax(logits, dim=-1) * rank_weights).sum(dim=-1)  # (B,)

        # Build K-1 binary targets: [rank >= k] for k=1..K-1
        # targets are 0-indexed; target_k[b,k] = 1 if target[b] >= k+1
        B = targets.size(0)
        binary_targets = torch.zeros(B, K - 1, device=logits.device)
        for k in range(K - 1):
            binary_targets[:, k] = (targets > k).float()

        # Logits for each threshold
        logits_ord = score.unsqueeze(1) - self.bias.unsqueeze(0)  # (B, K-1)
        loss = F.binary_cross_entropy_with_logits(
            logits_ord, binary_targets, reduction="mean"
        )
        return loss


class InceptionLoss(nn.Module):
    """
    Combined loss for Inception-v3 with auxiliary classifier.

    Total loss = primary_loss + aux_weight * aux_loss

    During evaluation (no aux_logits), falls back to primary only.

    Parameters
    ----------
    base_loss  : any loss module accepting (logits, targets)
    aux_weight : weight for auxiliary classifier loss (Inception recommends 0.3)
    """
    def __init__(
        self,
        base_loss: nn.Module,
        aux_weight: float = 0.3,
    ):
        super().__init__()
        self.base_loss = base_loss
        self.aux_weight = aux_weight

    def forward(
        self,
        logits: torch.Tensor,
        aux_logits: Optional[torch.Tensor],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        primary = self.base_loss(logits, targets)
        if aux_logits is not None and self.aux_weight > 0:
            aux = self.base_loss(aux_logits, targets)
            return primary + self.aux_weight * aux
        return primary


def build_loss(
    class_weights: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.1,
    aux_weight: float = 0.3,
    use_ordinal: bool = False,
) -> InceptionLoss:
    """
    Factory function: returns an InceptionLoss wrapping the chosen base loss.

    Parameters
    ----------
    class_weights   : (6,) tensor from dataset.class_weights, or None
    label_smoothing : ε for label smoothing; 0.1 recommended for noisy Fitzpatrick labels
    aux_weight      : weight for Inception auxiliary loss
    use_ordinal     : use OrdinalCrossEntropyLoss instead of CE
    """
    if use_ordinal:
        base = OrdinalCrossEntropyLoss(num_classes=6, class_weights=class_weights)
    else:
        base = WeightedCrossEntropyLoss(
            class_weights=class_weights,
            label_smoothing=label_smoothing,
        )
    return InceptionLoss(base_loss=base, aux_weight=aux_weight)
