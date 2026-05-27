import torch
import torch.nn.functional as F


def _dice_loss_from_logits(logits, target, eps=1e-6):
    probs = torch.sigmoid(logits)
    dims = tuple(range(1, target.ndim))

    intersection = (probs * target).sum(dim=dims)
    cardinality = probs.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * intersection + eps) / (cardinality + eps)
    return 1.0 - dice.mean()


def _focal_bce_loss_from_logits(logits, target, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(target > 0.5, probs, 1.0 - probs)
    focal_weight = torch.pow(1.0 - pt, gamma)
    return (focal_weight * bce).mean()


def mvtec_breakfast_hybrid_loss(
    logits,
    target,
    bce_weight=0.5,
    focal_weight=0.3,
    dice_weight=0.2,
    max_pos_weight=12.0,
):
    """Hybrid loss for sparse prompt-conditioned segmentation.

    - BCEWithLogits with dynamic positive weighting
    - Focal BCE to suppress easy negatives
    - Soft Dice to stabilize foreground overlap learning
    """

    if target.dtype != logits.dtype:
        target = target.to(dtype=logits.dtype)

    numel = torch.tensor(float(target.numel()), device=target.device, dtype=target.dtype)
    pos = target.sum()
    neg = numel - pos
    pos_weight = ((neg + 1.0) / (pos + 1.0)).clamp(1.0, max_pos_weight)

    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
    focal = _focal_bce_loss_from_logits(logits, target)
    dice = _dice_loss_from_logits(logits, target)

    return bce_weight * bce + focal_weight * focal + dice_weight * dice
