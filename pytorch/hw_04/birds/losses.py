"""Функция потерь: BCE по логитам и, по желанию, Dice. Считается по каждому каналу каждого примера."""
import torch
import torch.nn.functional as F


def segmentation_loss(logits, target, dice_weight=0.0, weights=None, eps=1.0):
    """weights: тензор (батч, каналы) из 0 и 1 — какие каналы каких примеров участвуют в обучении."""
    logits = logits.float()
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(dim=(2, 3))
    if dice_weight:
        probs = torch.sigmoid(logits)
        intersection = (probs * target).sum(dim=(2, 3))
        dice = (2 * intersection + eps) / (probs.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + eps)
        loss = loss + dice_weight * (1 - dice)
    if weights is None:
        return loss.mean()
    return (loss * weights).sum() / weights.sum().clamp(min=1)
