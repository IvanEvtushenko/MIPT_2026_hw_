"""IoU по правилам задания."""
import torch


def iou(prediction, target):
    """IoU двух булевых масок одного размера. Обе пустые — 1, пустая только одна — 0."""
    prediction, target = torch.as_tensor(prediction).bool(), torch.as_tensor(target).bool()
    union = (prediction | target).sum().item()
    if union == 0:
        return 1.0
    return (prediction & target).sum().item() / union
