import torch
from typing import Any

def update_confusion(confusion, labels, predictions):
    num_classes = confusion.size(0)
    indices = labels.cpu() * num_classes + predictions.cpu()
    confusion += torch.bincount(
        indices, minlength=num_classes * num_classes
    ).reshape(num_classes, num_classes)
    return confusion

def topk_correct(logits, labels, k: int) -> int:
    topk = logits.topk(k, dim=1).indices
    return int((topk == labels.unsqueeze(1)).any(dim=1).sum())

def classification_metrics(
    confusion,
    *,
    loss_sum: float,
    correct: int,
    top5_correct: int,
    total: int,
):
    if total <= 0:
        raise ValueError("total must be positive")
    tp = confusion.diag().float()
    fp = confusion.sum(dim=0).float() - tp
    fn = confusion.sum(dim=1).float() - tp
    precision = torch.where(
        tp + fp > 0, tp / (tp + fp).clamp(min=1.0), torch.zeros_like(tp)
    )
    recall = torch.where(
        tp + fn > 0, tp / (tp + fn).clamp(min=1.0), torch.zeros_like(tp)
    )
    f1 = torch.where(
        precision + recall > 0,
        2 * precision * recall / (precision + recall).clamp(min=1e-12),
        torch.zeros_like(tp),
    )
    return {
        "loss": loss_sum / total,
        "top1": correct / total,
        "top5": top5_correct / total,
        "macro_f1": float(f1.mean()),
        "per_class_recall": recall.tolist(),
    }

def expected_calibration_error(confidences, correct, num_bins: int = 15):
    if num_bins <= 0:
        raise ValueError("num_bins must be positive")
    confidences = confidences.detach().float().flatten()
    correct = correct.detach().float().flatten()
    if confidences.size(0) != correct.size(0):
        raise ValueError("confidences and correct must have equal length")
    if confidences.numel() == 0:
        raise ValueError("at least one sample is required")
    if float(confidences.min()) < 0.0 or float(confidences.max()) > 1.0:
        raise ValueError("confidences must be in [0, 1]")
    bin_indices = (confidences * num_bins).long().clamp(max=num_bins - 1)
    total = confidences.size(0)
    ece = 0.0
    for bin_index in range(num_bins):
        mask = bin_indices == bin_index
        count = int(mask.sum())
        if count == 0:
            continue
        accuracy = float(correct[mask].mean())
        confidence = float(confidences[mask].mean())
        ece += (count / total) * abs(accuracy - confidence)
    return ece
