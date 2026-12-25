import hashlib
import json
import logging
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from checkpoint import load_weights
from config import load_config
from data import DogDataset, development_split
from metrics import (
    classification_metrics,
    expected_calibration_error,
    topk_correct,
    update_confusion,
)
from model import build_model, checkpoint, count_parameters
from transforms import val_transform

logger = logging.getLogger(__name__)

def load_evaluation_model(config, checkpoint_path, device):
    model = build_model(replace(config.model, pretrained=False)).to(device)
    payload = load_weights(model, checkpoint_path, weights="ema")
    if "manifest_sha256" in payload:
        path = config.data.manifest
        if (payload["manifest_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
                or payload["classes"] != path.with_name("classes.txt").read_text().splitlines()
                or payload["config"]["data"]["split_seed"] != config.data.split_seed):
            raise ValueError("Checkpoint and evaluation split or classes differ")
    model.eval()
    epoch = payload.get("epoch")
    return model, epoch if isinstance(epoch, int) else None

def evaluate(model, loader, device, num_classes: int) -> dict:
    model.eval()
    loss_sum = 0.0
    correct = 0
    top5_correct = 0
    total = 0
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    confidences: list[torch.Tensor] = []
    correct_flags: list[torch.Tensor] = []
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss_sum += float(
                F.cross_entropy(logits.float(), labels, reduction="sum")
            )
            predictions = logits.argmax(dim=1)
            correct += int((predictions == labels).sum())
            top5_correct += topk_correct(logits, labels, 5)
            update_confusion(confusion, labels, predictions)
            probabilities = F.softmax(logits.float(), dim=1)
            confidences.append(probabilities.max(dim=1).values.cpu())
            correct_flags.append((predictions == labels).cpu())
            total += labels.size(0)
    metrics = classification_metrics(
        confusion,
        loss_sum=loss_sum,
        correct=correct,
        top5_correct=top5_correct,
        total=total,
    )
    metrics["ece_15bin"] = expected_calibration_error(
        torch.cat(confidences), torch.cat(correct_flags).float()
    )
    metrics["confusion_matrix"] = confusion.tolist()
    return metrics

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    config = load_config(Path("configs/baseline.toml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = config.paths.output / "best.pt"
    model, epoch = load_evaluation_model(config, checkpoint_path, device)
    logger.info(
        "model=%s params=%d device=%s checkpoint=%s epoch=%s",
        config.model.name,
        count_parameters(model),
        device,
        checkpoint_path,
        epoch,
    )

    mean, std, interpolation, crop_pct = checkpoint(model)
    eval_transform = val_transform(
        config.evaluation.image_size,
        mean,
        std,
        interpolation,
        crop_pct,
        crop_mode=config.evaluation.crop_mode,
    )
    _, val_records, _ = development_split(config, config.data.manifest)
    batch_size = min(
        phase.batch_size for phase in config.phases if phase.enabled
    )
    val_loader = DataLoader(
        DogDataset(val_records, eval_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory and device.type == "cuda",
        persistent_workers=config.data.num_workers > 0,
    )

    metrics = evaluate(model, val_loader, device, config.model.num_classes)
    worst_classes = sorted(
        range(config.model.num_classes),
        key=lambda i: metrics["per_class_recall"][i],
    )[:5]
    logger.info(
        "loss=%.4f top1=%.2f%% top5=%.2f%% macro_f1=%.4f ece_15bin=%.4f worst_classes=%s",
        metrics["loss"],
        100.0 * metrics["top1"],
        100.0 * metrics["top5"],
        metrics["macro_f1"],
        metrics["ece_15bin"],
        worst_classes,
    )

    config.paths.output.mkdir(parents=True, exist_ok=True)
    results_path = config.paths.output / "evaluation.json"
    with results_path.open("w") as file:
        json.dump(
            {
                "checkpoint": str(checkpoint_path),
                "epoch": epoch,
                "split_seed": config.data.split_seed,
                "image_size": config.evaluation.image_size,
                "crop_mode": config.evaluation.crop_mode,
                "metrics": metrics,
                "worst_classes": worst_classes,
            },
            file,
            indent=2,
        )
    logger.info("saved=%s", results_path)

if __name__ == "__main__":
    main()
