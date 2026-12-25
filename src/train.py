import hashlib
import logging
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from checkpoint import save_training_checkpoint
from config import Config, load_config
from data import build_dataloaders, development_split
from evaluate import evaluate
from model import build_model, checkpoint, count_parameters
from optim import build as build_optimizer
from transforms import train_transform, val_transform

logger = logging.getLogger(__name__)

def set_seed(seed) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"

def _setup_logging(output_dir: Path):
    if logger.handlers:
        return
    
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(output_dir / "train.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

def _autocast(precision, device):
    if device.type != "cuda" or precision == "fp32":
        return torch.autocast(device_type="cpu", enabled=False)
    
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)

def _soft_cross_entropy(logits, targets, label_smoothing):
    log_probs = F.log_softmax(logits.float(), dim=1)
    soft_less = -(targets * log_probs).sum(dim=1)
    smoothing_loss = -log_probs.mean(dim=1)
    
    return (1.0 - label_smoothing) * soft_less + label_smoothing * smoothing_loss

def _mix_batch(images, labels, mixing, num_classes: int):
    targets = F.one_hot(labels, num_classes=num_classes).float()
    if len(labels) < 2 or mixing.probability <= 0 or float(torch.rand(())) >= mixing.probability:
        return images, targets
    
    use_cutmix = float(torch.rand(())) < 0.5
    alpha = mixing.cutmix_alpha if use_cutmix else mixing.mixup_alpha
    if alpha <= 0:
        return images, targets
    
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    permutation = torch.arange(len(labels), device=labels.device).roll(random.randrange(1, len(labels)))
    if not use_cutmix:
        mixed = lam * images + (1.0 - lam) * images[permutation]
        soft = lam * targets + (1.0 - lam) * targets[permutation]
        return mixed, soft
    
    height, width = images.shape[2], images.shape[3]
    cut_ratio = math.sqrt(max(0.0, 1.0-lam))
    cut_w, cut_h = int(width*cut_ratio), int(height * cut_ratio)
    cx = int(torch.randint(0, width+1, ()).item())
    cy = int(torch.randint(0, height+1, ()).item())
    x1, x2 = max(cx - cut_w//2, 0), min(cx + cut_w//2, width)
    y1, y2 = max(cy - cut_h//2, 0), min(cy + cut_h//2, height)
    mixed = images.clone()
    
    mixed[:, :, y1:y2, x1:x2] = images[permutation, :, y1:y2, x1:x2]
    adjusted = 1.0 - ((x2-x1) * (y2-y1)) / (width*height)
    soft = adjusted*targets + (1.0 - adjusted) * targets[permutation]
    
    return mixed, soft

@torch.no_grad()
def _add_l2_sp(anchors, coefficient: float) -> None:
    for parameter, initial in anchors:
        if parameter.grad is not None:
            parameter.grad.add_(parameter - initial, alpha=coefficient)

def _schedules_backbone_lr(phase, epoch_index, phase_length):
    progress = epoch_index / (phase_length - 1) if phase_length > 1 else 1.0
    
    cosine = 0.5 * (1.0 + math.cos(math.pi*progress)) # cosine annealing scheduler: n_t = n_min = (0.5(n_max - n_min)(1+cos(t/T(pi))))
    return phase.lr_backbone_end + (phase.lr_backbone_start - phase.lr_backbone_end) * cosine

def training(config: Config, manifest_path: Path, device_name: str | None = None):
    set_seed(config.training.seed)
    output_dir = config.paths.output
    output_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(output_dir)
    
    device = torch.device(device_name if device_name is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    precision = config.training.precision
    if (precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported()):
       precision = "fp16"
    
    train_records, val_records, classes = development_split(config, manifest_path)
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    model = build_model(config.model, classes).to(device)
    forward = torch.compile(model) if device.type == "cuda" else model
    parameters_count = count_parameters(model)
    logger.info(
        "model=%s params=%d device=%s precision=%s",
        config.model.name,
        parameters_count,
        device,
        precision
    )
    
    mean, std, interpolation, crop_pct = checkpoint(model)
    enabled_phases = [phase for phase in config.phases if phase.enabled]
    reference_lr = max(max(phase.lr_backbone_start, phase.lr_backbone_end) for phase in enabled_phases)
    optimizer = build_optimizer(model, backbone_lr=reference_lr, classifier_lr=config.training.classifier_peak_lr,
                                weight_decay=config.training.weight_decay, backbone_weight_decay=config.training.backbone_weight_decay)
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    scaler = torch.amp.GradScaler(device.type, enabled=(precision == "fp16"))
    
    total_batches = sum(math.ceil(len(train_records) / p.batch_size) *
                        (p.end_epoch - p.start_epoch + 1) for p in enabled_phases)
    val_tf = val_transform(config.evaluation.image_size, mean, std, interpolation,
                           crop_pct, crop_mode=config.evaluation.crop_mode)
    anchors = [(p, p.detach().clone()) for name, p in model.named_parameters()
               if config.training.l2_sp and not name.startswith("head.fc.") and p.ndim > 1]
    ema = deepcopy(model).requires_grad_(False).eval()

    def save(filename, epoch, phase, metrics):
        save_training_checkpoint(
            output_dir / filename, model_state=model.state_dict(), ema_state=ema.state_dict(),
            optimizer_state=optimizer.state_dict(), scaler_state=scaler.state_dict(),
            epoch=epoch, phase=phase, config=config, metrics=metrics,
            classes=classes, manifest_sha256=manifest_sha256,
        )

    batches_done = 0
    
    for phase_index, phase in enumerate(enabled_phases):
        train_tf = train_transform(config.augmentation, image_size=phase.image_size,
                                   mean=mean, std=std, interpolation=interpolation)
        train_loader, val_loader = build_dataloaders(
            train_records, val_records, train_transform=train_tf, val_transform=val_tf,
            batch_size=phase.batch_size, num_workers=config.data.num_workers,
            pin_memory=config.data.pin_memory, seed=config.training.seed + phase_index,
        )
        if phase_index == 0:
            baseline = evaluate(ema, val_loader, device, config.model.num_classes)
            best_top1 = last_val_top1 = baseline["top1"]
            last_val_loss = baseline["loss"]
            for filename in ("epoch0.pt", "best.pt"):
                save(filename, 0, "initial", baseline)
            logger.info("epoch=0 val_top1=%.2f%% val_loss=%.4f", best_top1 * 100, last_val_loss)
            training_start = time.monotonic()
        phase_length = phase.end_epoch - phase.start_epoch + 1
        accumulation = phase.accumulation_steps(config.training.effective_batch_size)
        phase_best_top1 = -1.0
        patience_counter = 0
        logger.info(
            "phase=%s epochs=%d-%d image_size=%d batch_size=%d",
            phase.name,
            phase.start_epoch,
            phase.end_epoch,
            phase.image_size,
            phase.batch_size
        )

        for param_name, parameter in model.named_parameters():
            parameter.requires_grad = not (
                phase.frozen_backbone
                and not param_name.startswith("head.fc.")
            )

        for epoch_offset in range(phase_length):
            epoch = phase.start_epoch + epoch_offset
            scheduled_lr = _schedules_backbone_lr(phase, epoch_offset, phase_length)
            factor = scheduled_lr / reference_lr if reference_lr > 0 else 0.0
            
            for group, base_lr in zip(optimizer.param_groups, base_lrs):
                group["lr"] = base_lr * factor
                
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss, running_correct, running_total = 0.0, 0.0, 0
            
            bar = tqdm(train_loader, total=len(train_loader), unit="batch", desc=f"epoch {epoch} {phase.name}")
            for step_index, (images, labels) in enumerate(bar):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                mixed, soft_targets = _mix_batch(images, labels, config.mixing, config.model.num_classes)
                with _autocast(precision, device):
                    logits = forward(mixed)
                    per_sample = _soft_cross_entropy(logits, soft_targets, config.training.label_smoothing)
                loss_sum = per_sample.sum()
                if not torch.isfinite(loss_sum):
                    raise RuntimeError(f"non-finite loss at epoch {epoch} batch {step_index}")
                window_start = (step_index // accumulation) * accumulation
                window_samples = min(config.training.effective_batch_size,
                                     len(train_records) - window_start * phase.batch_size)
                scaler.scale(loss_sum / window_samples).backward()
                running_loss += float(loss_sum.detach())
                running_correct += float(soft_targets.gather(1, logits.argmax(1, keepdim=True)).sum())
                running_total += labels.size(0)
                batches_done += 1
                
                is_step_boundary = ((step_index+1) % accumulation == 0 or step_index == len(train_loader) - 1)
                if is_step_boundary:
                    scaler.unscale_(optimizer)
                    _add_l2_sp(anchors, config.training.l2_sp)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip,
                                                  error_if_nonfinite=not scaler.is_enabled())
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.get_scale() >= old_scale:
                        for shadow, parameter in zip(ema.parameters(), model.parameters(), strict=True):
                            if parameter.requires_grad:
                                shadow.lerp_(parameter.detach(), 1.0 - config.training.ema_decay)
                
                elapsed_total = time.monotonic() - training_start
                eta_seconds = elapsed_total * (total_batches/batches_done - 1.0)
                progress = 100.0 * batches_done/total_batches
                accuracy = 100.0 * running_correct/running_total
                val_acc_text = ("n/a" if last_val_top1 is None else f"{100.0 * last_val_top1:.2f}%")
                val_loss_text = ("n/a" if last_val_loss is None else f"{last_val_loss:.4f}")
                bar.set_postfix_str(
                    f"ps={progress:.2f}% "
                    f"acc={accuracy:.2f}% val_acc={val_acc_text} "
                    f"loss={running_loss / running_total:.4f} "
                    f"val_loss={val_loss_text} "
                    f"elapsed={_format_seconds(elapsed_total)} "
                    f"eta={_format_seconds(eta_seconds)} "
                )
            bar.close()
            
            val_metrics = evaluate(ema, val_loader, device, config.model.num_classes)
                
            last_val_top1 = val_metrics["top1"]
            last_val_loss = val_metrics["loss"]
            
            phase_improved = val_metrics["top1"] > phase_best_top1
            if phase_improved:
                phase_best_top1 = val_metrics["top1"]
                patience_counter = 0
            else:
                patience_counter += 1
            
            save("latest.pt", epoch, phase.name, val_metrics)
            if phase_improved:
                save(f"best_{phase.name}.pt", epoch, phase.name, val_metrics)
            if val_metrics["top1"] > best_top1:
                best_top1 = val_metrics["top1"]
                save("best.pt", epoch, phase.name, val_metrics)
                logger.info("new_best epoch=%d val_top1=%.4f", epoch, best_top1)

            if 0 < config.training.early_stopping_patience <= patience_counter:
                total_batches -= (phase_length - epoch_offset - 1) * len(train_loader)
                logger.info("early_stop phase=%s epoch=%d", phase.name, epoch)
                break
    
    return {
        "best_val_top1": best_top1,
        "output_dir": output_dir,
        "params": parameters_count
    }

def main() -> None:
    config = load_config(Path("configs/baseline.toml"))
    training(config, config.data.manifest)

if __name__ == "__main__":
    main()
