import logging
import math
import random
import time

from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from checkpoint import save_training_checkpoint
from config import Config, load_config
from data import loaders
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
    if mixing.probability <= 0 or float(torch.rand(())) >= mixing.probability:
        return images, targets
    
    use_cutmix = float(torch.rand(())) < 0.5
    alpha = mixing.cutmix_alpha if use_cutmix else mixing.mixup_alpha
    if alpha <= 0:
        return images, targets
    
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    permutation = torch.randperm(images.size(0), device=images.device)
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

def _macro_f1(confusion):
    tp = confusion.diag().float()
    fp = confusion.sum(dim=0).float() - tp
    fn = confusion.sum(dim=1).float() - tp
    precision = torch.where(tp+fp > 0, tp / (tp+fp).clamp(min=1.0), torch.zeros_like(tp))
    recall = torch.where(tp+fn > 0, tp/(tp+fn).clamp(min=1.0), torch.zeros_like(tp))
    f1 = torch.where(precision + recall > 0, 2*precision*recall / (precision + recall).clamp(min=1e-12), torch.zeros_like(tp))
    
    return float(f1.mean())

def _evaluate(model, loader, device, precision, num_classes):
    model.eval()
    loss_sum = 0.0
    correct = 0
    top5_correct = 0
    total = 0
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True) # cpu for training is trash, and non_blocking to run asynchronously with pausing the main thread
            labels = labels.to(device, non_blocking=True) # same for images.to()
            with _autocast(precision, device):
                logits = model(images)
            
            loss_sum += float(F.cross_entropy(logits.float(), labels, reduction="sum"))
            correct += int((logits.argmax(dim=1) == labels).sum())
            top5 = logits.topk(5, dim=1).indices
            top5_correct += int((top5==labels.unsqueeze(1)).any(dim=1).sum())
            indices = ((labels.cpu() * num_classes + logits.argmax(dim=1).cpu()))
            confusion += torch.bincount(indices, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
            total += labels.size(0)

    return {
        "loss": loss_sum/total,
        "top1": correct/total,
        "top5": top5_correct/total,
        "macro_f1": _macro_f1(confusion)
    }

def _schedules_backbone_lr(phase, epoch_index, phase_length):
    if phase.lr_backbone_start <= phase.lr_backbone_end:
        progress = (epoch_index + 1)/phase_length
    else:
        progress = epoch_index / max(1, phase_length-1)
    
    cosine = 0.5 * (1.0 + math.cos(math.pi*progress)) # cosine annealing scheduler: n_t = n_min = (0.5(n_max - n_min)(1+cos(t/T(pi))))
    return phase.lr_backbone_end + (phase.lr_backbone_start - phase.lr_backbone_end) * cosine

def training(config, manifest_path, device_name: str | None = None):
    set_seed(config.training.seed)
    output_dir = config.paths.output
    output_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(output_dir)
    
    device = torch.device(device_name if device_name is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    precision = config.training.precision
    if (precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported()):
       precision = "fp16"
    
    model = torch.compile(build_model(config.model).to(device))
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
    optimizer = build_optimizer(model, backbone_lr=reference_lr, classifier_lr=config.training.classifier_peak_lr, weight_decay=config.training.weight_decay)
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    scaler = torch.amp.GradScaler(device.type, enabled=(precision == "fp16"))
    
    phase_loaders = []
    total_batches = 0
    for phase in enabled_phases:
        train_tf = train_transform(
            config.augmentation,
            image_size=phase.image_size,
            mean=mean,
            std=std,
            interpolation=interpolation
        )
        val_tf = val_transform(
            config.evaluation.image_size,
            mean,
            std,
            interpolation,
            crop_pct
        )
        phase_loader_pair = loaders(
            config,
            manifest_path,
            train_transform=train_tf,
            val_transform=val_tf,
            batch_size=phase.batch_size
        )
        phase_loaders.append(phase_loader_pair)
        total_batches += len(phase_loader_pair[0]) * (phase.end_epoch - phase.start_epoch + 1)
        
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    trainable_params = [parameter for _, parameter in trainable]
    ema_shadow = [parameter.detach().clone() for parameter in trainable_params]
    
    best_top1 = -1.0
    batches_done = 0
    training_start = time.monotonic()
    last_val_top1 = None
    last_val_loss = None
    
    for phase_index, phase in enumerate(enabled_phases):
        train_loader, val_loader = phase_loaders[phase_index]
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
                and not param_name.removeprefix("_orig_mod.").startswith("head.")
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
            running_loss, running_correct, running_total, last_grad_norm = 0.0, 0, 0, 0.0
            
            bar = tqdm(train_loader, total=len(train_loader), unit="batch", desc=f"epoch {epoch} {phase.name}")
            for step_index, (images, labels) in enumerate(bar):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                mixed, soft_targets = _mix_batch(images, labels, config.mixing, config.model.num_classes)
                with _autocast(precision, device):
                    logits = model(mixed)
                    per_sample = _soft_cross_entropy(logits, soft_targets, config.training.label_smoothing)
                loss_sum = per_sample.sum()
                if not torch.isfinite(loss_sum):
                    raise RuntimeError(f"non-finite loss at epoch {epoch} batch {step_index}")
                window_start = (step_index // accumulation) * accumulation
                window_size = min(accumulation, len(train_loader)-window_start)
                scaler.scale(loss_sum/window_size).backward()
                running_loss += float(loss_sum.detach())
                running_correct += int((logits.argmax(dim=1) == labels).sum())
                running_total += labels.size(0)
                batches_done += 1
                
                is_step_boundary = ((step_index+1) % accumulation == 0 or step_index == len(train_loader) - 1)
                if is_step_boundary:
                    scaler.unscale_(optimizer)
                    last_grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip))
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    decay = config.training.ema_decay
                    for shadow, parameter in zip(ema_shadow, trainable_params):
                        shadow.mul_(decay).add_(parameter.detach(), alpha=1.0-decay)
                
                elasped_total = time.monotonic() - training_start
                eta_seconds = (elasped_total * (total_batches/batches_done - 1.0) if batches_done else 0.0)
                rate = batches_done / elasped_total if elasped_total > 0 else 0.0
                progress = 100.0 * batches_done/total_batches
                accuracy = 100.0 * running_correct/running_total
                val_acc_text = ("n/a" if last_val_top1 is None else f"{100.0 * last_val_top1:.2f}%")
                val_loss_text = ("n/a" if last_val_loss is None else f"{last_val_loss:.4f}")
                bar.set_postfix_str(
                    f"ps={progress:.2f}% "
                    f"acc={accuracy:.2f}% val_acc={val_acc_text} "
                    f"loss={running_loss / running_total:.4f} "
                    f"val_loss={val_loss_text} "
                    f"elapsed={_format_seconds(elasped_total)} "
                    f"eta={_format_seconds(eta_seconds)} "
                )
            bar.close()
            
            backup = [parameter.detach().clone() for parameter in trainable_params]
            for parameter, shadow in zip(trainable_params, ema_shadow):
                parameter.data.copy_(shadow)
            
            val_metrics = _evaluate(model, val_loader, device, precision, config.model.num_classes)
            for parameter, saved in zip(trainable_params, backup):
                parameter.data.copy_(saved)
                
            last_val_top1 = val_metrics["top1"]
            last_val_loss = val_metrics["loss"]
            
            if val_metrics["top1"] > phase_best_top1:
                phase_best_top1 = val_metrics["top1"]
                patience_counter = 0
            else:
                patience_counter += 1
            
            ema_state = dict(model.state_dict())
            for (name, _), shadow in zip(trainable, ema_shadow):
                ema_state[name] = shadow.detach().clone()

            checkpoint_args = {
                "model_state": model.state_dict(),
                "ema_state": ema_state,
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "epoch": epoch,
                "phase": phase.name,
                "config": config,
                "metrics": val_metrics,
            }
            save_training_checkpoint(output_dir/"latest.pt", **checkpoint_args)
            if val_metrics["top1"] > best_top1:
                best_top1 = val_metrics["top1"]
                save_training_checkpoint(output_dir/"best.pt", **checkpoint_args)
                logger.info("new_best epoch=%d val_top1=%.4f", epoch, best_top1)

            if patience_counter >= config.training.early_stopping_patience:
                logger.info("early_stop phase=%s epoch=%d", phase.name, epoch)
                break
    
    return {
        "best_val_top1": best_top1,
        "output_dir": output_dir,
        "params": parameters_count
    }

def main() -> None:
    config = load_config(Path("configs/baseline.toml"))
    training(config, Path("manifests/train.csv"))

if __name__ == "__main__":
    main()
