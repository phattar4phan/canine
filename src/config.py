import math
import tomllib
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    name: str
    pretrained: bool
    num_classes: int
    drop_rate: float
    drop_path_rate: float
    imagenet_head: bool = False

@dataclass(frozen=True)
class PathsConfig:
    data: Path
    output: Path

@dataclass(frozen=True)
class DataConfig:
    num_workers: int
    pin_memory: bool
    split_seed: int = 42
    manifest: Path = Path("manifests/train.csv")

@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    effective_batch_size: int
    classifier_peak_lr: float
    weight_decay: float
    label_smoothing: float
    ema_decay: float
    grad_clip: float
    precision: str
    early_stopping_patience: int
    checkpoint_metric: str
    backbone_weight_decay: float = 0.05
    l2_sp: float = 0.0

@dataclass(frozen=True)
class MixingConfig:
    probability: float
    mixup_alpha: float
    cutmix_alpha: float

@dataclass(frozen=True)
class AugmentationConfig:
    crop_scale_min: float
    crop_scale_max: float
    horizontal_flip_p: float
    color_jitter: float
    randaugment_num_ops: int
    randaugment_magnitude: int
    random_erasing_p: float

@dataclass(frozen=True)
class EvaluationConfig:
    image_size: int
    crop_mode: str = "center"

@dataclass(frozen=True)
class PhaseConfig:
    name: str
    start_epoch: int
    end_epoch: int
    image_size: int
    batch_size: int
    lr_backbone_start: float
    lr_backbone_end: float
    enabled: bool = True
    frozen_backbone: bool = False
    
    def accumulation_steps(self, effective_batch_size: int) -> int:
        if effective_batch_size % self.batch_size:
            raise ValueError(
                f"phase {self.name!r}: batch_size {self.batch_size} does not divide effective_batch_size {effective_batch_size}"
            )
        return effective_batch_size // self.batch_size

@dataclass(frozen=True)
class Config:
    model: ModelConfig
    paths: PathsConfig
    data: DataConfig
    training: TrainingConfig
    mixing: MixingConfig
    augmentation: AugmentationConfig
    evaluation: EvaluationConfig
    phases: tuple[PhaseConfig, ...]

def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    section = raw.get(name)
    if not isinstance(section, dict):
        raise TypeError(f'missing or invalid [{name}] table in config')
    return section

def _value(section: dict[str, Any], key: str, section_name: str) -> Any:
    try:
        return section[key]
    except KeyError:
        raise ValueError(f'missing [{section_name}] {key} in config') from None

def _validate(config: Config) -> None:
    if not 0.0 <= config.model.drop_rate < 1.0:
        raise ValueError('model.drop_rate must be in [0, 1]')
    if not 0.0 <= config.model.drop_path_rate < 1.0:
        raise ValueError('model.drop_path_rate must be in [0, 1]')
    
    training = config.training
    if not isinstance(config.model.imagenet_head, bool):
        raise TypeError("model.imagenet_head must be boolean")
    if config.model.imagenet_head and not config.model.pretrained:
        raise ValueError("imagenet_head requires pretrained weights")
    if config.evaluation.crop_mode not in {"center", "squash"}:
        raise ValueError("evaluation.crop_mode must be center or squash")
    if type(config.data.split_seed) is not int or training.early_stopping_patience < 0:
        raise ValueError("invalid split_seed or early_stopping_patience")
    for value in (training.backbone_weight_decay, training.l2_sp):
        if not math.isfinite(value) or value < 0:
            raise ValueError("backbone_weight_decay and l2_sp must be finite and nonnegative")
    if training.effective_batch_size <= 0:
        raise ValueError('training.effective_batch_size must be positive')
    if training.classifier_peak_lr <= 0:
        raise ValueError('training.classifier_peak_lr must be positive')
    if training.weight_decay < 0:
        raise ValueError('training.weight_decay must be non-negative')
    if not 0.0 <= training.label_smoothing < 1.0:
        raise ValueError('training.label_smoothing must be in [0, 1]')
    if not 0.0 <= training.ema_decay < 1.0:
        raise ValueError('training.ema_decay must be in [0, 1]')
    if training.grad_clip <= 0:
        raise ValueError('training.grad_clip must be positive')
    if training.precision not in {"bf16", "fp16", "fp32"}:
        raise ValueError('training.precision must be bf16, fp16, fp32')
    
    if not 0.0 <= config.mixing.probability <= 1.0:
        raise ValueError('mixing.probability must be in [0, 1]')
    
    augmentation = config.augmentation
    if not 0.0 < augmentation.crop_scale_min < augmentation.crop_scale_max <= 1.0:
        raise ValueError('augmentation crop_scale must be satisfy 0 < min < max <= 1')
    
    for field_name, p in (
        ("horizontal_flip_p", augmentation.horizontal_flip_p),
        ("random_erasing_p", augmentation.random_erasing_p)
    ):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"augmentation.{field_name} must be in [0, 1]")

    if not config.phases:
        raise ValueError('config must define at least one [[phases]] entry')
    if not any(phase.enabled for phase in config.phases):
        raise ValueError('at least one phase must be enabled')

    for previous, current in pairwise(config.phases):
        if current.start_epoch != previous.end_epoch + 1:
            raise ValueError(
                f"{previous.name!r} ends at {previous.end_epoch}, {current.name!r} starts at {current.start_epoch}"
            )

    for phase in config.phases:
        if phase.end_epoch < phase.start_epoch:
            raise ValueError(f'phase {phase.name!r}: end_epoch before start_epoch')
        if phase.image_size <= 0 or phase.batch_size <= 0:
            raise ValueError(f"phase {phase.name!r}: image/batch_size must be positive")
        if phase.lr_backbone_start < 0 or phase.lr_backbone_end < 0:
            raise ValueError(f"phase {phase.name!r}: backbone LR must be non-negative")
        phase.accumulation_steps(training.effective_batch_size)

# load and validate .toml config
def load_config(path: str | Path) -> Config:
    config_path = Path(path)
    with config_path.open("rb") as file:
        raw = tomllib.load(file)
        
    model = _section(raw, "model")
    paths = _section(raw, "paths")
    data = _section(raw, "data")
    training = _section(raw, "training")
    mixing = _section(raw, "mixing")
    augmentation = _section(raw, "augmentation")
    evaluation = _section(raw, "evaluation")
    
    phases_raw = raw.get("phases")
    if not isinstance(phases_raw, list) or not phases_raw:
        raise ValueError("missing or empty [[phases]] in config")
    phases = tuple(
        PhaseConfig(
            name=_value(phase, "name", "phases"),
            start_epoch=_value(phase, "start_epoch", "phases"),
            end_epoch=_value(phase, "end_epoch", "phases"),
            image_size=_value(phase, "image_size", "phases"),
            batch_size=_value(phase, "batch_size", "phases"),
            lr_backbone_start=_value(phase, "lr_backbone_start", "phases"),
            lr_backbone_end=_value(phase, "lr_backbone_end", "phases"),
            enabled=bool(phase.get("enabled", True)),
            frozen_backbone=bool(phase.get("frozen_backbone", False))
        )
        for phase in phases_raw
    )
    
    config = Config(
        model=ModelConfig(
            name=_value(model, "name", "model"),
            pretrained=bool(_value(model, "pretrained", "model")),
            num_classes=_value(model, "num_classes", "model"),
            drop_rate=_value(model, "drop_rate", "model"),
            drop_path_rate=_value(model, "drop_path_rate", "model"),
            imagenet_head=model.get("imagenet_head", False),
        ),
        paths=PathsConfig(
            data=Path(str(_value(paths, "data", "paths"))),
            output=Path(str(_value(paths, "output", "paths"))),
        ),
        data=DataConfig(
            num_workers=_value(data, "num_workers", "data"),
            pin_memory=bool(_value(data, "pin_memory", "data")),
            split_seed=data.get("split_seed", _value(training, "seed", "training")),
            manifest=Path(data.get("manifest", "manifests/train.csv")),
        ),
        training=TrainingConfig(
            seed=_value(training, "seed", "training"),
            effective_batch_size=_value(training, "effective_batch_size", "training"),
            classifier_peak_lr=_value(training, "classifier_peak_lr", "training"),
            weight_decay=_value(training, "weight_decay", "training"),
            backbone_weight_decay=training.get("backbone_weight_decay", _value(training, "weight_decay", "training")),
            l2_sp=training.get("l2_sp", 0.0),
            label_smoothing=_value(training, "label_smoothing", "training"),
            ema_decay=_value(training, "ema_decay", "training"),
            grad_clip=_value(training, "grad_clip", "training"),
            precision=str(_value(training, "precision", "training")),
            early_stopping_patience=_value(
                training, "early_stopping_patience", "training"
            ),
            checkpoint_metric=str(_value(training, "checkpoint_metric", "training")),
        ),
        mixing=MixingConfig(
            probability=_value(mixing, "probability", "mixing"),
            mixup_alpha=_value(mixing, "mixup_alpha", "mixing"),
            cutmix_alpha=_value(mixing, "cutmix_alpha", "mixing"),
        ),
        augmentation=AugmentationConfig(
            crop_scale_min=_value(augmentation, "crop_scale_min", "augmentation"),
            crop_scale_max=_value(augmentation, "crop_scale_max", "augmentation"),
            horizontal_flip_p=_value(augmentation, "horizontal_flip_p", "augmentation"),
            color_jitter=_value(augmentation, "color_jitter", "augmentation"),
            randaugment_num_ops=_value(
                augmentation, "randaugment_num_ops", "augmentation"
            ),
            randaugment_magnitude=_value(
                augmentation, "randaugment_magnitude", "augmentation"
            ),
            random_erasing_p=_value(augmentation, "random_erasing_p", "augmentation"),
        ),
        evaluation=EvaluationConfig(
            image_size=_value(evaluation, "image_size", "evaluation"),
            crop_mode=evaluation.get("crop_mode", "center"),
        ),
        phases=phases,
    )
    _validate(config)
    return config
