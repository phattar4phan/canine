import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from config import Config


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _strip_prefix(state: dict[str, Any]) -> dict[str, Any]:
    return {key.removeprefix("_orig_mod."): value for key, value in state.items()}


def save_training_checkpoint(
    path: Path,
    *,
    model_state: dict[str, Any],
    ema_state: dict[str, Any],
    optimizer_state: dict[str, Any],
    scaler_state: dict[str, Any],
    epoch: int,
    phase: str,
    config: Config,
    metrics: dict[str, Any],
    classes: list[str],
    manifest_sha256: str,
) -> None:
    settings = asdict(config)
    settings["paths"] = {k: str(v) for k, v in settings["paths"].items()}
    settings["data"]["manifest"] = str(config.data.manifest)
    payload = {
        "model": _strip_prefix(model_state),
        "ema": _strip_prefix(ema_state),
        "optimizer": optimizer_state,
        "scaler": scaler_state,
        "epoch": epoch,
        "phase": phase,
        "config": settings,
        "classes": classes,
        "manifest_sha256": manifest_sha256,
        "metrics": metrics,
        "python_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
    }
    _atomic_save(payload, path)


def load_training_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    weights: str = "model",
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    if weights not in {"ema", "model"}:
        raise ValueError("weights must be 'ema' or 'model'")
    with torch.serialization.safe_globals([type(Path())]):
        payload = torch.load(path, map_location=map_location, weights_only=True)
    if model is not None:
        state = payload.get(weights, payload.get("model"))
        if not isinstance(state, dict):
            raise ValueError(f"checkpoint {path} has no {weights} weights")
        model.load_state_dict(state)
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if scaler is not None and "scaler" in payload:
        scaler.load_state_dict(payload["scaler"])
    if "python_rng_state" in payload:
        random.setstate(payload["python_rng_state"])
    if "torch_rng_state" in payload:
        torch.set_rng_state(payload["torch_rng_state"].cpu())
    return payload


def save_weights_checkpoint(
    source_path: Path, destination_path: Path, *, weights: str = "ema"
) -> None:
    if weights not in {"ema", "model"}:
        raise ValueError("weights must be 'ema' or 'model'")
    with torch.serialization.safe_globals([type(Path())]):
        payload = torch.load(source_path, map_location="cpu", weights_only=True)
    state = payload.get(weights, payload.get("model"))
    if not isinstance(state, dict):
        raise TypeError(f"checkpoint {source_path} has no {weights} weights")
    stripped = {
        "model": _strip_prefix(state),
        "epoch": payload.get("epoch"),
        "phase": payload.get("phase"),
        "metrics": payload.get("metrics", {}),
        "classes": payload.get("classes"),
        "evaluation": payload.get("config", {}).get("evaluation"),
    }
    _atomic_save(stripped, destination_path)


def load_weights(
    model: torch.nn.Module,
    path: Path,
    *,
    weights: str = "ema",
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    if weights not in {"ema", "model"}:
        raise ValueError("weights must be 'ema' or 'model'")
    with torch.serialization.safe_globals([type(Path())]):
        payload = torch.load(path, map_location=map_location, weights_only=True)
    state = payload.get(weights, payload.get("model"))
    if not isinstance(state, dict):
        raise TypeError(f"checkpoint {path} has no {weights} weights")
    model.load_state_dict(state)
    return payload
