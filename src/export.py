import json
import logging
from dataclasses import replace
from pathlib import Path

import onnxruntime as ort
import torch

from checkpoint import load_weights, save_weights_checkpoint
from config import load_config
from model import build_model, checkpoint, count_parameters

logger = logging.getLogger(__name__)
CLASSES_PATH = Path("manifests/classes.txt")

def export_onnx(model, path: Path, image_size: int) -> None:
    model.eval()
    dummy = torch.zeros(1, 3, image_size, image_size)
    torch.onnx.export(
        model,
        dummy,
        path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )

def check_parity(model, onnx_path: Path, image_size: int, *, seed: int, tolerance: float = 1e-3,) -> dict:
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(2, 3, image_size, image_size, generator=generator)
    with torch.inference_mode():
        torch_logits = model(inputs)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits = torch.from_numpy(session.run(None, {"input": inputs.numpy()})[0])
    max_abs_diff = float((torch_logits - ort_logits).abs().max())
    predictions_match = bool(
        (torch_logits.argmax(dim=1) == ort_logits.argmax(dim=1)).all()
    )
    if not predictions_match or max_abs_diff > tolerance:
        raise RuntimeError(
            f"ONNX parity failed: max_abs_diff={max_abs_diff:.3e} "
            f"predictions_match={predictions_match}"
        )
    return {
        "max_abs_diff": max_abs_diff,
        "predictions_match": predictions_match,
        "tolerance": tolerance,
    }

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    config = load_config(Path("configs/baseline.toml"))
    output_dir = config.paths.output
    output_dir.mkdir(parents=True, exist_ok=True)

    source_checkpoint = output_dir / "best.pt"
    weights_checkpoint = output_dir / "best_weights.pt"
    save_weights_checkpoint(source_checkpoint, weights_checkpoint, weights="ema")

    model = build_model(replace(config.model, pretrained=False))
    payload = load_weights(model, weights_checkpoint, weights="model", map_location="cpu")
    model.eval()
    logger.info(
        "model=%s params=%d weights=%s",
        config.model.name,
        count_parameters(model),
        weights_checkpoint,
    )

    evaluation = payload.get("evaluation") or {}
    image_size = evaluation.get("image_size", config.evaluation.image_size)
    onnx_path = output_dir / "model.onnx"
    export_onnx(model, onnx_path, image_size)

    parity = check_parity(
        model, onnx_path, image_size, seed=config.training.seed
    )
    logger.info(
        "parity max_abs_diff=%.3e predictions_match=%s",
        parity["max_abs_diff"],
        parity["predictions_match"],
    )

    mean, std, interpolation, crop_pct = checkpoint(model)
    classes = payload.get("classes")
    if classes is None and CLASSES_PATH.is_file():
        classes = CLASSES_PATH.read_text().splitlines()
        if len(classes) != config.model.num_classes:
            raise ValueError(
                f"{CLASSES_PATH} has {len(classes)} classes, "
                f"expected {config.model.num_classes}"
            )
    metadata_path = output_dir / "model.metadata.json"
    with metadata_path.open("w") as file:
        json.dump(
            {
                "source_checkpoint": str(source_checkpoint),
                "weights_checkpoint": str(weights_checkpoint),
                "onnx_path": str(onnx_path),
                "input_name": "input",
                "output_name": "logits",
                "input_shape": [1, 3, image_size, image_size],
                "mean": list(mean),
                "std": list(std),
                "interpolation": interpolation.name,
                "crop_pct": crop_pct,
                "crop_mode": evaluation.get("crop_mode", config.evaluation.crop_mode),
                "num_classes": config.model.num_classes,
                "classes": classes,
                "parity": parity,
            },
            file,
            indent=2,
        )
    logger.info("saved=%s saved=%s", onnx_path, metadata_path)

if __name__ == "__main__":
    main()
