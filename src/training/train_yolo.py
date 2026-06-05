"""YOLOv8 training launcher for MatchVision datasets."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import yaml

from src.common.logging_utils import configure_logging
from src.training.dataset_utils import normalize_dataset_yaml

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "outputs/.mplconfig"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "outputs/.ultralytics"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover - optional dependency in CI/tests
    YOLO = None

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency in CI/tests
    torch = None


def _build_per_class_epoch_logger(target_class_names: set[str]):
    def _callback(trainer) -> None:
        validator = getattr(trainer, "validator", None)
        metrics = getattr(validator, "metrics", None)
        box = getattr(metrics, "box", None)
        if box is None or not hasattr(box, "class_result"):
            return

        raw_names = getattr(trainer, "data", {}).get("names", {})
        if isinstance(raw_names, dict):
            class_names = {int(k): str(v) for k, v in raw_names.items()}
        else:
            class_names = {idx: str(name) for idx, name in enumerate(raw_names)}

        epoch_idx = int(getattr(trainer, "epoch", 0)) + 1
        for class_id in sorted(class_names):
            class_name = class_names[class_id]
            if class_name.lower() not in target_class_names:
                continue
            try:
                p, r, ap50, _ = box.class_result(class_id)
            except Exception:
                continue
            LOGGER.info(
                "Epoch %d class=%s P=%.4f R=%.4f mAP50=%.4f",
                epoch_idx,
                class_name,
                float(p),
                float(r),
                float(ap50),
            )

    return _callback


def load_training_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_device(device: str, allow_cpu_fallback: bool = False) -> str:
    """Resolve device, optionally falling back to CPU if CUDA is unavailable."""
    normalized = str(device).strip().lower()
    if normalized == "cpu":
        return "cpu"

    if torch is None:
        LOGGER.warning("PyTorch not available for CUDA check, using device=%s", device)
        return device

    if torch.cuda.is_available():
        return device

    if allow_cpu_fallback:
        LOGGER.warning(
            "Requested device=%s but CUDA is unavailable. Falling back to device=cpu.",
            device,
        )
        return "cpu"

    raise RuntimeError(
        "CUDA requested but unavailable to PyTorch. "
        "Run `nvidia-smi` and `.venv/bin/python -c \"import torch; "
        "print(torch.cuda.is_available(), torch.cuda.device_count())\"` "
        "and fix NVIDIA driver/runtime first. "
        "If you intentionally want CPU training, set "
        "`common.allow_cpu_fallback: true` or `common.device: \"cpu\"`."
    )


def train(config: dict) -> None:
    if YOLO is None:
        raise ImportError("ultralytics is required to run training")

    models = config.get("models", ["yolov8n.pt", "yolov8s.pt"])
    common = config.get("common", {})

    data_yaml = common.get("data", "configs/soccernet.yaml")
    runtime_data_yaml = normalize_dataset_yaml(data_yaml)
    epochs = int(common.get("epochs", 80))
    imgsz = int(common.get("imgsz", 640))
    batch = int(common.get("batch", 16))
    patience = int(common.get("patience", 15))
    allow_cpu_fallback = bool(common.get("allow_cpu_fallback", False))
    device = resolve_device(str(common.get("device", "0")), allow_cpu_fallback=allow_cpu_fallback)
    workers = int(common.get("workers", 8))
    cache = common.get("cache", False)
    fraction = float(common.get("fraction", 1.0))
    train_overrides = common.get("train_overrides", {})
    class_weights = common.get("class_weights")
    project = common.get("project", "outputs/training_runs")

    Path(project).mkdir(parents=True, exist_ok=True)

    trainer_cls = None
    if class_weights is not None:
        if not isinstance(class_weights, list) or not class_weights:
            raise ValueError("common.class_weights must be a non-empty list of floats.")
        from src.training.class_weighted_trainer import ClassWeightedDetectionTrainer

        ClassWeightedDetectionTrainer.CLASS_WEIGHTS = [float(x) for x in class_weights]
        trainer_cls = ClassWeightedDetectionTrainer
        LOGGER.info("Enabled class-weighted loss with class_weights=%s", class_weights)

    for model_name in models:
        LOGGER.info("Training model=%s data=%s", model_name, runtime_data_yaml)
        model = YOLO(model_name)
        model.add_callback("on_fit_epoch_end", _build_per_class_epoch_logger({"player", "ball", "referee"}))
        model.train(
            data=str(runtime_data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=patience,
            device=device,
            workers=workers,
            cache=cache,
            fraction=fraction,
            project=project,
            name=Path(model_name).stem,
            verbose=True,
            trainer=trainer_cls,
            **train_overrides,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO models for MatchVision")
    parser.add_argument("--config", default="configs/training.yaml", help="Training config YAML")
    args = parser.parse_args()

    configure_logging()
    config = load_training_config(Path(args.config))
    train(config)


if __name__ == "__main__":
    main()
