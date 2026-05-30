"""Evaluate YOLO model and save metrics snapshot."""

from __future__ import annotations

import argparse
import json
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
except ImportError:  # pragma: no cover
    YOLO = None


def evaluate(model_path: str, data_yaml: str, imgsz: int, device: str, batch: int, split: str) -> dict:
    if YOLO is None:
        raise ImportError("ultralytics is required to run evaluation")

    model = YOLO(model_path)
    runtime_data_yaml = normalize_dataset_yaml(data_yaml)
    results = model.val(
        data=str(runtime_data_yaml),
        imgsz=imgsz,
        device=device,
        batch=batch,
        split=split,
        plots=False,
        verbose=True,
    )
    data_cfg = yaml.safe_load(Path(runtime_data_yaml).read_text(encoding="utf-8")) or {}
    raw_names = data_cfg.get("names", {})
    if isinstance(raw_names, dict):
        class_names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        class_names = {idx: str(name) for idx, name in enumerate(raw_names)}

    per_class_map50_95_by_id = {
        int(i): float(v) for i, v in enumerate(getattr(results.box, "maps", []))
    }
    per_class_map50_95 = {
        class_names.get(class_id, str(class_id)): score
        for class_id, score in per_class_map50_95_by_id.items()
    }

    per_class_detailed: dict[str, dict[str, float]] = {}
    for class_id in sorted(class_names):
        p, r, ap50, ap50_95 = results.box.class_result(class_id)
        per_class_detailed[class_names[class_id]] = {
            "precision": float(p),
            "recall": float(r),
            "map50": float(ap50),
            "map50_95": float(ap50_95),
        }

    metrics = {
        "model_path": model_path,
        "data_yaml": str(runtime_data_yaml),
        "device": device,
        "batch": batch,
        "split": split,
        "metrics": {
            "map50": float(results.box.map50),
            "map50_95": float(results.box.map),
            "precision": float(results.box.mp),
            "recall": float(results.box.mr),
        },
        "per_class_map50_95": per_class_map50_95,
        "per_class_map50_95_by_id": per_class_map50_95_by_id,
        "per_class_detailed": per_class_detailed,
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLO model")
    parser.add_argument("--model", required=True, help="Path to .pt weights")
    parser.add_argument("--data", default="configs/soccernet.yaml", help="Dataset yaml path")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--device", default="0", help="Validation device, e.g. '0' or 'cpu'")
    parser.add_argument("--batch", type=int, default=16, help="Validation batch size")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"], help="Split to evaluate")
    parser.add_argument("--output", default="outputs/evaluation/metrics.json", help="Output metrics JSON")
    args = parser.parse_args()

    configure_logging()
    metrics = evaluate(args.model, args.data, args.imgsz, args.device, args.batch, args.split)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    LOGGER.info("Evaluation metrics written to %s", output_path)


if __name__ == "__main__":
    main()
