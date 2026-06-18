"""Evaluate YOLO with tiled inference for small-object recall checks."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.common.logging_utils import configure_logging
from src.inference.postprocess import non_max_suppression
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


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _load_dataset(data_yaml: str, split: str) -> tuple[list[Path], Path, dict[int, str]]:
    runtime_data_yaml = normalize_dataset_yaml(data_yaml)
    cfg = yaml.safe_load(Path(runtime_data_yaml).read_text(encoding="utf-8")) or {}
    dataset_root = Path(cfg.get("path", "."))
    split_value = cfg.get(split)
    if split_value is None:
        raise KeyError(f"Split {split!r} not found in {runtime_data_yaml}")

    split_path = Path(split_value)
    if not split_path.is_absolute():
        split_path = dataset_root / split_path

    if split_path.is_file():
        image_paths = [
            Path(line.strip())
            for line in split_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        image_paths = sorted(
            path for path in split_path.rglob("*") if path.suffix.lower() in _IMAGE_SUFFIXES
        )

    raw_names = cfg.get("names", {})
    if isinstance(raw_names, dict):
        class_names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        class_names = {idx: str(name) for idx, name in enumerate(raw_names)}

    return image_paths, dataset_root, class_names


def _label_path_for_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    if "images" not in parts:
        raise ValueError(f"Could not infer label path for image outside images/: {image_path}")
    image_index = parts.index("images")
    parts[image_index] = "labels"
    return Path(*parts).with_suffix(".txt")


def _read_labels(label_path: Path, image_w: int, image_h: int) -> list[tuple[int, np.ndarray]]:
    labels: list[tuple[int, np.ndarray]] = []
    if not label_path.exists():
        return labels

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            class_id = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            continue

        cx = x * image_w
        cy = y * image_h
        bw = w * image_w
        bh = h * image_h
        labels.append(
            (
                class_id,
                np.array(
                    [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0],
                    dtype=np.float32,
                ),
            )
        )
    return labels


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]

    starts = list(range(0, length - tile_size + 1, stride))
    final = length - tile_size
    if starts[-1] != final:
        starts.append(final)
    return starts


def _iter_tiles(
    image: np.ndarray,
    tile_size: int,
    overlap: float,
) -> list[tuple[np.ndarray, int, int]]:
    h, w = image.shape[:2]
    tile_w = min(tile_size, w)
    tile_h = min(tile_size, h)
    stride = max(1, int(round(tile_size * (1.0 - overlap))))

    tiles: list[tuple[np.ndarray, int, int]] = []
    for y in _tile_starts(h, tile_h, stride):
        for x in _tile_starts(w, tile_w, stride):
            tiles.append((image[y : y + tile_h, x : x + tile_w], x, y))
    return tiles


def _class_ids_from_names(raw: str, class_names: dict[int, str]) -> list[int] | None:
    value = raw.strip()
    if not value or value.lower() == "none":
        return []
    if value.lower() == "all":
        return None

    name_to_id = {name.lower(): class_id for class_id, name in class_names.items()}
    class_ids: list[int] = []
    for token in value.split(","):
        item = token.strip()
        if not item:
            continue
        if item.isdigit():
            class_ids.append(int(item))
        else:
            key = item.lower()
            if key not in name_to_id:
                raise ValueError(f"Unknown class name {item!r}; known classes={class_names}")
            class_ids.append(name_to_id[key])
    return sorted(set(class_ids))


def _predictions_from_results(results, x_offset: int, y_offset: int, image_w: int, image_h: int) -> list[list[float]]:
    predictions: list[list[float]] = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
            score = float(box.conf.item())
            class_id = int(box.cls.item())
            predictions.append(
                [
                    max(0.0, min(image_w - 1.0, x1 + x_offset)),
                    max(0.0, min(image_h - 1.0, y1 + y_offset)),
                    max(0.0, min(image_w - 1.0, x2 + x_offset)),
                    max(0.0, min(image_h - 1.0, y2 + y_offset)),
                    score,
                    float(class_id),
                ]
            )
    return predictions


def _predict_image(
    model,
    image: np.ndarray,
    imgsz: int,
    conf: float,
    model_iou: float,
    merge_iou: float,
    tile_size: int,
    overlap: float,
    max_det: int,
    device: str,
    tile_class_ids: list[int] | None,
    full_class_ids: list[int],
    tile_batch_size: int,
    half: bool,
    include_full: bool,
) -> np.ndarray:
    image_h, image_w = image.shape[:2]
    predictions: list[list[float]] = []

    if include_full:
        full_results = model.predict(
            source=image,
            imgsz=imgsz,
            conf=conf,
            iou=model_iou,
            max_det=max_det,
            device=device,
            classes=full_class_ids,
            half=half,
            verbose=False,
        )
        predictions.extend(_predictions_from_results(full_results, 0, 0, image_w, image_h))

    if tile_class_ids != []:
        tile_batch = _iter_tiles(image, tile_size=tile_size, overlap=overlap)
        for start in range(0, len(tile_batch), tile_batch_size):
            chunk = tile_batch[start : start + tile_batch_size]
            tile_images = [tile for tile, _, _ in chunk]
            tile_results = model.predict(
                source=tile_images,
                imgsz=imgsz,
                conf=conf,
                iou=model_iou,
                max_det=max_det,
                device=device,
                classes=tile_class_ids,
                half=half,
                verbose=False,
            )
            for result, (_, x_offset, y_offset) in zip(tile_results, chunk):
                predictions.extend(
                    _predictions_from_results([result], x_offset, y_offset, image_w, image_h)
                )

    if not predictions:
        return np.empty((0, 6), dtype=np.float32)

    merged = non_max_suppression(np.array(predictions, dtype=np.float32), iou_threshold=merge_iou)
    return merged


def _iou_matrix(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    if pred_boxes.size == 0 or gt_boxes.size == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float32)

    x1 = np.maximum(pred_boxes[:, None, 0], gt_boxes[None, :, 0])
    y1 = np.maximum(pred_boxes[:, None, 1], gt_boxes[None, :, 1])
    x2 = np.minimum(pred_boxes[:, None, 2], gt_boxes[None, :, 2])
    y2 = np.minimum(pred_boxes[:, None, 3], gt_boxes[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    pred_area = np.maximum(0.0, pred_boxes[:, 2] - pred_boxes[:, 0]) * np.maximum(
        0.0, pred_boxes[:, 3] - pred_boxes[:, 1]
    )
    gt_area = np.maximum(0.0, gt_boxes[:, 2] - gt_boxes[:, 0]) * np.maximum(
        0.0, gt_boxes[:, 3] - gt_boxes[:, 1]
    )
    union = pred_area[:, None] + gt_area[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def _ap_from_pr(recall: np.ndarray, precision: np.ndarray) -> float:
    if recall.size == 0:
        return 0.0
    recall_points = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for point in recall_points:
        mask = recall >= point
        ap += float(np.max(precision[mask])) if np.any(mask) else 0.0
    return ap / len(recall_points)


def _evaluate_class(
    predictions: list[tuple[int, float, np.ndarray]],
    ground_truth: dict[int, list[np.ndarray]],
    iou_threshold: float,
) -> tuple[float, float, float, float]:
    total_gt = sum(len(boxes) for boxes in ground_truth.values())
    if total_gt == 0:
        return 0.0, 0.0, 0.0, 0.0

    predictions = sorted(predictions, key=lambda item: item[1], reverse=True)
    matched = {image_id: np.zeros(len(boxes), dtype=bool) for image_id, boxes in ground_truth.items()}

    tp = np.zeros(len(predictions), dtype=np.float32)
    fp = np.zeros(len(predictions), dtype=np.float32)

    for idx, (image_id, _score, pred_box) in enumerate(predictions):
        gt_boxes = ground_truth.get(image_id, [])
        if not gt_boxes:
            fp[idx] = 1.0
            continue

        gt_array = np.stack(gt_boxes).astype(np.float32)
        ious = _iou_matrix(np.expand_dims(pred_box.astype(np.float32), axis=0), gt_array)[0]
        best_idx = int(np.argmax(ious))
        if ious[best_idx] >= iou_threshold and not matched[image_id][best_idx]:
            tp[idx] = 1.0
            matched[image_id][best_idx] = True
        else:
            fp[idx] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / max(total_gt, 1)
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    ap = _ap_from_pr(recall, precision)

    if precision.size == 0:
        return 0.0, 0.0, ap, 0.0

    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    best_idx = int(np.argmax(f1))
    best_score = predictions[best_idx][1] if predictions else 0.0
    return float(precision[best_idx]), float(recall[best_idx]), float(ap), float(best_score)


def _compute_metrics(
    predictions_by_class: dict[int, list[tuple[int, float, np.ndarray]]],
    ground_truth_by_class: dict[int, dict[int, list[np.ndarray]]],
    class_names: dict[int, str],
) -> dict:
    thresholds = [round(x, 2) for x in np.arange(0.5, 1.0, 0.05)]
    per_class: dict[str, dict[str, float]] = {}
    p_values: list[float] = []
    r_values: list[float] = []
    ap50_values: list[float] = []
    ap5095_values: list[float] = []

    for class_id in sorted(class_names):
        predictions = predictions_by_class.get(class_id, [])
        ground_truth = ground_truth_by_class.get(class_id, {})
        p50, r50, ap50, best_conf = _evaluate_class(predictions, ground_truth, iou_threshold=0.5)
        aps = [
            _evaluate_class(predictions, ground_truth, iou_threshold=threshold)[2]
            for threshold in thresholds
        ]
        ap5095 = float(np.mean(aps)) if aps else 0.0

        per_class[class_names[class_id]] = {
            "precision": p50,
            "recall": r50,
            "map50": ap50,
            "map50_95": ap5095,
            "best_conf": best_conf,
            "num_predictions": len(predictions),
            "num_ground_truth": sum(len(boxes) for boxes in ground_truth.values()),
        }
        p_values.append(p50)
        r_values.append(r50)
        ap50_values.append(ap50)
        ap5095_values.append(ap5095)

    return {
        "metrics": {
            "precision": float(np.mean(p_values)) if p_values else 0.0,
            "recall": float(np.mean(r_values)) if r_values else 0.0,
            "map50": float(np.mean(ap50_values)) if ap50_values else 0.0,
            "map50_95": float(np.mean(ap5095_values)) if ap5095_values else 0.0,
        },
        "per_class_detailed": per_class,
    }


def evaluate_tiled(
    model_path: str,
    data_yaml: str,
    split: str,
    imgsz: int,
    tile_size: int,
    overlap: float,
    conf: float,
    model_iou: float,
    merge_iou: float,
    max_det: int,
    device: str,
    tile_classes: str,
    include_full: bool,
    max_images: int | None,
    sample_seed: int,
    tile_batch_size: int,
    half: bool,
) -> dict:
    if YOLO is None:
        raise ImportError("ultralytics is required to run tiled evaluation")

    image_paths, _dataset_root, class_names = _load_dataset(data_yaml, split)
    if max_images is not None:
        rng = random.Random(sample_seed)
        image_paths = rng.sample(image_paths, k=min(max_images, len(image_paths)))
    tile_class_ids = _class_ids_from_names(tile_classes, class_names)
    full_class_ids = sorted(class_names)

    model = YOLO(model_path)
    predictions_by_class: dict[int, list[tuple[int, float, np.ndarray]]] = defaultdict(list)
    ground_truth_by_class: dict[int, dict[int, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))

    for image_id, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path))
        if image is None:
            LOGGER.warning("Skipping unreadable image: %s", image_path)
            continue

        image_h, image_w = image.shape[:2]
        labels = _read_labels(_label_path_for_image(image_path), image_w=image_w, image_h=image_h)
        for class_id, box in labels:
            ground_truth_by_class[class_id][image_id].append(box)

        predictions = _predict_image(
            model=model,
            image=image,
            imgsz=imgsz,
            conf=conf,
            model_iou=model_iou,
            merge_iou=merge_iou,
            tile_size=tile_size,
            overlap=overlap,
            max_det=max_det,
            device=device,
            tile_class_ids=tile_class_ids,
            full_class_ids=full_class_ids,
            tile_batch_size=tile_batch_size,
            half=half,
            include_full=include_full,
        )
        for row in predictions:
            class_id = int(row[5])
            predictions_by_class[class_id].append((image_id, float(row[4]), row[:4].astype(np.float32)))

        if (image_id + 1) % 100 == 0:
            LOGGER.info("Processed %d/%d images", image_id + 1, len(image_paths))

    metrics = _compute_metrics(predictions_by_class, ground_truth_by_class, class_names)
    metrics.update(
        {
            "model_path": model_path,
            "data_yaml": data_yaml,
            "split": split,
            "imgsz": imgsz,
            "tile_size": tile_size,
            "overlap": overlap,
            "conf": conf,
            "model_iou": model_iou,
            "merge_iou": merge_iou,
            "tile_classes": tile_classes,
            "include_full": include_full,
            "num_images": len(image_paths),
            "sample_seed": sample_seed,
            "tile_batch_size": tile_batch_size,
            "half": half,
        }
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO with tiled inference")
    parser.add_argument("--model", required=True, help="Path to .pt weights")
    parser.add_argument("--data", default="configs/soccana_ball_focus_best.yaml", help="Dataset YAML")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Split to evaluate")
    parser.add_argument("--imgsz", type=int, default=960, help="YOLO inference image size")
    parser.add_argument("--tile-size", type=int, default=640, help="Tile size in source-image pixels")
    parser.add_argument("--overlap", type=float, default=0.35, help="Tile overlap fraction")
    parser.add_argument("--conf", type=float, default=0.001, help="Low confidence floor for AP curves")
    parser.add_argument("--model-iou", type=float, default=0.7, help="Ultralytics per-tile NMS IoU")
    parser.add_argument("--merge-iou", type=float, default=0.5, help="Global merge NMS IoU")
    parser.add_argument("--max-det", type=int, default=300, help="Maximum detections per full image/tile")
    parser.add_argument("--device", default="0", help="Inference device")
    parser.add_argument("--tile-batch-size", type=int, default=4, help="Tiles per model.predict call")
    parser.add_argument("--half", action="store_true", help="Use FP16 inference when supported")
    parser.add_argument(
        "--tile-classes",
        default="Ball",
        help="Comma-separated classes to add from tiles; use 'all' for all classes or 'none' to disable",
    )
    parser.add_argument("--no-full", action="store_true", help="Disable full-frame predictions")
    parser.add_argument("--max-images", type=int, default=None, help="Optional quick-test image limit")
    parser.add_argument("--sample-seed", type=int, default=42, help="Random seed for --max-images")
    parser.add_argument("--output", default="outputs/evaluation/tiled_metrics.json")
    args = parser.parse_args()

    configure_logging()
    metrics = evaluate_tiled(
        model_path=args.model,
        data_yaml=args.data,
        split=args.split,
        imgsz=args.imgsz,
        tile_size=args.tile_size,
        overlap=args.overlap,
        conf=args.conf,
        model_iou=args.model_iou,
        merge_iou=args.merge_iou,
        max_det=args.max_det,
        device=args.device,
        tile_classes=args.tile_classes,
        include_full=not args.no_full,
        max_images=args.max_images,
        sample_seed=args.sample_seed,
        tile_batch_size=args.tile_batch_size,
        half=args.half,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    LOGGER.info("Tiled evaluation metrics written to %s", output_path)
    LOGGER.info("Overall metrics: %s", metrics["metrics"])
    for class_name, values in metrics["per_class_detailed"].items():
        LOGGER.info("%s metrics: %s", class_name, values)


if __name__ == "__main__":
    main()
