"""Postprocessing for detection predictions."""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np

from src.common.schemas import BoundingBox, Detection
from src.inference.preprocess import PreprocessMetadata

LOGGER = logging.getLogger(__name__)


def iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])

    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def non_max_suppression(predictions: np.ndarray, iou_threshold: float = 0.45) -> np.ndarray:
    """Apply class-aware NMS on predictions shaped as [N, 6]."""
    if predictions.size == 0:
        return predictions

    kept = []
    for class_id in np.unique(predictions[:, 5].astype(np.int32)):
        cls_preds = predictions[predictions[:, 5] == class_id]
        order = np.argsort(cls_preds[:, 4])[::-1]
        cls_preds = cls_preds[order]

        while len(cls_preds) > 0:
            current = cls_preds[0]
            kept.append(current)
            if len(cls_preds) == 1:
                break
            ious = np.array([iou_xyxy(current[:4], other[:4]) for other in cls_preds[1:]])
            cls_preds = cls_preds[1:][ious < iou_threshold]

    if not kept:
        return np.empty((0, 6), dtype=np.float32)

    return np.stack(kept).astype(np.float32)


def scale_boxes(predictions: np.ndarray, meta: PreprocessMetadata) -> np.ndarray:
    """Scale boxes from letterboxed image space back to original frame size."""
    if predictions.size == 0:
        return predictions

    scaled = predictions.copy()
    gain_x, gain_y = meta.ratio
    pad_x, pad_y = meta.pad

    scaled[:, [0, 2]] -= pad_x
    scaled[:, [1, 3]] -= pad_y
    scaled[:, [0, 2]] /= gain_x
    scaled[:, [1, 3]] /= gain_y

    h, w = meta.original_shape
    scaled[:, [0, 2]] = scaled[:, [0, 2]].clip(0, w - 1)
    scaled[:, [1, 3]] = scaled[:, [1, 3]].clip(0, h - 1)

    return scaled


def _is_xyxy_cls_format(row: np.ndarray, n_classes: int) -> bool:
    if row.shape[0] < 6:
        return False
    class_val = row[5]
    return float(class_val).is_integer() and 0 <= class_val < n_classes


def _to_xyxy_from_xywh(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
    return x - (w / 2.0), y - (h / 2.0), x + (w / 2.0), y + (h / 2.0)


def _parse_yolov8_raw_rows(
    rows: Iterable[np.ndarray],
    class_names: list[str],
    conf_thresholds: dict[str, float],
) -> list[list[float]]:
    parsed: list[list[float]] = []
    n_classes = len(class_names)

    for row in rows:
        if row.shape[0] < 6:
            continue

        if _is_xyxy_cls_format(row, n_classes):
            class_id = int(row[5])
            label = class_names[class_id]
            score = float(row[4])
            if score >= conf_thresholds.get(label, 0.25):
                parsed.append([row[0], row[1], row[2], row[3], score, float(class_id)])
            continue

        objectness = float(row[4])
        class_scores = row[5 : 5 + n_classes]
        if class_scores.size == 0:
            continue

        class_id = int(np.argmax(class_scores))
        cls_conf = float(class_scores[class_id])
        score = objectness * cls_conf
        label = class_names[class_id]

        if score < conf_thresholds.get(label, 0.25):
            continue

        x1, y1, x2, y2 = _to_xyxy_from_xywh(row[0], row[1], row[2], row[3])
        parsed.append([x1, y1, x2, y2, score, float(class_id)])

    return parsed


def decode_predictions(
    raw_output: np.ndarray,
    class_names: list[str],
    conf_thresholds: dict[str, float],
    iou_threshold: float,
    preprocess_meta: PreprocessMetadata,
) -> list[Detection]:
    """Decode a YOLOv8 ONNX output tensor into typed detections."""
    pred = np.squeeze(raw_output)
    if pred.ndim == 1:
        pred = np.expand_dims(pred, axis=0)

    # Handle [C, N] layout emitted by some exports (e.g., [84, 8400]).
    expected_attr_dims = {len(class_names) + 4, len(class_names) + 5}
    if pred.ndim == 2 and pred.shape[0] in expected_attr_dims and pred.shape[1] > pred.shape[0]:
        pred = pred.T

    if pred.ndim != 2:
        LOGGER.warning("Unexpected output rank after squeeze: %s", pred.shape)
        return []

    parsed_rows = _parse_yolov8_raw_rows(pred, class_names, conf_thresholds)
    if not parsed_rows:
        return []

    parsed = np.array(parsed_rows, dtype=np.float32)
    filtered = non_max_suppression(parsed, iou_threshold=iou_threshold)
    scaled = scale_boxes(filtered, preprocess_meta)

    detections: list[Detection] = []
    for row in scaled:
        class_id = int(row[5])
        label = class_names[class_id]
        detections.append(
            Detection(
                label=label,
                confidence=float(row[4]),
                class_id=class_id,
                bbox=BoundingBox(x1=float(row[0]), y1=float(row[1]), x2=float(row[2]), y2=float(row[3])),
            )
        )
    return detections
