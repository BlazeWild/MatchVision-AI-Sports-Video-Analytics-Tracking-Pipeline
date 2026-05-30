from __future__ import annotations

import numpy as np

from src.inference.postprocess import decode_predictions, non_max_suppression
from src.inference.preprocess import PreprocessMetadata


def test_non_max_suppression_removes_overlaps():
    preds = np.array(
        [
            [10, 10, 100, 100, 0.95, 0],
            [12, 12, 98, 98, 0.90, 0],
            [200, 200, 260, 260, 0.70, 1],
        ],
        dtype=np.float32,
    )

    kept = non_max_suppression(preds, iou_threshold=0.5)
    assert kept.shape[0] == 2


def test_decode_predictions_supports_xyxy_cls_layout():
    raw = np.array(
        [
            [100, 100, 200, 200, 0.90, 0],
            [250, 250, 300, 300, 0.80, 3],
        ],
        dtype=np.float32,
    )

    meta = PreprocessMetadata(
        original_shape=(640, 640),
        resized_shape=(640, 640),
        ratio=(1.0, 1.0),
        pad=(0.0, 0.0),
    )
    detections = decode_predictions(
        raw_output=raw,
        class_names=["player", "goalkeeper", "referee", "ball"],
        conf_thresholds={"player": 0.3, "goalkeeper": 0.3, "referee": 0.3, "ball": 0.1},
        iou_threshold=0.45,
        preprocess_meta=meta,
    )

    assert len(detections) == 2
    assert detections[0].label in {"player", "ball"}
