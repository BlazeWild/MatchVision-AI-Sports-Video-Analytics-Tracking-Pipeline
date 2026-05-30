"""ONNX Runtime detector adapter."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.common.schemas import Detection
from src.inference.postprocess import decode_predictions
from src.inference.preprocess import preprocess_frame

LOGGER = logging.getLogger(__name__)


class ONNXDetector:
    def __init__(
        self,
        model_path: str,
        class_names: list[str],
        conf_thresholds: dict[str, float],
        iou_threshold: float,
        input_size: int = 640,
        providers: list[str] | None = None,
    ) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"ONNX model not found: {path}")

        providers = providers or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]

        self.class_names = class_names
        self.conf_thresholds = conf_thresholds
        self.iou_threshold = iou_threshold
        self.input_size = input_size

        LOGGER.info(
            "Loaded ONNX model=%s providers=%s input=%s outputs=%s",
            path,
            providers,
            self.input_name,
            self.output_names,
        )

    def infer(self, frame: np.ndarray) -> tuple[list[Detection], dict[str, float]]:
        timings: dict[str, float] = {}

        start = time.perf_counter()
        tensor, meta = preprocess_frame(frame, self.input_size)
        timings["preprocess_ms"] = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        timings["inference_ms"] = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        raw = outputs[0] if outputs else np.empty((0,))
        detections = decode_predictions(
            raw_output=raw,
            class_names=self.class_names,
            conf_thresholds=self.conf_thresholds,
            iou_threshold=self.iou_threshold,
            preprocess_meta=meta,
        )
        timings["postprocess_ms"] = (time.perf_counter() - start) * 1000.0
        timings["total_ms"] = sum(timings.values())
        return detections, timings
