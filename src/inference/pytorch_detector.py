"""PyTorch detector adapter powered by Ultralytics YOLO."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from src.common.schemas import BoundingBox, Detection

LOGGER = logging.getLogger(__name__)

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover - dependency optional for tests
    YOLO = None


class PyTorchDetector:
    def __init__(self, model_path: str, conf_thresholds: dict[str, float], device: str = "cpu") -> None:
        if YOLO is None:
            raise ImportError("ultralytics is required for PyTorch inference")
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model path not found: {model_path}")

        self.model = YOLO(model_path)
        self.device = device
        self.conf_thresholds = conf_thresholds
        LOGGER.info("Loaded PyTorch model from %s on device=%s", model_path, device)

    def infer(self, frame) -> tuple[list[Detection], float]:
        start = time.perf_counter()
        results = self.model.predict(frame, verbose=False, device=self.device)[0]

        detections: list[Detection] = []
        names = results.names
        for box in results.boxes:
            class_id = int(box.cls.item())
            label = names[class_id]
            confidence = float(box.conf.item())
            threshold = self.conf_thresholds.get(label, 0.25)
            if confidence < threshold:
                continue

            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
            detections.append(
                Detection(
                    label=label,
                    confidence=confidence,
                    class_id=class_id,
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                )
            )

        latency_ms = (time.perf_counter() - start) * 1000.0
        return detections, latency_ms
