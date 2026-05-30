"""Fallback detector for dry-runs when no model is available."""

from __future__ import annotations

import logging

from src.common.schemas import Detection

LOGGER = logging.getLogger(__name__)


class MockDetector:
    def infer(self, frame) -> tuple[list[Detection], dict[str, float]]:
        LOGGER.debug("Mock detector in use; returning no detections")
        return [], {"preprocess_ms": 0.0, "inference_ms": 0.0, "postprocess_ms": 0.0, "total_ms": 0.0}
