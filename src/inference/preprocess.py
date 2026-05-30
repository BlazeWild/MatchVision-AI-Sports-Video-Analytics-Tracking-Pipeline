"""Frame preprocessing utilities for detection inference."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class PreprocessMetadata:
    original_shape: tuple[int, int]
    resized_shape: tuple[int, int]
    ratio: tuple[float, float]
    pad: tuple[float, float]


def letterbox(
    image: np.ndarray,
    new_shape: tuple[int, int] | int = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
    """Resize image with unchanged aspect ratio using padding."""
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    shape = image.shape[:2]  # (h, w)
    scale = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * scale)), int(round(shape[0] * scale)))

    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    ratio = (scale, scale)
    pad = (dw, dh)
    return image, ratio, pad


def preprocess_frame(
    frame: np.ndarray,
    input_size: int,
) -> tuple[np.ndarray, PreprocessMetadata]:
    """Convert BGR frame into model tensor expected by YOLO ONNX export."""
    image, ratio, pad = letterbox(frame, (input_size, input_size))
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1).astype(np.float32)
    tensor /= 255.0
    tensor = np.expand_dims(tensor, axis=0)

    metadata = PreprocessMetadata(
        original_shape=frame.shape[:2],
        resized_shape=image.shape[:2],
        ratio=ratio,
        pad=pad,
    )
    return tensor, metadata
