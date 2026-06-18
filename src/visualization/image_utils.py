"""Small OpenCV presentation helpers shared by inference and the dashboard."""

from __future__ import annotations

import cv2
import numpy as np


def letterbox(image: np.ndarray, width: int, height: int) -> np.ndarray:
    src_h, src_w = image.shape[:2]
    scale = min(width / src_w, height / src_h)
    dst_w = max(1, int(round(src_w * scale)))
    dst_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(image, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), (18, 24, 20), dtype=np.uint8)
    x0 = (width - dst_w) // 2
    y0 = (height - dst_h) // 2
    canvas[y0 : y0 + dst_h, x0 : x0 + dst_w] = resized
    return canvas
