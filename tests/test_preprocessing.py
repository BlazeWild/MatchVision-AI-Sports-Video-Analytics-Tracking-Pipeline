from __future__ import annotations

import numpy as np

from src.inference.preprocess import preprocess_frame


def test_preprocess_frame_shape_and_range():
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    tensor, meta = preprocess_frame(frame, input_size=640)

    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= 1.0
    assert 0.0 <= float(tensor.max()) <= 1.0

    assert meta.original_shape == (480, 640)
    assert meta.resized_shape == (640, 640)
