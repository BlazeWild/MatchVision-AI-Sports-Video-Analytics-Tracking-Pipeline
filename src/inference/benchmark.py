"""Benchmark end-to-end pipeline latency and FPS."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from src.common.logging_utils import configure_logging
from src.common.settings import load_app_config
from src.pipeline.engine import MatchVisionEngine

LOGGER = logging.getLogger(__name__)


def _parse_source(source: str):
    return int(source) if source.isdigit() else source


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.array(values, dtype=np.float32)
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MatchVision pipeline")
    parser.add_argument("--config", default="configs/inference.yaml", help="App config path")
    parser.add_argument("--zones", default="configs/zones.yaml", help="Zones config path")
    parser.add_argument("--source", default="0", help="Video source")
    parser.add_argument("--frames", type=int, default=300, help="Number of frames to benchmark")
    parser.add_argument("--output", default="outputs/benchmark_results/latest.json", help="Output JSON path")
    args = parser.parse_args()

    config = load_app_config(args.config)
    configure_logging(config.logging_level)

    engine = MatchVisionEngine(config, zones_path=args.zones)
    cap = cv2.VideoCapture(_parse_source(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")

    timings_by_key: dict[str, list[float]] = {}
    total_frames = 0

    while total_frames < args.frames:
        ok, frame = cap.read()
        if not ok:
            break

        video_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        _, result = engine.process_frame(frame, frame_index=total_frames, video_time=video_time)

        for key, value in result["timings"].items():
            timings_by_key.setdefault(key, []).append(float(value))

        total_frames += 1

    cap.release()

    summary = {key: summarize(values) for key, values in timings_by_key.items()}
    fps_values = [1000.0 / ms for ms in timings_by_key.get("total_ms", []) if ms > 0]
    summary["fps"] = summarize(fps_values)
    summary["frames_processed"] = total_frames

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("Benchmark completed frames=%d output=%s", total_frames, output_path)


if __name__ == "__main__":
    main()
