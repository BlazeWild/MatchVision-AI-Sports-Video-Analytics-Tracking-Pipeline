"""Video-file processing helpers for stream-like MatchVision runs."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import cv2

from src.pipeline.engine import MatchVisionEngine

LOGGER = logging.getLogger(__name__)


def process_video_file(
    engine: MatchVisionEngine,
    source: str | int,
    output_path: str | Path,
    max_frames: int = 0,
    simulate_realtime: bool = False,
    progress_interval: int = 100,
) -> dict[str, Any]:
    """Process a camera/video source sequentially and save an annotated MP4."""

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source: {source}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    output_fps = source_fps if source_fps > 1.0 else 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    writer = None
    processed = 0
    total_events = 0
    total_detections = 0
    total_tracks = 0
    latency_values: list[float] = []
    started_at = time.perf_counter()

    LOGGER.info(
        "Starting video processing source=%s output=%s source_fps=%.2f max_frames=%d",
        source,
        output_path,
        output_fps,
        max_frames,
    )

    try:
        while True:
            loop_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break

            video_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if video_time <= 0.0 and output_fps > 0:
                video_time = processed / output_fps

            annotated, result = engine.process_frame(
                frame,
                frame_index=processed,
                video_time=video_time,
            )

            if writer is None:
                h, w = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    output_fps,
                    (w, h),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Failed to open output writer: {output_path}")

            writer.write(annotated)
            processed += 1
            total_events += len(result["events"])
            total_detections += len(result["detections"])
            total_tracks += len(result["tracks"])
            latency_values.append(float(result["timings"]["total_ms"]))

            if progress_interval and processed % progress_interval == 0:
                LOGGER.info(
                    "Progress frames=%d/%s avg_latency_ms=%.1f events=%d",
                    processed,
                    frame_count or "?",
                    sum(latency_values) / len(latency_values),
                    total_events,
                )

            if max_frames and processed >= max_frames:
                break

            if simulate_realtime and output_fps > 0:
                frame_period = 1.0 / output_fps
                elapsed = time.perf_counter() - loop_start
                if elapsed < frame_period:
                    time.sleep(frame_period - elapsed)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    elapsed_total = time.perf_counter() - started_at
    avg_latency = sum(latency_values) / len(latency_values) if latency_values else 0.0
    return {
        "source": str(source),
        "output_path": str(output_path),
        "source_fps": output_fps,
        "source_frame_count": frame_count,
        "frames_processed": processed,
        "processing_seconds": elapsed_total,
        "effective_fps": processed / elapsed_total if elapsed_total > 0 else 0.0,
        "avg_latency_ms": avg_latency,
        "total_events": total_events,
        "avg_detections_per_frame": total_detections / processed if processed else 0.0,
        "avg_tracks_per_frame": total_tracks / processed if processed else 0.0,
    }
