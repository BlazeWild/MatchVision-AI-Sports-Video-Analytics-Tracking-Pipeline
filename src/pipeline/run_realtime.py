"""CLI entrypoint for real-time MatchVision processing."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2

from src.common.logging_utils import configure_logging
from src.common.settings import load_app_config
from src.pipeline.engine import MatchVisionEngine
from src.pipeline.video_processor import process_video_file

LOGGER = logging.getLogger(__name__)


def _parse_source(source: str):
    return int(source) if source.isdigit() else source


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MatchVision real-time analytics")
    parser.add_argument("--config", default="configs/inference.yaml", help="Path to inference/app config YAML")
    parser.add_argument("--zones", default="configs/zones.yaml", help="Path to zone configuration YAML")
    parser.add_argument("--source", default="0", help="Camera index, video file, or stream URL")
    parser.add_argument("--display", action="store_true", help="Render live OpenCV window")
    parser.add_argument("--save-output", default="", help="Optional output video path")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional max frame count for batch runs")
    parser.add_argument("--simulate-realtime", action="store_true", help="Throttle file sources to source FPS")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_app_config(args.config)
    configure_logging(config.logging_level)

    engine = MatchVisionEngine(app_config=config, zones_path=args.zones)
    source = _parse_source(args.source)

    if args.save_output and not args.display:
        summary = process_video_file(
            engine=engine,
            source=source,
            output_path=args.save_output,
            max_frames=args.max_frames,
            simulate_realtime=args.simulate_realtime,
        )
        LOGGER.info("Processing complete summary=%s", summary)
        return

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source: {source}")

    writer = None
    if args.save_output:
        Path(args.save_output).parent.mkdir(parents=True, exist_ok=True)

    frame_index = 0
    LOGGER.info("Starting stream processing source=%s", source)

    while True:
        ok, frame = cap.read()
        if not ok:
            LOGGER.info("Stream ended or frame read failed at frame=%d", frame_index)
            break

        video_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        annotated, result = engine.process_frame(frame, frame_index=frame_index, video_time=video_time)

        if writer is None and args.save_output:
            h, w = annotated.shape[:2]
            source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            output_fps = source_fps if source_fps > 1.0 else 25.0
            writer = cv2.VideoWriter(args.save_output, cv2.VideoWriter_fourcc(*"mp4v"), output_fps, (w, h))

        if writer is not None:
            writer.write(annotated)

        if args.display:
            cv2.imshow("MatchVision AI", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                LOGGER.info("Stopping due to user input")
                break

        frame_index += 1
        if args.max_frames and frame_index >= args.max_frames:
            LOGGER.info("Reached max_frames=%d", args.max_frames)
            break

        if frame_index % 100 == 0:
            LOGGER.info(
                "Progress frame=%d fps=%.2f events=%d",
                frame_index,
                result["fps"],
                len(result["events"]),
            )

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    LOGGER.info("Processing complete. Frames processed=%d", frame_index)


if __name__ == "__main__":
    main()
