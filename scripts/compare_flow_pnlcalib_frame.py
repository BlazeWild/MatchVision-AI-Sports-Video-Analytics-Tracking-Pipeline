"""Compare a cached optical-flow homography against PnLCalib on one frame."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.pitch_geometry import PitchDimensions
from src.calibration.pitch_projection import (
    detect_pitch_line_mask,
    draw_projected_pitch,
    line_alignment_error,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default="data/video2.mp4")
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--pnl-json", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def normalize_h(value) -> np.ndarray:
    h = np.asarray(value, dtype=np.float64)
    return h / h[2, 2]


def load_flow_h(path: str | Path, frame_index: int) -> np.ndarray:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    row = next(frame for frame in payload["frames"] if int(frame["frame_index"]) == frame_index)
    return normalize_h(row["pitch_to_image_homography"])


def load_pnl_h(path: str | Path, frame_index: int) -> tuple[np.ndarray, dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    row = next(item for item in payload if int(item["frame_index"]) == frame_index)
    value = (
        row.get("pitch_to_image_homography_keypoint_refit")
        or row.get("pitch_to_image_homography_top_left")
    )
    return normalize_h(value), row


def panel(frame: np.ndarray, h: np.ndarray, title: str, error: float) -> np.ndarray:
    image = frame.copy()
    draw_projected_pitch(image, h, PitchDimensions())
    cv2.rectangle(image, (0, 0), (image.shape[1], 58), (0, 0, 0), -1)
    cv2.putText(
        image,
        f"{title} | line alignment error={error:.2f}px",
        (18, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)


def main() -> None:
    args = parse_args()
    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {args.frame}")

    flow_h = load_flow_h(args.cache, args.frame)
    pnl_h, pnl_row = load_pnl_h(args.pnl_json, args.frame)
    line_mask = detect_pitch_line_mask(frame)
    dimensions = PitchDimensions()
    flow_error = line_alignment_error(flow_h, line_mask, dimensions)
    pnl_error = line_alignment_error(pnl_h, line_mask, dimensions)
    comparison = np.hstack(
        [
            panel(frame, flow_h, "Cumulative optical flow", flow_error),
            panel(frame, pnl_h, "Absolute PnLCalib", pnl_error),
        ]
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), comparison)
    print(f"flow_line_error_px={flow_error:.3f}")
    print(f"pnlcalib_line_error_px={pnl_error:.3f}")
    print(f"pnlcalib_valid={pnl_row.get('valid')}")
    print(f"pnlcalib_keypoint_refit={pnl_row.get('keypoint_refit')}")
    print(f"wrote={output}")


if __name__ == "__main__":
    main()
