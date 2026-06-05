"""Convert SoccerNet-like tracking annotations into YOLO detection format."""

from __future__ import annotations

import argparse
import csv
import logging
from collections import defaultdict
from pathlib import Path

import cv2

from src.common.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)


def _require_existing_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"{description} not found: {path}. "
            "Pass a real file path; the README sample names are placeholders."
        )


def parse_class_map(raw: str) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for item in raw.split(","):
        if not item.strip():
            continue
        name, idx = item.split(":")
        mapping[name.strip()] = int(idx)
    return mapping


def _read_rows(annotation_file: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with annotation_file.open("r", encoding="utf-8") as handle:
        sample = handle.readline()
        handle.seek(0)

        if "," in sample:
            reader = csv.DictReader(handle)
        else:
            reader = csv.DictReader(
                handle,
                fieldnames=["frame", "track_id", "x", "y", "w", "h", "label"],
                delimiter=" ",
                skipinitialspace=True,
            )

        for row in reader:
            rows.append(row)
    return rows


def convert(
    video_path: Path,
    annotation_file: Path,
    output_dir: Path,
    class_map: dict[str, int],
    extract_frames: bool,
) -> None:
    _require_existing_file(video_path, "Video file")
    _require_existing_file(annotation_file, "Annotation file")

    output_images = output_dir / "images"
    output_labels = output_dir / "labels"
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    rows = _read_rows(annotation_file)
    rows_by_frame: dict[int, list[dict[str, str]]] = defaultdict(list)

    for row in rows:
        try:
            frame_idx = int(float(row["frame"]))
        except (ValueError, KeyError):
            continue
        rows_by_frame[frame_idx].append(row)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_index = 0
    written_labels = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break

        frame_index += 1
        h, w = frame.shape[:2]
        annotations = rows_by_frame.get(frame_index, [])
        label_lines: list[str] = []

        for row in annotations:
            raw_label = row.get("label", "player").strip().lower()
            if raw_label not in class_map:
                continue

            try:
                x = float(row["x"])
                y = float(row["y"])
                bw = float(row["w"])
                bh = float(row["h"])
            except (ValueError, KeyError):
                continue

            xc = (x + (bw / 2.0)) / w
            yc = (y + (bh / 2.0)) / h
            nw = bw / w
            nh = bh / h

            if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < nw <= 1 and 0 < nh <= 1):
                continue

            label_lines.append(f"{class_map[raw_label]} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

        frame_name = f"frame_{frame_index:06d}"
        label_path = output_labels / f"{frame_name}.txt"
        label_path.write_text("\n".join(label_lines), encoding="utf-8")
        written_labels += 1

        if extract_frames:
            cv2.imwrite(str(output_images / f"{frame_name}.jpg"), frame)

    capture.release()
    LOGGER.info(
        "Conversion complete video=%s frames=%d labels=%d output=%s",
        video_path,
        frame_index,
        written_labels,
        output_dir,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert SoccerNet annotations to YOLO format")
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--annotations", required=True, help="Annotation CSV/TXT path")
    parser.add_argument("--output-dir", default="data/processed/soccernet", help="Output dataset directory")
    parser.add_argument(
        "--class-map",
        default="player:0,goalkeeper:1,referee:2,ball:3",
        help="Class-to-index mapping",
    )
    parser.add_argument("--extract-frames", action="store_true", help="Save video frames as images")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_logging()
    class_map = parse_class_map(args.class_map)
    convert(
        video_path=Path(args.video),
        annotation_file=Path(args.annotations),
        output_dir=Path(args.output_dir),
        class_map=class_map,
        extract_frames=args.extract_frames,
    )


if __name__ == "__main__":
    main()
