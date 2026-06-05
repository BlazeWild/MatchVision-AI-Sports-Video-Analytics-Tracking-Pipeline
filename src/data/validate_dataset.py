"""Dataset validation checks for YOLO-style labels."""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path

from src.common.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _load_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate(dataset_dir: Path) -> dict[str, int]:
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"

    image_files = [p for p in images_dir.rglob("*") if p.suffix.lower() in _IMAGE_SUFFIXES]
    stats = Counter()

    for image_file in image_files:
        relative_label = image_file.relative_to(images_dir).with_suffix(".txt")
        label_file = labels_dir / relative_label
        if not label_file.exists():
            stats["missing_label_file"] += 1
            continue

        lines = _load_lines(label_file)
        if not lines:
            stats["empty_label_file"] += 1

        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                stats["invalid_label_format"] += 1
                continue

            try:
                cls = int(parts[0])
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                stats["invalid_numeric"] += 1
                continue

            if cls < 0:
                stats["invalid_class_id"] += 1
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                stats["out_of_range_bbox"] += 1

        stats["images_checked"] += 1

    return dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate YOLO dataset labels")
    parser.add_argument("--dataset-dir", default="data/processed/soccernet", help="Dataset root containing images/labels")
    args = parser.parse_args()

    configure_logging()
    summary = validate(Path(args.dataset_dir))
    LOGGER.info("Validation summary: %s", summary)


if __name__ == "__main__":
    main()
