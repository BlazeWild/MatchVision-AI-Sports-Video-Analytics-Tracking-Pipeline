"""Visualize random YOLO annotations for quick quality audit."""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

import cv2

from src.common.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def draw_boxes(image_path: Path, label_path: Path, class_names: list[str]) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        return

    h, w = image.shape[:2]
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])

        x1 = int((xc - bw / 2.0) * w)
        y1 = int((yc - bh / 2.0) * h)
        x2 = int((xc + bw / 2.0) * w)
        y2 = int((yc + bh / 2.0) * h)

        label = class_names[cls] if 0 <= cls < len(class_names) else str(cls)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.putText(image, label, (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

    cv2.imshow("Annotation sample", image)
    cv2.waitKey(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize random YOLO annotations")
    parser.add_argument("--dataset-dir", default="data/processed/soccernet", help="Dataset root with images/labels")
    parser.add_argument(
        "--class-names",
        default="player,goalkeeper,referee,ball",
        help="Comma separated class names",
    )
    parser.add_argument("--samples", type=int, default=5, help="Number of samples to display")
    args = parser.parse_args()

    configure_logging()
    class_names = [name.strip() for name in args.class_names.split(",") if name.strip()]
    dataset_dir = Path(args.dataset_dir)
    images = [path for path in (dataset_dir / "images").rglob("*") if path.suffix.lower() in _IMAGE_SUFFIXES]
    if not images:
        LOGGER.warning("No images found in %s", dataset_dir / "images")
        return

    for image_path in random.sample(images, min(len(images), args.samples)):
        label_path = dataset_dir / "labels" / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        draw_boxes(image_path, label_path, class_names)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
