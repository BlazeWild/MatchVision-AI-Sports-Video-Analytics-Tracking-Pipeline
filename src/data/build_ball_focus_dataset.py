"""Build ball-focused crop augmentation for YOLO soccer datasets."""

from __future__ import annotations

import argparse
import logging
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from src.common.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class YoloBox:
    class_id: int
    x: float
    y: float
    w: float
    h: float


def _read_labels(label_path: Path) -> list[YoloBox]:
    if not label_path.exists():
        return []

    boxes: list[YoloBox] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            class_id = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            continue
        boxes.append(YoloBox(class_id, x, y, w, h))
    return boxes


def _box_to_xyxy(box: YoloBox, image_w: int, image_h: int) -> tuple[float, float, float, float]:
    bw = box.w * image_w
    bh = box.h * image_h
    cx = box.x * image_w
    cy = box.y * image_h
    return cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0


def _clip_box_to_crop(
    box: YoloBox,
    image_w: int,
    image_h: int,
    crop: tuple[int, int, int, int],
    min_visible: float,
) -> YoloBox | None:
    crop_x1, crop_y1, crop_x2, crop_y2 = crop
    x1, y1, x2, y2 = _box_to_xyxy(box, image_w, image_h)

    inter_x1 = max(x1, crop_x1)
    inter_y1 = max(y1, crop_y1)
    inter_x2 = min(x2, crop_x2)
    inter_y2 = min(y2, crop_y2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return None

    original_area = max((x2 - x1) * (y2 - y1), 1e-9)
    visible_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    if visible_area / original_area < min_visible:
        return None

    crop_w = crop_x2 - crop_x1
    crop_h = crop_y2 - crop_y1
    new_x1 = inter_x1 - crop_x1
    new_y1 = inter_y1 - crop_y1
    new_x2 = inter_x2 - crop_x1
    new_y2 = inter_y2 - crop_y1

    return YoloBox(
        class_id=box.class_id,
        x=((new_x1 + new_x2) / 2.0) / crop_w,
        y=((new_y1 + new_y2) / 2.0) / crop_h,
        w=(new_x2 - new_x1) / crop_w,
        h=(new_y2 - new_y1) / crop_h,
    )


def _make_crop(
    ball: YoloBox,
    image_w: int,
    image_h: int,
    crop_size: int,
    jitter_ratio: float,
) -> tuple[int, int, int, int]:
    crop_w = min(crop_size, image_w)
    crop_h = min(crop_size, image_h)
    ball_cx = ball.x * image_w
    ball_cy = ball.y * image_h
    jitter_x = random.uniform(-jitter_ratio, jitter_ratio) * crop_w
    jitter_y = random.uniform(-jitter_ratio, jitter_ratio) * crop_h

    x1 = int(round(ball_cx + jitter_x - crop_w / 2.0))
    y1 = int(round(ball_cy + jitter_y - crop_h / 2.0))
    x1 = max(0, min(x1, image_w - crop_w))
    y1 = max(0, min(y1, image_h - crop_h))
    return x1, y1, x1 + crop_w, y1 + crop_h


def _make_random_crop(
    image_w: int,
    image_h: int,
    crop_size: int,
) -> tuple[int, int, int, int]:
    crop_w = min(crop_size, image_w)
    crop_h = min(crop_size, image_h)
    max_x = max(0, image_w - crop_w)
    max_y = max(0, image_h - crop_h)
    x1 = random.randint(0, max_x) if max_x else 0
    y1 = random.randint(0, max_y) if max_y else 0
    return x1, y1, x1 + crop_w, y1 + crop_h


def _write_labels(path: Path, boxes: list[YoloBox]) -> None:
    lines = [
        f"{box.class_id} {box.x:.6f} {box.y:.6f} {box.w:.6f} {box.h:.6f}"
        for box in boxes
        if 0 <= box.x <= 1 and 0 <= box.y <= 1 and 0 < box.w <= 1 and 0 < box.h <= 1
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_ball_focus_dataset(
    dataset_root: Path,
    split: str,
    output_root: Path,
    combined_manifest: Path,
    base_manifest: Path,
    ball_class_id: int,
    crop_size: int,
    crops_per_ball: int,
    min_source_size: int,
    min_visible: float,
    jitter_ratio: float,
    hard_negative_crops: int,
    hard_negative_tries: int,
    seed: int,
    max_crops: int | None,
) -> dict[str, int]:
    images_dir = dataset_root / "images" / split
    labels_dir = dataset_root / "labels" / split
    output_images = output_root / "images" / split
    output_labels = output_root / "labels" / split
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    crop_paths: list[str] = []
    hard_negative_paths: list[str] = []
    source_images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)

    for image_path in source_images:
        boxes = _read_labels(labels_dir / f"{image_path.stem}.txt")
        ball_boxes = [box for box in boxes if box.class_id == ball_class_id]
        if not ball_boxes:
            continue

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_w, image_h = image.size
            if min(image_w, image_h) < min_source_size:
                continue

            for ball_index, ball in enumerate(ball_boxes):
                for crop_index in range(crops_per_ball):
                    if max_crops is not None and len(crop_paths) >= max_crops:
                        break

                    crop = _make_crop(
                        ball=ball,
                        image_w=image_w,
                        image_h=image_h,
                        crop_size=crop_size,
                        jitter_ratio=0.0 if crop_index == 0 else jitter_ratio,
                    )
                    crop_labels = [
                        clipped
                        for box in boxes
                        if (clipped := _clip_box_to_crop(box, image_w, image_h, crop, min_visible))
                        is not None
                    ]
                    if not any(box.class_id == ball_class_id for box in crop_labels):
                        continue

                    stem = f"ball_focus_{image_path.stem}_{ball_index:02d}_{crop_index:02d}"
                    out_image = output_images / f"{stem}.jpg"
                    out_label = output_labels / f"{stem}.txt"
                    image.crop(crop).save(out_image, quality=95)
                    _write_labels(out_label, crop_labels)
                    crop_paths.append(str(out_image.resolve()))

                if max_crops is not None and len(crop_paths) >= max_crops:
                    break

            for neg_index in range(hard_negative_crops):
                for _ in range(hard_negative_tries):
                    crop = _make_random_crop(
                        image_w=image_w,
                        image_h=image_h,
                        crop_size=crop_size,
                    )
                    crop_labels = [
                        clipped
                        for box in boxes
                        if (clipped := _clip_box_to_crop(box, image_w, image_h, crop, min_visible))
                        is not None
                    ]
                    if any(box.class_id == ball_class_id for box in crop_labels):
                        continue
                    if not crop_labels:
                        continue

                    stem = f"ball_hardneg_{image_path.stem}_{neg_index:02d}"
                    out_image = output_images / f"{stem}.jpg"
                    out_label = output_labels / f"{stem}.txt"
                    image.crop(crop).save(out_image, quality=95)
                    _write_labels(out_label, crop_labels)
                    hard_negative_paths.append(str(out_image.resolve()))
                    break
        if max_crops is not None and len(crop_paths) >= max_crops:
            break

    generated_paths = crop_paths + hard_negative_paths
    output_manifest = output_root / f"{split}.txt"
    output_manifest.write_text(
        "\n".join(generated_paths) + ("\n" if generated_paths else ""),
        encoding="utf-8",
    )

    base_lines = []
    if base_manifest.exists():
        base_lines = [
            line.strip()
            for line in base_manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    combined_manifest.parent.mkdir(parents=True, exist_ok=True)
    combined_manifest.write_text(
        "\n".join(base_lines + generated_paths) + ("\n" if base_lines or generated_paths else ""),
        encoding="utf-8",
    )

    return {
        "source_images": len(source_images),
        "base_manifest_rows": len(base_lines),
        "ball_focus_crops": len(crop_paths),
        "hard_negative_crops": len(hard_negative_paths),
        "combined_manifest_rows": len(base_lines) + len(generated_paths),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ball-focused YOLO crop augmentation")
    parser.add_argument("--dataset-root", default="data/raw/soccana_v1/V1")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-root", default="data/processed/soccana_ball_focus_v1")
    parser.add_argument("--combined-manifest", default="data/raw/soccana_v1/V1/train_ball_focus_v1.txt")
    parser.add_argument("--base-manifest", default="data/raw/soccana_v1/V1/train_balanced_v2.txt")
    parser.add_argument("--ball-class-id", type=int, default=1)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--crops-per-ball", type=int, default=2)
    parser.add_argument("--min-source-size", type=int, default=256)
    parser.add_argument("--min-visible", type=float, default=0.35)
    parser.add_argument("--jitter-ratio", type=float, default=0.20)
    parser.add_argument("--hard-negative-crops", type=int, default=0)
    parser.add_argument("--hard-negative-tries", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-crops", type=int, default=None)
    args = parser.parse_args()

    configure_logging()
    summary = build_ball_focus_dataset(
        dataset_root=Path(args.dataset_root),
        split=args.split,
        output_root=Path(args.output_root),
        combined_manifest=Path(args.combined_manifest),
        base_manifest=Path(args.base_manifest),
        ball_class_id=args.ball_class_id,
        crop_size=args.crop_size,
        crops_per_ball=args.crops_per_ball,
        min_source_size=args.min_source_size,
        min_visible=args.min_visible,
        jitter_ratio=args.jitter_ratio,
        hard_negative_crops=args.hard_negative_crops,
        hard_negative_tries=args.hard_negative_tries,
        seed=args.seed,
        max_crops=args.max_crops,
    )
    LOGGER.info("Ball-focused dataset summary: %s", summary)


if __name__ == "__main__":
    main()
