"""Split YOLO images/labels into train/val/test folders."""

from __future__ import annotations

import argparse
import logging
import random
import shutil
from pathlib import Path

from src.common.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _collect_images(images_dir: Path) -> list[Path]:
    return sorted([p for p in images_dir.rglob("*") if p.suffix.lower() in _IMAGE_SUFFIXES])


def _ratio_counts(total: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)
    test_count = total - train_count - val_count
    return train_count, val_count, test_count


def _ensure_split_dirs(root: Path) -> None:
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)


def _copy_pair(image_path: Path, labels_root: Path, out_root: Path, split: str) -> bool:
    label_path = labels_root / f"{image_path.stem}.txt"
    if not label_path.exists():
        return False

    target_image = out_root / "images" / split / image_path.name
    target_label = out_root / "labels" / split / label_path.name

    shutil.copy2(image_path, target_image)
    shutil.copy2(label_path, target_label)
    return True


def split_dataset(
    dataset_root: Path,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    cleanup_original: bool,
) -> None:
    images_root = dataset_root / "images"
    labels_root = dataset_root / "labels"

    if not images_root.exists() or not labels_root.exists():
        raise FileNotFoundError("Expected dataset_root/images and dataset_root/labels")

    images = _collect_images(images_root)
    if not images:
        raise RuntimeError(f"No images found in {images_root}")

    random.seed(seed)
    random.shuffle(images)

    train_count, val_count, test_count = _ratio_counts(len(images), train_ratio, val_ratio)
    LOGGER.info(
        "Splitting %d images -> train=%d val=%d test=%d",
        len(images),
        train_count,
        val_count,
        test_count,
    )

    _ensure_split_dirs(dataset_root)

    splits = {
        "train": images[:train_count],
        "val": images[train_count : train_count + val_count],
        "test": images[train_count + val_count :],
    }

    copied = {"train": 0, "val": 0, "test": 0}
    for split_name, split_images in splits.items():
        for img_path in split_images:
            ok = _copy_pair(img_path, labels_root, dataset_root, split_name)
            if ok:
                copied[split_name] += 1

    LOGGER.info("Copied pairs: %s", copied)

    if cleanup_original:
        for image_file in _collect_images(images_root):
            if image_file.parent == images_root:
                image_file.unlink(missing_ok=True)
        for label_file in labels_root.glob("*.txt"):
            label_file.unlink(missing_ok=True)
        LOGGER.info("Removed original unsplit files from top-level images/labels")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split YOLO dataset into train/val/test")
    parser.add_argument("--dataset-root", default="data/processed/soccernet", help="Dataset root with images/labels")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--cleanup-original",
        action="store_true",
        help="Remove top-level unsplit files after split",
    )
    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be >0 and sum to <1")

    configure_logging()
    split_dataset(
        dataset_root=Path(args.dataset_root),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        cleanup_original=args.cleanup_original,
    )


if __name__ == "__main__":
    main()
