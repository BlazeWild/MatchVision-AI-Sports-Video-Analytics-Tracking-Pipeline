"""Create an oversampled train manifest for class-imbalanced YOLO datasets.

This does not remove any data. It repeats image paths for minority-heavy images
in a `.txt` manifest that Ultralytics can use as `train:` input.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from collections import Counter
from pathlib import Path

from src.common.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _parse_fixed_weights(raw: str) -> dict[int, float]:
    if not raw.strip():
        return {}
    out: dict[int, float] = {}
    for token in raw.split(","):
        k, v = token.split(":")
        out[int(k.strip())] = float(v.strip())
    return out


def _class_ids_from_label(label_file: Path) -> list[int]:
    class_ids: list[int] = []
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            cid = int(parts[0])
        except ValueError:
            continue
        class_ids.append(cid)
    return class_ids


def build_manifest(
    dataset_root: Path,
    split: str,
    output_txt: Path,
    strategy: str,
    max_multiplier: float,
    fixed_weights: dict[int, float],
    seed: int,
) -> dict:
    images_dir = dataset_root / "images" / split
    labels_dir = dataset_root / "labels" / split

    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"Missing expected dirs: {images_dir} and/or {labels_dir}")

    random.seed(seed)

    image_paths = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in _IMAGE_EXTS])
    class_presence = Counter()
    image_classes: dict[Path, set[int]] = {}

    for image_path in image_paths:
        label_file = labels_dir / f"{image_path.stem}.txt"
        if not label_file.exists():
            image_classes[image_path] = set()
            continue

        cids = set(_class_ids_from_label(label_file))
        image_classes[image_path] = cids
        for cid in cids:
            class_presence[cid] += 1

    if not class_presence:
        raise RuntimeError("No class labels found in training split")

    if strategy == "fixed":
        class_multiplier = {cid: max(1.0, fixed_weights.get(cid, 1.0)) for cid in class_presence}
    else:
        target = max(class_presence.values())
        class_multiplier = {
            cid: min(max_multiplier, max(1.0, target / count))
            for cid, count in class_presence.items()
        }

    sampled_paths: list[str] = []
    effective_presence = Counter()

    for image_path in image_paths:
        cids = image_classes.get(image_path, set())
        if cids:
            mult = max(class_multiplier.get(cid, 1.0) for cid in cids)
        else:
            mult = 1.0

        mult = min(max_multiplier, max(1.0, mult))
        whole = int(math.floor(mult))
        frac = mult - whole
        reps = whole + (1 if random.random() < frac else 0)

        for _ in range(reps):
            sampled_paths.append(str(image_path.resolve()))
            for cid in cids:
                effective_presence[cid] += 1

    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_txt.write_text("\n".join(sampled_paths) + "\n", encoding="utf-8")

    summary = {
        "split": split,
        "num_source_images": len(image_paths),
        "num_manifest_rows": len(sampled_paths),
        "class_presence_source": dict(sorted(class_presence.items())),
        "class_multiplier": {int(k): float(v) for k, v in sorted(class_multiplier.items())},
        "class_presence_effective": dict(sorted(effective_presence.items())),
        "manifest_path": str(output_txt),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build oversampled train manifest for YOLO datasets")
    parser.add_argument("--dataset-root", default="data/raw/soccana_v1/V1")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", default="data/raw/soccana_v1/V1/train_balanced.txt")
    parser.add_argument(
        "--strategy",
        choices=["auto", "fixed"],
        default="auto",
        help="auto: inverse-frequency by class presence, fixed: use --fixed-weights",
    )
    parser.add_argument(
        "--fixed-weights",
        default="",
        help="Comma-separated class multipliers for fixed strategy, e.g. '0:1,1:4,2:2'",
    )
    parser.add_argument("--max-multiplier", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--summary-json", default="outputs/benchmark_results/train_manifest_summary.json")
    args = parser.parse_args()

    configure_logging()

    fixed = _parse_fixed_weights(args.fixed_weights)
    summary = build_manifest(
        dataset_root=Path(args.dataset_root),
        split=args.split,
        output_txt=Path(args.output),
        strategy=args.strategy,
        max_multiplier=args.max_multiplier,
        fixed_weights=fixed,
        seed=args.seed,
    )

    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    LOGGER.info("Balanced manifest written: %s", summary["manifest_path"])
    LOGGER.info("Summary: %s", summary_path)
    LOGGER.info("Source images=%d, manifest rows=%d", summary["num_source_images"], summary["num_manifest_rows"])


if __name__ == "__main__":
    main()
