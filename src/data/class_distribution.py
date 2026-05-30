"""Class distribution analysis for YOLO dataset labels."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from src.common.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)


def analyze(labels_dir: Path, class_names: list[str]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for label_file in labels_dir.rglob("*.txt"):
        for line in label_file.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            if 0 <= class_id < len(class_names):
                counts[class_names[class_id]] += 1
            else:
                counts[f"unknown_{class_id}"] += 1
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize class distribution")
    parser.add_argument("--labels-dir", default="data/processed/soccernet/labels", help="YOLO labels directory")
    parser.add_argument(
        "--class-names",
        default="player,goalkeeper,referee,ball",
        help="Comma separated class names",
    )
    parser.add_argument("--output", default="outputs/class_distribution.json", help="Output JSON path")
    args = parser.parse_args()

    configure_logging()
    class_names = [name.strip() for name in args.class_names.split(",") if name.strip()]
    counts = analyze(Path(args.labels_dir), class_names)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(counts, indent=2), encoding="utf-8")
    LOGGER.info("Class distribution written to %s", output_path)
    total = sum(counts.values())
    LOGGER.info("Total labeled instances: %d", total)
    for name, count in sorted(counts.items(), key=lambda item: item[1], reverse=True):
        ratio = (count / total * 100.0) if total else 0.0
        LOGGER.info("  %-16s %7d (%.2f%%)", name, count, ratio)


if __name__ == "__main__":
    main()
