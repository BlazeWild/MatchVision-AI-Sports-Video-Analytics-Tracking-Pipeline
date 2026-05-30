"""Remove duplicate rows from YOLO label files."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.common.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)


def deduplicate_labels(labels_root: Path) -> dict[str, int]:
    if not labels_root.exists():
        raise FileNotFoundError(f"Labels directory not found: {labels_root}")

    files_scanned = 0
    files_changed = 0
    total_removed = 0

    for label_file in labels_root.rglob("*.txt"):
        files_scanned += 1
        lines = [line.strip() for line in label_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        seen: set[str] = set()
        unique_lines: list[str] = []

        removed_here = 0
        for line in lines:
            if line in seen:
                removed_here += 1
                continue
            seen.add(line)
            unique_lines.append(line)

        if removed_here > 0:
            files_changed += 1
            total_removed += removed_here
            label_file.write_text("\n".join(unique_lines) + ("\n" if unique_lines else ""), encoding="utf-8")

    return {
        "files_scanned": files_scanned,
        "files_changed": files_changed,
        "duplicates_removed": total_removed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove duplicate YOLO label rows")
    parser.add_argument(
        "--labels-root",
        default="data/raw/soccana_v1/V1/labels",
        help="Root folder containing YOLO label .txt files",
    )
    args = parser.parse_args()

    configure_logging()
    summary = deduplicate_labels(Path(args.labels_root))
    LOGGER.info("Deduplication summary: %s", summary)


if __name__ == "__main__":
    main()
