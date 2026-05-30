"""Dataset YAML path normalization for Ultralytics training/evaluation."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

LOGGER = logging.getLogger(__name__)


class DatasetConfigError(RuntimeError):
    """Raised when dataset config cannot be normalized."""


def normalize_dataset_yaml(dataset_yaml_path: str | Path, output_dir: str | Path = "outputs/runtime_configs") -> Path:
    """Create a normalized dataset YAML with absolute `path` for Ultralytics.

    Ultralytics prepends its global datasets_dir to relative `path` values in YAML.
    This helper writes a runtime copy with an absolute `path` anchored to the
    current project directory (cwd), making runs deterministic across machines.
    """
    source = Path(dataset_yaml_path)
    if not source.exists():
        raise DatasetConfigError(f"Dataset yaml not found: {source}")

    with source.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise DatasetConfigError(f"Expected mapping in dataset yaml, got {type(data).__name__}")

    raw_path = data.get("path", "")
    base = Path.cwd()
    if raw_path:
        raw_path_obj = Path(raw_path)
        resolved = raw_path_obj if raw_path_obj.is_absolute() else (base / raw_path_obj)
    else:
        # Fallback: if no path is provided, anchor to dataset yaml parent.
        resolved = source.parent

    resolved = resolved.resolve()

    if not resolved.exists():
        raise DatasetConfigError(f"Resolved dataset path does not exist: {resolved}")

    data["path"] = str(resolved)

    runtime_dir = Path(output_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    target = runtime_dir / f"{source.stem}.runtime.yaml"
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)

    LOGGER.info("Normalized dataset yaml: source=%s runtime=%s path=%s", source, target, resolved)
    return target
