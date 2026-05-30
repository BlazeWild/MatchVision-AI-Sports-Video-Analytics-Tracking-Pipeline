"""Typed configuration loader for MatchVision AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(RuntimeError):
    """Raised when pipeline configuration cannot be loaded."""


@dataclass(slots=True)
class InferenceConfig:
    backend: str = "onnx"
    model_path: str = "weights/yolov8n_soccernet.onnx"
    model_input_size: int = 640
    device: str = "cpu"
    conf_thresholds: dict[str, float] = field(
        default_factory=lambda: {
            "player": 0.45,
            "goalkeeper": 0.4,
            "referee": 0.4,
            "ball": 0.15,
        }
    )
    iou_threshold: float = 0.45


@dataclass(slots=True)
class TrackingConfig:
    tracker_type: str = "iou"
    iou_match_threshold: float = 0.35
    max_missed_frames: int = 20


@dataclass(slots=True)
class TeamConfig:
    enabled: bool = True
    kmeans_k: int = 2
    min_crop_height: int = 24


@dataclass(slots=True)
class PossessionConfig:
    distance_threshold_px: float = 90.0
    stable_frames: int = 4
    smoothing_window: int = 10


@dataclass(slots=True)
class RulesConfig:
    cooldown_seconds: float = 3.0
    high_latency_ms: float = 45.0
    shot_speed_px_per_frame: float = 45.0


@dataclass(slots=True)
class EventStoreConfig:
    sqlite_path: str = "outputs/events.db"
    evidence_dir: str = "outputs/evidence"


@dataclass(slots=True)
class AppConfig:
    project_name: str = "MatchVision AI"
    logging_level: str = "INFO"
    class_names: list[str] = field(
        default_factory=lambda: ["player", "goalkeeper", "referee", "ball"]
    )
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    team: TeamConfig = field(default_factory=TeamConfig)
    possession: PossessionConfig = field(default_factory=PossessionConfig)
    rules: RulesConfig = field(default_factory=RulesConfig)
    event_store: EventStoreConfig = field(default_factory=EventStoreConfig)


@dataclass(slots=True)
class ZonesConfig:
    zones: list[dict[str, Any]]


def _read_yaml(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        raise ConfigError(f"Config file does not exist: {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Expected mapping in {file_path}, got {type(data).__name__}")
    return data


def load_app_config(path: str | Path) -> AppConfig:
    data = _read_yaml(path)
    try:
        return AppConfig(
            project_name=data.get("project_name", "MatchVision AI"),
            logging_level=data.get("logging_level", "INFO"),
            class_names=data.get("class_names", ["player", "goalkeeper", "referee", "ball"]),
            inference=InferenceConfig(**data.get("inference", {})),
            tracking=TrackingConfig(**data.get("tracking", {})),
            team=TeamConfig(**data.get("team", {})),
            possession=PossessionConfig(**data.get("possession", {})),
            rules=RulesConfig(**data.get("rules", {})),
            event_store=EventStoreConfig(**data.get("event_store", {})),
        )
    except TypeError as exc:
        raise ConfigError(f"Invalid app config structure in {path}: {exc}") from exc


def load_zones_config(path: str | Path) -> ZonesConfig:
    data = _read_yaml(path)
    zones = data.get("zones", [])
    if not isinstance(zones, list):
        raise ConfigError("'zones' must be a list")
    return ZonesConfig(zones=zones)
