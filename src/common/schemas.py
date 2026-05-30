"""Core typed schemas used across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(slots=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def clip(self, width: int, height: int) -> "BoundingBox":
        return BoundingBox(
            x1=max(0.0, min(self.x1, width - 1)),
            y1=max(0.0, min(self.y1, height - 1)),
            x2=max(0.0, min(self.x2, width - 1)),
            y2=max(0.0, min(self.y2, height - 1)),
        )


@dataclass(slots=True)
class Detection:
    label: str
    confidence: float
    bbox: BoundingBox
    class_id: int = -1


@dataclass(slots=True)
class Track:
    track_id: int
    label: str
    confidence: float
    bbox: BoundingBox
    team: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Zone:
    name: str
    points: list[tuple[float, float]]
    event_tag: str
    team_scope: str = "all"


@dataclass(slots=True)
class PipelineMetrics:
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    tracking_ms: float = 0.0
    analytics_ms: float = 0.0
    total_ms: float = 0.0


@dataclass(slots=True)
class EventRecord:
    event_type: str
    timestamp: datetime
    frame_index: int
    video_time: float
    team: str | None
    player_track_id: int | None
    ball_confidence: float | None
    details: dict[str, Any] = field(default_factory=dict)
    frame_path: str | None = None
    model_backend: str = "unknown"
    pipeline_latency_ms: float | None = None

    def to_db_row(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "timestamp": self.timestamp.isoformat(timespec="milliseconds"),
            "frame_index": self.frame_index,
            "video_time": self.video_time,
            "team": self.team,
            "player_track_id": self.player_track_id,
            "ball_confidence": self.ball_confidence,
            "details_json": self.details,
            "frame_path": self.frame_path,
            "model_backend": self.model_backend,
            "pipeline_latency_ms": self.pipeline_latency_ms,
        }
