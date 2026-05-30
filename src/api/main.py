"""FastAPI service for MatchVision analytics and incident retrieval."""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from src.common.logging_utils import configure_logging
from src.common.schemas import EventRecord
from src.common.settings import load_app_config
from src.pipeline.engine import MatchVisionEngine

LOGGER = logging.getLogger(__name__)


class ManualEventRequest(BaseModel):
    event_type: str
    team: str | None = None
    player_track_id: int | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    backend: str
    event_db: str


app = FastAPI(title="MatchVision AI API", version="1.0.0")


@app.on_event("startup")
def on_startup() -> None:
    config_path = os.getenv("MATCHVISION_CONFIG", "configs/inference.yaml")
    zones_path = os.getenv("MATCHVISION_ZONES", "configs/zones.yaml")

    config = load_app_config(config_path)
    configure_logging(config.logging_level)

    engine = MatchVisionEngine(config, zones_path=zones_path)
    app.state.config = config
    app.state.engine = engine

    LOGGER.info("API startup complete config=%s zones=%s", config_path, zones_path)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    engine = app.state.engine
    return HealthResponse(
        status="ok",
        backend=engine.backend_name,
        event_db=str(engine.event_logger.db_path),
    )


@app.get("/events")
def list_events(limit: int = Query(default=100, ge=1, le=1000), event_type: str | None = None):
    return app.state.engine.event_logger.list_events(limit=limit, event_type=event_type)


@app.get("/events/summary")
def events_summary():
    return app.state.engine.event_logger.get_summary()


@app.post("/events/manual")
def create_manual_event(request: ManualEventRequest):
    event = EventRecord(
        event_type=request.event_type,
        timestamp=datetime.now(UTC),
        frame_index=-1,
        video_time=0.0,
        team=request.team,
        player_track_id=request.player_track_id,
        ball_confidence=None,
        details=request.details,
        model_backend=app.state.engine.backend_name,
        pipeline_latency_ms=None,
    )
    event_id = app.state.engine.event_logger.log_event(event)
    return {"event_id": event_id}


@app.post("/pipeline/process")
async def process_frame(file: UploadFile = File(...)):
    raw = await file.read()
    np_buffer = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image payload")

    _, result = app.state.engine.process_frame(frame, frame_index=0, video_time=0.0)

    return {
        "detections": [
            {
                "label": det.label,
                "confidence": det.confidence,
                "bbox": [det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2],
            }
            for det in result["detections"]
        ],
        "tracks": [
            {
                "track_id": tr.track_id,
                "label": tr.label,
                "team": tr.team,
                "confidence": tr.confidence,
                "bbox": [tr.bbox.x1, tr.bbox.y1, tr.bbox.x2, tr.bbox.y2],
            }
            for tr in result["tracks"]
        ],
        "events": [event.event_type for event in result["events"]],
        "timings": result["timings"],
        "fps": result["fps"],
        "possession": result["possession"].percentages,
    }
