"""FastAPI service for MatchVision analytics and incident retrieval."""

from __future__ import annotations

import logging
import os
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.common.logging_utils import configure_logging
from src.common.schemas import EventRecord
from src.common.settings import load_app_config
from src.pipeline.engine import MatchVisionEngine
from src.pipeline.video_processor import process_video_file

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


ARTIFACTS_DIR = Path("outputs").resolve()
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="MatchVision AI API", version="1.0.0")
app.mount("/artifacts", StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts")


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


@app.post("/pipeline/process-video")
async def process_video(
    file: UploadFile = File(...),
    max_frames: int = Query(default=0, ge=0),
    simulate_realtime: bool = Query(default=False),
):
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    upload_dir = ARTIFACTS_DIR / "uploads"
    output_dir = ARTIFACTS_DIR / "processed_videos"
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = uuid.uuid4().hex
    input_path = upload_dir / f"{run_id}{suffix}"
    output_path = output_dir / f"{run_id}_annotated.mp4"

    with input_path.open("wb") as handle:
        shutil.copyfileobj(file.file, handle)

    try:
        summary = process_video_file(
            engine=app.state.engine,
            source=str(input_path),
            output_path=output_path,
            max_frames=max_frames,
            simulate_realtime=simulate_realtime,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    relative_output = output_path.relative_to(ARTIFACTS_DIR).as_posix()
    return {
        **summary,
        "input_path": str(input_path),
        "output_video_url": f"/artifacts/{relative_output}",
    }
