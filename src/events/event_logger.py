"""SQLite event store and evidence frame persistence."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import cv2

from src.common.schemas import EventRecord

LOGGER = logging.getLogger(__name__)


class EventLogger:
    def __init__(self, db_path: str = "outputs/events.db", evidence_dir: str = "outputs/evidence") -> None:
        self.db_path = Path(db_path)
        self.evidence_dir = Path(evidence_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize(self) -> None:
        sql = """
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            event_type TEXT NOT NULL,
            frame_index INTEGER NOT NULL,
            video_time REAL NOT NULL,
            team TEXT,
            player_track_id INTEGER,
            ball_confidence REAL,
            details_json TEXT,
            frame_path TEXT,
            model_backend TEXT,
            pipeline_latency_ms REAL
        );

        CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
        CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
        """
        with self._connect() as conn:
            conn.executescript(sql)
            conn.commit()

        LOGGER.info("Event database initialized at %s", self.db_path)

    def log_event(self, event: EventRecord) -> int:
        row = event.to_db_row()
        query = """
        INSERT INTO events (
            timestamp, event_type, frame_index, video_time, team, player_track_id,
            ball_confidence, details_json, frame_path, model_backend, pipeline_latency_ms
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        values = (
            row["timestamp"],
            row["event_type"],
            row["frame_index"],
            row["video_time"],
            row["team"],
            row["player_track_id"],
            row["ball_confidence"],
            json.dumps(row["details_json"]),
            row["frame_path"],
            row["model_backend"],
            row["pipeline_latency_ms"],
        )
        with self._connect() as conn:
            cursor = conn.execute(query, values)
            conn.commit()
            event_id = int(cursor.lastrowid)
        LOGGER.debug("Logged event id=%s type=%s", event_id, event.event_type)
        return event_id

    def log_events(self, events: list[EventRecord]) -> list[int]:
        return [self.log_event(event) for event in events]

    def list_events(self, limit: int = 100, event_type: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM events"
        params: list[Any] = []
        if event_type:
            query += " WHERE event_type = ?"
            params.append(event_type)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        events = []
        for row in rows:
            payload = dict(row)
            try:
                payload["details_json"] = json.loads(payload.get("details_json") or "{}")
            except json.JSONDecodeError:
                payload["details_json"] = {}
            events.append(payload)
        return events

    def get_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            by_type_rows = conn.execute(
                "SELECT event_type, COUNT(*) as count FROM events GROUP BY event_type ORDER BY count DESC"
            ).fetchall()

        by_type = {row["event_type"]: row["count"] for row in by_type_rows}
        return {"total_events": total, "events_by_type": by_type}

    def save_evidence_frame(self, frame, frame_index: int, event_type: str) -> str:
        safe_event = event_type.lower().replace(" ", "_")
        filename = f"{safe_event}_frame_{frame_index:06d}.jpg"
        path = self.evidence_dir / filename
        cv2.imwrite(str(path), frame)
        return str(path)
