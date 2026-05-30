from __future__ import annotations

from datetime import UTC, datetime

from src.common.schemas import EventRecord
from src.events.event_logger import EventLogger


def test_event_logger_insert_and_query(tmp_path):
    db_path = tmp_path / "events.db"
    evidence = tmp_path / "evidence"
    logger = EventLogger(db_path=str(db_path), evidence_dir=str(evidence))

    event = EventRecord(
        event_type="POSSESSION_CHANGE",
        timestamp=datetime.now(UTC),
        frame_index=12,
        video_time=1.2,
        team="Team_A",
        player_track_id=3,
        ball_confidence=0.88,
        details={"from": "Team_B", "to": "Team_A"},
        model_backend="onnx",
        pipeline_latency_ms=20.5,
    )

    event_id = logger.log_event(event)
    assert event_id > 0

    rows = logger.list_events(limit=5)
    assert len(rows) == 1
    assert rows[0]["event_type"] == "POSSESSION_CHANGE"

    summary = logger.get_summary()
    assert summary["total_events"] == 1
