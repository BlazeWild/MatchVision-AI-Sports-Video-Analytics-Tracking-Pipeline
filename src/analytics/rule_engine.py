"""Analytics event rule engine for football insights."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from src.analytics.possession import PossessionSnapshot
from src.common.schemas import EventRecord, Track, Zone

LOGGER = logging.getLogger(__name__)


class RuleEngine:
    def __init__(self, cooldown_seconds: float = 3.0, high_latency_ms: float = 45.0, shot_speed_px_per_frame: float = 45.0):
        self.cooldown = timedelta(seconds=cooldown_seconds)
        self.high_latency_ms = high_latency_ms
        self.shot_speed_px_per_frame = shot_speed_px_per_frame
        self.last_emitted: dict[str, datetime] = {}
        self.previous_track_ids: set[int] = set()

    def _emit_with_cooldown(self, key: str, now: datetime) -> bool:
        last = self.last_emitted.get(key)
        if last and now - last < self.cooldown:
            return False
        self.last_emitted[key] = now
        return True

    def _ball_speed(self, ball_track: Track) -> float:
        trajectory = ball_track.metadata.get("trajectory", [])
        if len(trajectory) < 2:
            return 0.0
        p1 = trajectory[-2]
        p2 = trajectory[-1]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        return (dx * dx + dy * dy) ** 0.5

    def evaluate(
        self,
        frame_index: int,
        video_time: float,
        tracks: list[Track],
        zone_entries: list[tuple[Track, Zone]],
        possession: PossessionSnapshot,
        pipeline_latency_ms: float,
        model_backend: str,
    ) -> list[EventRecord]:
        now = datetime.now(UTC)
        events: list[EventRecord] = []

        for track, zone in zone_entries:
            if zone.team_scope != "all" and track.team != zone.team_scope:
                continue

            if track.label in {"player", "goalkeeper"} and zone.event_tag == "final_third":
                key = f"final_third:{track.track_id}:{zone.name}"
                if self._emit_with_cooldown(key, now):
                    events.append(
                        EventRecord(
                            event_type="PLAYER_ENTERED_FINAL_THIRD",
                            timestamp=now,
                            frame_index=frame_index,
                            video_time=video_time,
                            team=track.team,
                            player_track_id=track.track_id,
                            ball_confidence=None,
                            details={"zone": zone.name},
                            model_backend=model_backend,
                            pipeline_latency_ms=pipeline_latency_ms,
                        )
                    )

            if track.label == "ball" and zone.event_tag == "penalty_area":
                key = f"penalty_ball:{zone.name}"
                if self._emit_with_cooldown(key, now):
                    events.append(
                        EventRecord(
                            event_type="BALL_ENTERED_PENALTY_AREA",
                            timestamp=now,
                            frame_index=frame_index,
                            video_time=video_time,
                            team=possession.current_team,
                            player_track_id=possession.current_player_id,
                            ball_confidence=track.confidence,
                            details={"zone": zone.name},
                            model_backend=model_backend,
                            pipeline_latency_ms=pipeline_latency_ms,
                        )
                    )

        if possession.changed and possession.current_team is not None:
            key = f"possession_change:{possession.current_team}"
            if self._emit_with_cooldown(key, now):
                events.append(
                    EventRecord(
                        event_type="POSSESSION_CHANGE",
                        timestamp=now,
                        frame_index=frame_index,
                        video_time=video_time,
                        team=possession.current_team,
                        player_track_id=possession.current_player_id,
                        ball_confidence=None,
                        details={"percentages": possession.percentages},
                        model_backend=model_backend,
                        pipeline_latency_ms=pipeline_latency_ms,
                    )
                )

        ball_tracks = [track for track in tracks if track.label == "ball"]
        if ball_tracks:
            ball = max(ball_tracks, key=lambda track: track.confidence)
            speed = self._ball_speed(ball)
            if speed >= self.shot_speed_px_per_frame:
                key = "possible_shot"
                if self._emit_with_cooldown(key, now):
                    events.append(
                        EventRecord(
                            event_type="POSSIBLE_SHOT",
                            timestamp=now,
                            frame_index=frame_index,
                            video_time=video_time,
                            team=possession.current_team,
                            player_track_id=possession.current_player_id,
                            ball_confidence=ball.confidence,
                            details={"ball_speed_px_frame": speed},
                            model_backend=model_backend,
                            pipeline_latency_ms=pipeline_latency_ms,
                        )
                    )

        if pipeline_latency_ms >= self.high_latency_ms:
            key = "high_latency"
            if self._emit_with_cooldown(key, now):
                events.append(
                    EventRecord(
                        event_type="HIGH_LATENCY_WARNING",
                        timestamp=now,
                        frame_index=frame_index,
                        video_time=video_time,
                        team=None,
                        player_track_id=None,
                        ball_confidence=None,
                        details={"latency_ms": pipeline_latency_ms},
                        model_backend=model_backend,
                        pipeline_latency_ms=pipeline_latency_ms,
                    )
                )

        current_ids = {track.track_id for track in tracks if track.label in {"player", "goalkeeper", "ball"}}
        lost_ids = self.previous_track_ids - current_ids
        for track_id in sorted(lost_ids):
            key = f"track_lost:{track_id}"
            if self._emit_with_cooldown(key, now):
                events.append(
                    EventRecord(
                        event_type="TRACK_LOST",
                        timestamp=now,
                        frame_index=frame_index,
                        video_time=video_time,
                        team=None,
                        player_track_id=track_id,
                        ball_confidence=None,
                        details={},
                        model_backend=model_backend,
                        pipeline_latency_ms=pipeline_latency_ms,
                    )
                )

        self.previous_track_ids = current_ids
        if events:
            LOGGER.info("Generated %d event(s) at frame=%d", len(events), frame_index)
        return events
