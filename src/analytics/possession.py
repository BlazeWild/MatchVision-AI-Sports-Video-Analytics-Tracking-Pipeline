"""Approximate possession estimation based on nearest-player-to-ball logic."""

from __future__ import annotations

import logging
from collections import Counter, deque
from dataclasses import dataclass

from src.common.schemas import Track

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class PossessionSnapshot:
    current_team: str | None
    current_player_id: int | None
    changed: bool
    percentages: dict[str, float]


class PossessionEstimator:
    def __init__(self, distance_threshold_px: float = 90.0, stable_frames: int = 4, smoothing_window: int = 10):
        self.distance_threshold_px = distance_threshold_px
        self.stable_frames = stable_frames
        self.history = deque(maxlen=smoothing_window)
        self.current_team: str | None = None
        self.current_player_id: int | None = None
        self._candidate_team: str | None = None
        self._candidate_player_id: int | None = None
        self._candidate_count = 0

    @staticmethod
    def _distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
        dx = p1[0] - p2[0]
        dy = p1[1] - p2[1]
        return (dx * dx + dy * dy) ** 0.5

    def _nearest_player_to_ball(self, players: list[Track], ball: Track) -> Track | None:
        best_player = None
        best_distance = float("inf")
        ball_center = ball.bbox.center

        for player in players:
            d = self._distance(player.bbox.center, ball_center)
            if d < best_distance:
                best_distance = d
                best_player = player

        if best_player is None or best_distance > self.distance_threshold_px:
            return None
        return best_player

    def update(self, tracks: list[Track]) -> PossessionSnapshot:
        players = [t for t in tracks if t.label in {"player", "goalkeeper"} and t.team in {"Team_A", "Team_B"}]
        balls = [t for t in tracks if t.label == "ball"]
        if not players or not balls:
            percentages = self._compute_percentages()
            return PossessionSnapshot(self.current_team, self.current_player_id, False, percentages)

        ball = max(balls, key=lambda t: t.confidence)
        owner = self._nearest_player_to_ball(players, ball)
        if owner is None:
            percentages = self._compute_percentages()
            return PossessionSnapshot(self.current_team, self.current_player_id, False, percentages)

        team = owner.team
        player_id = owner.track_id

        changed = False
        if team == self.current_team and player_id == self.current_player_id:
            self._candidate_count = 0
            self._candidate_team = None
            self._candidate_player_id = None
        else:
            if self._candidate_team == team and self._candidate_player_id == player_id:
                self._candidate_count += 1
            else:
                self._candidate_team = team
                self._candidate_player_id = player_id
                self._candidate_count = 1

            if self._candidate_count >= self.stable_frames:
                changed = team != self.current_team
                self.current_team = team
                self.current_player_id = player_id
                self._candidate_count = 0
                self._candidate_team = None
                self._candidate_player_id = None

        if self.current_team is not None:
            self.history.append(self.current_team)

        percentages = self._compute_percentages()
        return PossessionSnapshot(
            current_team=self.current_team,
            current_player_id=self.current_player_id,
            changed=changed,
            percentages=percentages,
        )

    def _compute_percentages(self) -> dict[str, float]:
        if not self.history:
            return {"Team_A": 0.0, "Team_B": 0.0}

        counts = Counter(self.history)
        total = len(self.history)
        return {
            "Team_A": (counts.get("Team_A", 0) / total) * 100.0,
            "Team_B": (counts.get("Team_B", 0) / total) * 100.0,
        }
