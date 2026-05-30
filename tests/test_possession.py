from __future__ import annotations

from src.analytics.possession import PossessionEstimator
from src.common.schemas import BoundingBox, Track


def test_possession_changes_after_stable_frames():
    estimator = PossessionEstimator(distance_threshold_px=200, stable_frames=2, smoothing_window=10)

    player_a = Track(track_id=1, label="player", confidence=0.9, bbox=BoundingBox(10, 10, 50, 80), team="Team_A")
    ball = Track(track_id=99, label="ball", confidence=0.8, bbox=BoundingBox(12, 12, 22, 22))

    snap1 = estimator.update([player_a, ball])
    snap2 = estimator.update([player_a, ball])

    assert not snap1.changed
    assert snap2.current_team == "Team_A"
