from src.common.schemas import BoundingBox, Track
from src.tracking.label_smoother import TrackLabelSmoother


def make_track(label: str, confidence: float = 0.8) -> Track:
    return Track(
        track_id=7,
        label=label,
        confidence=confidence,
        bbox=BoundingBox(0, 0, 10, 20),
    )


def test_single_referee_flicker_does_not_change_player_track() -> None:
    smoother = TrackLabelSmoother()
    assert smoother.update(make_track("player")).label == "player"
    assert smoother.update(make_track("referee", 0.95)).label == "player"


def test_strong_jersey_evidence_forces_referee_detection_to_player() -> None:
    smoother = TrackLabelSmoother()
    track = smoother.update(make_track("referee"), force_player=True)
    assert track.label == "player"
    assert track.metadata["raw_label"] == "referee"
