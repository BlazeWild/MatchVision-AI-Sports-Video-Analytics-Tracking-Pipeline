"""Temporal stabilization for detector class labels attached to track IDs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from src.common.schemas import Track


@dataclass(slots=True)
class _LabelState:
    scores: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    stable_label: str | None = None
    challenger: str | None = None
    challenger_frames: int = 0


class TrackLabelSmoother:
    """Prevent one-frame player/referee class flicker on an existing track."""

    def __init__(
        self,
        decay: float = 0.92,
        switch_frames: int = 6,
        referee_switch_frames: int = 12,
        switch_margin: float = 1.35,
    ) -> None:
        self.decay = decay
        self.switch_frames = switch_frames
        self.referee_switch_frames = referee_switch_frames
        self.switch_margin = switch_margin
        self.states: dict[int, _LabelState] = {}

    def update(self, track: Track, force_player: bool = False) -> Track:
        observed = "player" if force_player and track.label == "referee" else track.label.lower()
        if observed == "goalkeeper":
            observed = "player"
        if observed not in {"player", "referee", "ball"}:
            return track

        state = self.states.setdefault(track.track_id, _LabelState())
        for label in list(state.scores):
            state.scores[label] *= self.decay
        state.scores[observed] += max(0.05, float(track.confidence))

        if state.stable_label is None:
            state.stable_label = observed
        elif force_player:
            state.stable_label = "player"
            state.challenger = None
            state.challenger_frames = 0
        elif observed == state.stable_label:
            state.challenger = None
            state.challenger_frames = 0
        else:
            stable_score = state.scores.get(state.stable_label, 0.0)
            challenger_score = state.scores.get(observed, 0.0)
            if observed == state.challenger:
                state.challenger_frames += 1
            else:
                state.challenger = observed
                state.challenger_frames = 1

            required_frames = (
                self.referee_switch_frames if observed == "referee" else self.switch_frames
            )
            if (
                state.challenger_frames >= required_frames
                and challenger_score >= stable_score * self.switch_margin
            ):
                state.stable_label = observed
                state.challenger = None
                state.challenger_frames = 0

        track.metadata["raw_label"] = track.label
        track.metadata["label_smoothed"] = state.stable_label != track.label
        track.label = state.stable_label
        return track
