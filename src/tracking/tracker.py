"""Tracking abstraction with a lightweight IoU tracker fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from src.common.schemas import BoundingBox, Detection, Track

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class _InternalTrack:
    track_id: int
    label: str
    bbox: BoundingBox
    confidence: float
    missed_frames: int = 0
    age: int = 0
    trajectory: list[tuple[float, float]] = field(default_factory=list)


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    union = a.area + b.area - inter
    if union <= 0.0:
        return 0.0
    return inter / union


class IoUTracker:
    """Simple online tracker suitable for baseline demos and tests."""

    def __init__(self, iou_match_threshold: float = 0.35, max_missed_frames: int = 20):
        self.iou_match_threshold = iou_match_threshold
        self.max_missed_frames = max_missed_frames
        self._tracks: dict[int, _InternalTrack] = {}
        self._next_track_id = 1

    def update(self, detections: list[Detection]) -> list[Track]:
        active_labels = {"player", "goalkeeper", "referee", "ball"}
        candidates = [det for det in detections if det.label in active_labels]

        matches: dict[int, int] = {}
        used_detection_indices: set[int] = set()

        for track_id, track in list(self._tracks.items()):
            best_det_idx = -1
            best_iou = 0.0

            for idx, det in enumerate(candidates):
                if idx in used_detection_indices:
                    continue
                if det.label != track.label:
                    continue

                score = _iou(track.bbox, det.bbox)
                if score > best_iou:
                    best_iou = score
                    best_det_idx = idx

            if best_det_idx >= 0 and best_iou >= self.iou_match_threshold:
                matches[track_id] = best_det_idx
                used_detection_indices.add(best_det_idx)
            else:
                track.missed_frames += 1

        for track_id, det_idx in matches.items():
            det = candidates[det_idx]
            internal = self._tracks[track_id]
            internal.bbox = det.bbox
            internal.confidence = det.confidence
            internal.missed_frames = 0
            internal.age += 1
            internal.trajectory.append(det.bbox.center)
            if len(internal.trajectory) > 128:
                internal.trajectory.pop(0)

        for idx, det in enumerate(candidates):
            if idx in used_detection_indices:
                continue
            new_track = _InternalTrack(
                track_id=self._next_track_id,
                label=det.label,
                bbox=det.bbox,
                confidence=det.confidence,
                age=1,
                trajectory=[det.bbox.center],
            )
            self._tracks[self._next_track_id] = new_track
            self._next_track_id += 1

        for track_id in list(self._tracks.keys()):
            if self._tracks[track_id].missed_frames > self.max_missed_frames:
                del self._tracks[track_id]

        outputs: list[Track] = []
        for internal in self._tracks.values():
            if internal.missed_frames != 0:
                continue
            outputs.append(
                Track(
                    track_id=internal.track_id,
                    label=internal.label,
                    confidence=internal.confidence,
                    bbox=internal.bbox,
                    metadata={
                        "age": internal.age,
                        "trajectory": list(internal.trajectory),
                    },
                )
            )

        LOGGER.debug("Tracker active=%d detections=%d", len(outputs), len(detections))
        return outputs
