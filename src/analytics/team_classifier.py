"""Team assignment based on jersey color clustering."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from src.common.schemas import BoundingBox, Track

LOGGER = logging.getLogger(__name__)


class TeamClassifier:
    def __init__(self, enabled: bool = True, min_crop_height: int = 24):
        self.enabled = enabled
        self.min_crop_height = min_crop_height
        self.cluster_centers: np.ndarray | None = None

    def _extract_jersey_color(
        self,
        frame: np.ndarray,
        bbox: BoundingBox,
        min_color_fraction: float = 0.025,
    ) -> np.ndarray | None:
        x1, y1, x2, y2 = map(int, [bbox.x1, bbox.y1, bbox.x2, bbox.y2])
        h, w = frame.shape[:2]
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w - 1))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h - 1))
        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        crop_h, crop_w = crop.shape[:2]
        torso_y1 = int(round(crop_h * 0.18))
        torso_y2 = max(torso_y1 + 1, int(round(crop_h * 0.62)))
        torso_x1 = int(round(crop_w * 0.18))
        torso_x2 = max(torso_x1 + 1, int(round(crop_w * 0.82)))
        jersey = crop[torso_y1:torso_y2, torso_x1:torso_x2]
        if jersey.shape[0] < self.min_crop_height:
            return None

        hsv = cv2.cvtColor(jersey, cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0]
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        colorful = (saturation >= 45) & (value >= 30)
        red_mask = colorful & ((hue <= 35) | (hue >= 165))
        blue_mask = colorful & (hue >= 85) & (hue <= 135)

        red_count = int(np.count_nonzero(red_mask))
        blue_count = int(np.count_nonzero(blue_mask))
        minimum_pixels = max(
            4,
            int(round(jersey.shape[0] * jersey.shape[1] * min_color_fraction)),
        )
        if max(red_count, blue_count) < minimum_pixels:
            return None

        selected_mask = blue_mask if blue_count > red_count else red_mask
        pixels = jersey[selected_mask]
        return np.median(pixels, axis=0).astype(np.float32)

    def _canonical_blue_red_team(self, color: np.ndarray) -> str | None:
        hsv = cv2.cvtColor(np.asarray([[color]], dtype=np.uint8), cv2.COLOR_BGR2HSV)[0, 0]
        hue = int(hsv[0])
        saturation = int(hsv[1])
        value = int(hsv[2])
        if saturation < 35 or value < 35:
            return None

        # OpenCV hue uses 0-179. Include cyan-blue shirts affected by lighting.
        blue_distance = min(abs(hue - 105), abs(hue - 90))
        red_distance = min(hue, 180 - hue)
        if blue_distance <= 45:
            return "Team_A"
        if red_distance <= 35:
            return "Team_B"
        return "Team_A" if blue_distance < red_distance else "Team_B"

    def classify_team_evidence(self, frame: np.ndarray, bbox: BoundingBox) -> str | None:
        """Return strong blue/red jersey evidence without requiring a player label."""
        color = self._extract_jersey_color(frame, bbox, min_color_fraction=0.15)
        if color is None:
            return None
        return self._canonical_blue_red_team(color)

    def _fit_or_update_clusters(self, colors: np.ndarray) -> None:
        if colors.shape[0] < 2:
            return

        if self.cluster_centers is None:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.2)
            _, labels, centers = cv2.kmeans(
                data=colors,
                K=2,
                bestLabels=None,
                criteria=criteria,
                attempts=5,
                flags=cv2.KMEANS_PP_CENTERS,
            )
            self.cluster_centers = centers
            LOGGER.info("Initialized team color clusters with %d samples", len(labels))
            return

        # EMA update to keep clusters stable while adapting to lighting drift.
        for color in colors:
            dists = np.linalg.norm(self.cluster_centers - color, axis=1)
            idx = int(np.argmin(dists))
            self.cluster_centers[idx] = 0.9 * self.cluster_centers[idx] + 0.1 * color

    def assign_teams(self, frame: np.ndarray, tracks: list[Track]) -> list[Track]:
        if not self.enabled:
            return tracks

        player_tracks = [t for t in tracks if t.label in {"player", "goalkeeper"}]
        if not player_tracks:
            return tracks

        colors = []
        color_by_track: dict[int, np.ndarray] = {}

        for track in player_tracks:
            color = self._extract_jersey_color(frame, track.bbox)
            if color is None:
                continue
            colors.append(color)
            color_by_track[track.track_id] = color

        if colors:
            stacked = np.stack(colors).astype(np.float32)
            self._fit_or_update_clusters(stacked)

        for track in tracks:
            if track.label == "referee":
                track.team = "Referee"
                continue

            if track.label not in {"player", "goalkeeper"}:
                continue

            color = color_by_track.get(track.track_id)
            if color is None:
                track.team = track.team or "Unknown"
                continue

            canonical_team = self._canonical_blue_red_team(color)
            if canonical_team is not None:
                track.team = canonical_team
                continue

            if self.cluster_centers is None:
                track.team = track.team or "Unknown"
                continue

            distances = np.linalg.norm(self.cluster_centers - color, axis=1)
            team_idx = int(np.argmin(distances))
            track.team = "Team_A" if team_idx == 0 else "Team_B"

        return tracks
