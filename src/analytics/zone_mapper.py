"""Pitch zone mapping and transition tracking."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

from src.common.schemas import Track, Zone

LOGGER = logging.getLogger(__name__)


def point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    x, y = point
    inside = False
    n = len(polygon)
    if n < 3:
        return False

    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


class ZoneMapper:
    def __init__(self, zones: list[Zone]):
        self.zones = zones
        self.track_last_zone: dict[int, str] = {}

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ZoneMapper":
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}

        zones: list[Zone] = []
        for item in payload.get("zones", []):
            points = [tuple(point) for point in item.get("points", [])]
            zone = Zone(
                name=item["name"],
                points=points,
                event_tag=item.get("event_tag", item["name"]),
                team_scope=item.get("team_scope", "all"),
            )
            zones.append(zone)

        LOGGER.info("Loaded %d pitch zones from %s", len(zones), path)
        return cls(zones=zones)

    def get_zone_for_track(self, track: Track) -> Zone | None:
        center = track.bbox.center
        for zone in self.zones:
            if point_in_polygon(center, zone.points):
                return zone
        return None

    def detect_entries(self, tracks: list[Track]) -> list[tuple[Track, Zone]]:
        entries: list[tuple[Track, Zone]] = []
        for track in tracks:
            if track.label not in {"player", "goalkeeper", "ball"}:
                continue

            current_zone = self.get_zone_for_track(track)
            current_name = current_zone.name if current_zone else ""
            last_name = self.track_last_zone.get(track.track_id, "")

            if current_zone and current_name != last_name:
                entries.append((track, current_zone))
            self.track_last_zone[track.track_id] = current_name

        return entries
