from __future__ import annotations

from src.analytics.zone_mapper import ZoneMapper, point_in_polygon
from src.common.schemas import BoundingBox, Track, Zone


def test_point_in_polygon_basic():
    polygon = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), polygon)
    assert not point_in_polygon((20, 20), polygon)


def test_zone_entry_detection():
    zone = Zone(name="Final", points=[(0, 0), (100, 0), (100, 100), (0, 100)], event_tag="final_third")
    mapper = ZoneMapper(zones=[zone])

    track_outside = Track(track_id=1, label="player", confidence=0.8, bbox=BoundingBox(120, 120, 160, 160))
    track_inside = Track(track_id=1, label="player", confidence=0.8, bbox=BoundingBox(20, 20, 60, 60))

    entries_1 = mapper.detect_entries([track_outside])
    entries_2 = mapper.detect_entries([track_inside])

    assert len(entries_1) == 0
    assert len(entries_2) == 1
    assert entries_2[0][1].name == "Final"
