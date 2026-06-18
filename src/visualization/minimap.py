"""OpenCV renderer for an exact-ratio top-down football pitch."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np

from src.calibration.pitch_geometry import PitchDimensions, Point2D


Color = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class MinimapPoint:
    position: Point2D
    color: Color
    label: str = ""
    radius: int = 9
    outline: bool = True


def pitch_to_canvas(
    point: Point2D,
    canvas_width: int = 1050,
    canvas_height: int = 680,
    dimensions: PitchDimensions | None = None,
) -> tuple[int, int]:
    d = dimensions or PitchDimensions()
    x, y = point
    px = int(round((x / d.length) * canvas_width))
    py = int(round((y / d.width) * canvas_height))
    return px, py


def draw_pitch(
    canvas_width: int = 1050,
    canvas_height: int = 680,
    dimensions: PitchDimensions | None = None,
    points: Iterable[MinimapPoint] | None = None,
) -> np.ndarray:
    """Draw a complete football pitch in BGR format."""

    d = dimensions or PitchDimensions()
    canvas = np.full((canvas_height, canvas_width, 3), (38, 120, 58), dtype=np.uint8)

    # 18 lengthwise rows: 9 per half, with the 5.5m goal area near one row
    # and the 16.5m penalty area near three rows on a 105m pitch.
    band_count = 18
    for idx in range(band_count):
        if idx % 2 != 0:
            x1 = int(round(idx * canvas_width / band_count))
            x2 = int(round((idx + 1) * canvas_width / band_count))
            cv2.rectangle(canvas, (x1, 0), (x2, canvas_height), (34, 112, 54), -1)

    line = (238, 244, 238)
    thin = max(2, canvas_width // 420)
    thick = max(3, canvas_width // 300)

    def p(point: Point2D) -> tuple[int, int]:
        return pitch_to_canvas(point, canvas_width, canvas_height, d)

    def rect(x1: float, y1: float, x2: float, y2: float, width: int = thick) -> None:
        cv2.rectangle(canvas, p((x1, y1)), p((x2, y2)), line, width, cv2.LINE_AA)

    rect(0.0, 0.0, d.length, d.width, thick)
    cv2.line(canvas, p((d.length / 2.0, 0.0)), p((d.length / 2.0, d.width)), line, thick)
    cv2.circle(
        canvas,
        p((d.length / 2.0, d.width / 2.0)),
        int(round((d.center_circle_radius / d.length) * canvas_width)),
        line,
        thick,
        cv2.LINE_AA,
    )
    cv2.circle(canvas, p((d.length / 2.0, d.width / 2.0)), thin + 1, line, -1, cv2.LINE_AA)

    penalty_top = (d.width - d.penalty_area_width) / 2.0
    penalty_bottom = (d.width + d.penalty_area_width) / 2.0
    goal_top = (d.width - d.goal_area_width) / 2.0
    goal_bottom = (d.width + d.goal_area_width) / 2.0

    rect(0.0, penalty_top, d.penalty_area_length, penalty_bottom)
    rect(d.length - d.penalty_area_length, penalty_top, d.length, penalty_bottom)
    rect(0.0, goal_top, d.goal_area_length, goal_bottom)
    rect(d.length - d.goal_area_length, goal_top, d.length, goal_bottom)

    cv2.circle(canvas, p((d.penalty_mark_distance, d.width / 2.0)), thin + 1, line, -1)
    cv2.circle(
        canvas,
        p((d.length - d.penalty_mark_distance, d.width / 2.0)),
        thin + 1,
        line,
        -1,
    )

    _draw_penalty_arc(canvas, d, left=True, width=thick, color=line)
    _draw_penalty_arc(canvas, d, left=False, width=thick, color=line)

    if points:
        for item in points:
            _draw_point(canvas, item, canvas_width, canvas_height, d)

    return canvas


def _draw_penalty_arc(
    canvas: np.ndarray,
    dimensions: PitchDimensions,
    left: bool,
    width: int,
    color: Color,
) -> None:
    canvas_height, canvas_width = canvas.shape[:2]
    d = dimensions
    center_x = d.penalty_mark_distance if left else d.length - d.penalty_mark_distance
    center = (center_x, d.width / 2.0)
    pts: list[tuple[int, int]] = []
    for degrees in range(0, 361, 2):
        theta = math.radians(degrees)
        x = center[0] + d.center_circle_radius * math.cos(theta)
        y = center[1] + d.center_circle_radius * math.sin(theta)
        if left and x >= d.penalty_area_length:
            pts.append(pitch_to_canvas((x, y), canvas_width, canvas_height, d))
        elif not left and x <= d.length - d.penalty_area_length:
            pts.append(pitch_to_canvas((x, y), canvas_width, canvas_height, d))
    if len(pts) >= 2:
        cv2.polylines(
            canvas,
            [np.asarray(pts, dtype=np.int32)],
            False,
            color,
            width,
            cv2.LINE_AA,
        )


def _draw_point(
    canvas: np.ndarray,
    point: MinimapPoint,
    canvas_width: int,
    canvas_height: int,
    dimensions: PitchDimensions,
) -> None:
    x, y = pitch_to_canvas(point.position, canvas_width, canvas_height, dimensions)
    if not (0 <= x < canvas_width and 0 <= y < canvas_height):
        return
    if point.outline:
        cv2.circle(canvas, (x, y), point.radius + 3, (12, 18, 12), -1, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), point.radius, point.color, -1, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), point.radius, (245, 248, 245), 2, cv2.LINE_AA)
    if point.label:
        tx = min(canvas_width - 8, x + point.radius + 6)
        ty = max(16, y - point.radius - 2)
        cv2.putText(
            canvas,
            point.label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (8, 20, 8),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            point.label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (245, 248, 245),
            1,
            cv2.LINE_AA,
        )
