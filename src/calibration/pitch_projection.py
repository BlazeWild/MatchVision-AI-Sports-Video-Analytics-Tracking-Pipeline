"""Pitch-line extraction, projection geometry, and calibration diagnostics."""

from __future__ import annotations

import cv2
import numpy as np

from src.calibration.pitch_geometry import PitchDimensions, Point2D


def detect_pitch_line_mask(frame: np.ndarray) -> np.ndarray:
    """Extract likely white pitch markings inside the largest grass region."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (32, 35, 35), (95, 255, 255))
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

    contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    grass = np.zeros_like(green)
    if contours:
        cv2.drawContours(grass, [max(contours, key=cv2.contourArea)], -1, 255, -1)
    else:
        grass = green
    grass = cv2.dilate(grass, np.ones((11, 11), np.uint8), iterations=1)

    _hue, saturation, value = cv2.split(hsv)
    white = ((saturation < 95) & (value > 145)).astype(np.uint8) * 255
    white = cv2.bitwise_and(white, grass)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def _sampled_polyline(points: list[Point2D], step_m: float = 0.35) -> list[Point2D]:
    sampled: list[Point2D] = []
    for start, end in zip(points, points[1:]):
        sx, sy = start
        ex, ey = end
        distance = float(np.hypot(ex - sx, ey - sy))
        count = max(2, int(np.ceil(distance / step_m)))
        for t in np.linspace(0.0, 1.0, count, endpoint=False):
            sampled.append((sx + (ex - sx) * t, sy + (ey - sy) * t))
    sampled.append(points[-1])
    return sampled


def pitch_polylines(dimensions: PitchDimensions | None = None) -> list[list[Point2D]]:
    """Return the metric pitch markings as densely sampled polylines."""
    d = dimensions or PitchDimensions()
    penalty_top = (d.width - d.penalty_area_width) / 2.0
    penalty_bottom = (d.width + d.penalty_area_width) / 2.0
    goal_top = (d.width - d.goal_area_width) / 2.0
    goal_bottom = (d.width + d.goal_area_width) / 2.0
    polylines: list[list[Point2D]] = [
        [(0.0, 0.0), (d.length, 0.0), (d.length, d.width), (0.0, d.width), (0.0, 0.0)],
        [(d.length / 2.0, 0.0), (d.length / 2.0, d.width)],
        [(0.0, penalty_top), (d.penalty_area_length, penalty_top), (d.penalty_area_length, penalty_bottom), (0.0, penalty_bottom)],
        [(0.0, goal_top), (d.goal_area_length, goal_top), (d.goal_area_length, goal_bottom), (0.0, goal_bottom)],
        [(d.length - d.penalty_area_length, penalty_top), (d.length, penalty_top), (d.length, penalty_bottom), (d.length - d.penalty_area_length, penalty_bottom)],
        [(d.length - d.goal_area_length, goal_top), (d.length, goal_top), (d.length, goal_bottom), (d.length - d.goal_area_length, goal_bottom)],
    ]
    center = (d.length / 2.0, d.width / 2.0)
    polylines.append(
        [
            (
                center[0] + d.center_circle_radius * np.cos(theta),
                center[1] + d.center_circle_radius * np.sin(theta),
            )
            for theta in np.linspace(0.0, 2.0 * np.pi, 241)
        ]
    )
    for left in (True, False):
        mark_x = d.penalty_mark_distance if left else d.length - d.penalty_mark_distance
        arc = []
        for theta in np.linspace(0.0, 2.0 * np.pi, 241):
            x = mark_x + d.center_circle_radius * np.cos(theta)
            y = d.width / 2.0 + d.center_circle_radius * np.sin(theta)
            if left and x >= d.penalty_area_length:
                arc.append((x, y))
            elif not left and x <= d.length - d.penalty_area_length:
                arc.append((x, y))
        polylines.append(arc)
    return [_sampled_polyline(polyline) for polyline in polylines if len(polyline) >= 2]


def pitch_template_points(dimensions: PitchDimensions | None = None) -> np.ndarray:
    points = [point for line in pitch_polylines(dimensions) for point in line]
    return np.asarray(points, dtype=np.float32)


def draw_projected_pitch(
    frame: np.ndarray,
    pitch_to_image: np.ndarray,
    dimensions: PitchDimensions | None = None,
    color: tuple[int, int, int] = (30, 235, 255),
) -> None:
    """Draw metric pitch markings onto a video frame using pitch-to-image H."""
    rect = (0, 0, frame.shape[1], frame.shape[0])
    for line in pitch_polylines(dimensions):
        projected = cv2.perspectiveTransform(
            np.asarray(line, dtype=np.float32).reshape(-1, 1, 2),
            pitch_to_image,
        ).reshape(-1, 2)
        if not np.isfinite(projected).all():
            continue
        for start, end in zip(projected, projected[1:]):
            p1 = (int(round(start[0])), int(round(start[1])))
            p2 = (int(round(end[0])), int(round(end[1])))
            ok, clipped_start, clipped_end = cv2.clipLine(rect, p1, p2)
            if ok:
                cv2.line(frame, clipped_start, clipped_end, color, 2, cv2.LINE_AA)


def line_alignment_error(
    pitch_to_image: np.ndarray,
    line_mask: np.ndarray,
    dimensions: PitchDimensions | None = None,
) -> float:
    """Robust pixel distance between projected pitch geometry and image lines."""
    distance_map = cv2.distanceTransform(255 - line_mask, cv2.DIST_L2, 5)
    projected = cv2.perspectiveTransform(
        pitch_template_points(dimensions).reshape(-1, 1, 2),
        pitch_to_image,
    ).reshape(-1, 2)
    height, width = line_mask.shape[:2]
    valid = (
        np.isfinite(projected).all(axis=1)
        & (projected[:, 0] >= 0)
        & (projected[:, 0] < width)
        & (projected[:, 1] >= 0)
        & (projected[:, 1] < height)
    )
    if int(valid.sum()) < 250:
        return float("inf")
    xy = np.rint(projected[valid]).astype(np.int32)
    xy[:, 0] = np.clip(xy[:, 0], 0, width - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, height - 1)
    distances = distance_map[xy[:, 1], xy[:, 0]]
    clipped = np.minimum(distances, 40.0)
    return float(np.percentile(clipped, 65) + 0.25 * clipped.mean())
