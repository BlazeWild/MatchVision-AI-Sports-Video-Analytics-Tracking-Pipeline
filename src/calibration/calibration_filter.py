"""Validation helpers for accepting or rejecting pitch calibrations."""

from __future__ import annotations

from dataclasses import dataclass

from src.calibration.pitch_geometry import PitchDimensions, Point2D
from src.calibration.pixel_to_pitch import HomographyPixelToPitch


@dataclass(frozen=True, slots=True)
class CalibrationThresholds:
    min_inlier_points: int = 4
    max_reprojection_error_px: float = 25.0
    pitch_margin_m: float = 2.0


def pitch_point_is_valid(
    point: Point2D,
    dimensions: PitchDimensions | None = None,
    margin_m: float = 0.0,
) -> bool:
    d = dimensions or PitchDimensions()
    x, y = point
    return -margin_m <= x <= d.length + margin_m and -margin_m <= y <= d.width + margin_m


def calibration_is_valid(
    calibration: HomographyPixelToPitch,
    thresholds: CalibrationThresholds | None = None,
) -> bool:
    limits = thresholds or CalibrationThresholds()
    inliers = sum(calibration.inlier_mask) if calibration.inlier_mask else 0
    if inliers < limits.min_inlier_points:
        return False
    if calibration.reprojection_error_px is None:
        return False
    return calibration.reprojection_error_px <= limits.max_reprojection_error_px
