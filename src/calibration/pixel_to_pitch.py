"""Homography-backed conversion between video pixels and pitch metres."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

import cv2
import numpy as np

from src.calibration.pitch_geometry import PitchDimensions, Point2D


def _as_points(points: Iterable[Point2D]) -> np.ndarray:
    arr = np.asarray(list(points), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("Expected a sequence of (x, y) points")
    return arr


@dataclass(slots=True)
class HomographyPixelToPitch:
    """Planar mapping from image pixels to top-left-origin pitch metres."""

    image_to_pitch: np.ndarray
    pitch_to_image: np.ndarray
    dimensions: PitchDimensions = field(default_factory=PitchDimensions)
    reprojection_error_px: float | None = None
    inlier_mask: list[bool] = field(default_factory=list)
    source: str = "homography"

    @classmethod
    def from_image_to_pitch_matrix(
        cls,
        image_to_pitch: np.ndarray,
        dimensions: PitchDimensions | None = None,
        source: str = "homography",
    ) -> "HomographyPixelToPitch":
        """Create a transform from a 3x3 image->top-left-pitch matrix."""

        matrix = np.asarray(image_to_pitch, dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError("image_to_pitch must be a 3x3 homography matrix")
        return cls(
            image_to_pitch=matrix,
            pitch_to_image=np.linalg.inv(matrix),
            dimensions=dimensions or PitchDimensions(),
            source=source,
        )

    @classmethod
    def from_centered_pitch_homography(
        cls,
        homography: np.ndarray,
        dimensions: PitchDimensions | None = None,
        source: str = "centered_pitch",
    ) -> "HomographyPixelToPitch":
        """Create a transform from image->centred-pitch homography output.

        PnLCalib exposes homographies that map image pixels into SoccerNet-style
        centred pitch metres: x=0/y=0 at midfield. The minimap uses top-left
        origin metres, so this applies the required translation.
        """

        d = dimensions or PitchDimensions()
        h = np.asarray(homography, dtype=np.float64)
        if h.shape != (3, 3):
            raise ValueError("Centered pitch homography must be a 3x3 matrix")
        translate_to_top_left = np.eye(3, dtype=np.float64)
        translate_to_top_left[0, 2] = d.length / 2.0
        translate_to_top_left[1, 2] = d.width / 2.0
        return cls.from_image_to_pitch_matrix(
            translate_to_top_left @ h,
            dimensions=d,
            source=source,
        )

    @classmethod
    def from_pnlcalib_homography(
        cls,
        homography: np.ndarray,
        dimensions: PitchDimensions | None = None,
    ) -> "HomographyPixelToPitch":
        """Create a transform from PnLCalib's image->centred-pitch homography."""

        return cls.from_centered_pitch_homography(
            homography,
            dimensions=dimensions,
            source="pnlcalib",
        )

    @classmethod
    def from_correspondences(
        cls,
        image_points: Iterable[Point2D],
        pitch_points: Iterable[Point2D],
        dimensions: PitchDimensions | None = None,
        ransac_reprojection_threshold: float | None = 5.0,
        source: str = "manual",
    ) -> "HomographyPixelToPitch":
        """Estimate image->pitch homography from at least four point pairs."""

        image_arr = _as_points(image_points)
        pitch_arr = _as_points(pitch_points)
        if len(image_arr) != len(pitch_arr):
            raise ValueError("image_points and pitch_points must have the same length")
        if len(image_arr) < 4:
            raise ValueError("At least four point correspondences are required")

        method = cv2.RANSAC if ransac_reprojection_threshold is not None else 0
        threshold = float(ransac_reprojection_threshold or 0.0)
        homography, mask = cv2.findHomography(image_arr, pitch_arr, method, threshold)
        if homography is None:
            raise RuntimeError("Could not estimate a valid image-to-pitch homography")

        pitch_to_image = np.linalg.inv(homography)
        projected_image = cv2.perspectiveTransform(
            pitch_arr.reshape(-1, 1, 2),
            pitch_to_image,
        ).reshape(-1, 2)
        errors = np.linalg.norm(projected_image - image_arr, axis=1)
        if mask is not None and mask.size:
            inliers = mask.astype(bool).ravel()
            error_source = errors[inliers] if np.any(inliers) else errors
            inlier_mask = inliers.tolist()
        else:
            error_source = errors
            inlier_mask = [True] * len(errors)

        return cls(
            image_to_pitch=homography.astype(np.float64),
            pitch_to_image=pitch_to_image.astype(np.float64),
            dimensions=dimensions or PitchDimensions(),
            reprojection_error_px=float(np.mean(error_source)),
            inlier_mask=inlier_mask,
            source=source,
        )

    @classmethod
    def from_named_points(
        cls,
        image_points_by_name: Mapping[str, Point2D],
        pitch_points_by_name: Mapping[str, Point2D],
        dimensions: PitchDimensions | None = None,
        ransac_reprojection_threshold: float | None = 5.0,
        source: str = "manual",
    ) -> "HomographyPixelToPitch":
        names = [name for name in image_points_by_name if name in pitch_points_by_name]
        if len(names) < 4:
            raise ValueError("Need at least four named points present in both mappings")
        return cls.from_correspondences(
            [image_points_by_name[name] for name in names],
            [pitch_points_by_name[name] for name in names],
            dimensions=dimensions,
            ransac_reprojection_threshold=ransac_reprojection_threshold,
            source=source,
        )

    def pixel_to_pitch(self, point: Point2D) -> Point2D:
        projected = cv2.perspectiveTransform(
            np.asarray([[point]], dtype=np.float32),
            self.image_to_pitch,
        )[0, 0]
        return (float(projected[0]), float(projected[1]))

    def pitch_to_pixel(self, point: Point2D) -> Point2D:
        projected = cv2.perspectiveTransform(
            np.asarray([[point]], dtype=np.float32),
            self.pitch_to_image,
        )[0, 0]
        return (float(projected[0]), float(projected[1]))


def bbox_footpoint(box: tuple[float, float, float, float]) -> Point2D:
    """Approximate a player's ground-contact point from an xyxy box."""

    x1, _y1, x2, y2 = box
    return ((x1 + x2) / 2.0, y2)


def bbox_center(box: tuple[float, float, float, float]) -> Point2D:
    """Use centre projection for ball boxes, which may not be on the ground."""

    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
