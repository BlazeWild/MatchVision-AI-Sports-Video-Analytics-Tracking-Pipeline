from __future__ import annotations

import numpy as np

from src.calibration.pitch_geometry import PitchDimensions, canonical_field_points
from src.calibration.pixel_to_pitch import HomographyPixelToPitch, bbox_footpoint
from src.visualization.minimap import draw_pitch, pitch_to_canvas


def test_canonical_pitch_points_use_top_left_origin() -> None:
    dims = PitchDimensions()
    points = canonical_field_points(dims)

    assert points["TL_PITCH_CORNER"] == (0.0, 0.0)
    assert points["BR_PITCH_CORNER"] == (105.0, 68.0)
    assert points["CENTER_MARK"] == (52.5, 34.0)
    assert points["L_PENALTY_MARK"] == (11.0, 34.0)
    assert points["R_PENALTY_MARK"] == (94.0, 34.0)


def test_official_pitch_landmark_aliases_match_105x68_template() -> None:
    points = canonical_field_points(PitchDimensions())

    expected = {
        "top_left_corner": (0.0, 0.0),
        "top_right_corner": (105.0, 0.0),
        "bottom_right_corner": (105.0, 68.0),
        "bottom_left_corner": (0.0, 68.0),
        "halfway_top": (52.5, 0.0),
        "centre_mark": (52.5, 34.0),
        "halfway_bottom": (52.5, 68.0),
        "centre_circle_left": (43.35, 34.0),
        "centre_circle_right": (61.65, 34.0),
        "centre_circle_top": (52.5, 24.85),
        "centre_circle_bottom": (52.5, 43.15),
        "left_pa_goal_top": (0.0, 13.84),
        "left_pa_front_top": (16.5, 13.84),
        "left_pa_front_bottom": (16.5, 54.16),
        "left_pa_goal_bottom": (0.0, 54.16),
        "right_pa_front_top": (88.5, 13.84),
        "right_pa_goal_top": (105.0, 13.84),
        "right_pa_goal_bottom": (105.0, 54.16),
        "right_pa_front_bottom": (88.5, 54.16),
        "left_ga_goal_top": (0.0, 24.84),
        "left_ga_front_top": (5.5, 24.84),
        "left_ga_front_bottom": (5.5, 43.16),
        "left_ga_goal_bottom": (0.0, 43.16),
        "right_ga_front_top": (99.5, 24.84),
        "right_ga_goal_top": (105.0, 24.84),
        "right_ga_goal_bottom": (105.0, 43.16),
        "right_ga_front_bottom": (99.5, 43.16),
        "left_penalty_mark": (11.0, 34.0),
        "right_penalty_mark": (94.0, 34.0),
        "left_goal_upper_post": (0.0, 30.34),
        "left_goal_lower_post": (0.0, 37.66),
        "right_goal_upper_post": (105.0, 30.34),
        "right_goal_lower_post": (105.0, 37.66),
    }

    for name, coordinate in expected.items():
        assert np.allclose(points[name], coordinate, atol=1e-4), name

    assert np.allclose(points["left_arc_top"], (16.5, 26.6875), atol=1e-4)
    assert np.allclose(points["left_arc_bottom"], (16.5, 41.3125), atol=1e-4)
    assert np.allclose(points["right_arc_top"], (88.5, 26.6875), atol=1e-4)
    assert np.allclose(points["right_arc_bottom"], (88.5, 41.3125), atol=1e-4)


def test_homography_maps_pixels_to_pitch_metres() -> None:
    image_points = [(100.0, 200.0), (1100.0, 200.0), (1100.0, 700.0), (100.0, 700.0)]
    pitch_points = [(0.0, 0.0), (105.0, 0.0), (105.0, 68.0), (0.0, 68.0)]

    transform = HomographyPixelToPitch.from_correspondences(
        image_points,
        pitch_points,
        ransac_reprojection_threshold=None,
    )

    projected = transform.pixel_to_pitch((600.0, 450.0))
    assert np.allclose(projected, (52.5, 34.0), atol=1e-4)
    assert transform.reprojection_error_px is not None
    assert transform.reprojection_error_px < 1e-3


def test_pnlcalib_centered_homography_is_translated_to_top_left_pitch() -> None:
    transform = HomographyPixelToPitch.from_pnlcalib_homography(np.eye(3))

    assert transform.source == "pnlcalib"
    assert np.allclose(transform.pixel_to_pitch((0.0, 0.0)), (52.5, 34.0))

def test_bbox_footpoint_uses_bottom_center() -> None:
    assert bbox_footpoint((10.0, 20.0, 30.0, 80.0)) == (20.0, 80.0)


def test_minimap_respects_pitch_ratio() -> None:
    pitch = draw_pitch(canvas_width=1050, canvas_height=680)

    assert pitch.shape == (680, 1050, 3)
    assert pitch_to_canvas((105.0, 68.0)) == (1050, 680)
