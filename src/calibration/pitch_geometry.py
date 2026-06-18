"""Metric football pitch geometry used by calibration and minimap rendering."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt


Point2D = tuple[float, float]


@dataclass(frozen=True, slots=True)
class PitchDimensions:
    """FIFA-style pitch dimensions in metres.

    Coordinates use a top-left origin for the 2D minimap:
    x grows left-to-right from 0 to length, y grows top-to-bottom from 0 to width.
    """

    length: float = 105.0
    width: float = 68.0
    penalty_area_length: float = 16.5
    penalty_area_width: float = 40.32
    goal_area_length: float = 5.5
    goal_area_width: float = 18.32
    goal_width: float = 7.32
    center_circle_radius: float = 9.15
    penalty_mark_distance: float = 11.0


def canonical_field_points(dimensions: PitchDimensions | None = None) -> dict[str, Point2D]:
    """Return named pitch landmarks in top-left-origin metres."""

    d = dimensions or PitchDimensions()
    half_width = d.width / 2.0
    penalty_top = (d.width - d.penalty_area_width) / 2.0
    penalty_bottom = (d.width + d.penalty_area_width) / 2.0
    goal_area_top = (d.width - d.goal_area_width) / 2.0
    goal_area_bottom = (d.width + d.goal_area_width) / 2.0
    goal_top = (d.width - d.goal_width) / 2.0
    goal_bottom = (d.width + d.goal_width) / 2.0

    arc_dx = d.penalty_area_length - d.penalty_mark_distance
    arc_dy = sqrt(max(0.0, d.center_circle_radius**2 - arc_dx**2))
    left_arc_top = half_width - arc_dy
    left_arc_bottom = half_width + arc_dy

    right_penalty_x = d.length - d.penalty_area_length
    right_penalty_mark_x = d.length - d.penalty_mark_distance

    points = {
        "TL_PITCH_CORNER": (0.0, 0.0),
        "TR_PITCH_CORNER": (d.length, 0.0),
        "BL_PITCH_CORNER": (0.0, d.width),
        "BR_PITCH_CORNER": (d.length, d.width),
        "CENTER_MARK": (d.length / 2.0, half_width),
        "T_TOUCH_AND_HALFWAY_LINES_INTERSECTION": (d.length / 2.0, 0.0),
        "B_TOUCH_AND_HALFWAY_LINES_INTERSECTION": (d.length / 2.0, d.width),
        "T_HALFWAY_LINE_AND_CENTER_CIRCLE_INTERSECTION": (
            d.length / 2.0,
            half_width - d.center_circle_radius,
        ),
        "B_HALFWAY_LINE_AND_CENTER_CIRCLE_INTERSECTION": (
            d.length / 2.0,
            half_width + d.center_circle_radius,
        ),
        "L_PENALTY_MARK": (d.penalty_mark_distance, half_width),
        "R_PENALTY_MARK": (right_penalty_mark_x, half_width),
        "L_PENALTY_AREA_TL_CORNER": (0.0, penalty_top),
        "L_PENALTY_AREA_TR_CORNER": (d.penalty_area_length, penalty_top),
        "L_PENALTY_AREA_BL_CORNER": (0.0, penalty_bottom),
        "L_PENALTY_AREA_BR_CORNER": (d.penalty_area_length, penalty_bottom),
        "R_PENALTY_AREA_TL_CORNER": (right_penalty_x, penalty_top),
        "R_PENALTY_AREA_TR_CORNER": (d.length, penalty_top),
        "R_PENALTY_AREA_BL_CORNER": (right_penalty_x, penalty_bottom),
        "R_PENALTY_AREA_BR_CORNER": (d.length, penalty_bottom),
        "L_GOAL_AREA_TL_CORNER": (0.0, goal_area_top),
        "L_GOAL_AREA_TR_CORNER": (d.goal_area_length, goal_area_top),
        "L_GOAL_AREA_BL_CORNER": (0.0, goal_area_bottom),
        "L_GOAL_AREA_BR_CORNER": (d.goal_area_length, goal_area_bottom),
        "R_GOAL_AREA_TL_CORNER": (d.length - d.goal_area_length, goal_area_top),
        "R_GOAL_AREA_TR_CORNER": (d.length, goal_area_top),
        "R_GOAL_AREA_BL_CORNER": (d.length - d.goal_area_length, goal_area_bottom),
        "R_GOAL_AREA_BR_CORNER": (d.length, goal_area_bottom),
        "L_GOAL_TOP_POST": (0.0, goal_top),
        "L_GOAL_BOTTOM_POST": (0.0, goal_bottom),
        "R_GOAL_TOP_POST": (d.length, goal_top),
        "R_GOAL_BOTTOM_POST": (d.length, goal_bottom),
        "TL_16M_LINE_AND_PENALTY_ARC_INTERSECTION": (
            d.penalty_area_length,
            left_arc_top,
        ),
        "BL_16M_LINE_AND_PENALTY_ARC_INTERSECTION": (
            d.penalty_area_length,
            left_arc_bottom,
        ),
        "TR_16M_LINE_AND_PENALTY_ARC_INTERSECTION": (
            right_penalty_x,
            left_arc_top,
        ),
        "BR_16M_LINE_AND_PENALTY_ARC_INTERSECTION": (
            right_penalty_x,
            left_arc_bottom,
        ),
    }
    points.update(
        {
            "top_left_corner": points["TL_PITCH_CORNER"],
            "top_right_corner": points["TR_PITCH_CORNER"],
            "bottom_right_corner": points["BR_PITCH_CORNER"],
            "bottom_left_corner": points["BL_PITCH_CORNER"],
            "halfway_top": points["T_TOUCH_AND_HALFWAY_LINES_INTERSECTION"],
            "centre_mark": points["CENTER_MARK"],
            "halfway_bottom": points["B_TOUCH_AND_HALFWAY_LINES_INTERSECTION"],
            "centre_circle_left": (
                d.length / 2.0 - d.center_circle_radius,
                half_width,
            ),
            "centre_circle_right": (
                d.length / 2.0 + d.center_circle_radius,
                half_width,
            ),
            "centre_circle_top": points[
                "T_HALFWAY_LINE_AND_CENTER_CIRCLE_INTERSECTION"
            ],
            "centre_circle_bottom": points[
                "B_HALFWAY_LINE_AND_CENTER_CIRCLE_INTERSECTION"
            ],
            "left_pa_goal_top": points["L_PENALTY_AREA_TL_CORNER"],
            "left_pa_front_top": points["L_PENALTY_AREA_TR_CORNER"],
            "left_pa_front_bottom": points["L_PENALTY_AREA_BR_CORNER"],
            "left_pa_goal_bottom": points["L_PENALTY_AREA_BL_CORNER"],
            "right_pa_front_top": points["R_PENALTY_AREA_TL_CORNER"],
            "right_pa_goal_top": points["R_PENALTY_AREA_TR_CORNER"],
            "right_pa_goal_bottom": points["R_PENALTY_AREA_BR_CORNER"],
            "right_pa_front_bottom": points["R_PENALTY_AREA_BL_CORNER"],
            "left_ga_goal_top": points["L_GOAL_AREA_TL_CORNER"],
            "left_ga_front_top": points["L_GOAL_AREA_TR_CORNER"],
            "left_ga_front_bottom": points["L_GOAL_AREA_BR_CORNER"],
            "left_ga_goal_bottom": points["L_GOAL_AREA_BL_CORNER"],
            "right_ga_front_top": points["R_GOAL_AREA_TL_CORNER"],
            "right_ga_goal_top": points["R_GOAL_AREA_TR_CORNER"],
            "right_ga_goal_bottom": points["R_GOAL_AREA_BR_CORNER"],
            "right_ga_front_bottom": points["R_GOAL_AREA_BL_CORNER"],
            "left_penalty_mark": points["L_PENALTY_MARK"],
            "right_penalty_mark": points["R_PENALTY_MARK"],
            "left_arc_top": points["TL_16M_LINE_AND_PENALTY_ARC_INTERSECTION"],
            "left_arc_bottom": points["BL_16M_LINE_AND_PENALTY_ARC_INTERSECTION"],
            "right_arc_top": points["TR_16M_LINE_AND_PENALTY_ARC_INTERSECTION"],
            "right_arc_bottom": points["BR_16M_LINE_AND_PENALTY_ARC_INTERSECTION"],
            "left_goal_upper_post": points["L_GOAL_TOP_POST"],
            "left_goal_lower_post": points["L_GOAL_BOTTOM_POST"],
            "right_goal_upper_post": points["R_GOAL_TOP_POST"],
            "right_goal_lower_post": points["R_GOAL_BOTTOM_POST"],
        }
    )
    return points


def centered_to_top_left(point: Point2D, dimensions: PitchDimensions | None = None) -> Point2D:
    """Convert TVCalib/SoccerNet centred pitch coordinates to top-left-origin metres."""

    d = dimensions or PitchDimensions()
    return (point[0] + d.length / 2.0, point[1] + d.width / 2.0)


def top_left_to_centered(point: Point2D, dimensions: PitchDimensions | None = None) -> Point2D:
    """Convert top-left-origin pitch coordinates to TVCalib/SoccerNet centred metres."""

    d = dimensions or PitchDimensions()
    return (point[0] - d.length / 2.0, point[1] - d.width / 2.0)
