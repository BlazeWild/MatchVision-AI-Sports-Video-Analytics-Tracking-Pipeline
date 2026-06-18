"""Run PnLCalib over an image folder and export per-frame homographies.

The output JSONL keeps PnLCalib's image->centred-pitch homography and also
stores the translated image->top-left-pitch matrix used by this repository.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PNL_ROOT = ROOT / "external" / "pnlcalib"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PNL_ROOT) not in sys.path:
    sys.path.insert(0, str(PNL_ROOT))

from src.calibration.pitch_geometry import PitchDimensions, Point2D
from src.calibration.pixel_to_pitch import HomographyPixelToPitch


LINE_NAMES = [
    "Big rect. left bottom",
    "Big rect. left main",
    "Big rect. left top",
    "Big rect. right bottom",
    "Big rect. right main",
    "Big rect. right top",
    "Goal left crossbar",
    "Goal left post left ",
    "Goal left post right",
    "Goal right crossbar",
    "Goal right post left",
    "Goal right post right",
    "Middle line",
    "Side line bottom",
    "Side line left",
    "Side line right",
    "Side line top",
    "Small rect. left bottom",
    "Small rect. left main",
    "Small rect. left top",
    "Small rect. right bottom",
    "Small rect. right main",
    "Small rect. right top",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--weights-kp",
        default="external/pnlcalib/weights/SV_kp",
        help="PnLCalib single-view keypoint weights.",
    )
    parser.add_argument(
        "--weights-line",
        default="external/pnlcalib/weights/SV_lines",
        help="PnLCalib single-view line-extremity weights.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--kp-threshold", type=float, default=0.3434)
    parser.add_argument("--line-threshold", type=float, default=0.7867)
    parser.add_argument("--max-reprojection-error", type=float, default=12.0)
    parser.add_argument("--min-keypoints", type=int, default=4)
    parser.add_argument("--min-lines", type=int, default=2)
    parser.add_argument("--pnl-refine", action="store_true")
    parser.add_argument(
        "--refit-from-keypoints",
        action="store_true",
        help="Re-estimate a pitch-to-image homography directly from exported PnLCalib semantic keypoints.",
    )
    parser.add_argument(
        "--use-keypoint-refit",
        action="store_true",
        help="When --refit-from-keypoints succeeds, use that homography for exported top-left matrices and debug drawing.",
    )
    parser.add_argument("--keypoint-refit-threshold", type=float, default=0.30)
    parser.add_argument("--debug-width", type=int, default=1280)
    return parser.parse_args()


def normalize_device(device: str) -> str:
    if device == "cpu" or device.startswith("cuda"):
        return device
    if device.isdigit():
        return f"cuda:{device}"
    return device


def frame_index_from_path(path: Path) -> int:
    matches = re.findall(r"\d+", path.stem)
    if not matches:
        raise ValueError(f"Could not parse frame index from {path.name}")
    return int(matches[-1])


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def sampled_line(points: list[Point2D], step_m: float = 0.5) -> list[Point2D]:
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


def pitch_polylines(dimensions: PitchDimensions) -> list[list[Point2D]]:
    d = dimensions
    penalty_top = (d.width - d.penalty_area_width) / 2.0
    penalty_bottom = (d.width + d.penalty_area_width) / 2.0
    goal_top = (d.width - d.goal_area_width) / 2.0
    goal_bottom = (d.width + d.goal_area_width) / 2.0
    lines: list[list[Point2D]] = [
        [(0.0, 0.0), (d.length, 0.0), (d.length, d.width), (0.0, d.width), (0.0, 0.0)],
        [(d.length / 2.0, 0.0), (d.length / 2.0, d.width)],
        [(0.0, penalty_top), (d.penalty_area_length, penalty_top), (d.penalty_area_length, penalty_bottom), (0.0, penalty_bottom)],
        [(0.0, goal_top), (d.goal_area_length, goal_top), (d.goal_area_length, goal_bottom), (0.0, goal_bottom)],
        [(d.length - d.penalty_area_length, penalty_top), (d.length, penalty_top), (d.length, penalty_bottom), (d.length - d.penalty_area_length, penalty_bottom)],
        [(d.length - d.goal_area_length, goal_top), (d.length, goal_top), (d.length, goal_bottom), (d.length - d.goal_area_length, goal_bottom)],
    ]
    center = (d.length / 2.0, d.width / 2.0)
    lines.append(
        [
            (
                center[0] + d.center_circle_radius * np.cos(theta),
                center[1] + d.center_circle_radius * np.sin(theta),
            )
            for theta in np.linspace(0.0, 2.0 * np.pi, 181)
        ]
    )
    for left in (True, False):
        mark_x = d.penalty_mark_distance if left else d.length - d.penalty_mark_distance
        arc = []
        for theta in np.linspace(0.0, 2.0 * np.pi, 181):
            x = mark_x + d.center_circle_radius * np.cos(theta)
            y = d.width / 2.0 + d.center_circle_radius * np.sin(theta)
            if left and x >= d.penalty_area_length:
                arc.append((x, y))
            elif not left and x <= d.length - d.penalty_area_length:
                arc.append((x, y))
        lines.append(arc)
    return [sampled_line(line) for line in lines if len(line) >= 2]


KPT_WORLD_TOP_LEFT = {
    1: (0.0, 0.0),
    2: (52.5, 0.0),
    3: (105.0, 0.0),
    4: (0.0, 13.84),
    5: (16.5, 13.84),
    6: (88.5, 13.84),
    7: (105.0, 13.84),
    8: (0.0, 24.84),
    9: (5.5, 24.84),
    10: (99.5, 24.84),
    11: (105.0, 24.84),
    12: (0.0, 30.34),
    13: (0.0, 30.34),
    14: (105.0, 30.34),
    15: (105.0, 30.34),
    16: (0.0, 37.66),
    17: (0.0, 37.66),
    18: (105.0, 37.66),
    19: (105.0, 37.66),
    20: (0.0, 43.16),
    21: (5.5, 43.16),
    22: (99.5, 43.16),
    23: (105.0, 43.16),
    24: (0.0, 54.16),
    25: (16.5, 54.16),
    26: (88.5, 54.16),
    27: (105.0, 54.16),
    28: (0.0, 68.0),
    29: (52.5, 68.0),
    30: (105.0, 68.0),
    31: (16.5, 26.68),
    32: (52.5, 24.85),
    33: (88.5, 26.68),
    34: (16.5, 41.31),
    35: (52.5, 43.15),
    36: (88.5, 41.31),
    37: (19.99, 32.29),
    38: (43.68, 31.53),
    39: (61.31, 31.53),
    40: (85.0, 32.29),
    41: (19.99, 35.7),
    42: (43.68, 36.46),
    43: (61.31, 36.46),
    44: (85.0, 35.7),
    45: (11.0, 34.0),
    46: (16.5, 34.0),
    47: (20.15, 34.0),
    48: (46.03, 27.53),
    49: (58.97, 27.53),
    50: (43.35, 34.0),
    51: (52.5, 34.0),
    52: (61.5, 34.0),
    53: (46.03, 40.47),
    54: (58.97, 40.47),
    55: (84.85, 34.0),
    56: (88.5, 34.0),
    57: (94.0, 34.0),
}


def refit_transform_from_keypoints(
    keypoints: dict[int, Any] | dict[str, Any],
    dimensions: PitchDimensions,
    threshold: float,
) -> tuple[HomographyPixelToPitch | None, dict[str, Any]]:
    world_points = []
    image_points = []
    used_ids = []
    for key, value in keypoints.items():
        try:
            key_id = int(key)
            world = KPT_WORLD_TOP_LEFT[key_id]
            x = float(value["x"])
            y = float(value["y"])
            score = float(value.get("p", 0.0))
        except (KeyError, TypeError, ValueError):
            continue
        if score < threshold:
            continue
        world_points.append(world)
        image_points.append((x, y))
        used_ids.append(key_id)

    if len(world_points) < 4:
        return None, {"num_used_keypoints": len(world_points), "used_keypoint_ids": used_ids}

    world_arr = np.asarray(world_points, dtype=np.float32)
    image_arr = np.asarray(image_points, dtype=np.float32)
    h_pitch_to_image, mask = cv2.findHomography(world_arr, image_arr, cv2.RANSAC, 8.0)
    if h_pitch_to_image is None:
        h_pitch_to_image, mask = cv2.findHomography(world_arr, image_arr, 0)
    if h_pitch_to_image is None:
        return None, {"num_used_keypoints": len(world_points), "used_keypoint_ids": used_ids}

    projected = cv2.perspectiveTransform(world_arr.reshape(-1, 1, 2), h_pitch_to_image).reshape(-1, 2)
    errors = np.linalg.norm(projected - image_arr, axis=1)
    inliers = mask.astype(bool).ravel() if mask is not None and mask.size else np.ones(len(errors), dtype=bool)
    transform = HomographyPixelToPitch.from_image_to_pitch_matrix(
        np.linalg.inv(h_pitch_to_image),
        dimensions=dimensions,
        source="pnlcalib-keypoint-refit",
    )
    transform.reprojection_error_px = float(np.mean(errors[inliers])) if np.any(inliers) else float(np.mean(errors))
    transform.inlier_mask = inliers.tolist()
    return transform, {
        "num_used_keypoints": len(world_points),
        "used_keypoint_ids": used_ids,
        "num_inliers": int(inliers.sum()),
        "mean_error_px": float(np.mean(errors[inliers])) if np.any(inliers) else float(np.mean(errors)),
        "max_error_px": float(np.max(errors[inliers])) if np.any(inliers) else float(np.max(errors)),
    }


def draw_projected_pitch(
    frame: np.ndarray,
    transform: HomographyPixelToPitch,
    dimensions: PitchDimensions,
) -> None:
    height, width = frame.shape[:2]
    rect = (0, 0, width, height)
    for line in pitch_polylines(dimensions):
        projected = cv2.perspectiveTransform(
            np.asarray(line, dtype=np.float32).reshape(-1, 1, 2),
            transform.pitch_to_image,
        ).reshape(-1, 2)
        if not np.isfinite(projected).all():
            continue
        for a, b in zip(projected, projected[1:]):
            p1 = (int(round(a[0])), int(round(a[1])))
            p2 = (int(round(b[0])), int(round(b[1])))
            ok, clipped_a, clipped_b = cv2.clipLine(rect, p1, p2)
            if ok:
                cv2.line(frame, clipped_a, clipped_b, (30, 235, 255), 2, cv2.LINE_AA)


def draw_label(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    scale: float = 0.42,
) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_observations(frame: np.ndarray, keypoints: dict[Any, Any], lines: dict[Any, Any]) -> None:
    for key, value in lines.items():
        try:
            p1 = (int(round(value["x_1"])), int(round(value["y_1"])))
            p2 = (int(round(value["x_2"])), int(round(value["y_2"])))
        except (KeyError, TypeError, ValueError):
            continue
        cv2.line(frame, p1, p2, (255, 70, 255), 2, cv2.LINE_AA)
        label = LINE_NAMES[int(key) - 1] if str(key).isdigit() and 1 <= int(key) <= len(LINE_NAMES) else str(key)
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        draw_label(frame, label[:18], mid, (255, 170, 255), 0.35)

    for key, value in keypoints.items():
        try:
            point = (int(round(value["x"])), int(round(value["y"])))
            score = float(value.get("p", 0.0))
        except (KeyError, TypeError, ValueError):
            continue
        cv2.circle(frame, point, 7, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, point, 4, (0, 255, 255), -1, cv2.LINE_AA)
        draw_label(frame, f"kp{key}:{score:.2f}", (point[0] + 7, max(16, point[1] - 6)), (0, 255, 255), 0.34)


def resize_for_debug(image: np.ndarray, width: int) -> np.ndarray:
    height, src_width = image.shape[:2]
    scale = width / src_width
    return cv2.resize(image, (width, int(round(height * scale))), interpolation=cv2.INTER_AREA)


def load_models(device: str):
    import torch
    import yaml

    from model.cls_hrnet import get_cls_net
    from model.cls_hrnet_l import get_cls_net as get_cls_net_l

    cfg = yaml.safe_load((PNL_ROOT / "config" / "hrnetv2_w48.yaml").read_text())
    cfg_l = yaml.safe_load((PNL_ROOT / "config" / "hrnetv2_w48_l.yaml").read_text())
    model = get_cls_net(cfg)
    model_l = get_cls_net_l(cfg_l)
    return torch, model, model_l


def predict_observations(
    frame: np.ndarray,
    model,
    model_l,
    torch_module,
    device: str,
    kp_threshold: float,
    line_threshold: float,
) -> tuple[dict[int, Any], dict[int, Any], float]:
    from PIL import Image
    import torchvision.transforms as T
    import torchvision.transforms.functional as f

    from utils.utils_heatmap import (
        complete_keypoints,
        coords_to_dict,
        get_keypoints_from_heatmap_batch_maxpool,
        get_keypoints_from_heatmap_batch_maxpool_l,
    )

    started = time.perf_counter()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = f.to_tensor(Image.fromarray(rgb)).float().unsqueeze(0)
    _, _, h_original, w_original = tensor.size()
    if w_original != 960:
        tensor = T.Resize((540, 960))(tensor)
    tensor = tensor.to(device)
    _, _, h, w = tensor.size()

    with torch_module.no_grad():
        heatmaps = model(tensor)
        heatmaps_l = model_l(tensor)

    kp_coords = get_keypoints_from_heatmap_batch_maxpool(heatmaps[:, :-1, :, :])
    line_coords = get_keypoints_from_heatmap_batch_maxpool_l(heatmaps_l[:, :-1, :, :])
    kp_dict = coords_to_dict(kp_coords, threshold=kp_threshold)
    lines_dict = coords_to_dict(line_coords, threshold=line_threshold)
    kp_dict, lines_dict = complete_keypoints(kp_dict[0], lines_dict[0], w=w, h=h, normalize=True)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return kp_dict, lines_dict, elapsed_ms


def calibrate_frame(
    frame: np.ndarray,
    kp_dict: dict[int, Any],
    lines_dict: dict[int, Any],
    pnl_refine: bool,
):
    from utils.utils_calib import FramebyFrameCalib

    height, width = frame.shape[:2]
    cam_ground = FramebyFrameCalib(iwidth=width, iheight=height, denormalize=True)
    cam_ground.update(copy.deepcopy(kp_dict), copy.deepcopy(lines_dict))
    ground_result = cam_ground.heuristic_voting_ground(refine_lines=pnl_refine)

    cam_camera = FramebyFrameCalib(iwidth=width, iheight=height, denormalize=True)
    cam_camera.update(copy.deepcopy(kp_dict), copy.deepcopy(lines_dict))
    camera_result = cam_camera.heuristic_voting(refine_lines=pnl_refine)
    return ground_result, camera_result, cam_ground.keypoints_dict, cam_ground.lines_dict


def main() -> None:
    args = parse_args()
    device = normalize_device(args.device)
    images_path = Path(args.images_path)
    output_dir = Path(args.output_dir)
    debug_dir = output_dir / "debug"
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        path
        for path in images_path.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {images_path}")

    torch_module, model, model_l = load_models(device)
    model.load_state_dict(torch_module.load(args.weights_kp, map_location=device))
    model_l.load_state_dict(torch_module.load(args.weights_line, map_location=device))
    model.to(device).eval()
    model_l.to(device).eval()

    dimensions = PitchDimensions()
    jsonl_path = output_dir / "per_sample_output.jsonl"
    rows: list[dict[str, Any]] = []

    with jsonl_path.open("w", encoding="utf-8") as fp:
        for image_path in image_paths:
            frame = cv2.imread(str(image_path))
            if frame is None:
                print(f"skip {image_path}: could not read")
                continue
            frame_index = frame_index_from_path(image_path)
            kp_dict, lines_dict, inference_ms = predict_observations(
                frame,
                model,
                model_l,
                torch_module,
                device,
                args.kp_threshold,
                args.line_threshold,
            )
            ground_result, camera_result, pixel_keypoints, pixel_lines = calibrate_frame(
                frame,
                kp_dict,
                lines_dict,
                args.pnl_refine,
            )

            transform = None
            homography = None
            rep_err = None
            use_ransac = None
            if ground_result is not None:
                homography = np.asarray(ground_result["homography"], dtype=np.float64)
                rep_err = float(ground_result["rep_err"])
                use_ransac = float(ground_result["use_ransac"])
                transform = HomographyPixelToPitch.from_pnlcalib_homography(
                    homography,
                    dimensions=dimensions,
                )
                transform.reprojection_error_px = rep_err

            refit_transform = None
            refit_info = None
            if args.refit_from_keypoints:
                refit_transform, refit_info = refit_transform_from_keypoints(
                    pixel_keypoints,
                    dimensions,
                    args.keypoint_refit_threshold,
                )
                if args.use_keypoint_refit and refit_transform is not None:
                    transform = refit_transform

            line_supported = (
                transform is not None
                and rep_err is not None
                and rep_err <= args.max_reprojection_error
                and len(pixel_keypoints) >= args.min_keypoints
                and len(pixel_lines) >= args.min_lines
            )
            keypoint_supported = (
                refit_transform is not None
                and refit_info is not None
                and int(refit_info.get("num_used_keypoints", 0)) >= 8
                and int(refit_info.get("num_inliers", 0)) >= 6
                and float(refit_info.get("mean_error_px", float("inf"))) <= 4.0
                and float(refit_info.get("max_error_px", float("inf"))) <= 12.0
            )
            valid = line_supported or keypoint_supported
            validation_mode = (
                "lines+keypoints"
                if line_supported
                else "keypoint-refit"
                if keypoint_supported
                else "rejected"
            )
            camera_rep_err = None if camera_result is None else float(camera_result["rep_err"])

            row = {
                "image_id": image_path.name,
                "frame_index": frame_index,
                "valid": valid,
                "validation_mode": validation_mode,
                "reprojection_error_px": rep_err,
                "use_ransac": use_ransac,
                "mode": None if camera_result is None else camera_result.get("mode"),
                "camera_reprojection_error_px": camera_rep_err,
                "camera_use_ransac": None if camera_result is None else camera_result.get("use_ransac"),
                "camera_calib_plane": None if camera_result is None else camera_result.get("calib_plane"),
                "num_keypoints": len(pixel_keypoints),
                "num_lines": len(pixel_lines),
                "keypoints": pixel_keypoints,
                "lines": pixel_lines,
                "homography_coordinate_system": "image_pixels_to_centered_pitch_meters",
                "homography": None if homography is None else homography,
                "image_to_centered_pitch_homography": None if homography is None else homography,
                "image_to_pitch_homography_top_left": None if transform is None else transform.image_to_pitch,
                "pitch_to_image_homography_top_left": None if transform is None else transform.pitch_to_image,
                "keypoint_refit": refit_info,
                "image_to_pitch_homography_keypoint_refit": None if refit_transform is None else refit_transform.image_to_pitch,
                "pitch_to_image_homography_keypoint_refit": None if refit_transform is None else refit_transform.pitch_to_image,
                "pnl_refine": args.pnl_refine,
                "inference_ms": inference_ms,
                "camera_result": camera_result,
            }
            row = jsonable(row)
            fp.write(json.dumps(row) + "\n")
            rows.append(row)

            debug = frame.copy()
            if transform is not None:
                draw_projected_pitch(debug, transform, dimensions)
            draw_observations(debug, pixel_keypoints, pixel_lines)
            status = "ACCEPT" if valid else "REJECT"
            caption = (
                f"PnLCalib frame {frame_index} | {status} | "
                f"ground err={rep_err if rep_err is not None else float('nan'):.2f}px | "
                f"kps={len(pixel_keypoints)} lines={len(pixel_lines)} | "
                f"model {inference_ms:.1f}ms"
            )
            cv2.rectangle(debug, (0, 0), (debug.shape[1], 44), (0, 0, 0), -1)
            cv2.putText(debug, caption, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(
                str(debug_dir / f"{image_path.stem}_pnlcalib_debug.jpg"),
                resize_for_debug(debug, args.debug_width),
            )
            print(
                f"frame={frame_index} valid={valid} err={rep_err} "
                f"kps={len(pixel_keypoints)} lines={len(pixel_lines)}"
            )

    json_path = output_dir / "per_sample_output.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote={jsonl_path}")
    print(f"wrote={json_path}")
    print(f"debug_dir={debug_dir}")


if __name__ == "__main__":
    main()
