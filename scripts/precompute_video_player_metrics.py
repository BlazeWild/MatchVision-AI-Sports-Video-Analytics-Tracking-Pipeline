"""Precompute player pitch positions and distance/speed metrics for a video segment."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analytics.team_classifier import TeamClassifier
from src.calibration.calibration_filter import pitch_point_is_valid
from src.calibration.optical_flow_tracker import OpticalFlowTracker
from src.calibration.pitch_geometry import PitchDimensions
from src.calibration.pitch_projection import (
    detect_pitch_line_mask,
    draw_projected_pitch,
    line_alignment_error,
    pitch_template_points,
)
from src.calibration.pixel_to_pitch import HomographyPixelToPitch, bbox_center, bbox_footpoint
from src.common.schemas import BoundingBox, Track
from src.tracking.label_smoother import TrackLabelSmoother
from src.visualization.image_utils import letterbox
from src.visualization.minimap import MinimapPoint, draw_pitch

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover - optional dependency
    YOLO = None


TEAM_COLORS = {
    "Team_A": (255, 50, 50), # Blue (BGR)
    "Team_B": (50, 50, 255), # Red (BGR)
    "Unknown": (230, 230, 230),
    "Referee": (0, 210, 255),
    "ball": (40, 220, 240),
}

HOMOGRAPHY_KEYS = (
    "pitch_to_image_homography_final",
    "pitch_to_image_homography_refined",
    "pitch_to_image_homography_top_left",
    "pitch_to_image_homography_keypoint_refit",
)


@dataclass(slots=True)
class PlayerAccumulator:
    track_id: int
    display_name: str
    team_votes: Counter[str] = field(default_factory=Counter)
    positions: list[tuple[int, float, tuple[float, float]]] = field(default_factory=list)
    distance_m: float = 0.0
    max_speed_mps: float = 0.0

    def add_team_vote(self, team: str) -> None:
        if team and team != "Unknown":
            self.team_votes[team] += 1

    def add_position(
        self,
        frame_index: int,
        video_time_s: float,
        point: tuple[float, float],
        team: str,
        max_step_speed_mps: float,
    ) -> float | None:
        self.add_team_vote(team)
        instantaneous_speed = None
        if self.positions:
            _prev_frame, prev_time_s, prev_point = self.positions[-1]
            dt = max(1e-6, video_time_s - prev_time_s)
            step_distance = float(np.linalg.norm(np.asarray(point) - np.asarray(prev_point)))
            speed = step_distance / dt
            if speed <= max_step_speed_mps:
                self.distance_m += step_distance
                self.max_speed_mps = max(self.max_speed_mps, speed)
                instantaneous_speed = speed
        self.positions.append((frame_index, video_time_s, point))
        return instantaneous_speed

    @property
    def team(self) -> str:
        if not self.team_votes:
            return "Unknown"
        return self.team_votes.most_common(1)[0][0]

    def to_summary(self) -> dict:
        if not self.positions:
            active_seconds = 0.0
            first_frame = None
            last_frame = None
        else:
            active_seconds = max(0.0, self.positions[-1][1] - self.positions[0][1])
            first_frame = self.positions[0][0]
            last_frame = self.positions[-1][0]
        avg_speed = self.distance_m / active_seconds if active_seconds > 0 else 0.0
        return {
            "track_id": self.track_id,
            "display_name": self.display_name,
            "team": self.team,
            "frames_seen": len(self.positions),
            "first_frame": first_frame,
            "last_frame": last_frame,
            "active_seconds": round(active_seconds, 3),
            "distance_m": round(self.distance_m, 2),
            "avg_speed_mps": round(avg_speed, 2),
            "max_speed_mps": round(self.max_speed_mps, 2),
        }


@dataclass(slots=True)
class TeamState:
    team: str = "Unknown"
    pending_team: str = "Unknown"
    pending_count: int = 0


class TeamSmoother:
    def __init__(self, switch_frames: int = 3):
        self.switch_frames = switch_frames
        self.states: dict[int, TeamState] = {}

    def update(self, track_id: int, observed_team: str) -> str:
        observed_team = observed_team if observed_team in {"Team_A", "Team_B"} else "Unknown"
        state = self.states.setdefault(track_id, TeamState())
        if observed_team == "Unknown":
            return state.team
        if state.team == "Unknown" or observed_team == state.team:
            state.team = observed_team
            state.pending_team = "Unknown"
            state.pending_count = 0
            return state.team
        if observed_team == state.pending_team:
            state.pending_count += 1
        else:
            state.pending_team = observed_team
            state.pending_count = 1
        if state.pending_count >= self.switch_frames:
            state.team = observed_team
            state.pending_team = "Unknown"
            state.pending_count = 0
        return state.team


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default="data/video2.mp4")
    parser.add_argument("--start-frame", type=int, default=5000)
    parser.add_argument("--frames", type=int, default=3000)
    parser.add_argument("--max-frames", type=int, default=3000)
    parser.add_argument("--anchor-frame", type=int, default=5000)
    parser.add_argument(
        "--anchor-json",
        default="outputs/pitch_registration/video2_anchor_candidates/pnlcalib/per_sample_output.json",
    )
    parser.add_argument(
        "--weights",
        default="outputs/training_runs_soccana_ball_focus_v2/best/weights/best.pt",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--preview-fps", type=float, default=24.0)
    parser.add_argument("--preview-crf", type=int, default=24)
    parser.add_argument("--keep-raw-preview", action="store_true")
    parser.add_argument("--save-overlay-frames", action="store_true")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--max-flow-p95-shift-px", type=float, default=140.0)
    parser.add_argument("--max-line-error-px", type=float, default=18.0)
    parser.add_argument("--min-line-improvement-px", type=float, default=0.15)
    parser.add_argument("--max-step-speed-mps", type=float, default=12.0)
    parser.add_argument(
        "--output-dir",
        default="outputs/pitch_registration/video2_player_metrics_5000_7999_img960_fps24_3k",
    )
    return parser.parse_args()


def clamp_frame_request(args: argparse.Namespace) -> int:
    if args.end_frame is not None:
        if args.end_frame < args.start_frame:
            raise ValueError("--end-frame must be greater than or equal to --start-frame")
        requested = args.end_frame - args.start_frame + 1
    else:
        requested = args.frames
    return max(1, min(int(requested), int(args.max_frames)))


def normalize_h(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=np.float64)
    if abs(float(h[2, 2])) < 1e-9:
        return h
    return h / h[2, 2]


def load_anchor_rows(path: str | Path) -> list[dict]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return raw if isinstance(raw, list) else [json.loads(line) for line in str(raw).splitlines() if line.strip()]


def row_pitch_to_image(row: dict) -> np.ndarray | None:
    for key in HOMOGRAPHY_KEYS:
        if row.get(key) is not None:
            return normalize_h(np.asarray(row[key], dtype=np.float64))
    return None


def row_is_usable_anchor(row: dict) -> bool:
    if row.get("valid") is True:
        return True
    refit = row.get("keypoint_refit") or {}
    strong_refit = (
        int(refit.get("num_used_keypoints", 0)) >= 8
        and int(refit.get("num_inliers", 0)) >= 6
        and float(refit.get("mean_error_px", float("inf"))) <= 4.0
        and float(refit.get("max_error_px", float("inf"))) <= 12.0
    )
    legacy_keypoint_solution = (
        int(row.get("num_keypoints", 0)) >= 8
        and float(row.get("reprojection_error_px", float("inf"))) <= 4.0
    )
    return strong_refit or legacy_keypoint_solution


def load_all_homographies(path: str | Path) -> dict[int, np.ndarray]:
    rows = load_anchor_rows(path)
    homographies = {
        int(row["frame_index"]): h
        for row in rows
        if row.get("frame_index") is not None
        and row_is_usable_anchor(row)
        for h in [row_pitch_to_image(row)]
        if h is not None
    }
    if not homographies:
        raise RuntimeError(f"No pitch-to-image homographies found in {path}")
    return homographies


def homography_shift_p95(h_prev: np.ndarray, h_candidate: np.ndarray, dimensions: PitchDimensions) -> float:
    points = pitch_template_points(dimensions).reshape(-1, 1, 2)
    prev = cv2.perspectiveTransform(points, h_prev).reshape(-1, 2)
    candidate = cv2.perspectiveTransform(points, h_candidate).reshape(-1, 2)
    finite = np.isfinite(prev).all(axis=1) & np.isfinite(candidate).all(axis=1)
    if not finite.any():
        return float("inf")
    distances = np.linalg.norm(prev[finite] - candidate[finite], axis=1)
    return float(np.percentile(distances, 95))


def refine_homography(
    h_initial: np.ndarray,
    raw_mask: np.ndarray,
    frame_shape: tuple[int, int],
    maxiter: int = 50,
) -> np.ndarray:
    h_init = normalize_h(h_initial)

    # Render the projected pitch lines as a template
    template_3c = np.zeros((frame_shape[0], frame_shape[1], 3), dtype=np.uint8)
    draw_projected_pitch(template_3c, h_init, PitchDimensions())
    template = cv2.cvtColor(template_3c, cv2.COLOR_BGR2GRAY)

    scale = 0.25
    img1 = cv2.resize(template, (0, 0), fx=scale, fy=scale).astype(np.float32)
    img2 = cv2.resize(raw_mask, (0, 0), fx=scale, fy=scale).astype(np.float32)

    # Smooth images to increase basin of attraction
    img1 = cv2.GaussianBlur(img1, (5, 5), 0)
    img2 = cv2.GaussianBlur(img2, (5, 5), 0)

    warp_matrix_s = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, maxiter, 1e-5)

    try:
        cc, warp_matrix_s = cv2.findTransformECC(
            templateImage=img1,
            inputImage=img2,
            warpMatrix=warp_matrix_s,
            motionType=cv2.MOTION_AFFINE,
            criteria=criteria,
            inputMask=None,
            gaussFiltSize=3
        )

        warp_3x3_s = np.eye(3, 3, dtype=np.float64)
        warp_3x3_s[0:2, :] = warp_matrix_s

        Ms = np.array([
            [scale, 0, 0],
            [0, scale, 0],
            [0, 0, 1]
        ], dtype=np.float64)

        Ms_inv = np.array([
            [1.0/scale, 0, 0],
            [0, 1.0/scale, 0],
            [0, 0, 1]
        ], dtype=np.float64)

        warp_3x3 = Ms_inv @ warp_3x3_s @ Ms
        h_refined = warp_3x3 @ h_init
        return normalize_h(h_refined)

    except cv2.error:
        # ECC Affine Snapping Failed to converge
        return h_init


def refine_homography_if_better(
    h_initial: np.ndarray,
    raw_mask: np.ndarray,
    frame_shape: tuple[int, int],
    dimensions: PitchDimensions,
    max_error_px: float,
    min_improvement_px: float,
) -> tuple[np.ndarray, float, bool]:
    before = line_alignment_error(h_initial, raw_mask, dimensions)
    candidate = refine_homography(h_initial, raw_mask, frame_shape, 100)
    after = line_alignment_error(candidate, raw_mask, dimensions)
    accepted = (
        projected_pitch_is_sane(candidate, frame_shape, dimensions)
        and after <= max_error_px
        and after + min_improvement_px < before
    )
    return (candidate if accepted else h_initial), (after if accepted else before), accepted


def projected_pitch_is_sane(
    h_pitch_to_image: np.ndarray,
    frame_shape: tuple[int, int],
    dimensions: PitchDimensions,
) -> bool:
    if not np.isfinite(h_pitch_to_image).all() or abs(float(h_pitch_to_image[2, 2])) < 1e-9:
        return False
    height, width = frame_shape
    points = pitch_template_points(dimensions).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(points, h_pitch_to_image).reshape(-1, 2)
    finite = np.isfinite(projected).all(axis=1)
    in_bounds = (
        finite
        & (projected[:, 0] >= 0)
        & (projected[:, 0] < width)
        & (projected[:, 1] >= 0)
        & (projected[:, 1] < height)
    )
    visible = projected[in_bounds]
    if len(visible) < 300:
        return False
    x_span = float(np.percentile(visible[:, 0], 95) - np.percentile(visible[:, 0], 5))
    y_span = float(np.percentile(visible[:, 1], 95) - np.percentile(visible[:, 1], 5))
    return x_span >= width * 0.35 and y_span >= height * 0.16


def model_tracks_for_frame(model, frame: np.ndarray, args: argparse.Namespace) -> tuple[list[Track], float]:
    started_at = time.perf_counter()
    result = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        imgsz=args.imgsz,
        conf=0.20,
        iou=0.50,
        device=args.device,
        verbose=False,
    )[0]
    inference_ms = (time.perf_counter() - started_at) * 1000.0
    if result.boxes.id is None:
        return [], inference_ms

    tracks = []
    ids = result.boxes.id.cpu().numpy().astype(int).tolist()
    class_ids = result.boxes.cls.cpu().numpy().astype(int).tolist()
    confidences = result.boxes.conf.cpu().numpy().tolist()
    boxes = result.boxes.xyxy.cpu().numpy().tolist()
    for track_id, class_id, confidence, box in zip(ids, class_ids, confidences, boxes):
        label = str(result.names[int(class_id)]).lower()
        if label == "player" and confidence < 0.35:
            continue
        if label == "ball" and confidence < 0.20:
            continue
        if label == "referee" and confidence < 0.35:
            continue
        tracks.append(
            Track(
                track_id=int(track_id),
                label=label,
                confidence=float(confidence),
                bbox=BoundingBox(*[float(v) for v in box]),
            )
        )
    return tracks, inference_ms


def color_for_record(record: dict) -> tuple[int, int, int]:
    if record["label"] == "ball":
        return TEAM_COLORS["ball"]
    if record["label"] == "referee":
        return TEAM_COLORS["Referee"]
    return TEAM_COLORS.get(record.get("team") or "Unknown", TEAM_COLORS["Unknown"])


def draw_track_box(frame: np.ndarray, record: dict) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in record["bbox"]]
    color = color_for_record(record)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    cv2.circle(frame, tuple(int(round(v)) for v in record["image_point"]), 4, color, -1, cv2.LINE_AA)
    text = record["display_name"]
    cv2.putText(frame, text, (x1, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, (x1, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def build_minimap(records: list[dict], dimensions: PitchDimensions) -> tuple[np.ndarray, int]:
    points: list[MinimapPoint] = []
    for record in records:
        pitch_point = record.get("pitch_point")
        if pitch_point is None:
            continue
        label = record["display_name"] if record["label"] == "player" else record["label"][:1].upper()
        points.append(MinimapPoint(position=tuple(pitch_point), color=color_for_record(record), label=label, radius=7))
    return draw_pitch(1050, 680, dimensions, points), len(points)


def write_contact_sheet(images: list[np.ndarray], output_path: Path) -> None:
    if not images:
        return
    width = max(image.shape[1] for image in images)
    padded = []
    for image in images:
        if image.shape[1] == width:
            padded.append(image)
        else:
            padded.append(cv2.copyMakeBorder(image, 0, 0, 0, width - image.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0)))
    cv2.imwrite(str(output_path), np.vstack(padded))


def transcode_to_browser_mp4(
    raw_path: Path,
    final_path: Path,
    preview_fps: float,
    crf: int,
    keep_raw: bool,
) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return raw_path

    tmp_path = final_path.with_name(f"{final_path.stem}.tmp{final_path.suffix}")
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(raw_path),
        "-an",
        "-r",
        f"{preview_fps:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not tmp_path.exists():
        tmp_path.unlink(missing_ok=True)
        return raw_path

    tmp_path.replace(final_path)
    if not keep_raw:
        raw_path.unlink(missing_ok=True)
    return final_path


def initialize_segment_homography(
    cap: cv2.VideoCapture,
    args: argparse.Namespace,
    all_homographies: dict[int, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, str, dict, float, int]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Could not read start frame {args.start_frame}")

    if args.start_frame in all_homographies:
        h_curr = all_homographies[args.start_frame]
        source = "pnlcalib_raw"
        chosen_frame = args.start_frame
    else:
        prior_frames = [f for f in all_homographies if f <= args.start_frame]
        if prior_frames:
            chosen_frame = max(prior_frames)
        else:
            chosen_frame = min(all_homographies, key=lambda f: abs(f - args.start_frame))
        h_curr = all_homographies[chosen_frame]
        source = f"pnlcalib_fallback_{chosen_frame}"

    # Apply live ECC snapping on the very first frame too
    raw_mask = detect_pitch_line_mask(frame)
    h_curr, _line_error, accepted = refine_homography_if_better(
        h_curr,
        raw_mask,
        frame.shape[:2],
        PitchDimensions(),
        args.max_line_error_px,
        args.min_line_improvement_px,
    )
    source += "_ecc_refined" if accepted else "_ecc_rejected"

    flow_info = {"inliers": 0, "tracked": 0}
    flow_p95_shift = 0.0

    return frame, h_curr, source, flow_info, flow_p95_shift, chosen_frame


def main() -> None:
    args = parse_args()
    if YOLO is None:
        raise ImportError("ultralytics is required for this precompute script")
    frames_to_process = clamp_frame_request(args)

    output_dir = Path(args.output_dir)
    debug_dir = output_dir / "debug"
    overlay_dir = output_dir / "overlay_frames"
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)
    if args.save_overlay_frames:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    dimensions = PitchDimensions()
    all_homographies = load_all_homographies(args.anchor_json)
    model = YOLO(args.weights)
    if str(args.device).lower() != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(f"GPU device {args.device} requested, but CUDA is not available")
    compute_device = "cpu"
    if str(args.device).lower() != "cpu":
        device_index = int(str(args.device).split(":")[-1])
        compute_device = f"cuda:{device_index} ({torch.cuda.get_device_name(device_index)})"
    print(f"compute_device={compute_device} weights={args.weights} imgsz={args.imgsz}", flush=True)

    team_classifier = TeamClassifier(enabled=True, min_crop_height=6)
    team_smoother = TeamSmoother(switch_frames=5)
    label_smoother = TrackLabelSmoother()
    flow_tracker = OpticalFlowTracker(min_features=250, max_features=1200)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame, h_prev, start_homography_source, start_flow_info, start_flow_p95_shift, resolved_anchor_frame = initialize_segment_homography(
        cap,
        args,
        all_homographies,
    )
    flow_tracker.initialize(frame)
    preview_fps = float(args.preview_fps if args.preview_fps > 0 else fps)
    raw_writer_path = output_dir / "mapping_preview_raw.mp4"
    final_writer_path = output_dir / "mapping_preview.mp4"
    writer = cv2.VideoWriter(str(raw_writer_path), cv2.VideoWriter_fourcc(*"mp4v"), preview_fps, (1920, 540))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open writer: {raw_writer_path}")

    player_stats: dict[int, PlayerAccumulator] = {}
    frames = []
    sample_frames = []
    started_at = time.perf_counter()

    for offset in range(frames_to_process):
        frame_index = args.start_frame + offset
        if offset > 0:
            ok, frame = cap.read()
            if not ok:
                break
        raw_mask = detect_pitch_line_mask(frame)

        if offset == 0:
            h_curr = h_prev
            homography_source = start_homography_source
            flow_p95_shift = start_flow_p95_shift
            flow_info = start_flow_info
        else:
            if frame_index in all_homographies:
                h_cand = all_homographies[frame_index]
                shift = homography_shift_p95(h_prev, h_cand, dimensions)
                anchor_line_error = line_alignment_error(h_cand, raw_mask, dimensions)
                if (
                    projected_pitch_is_sane(h_cand, frame.shape[:2], dimensions)
                    and anchor_line_error <= args.max_line_error_px
                ):
                    h_curr = h_cand
                    homography_source = "pnlcalib_raw"
                    flow_p95_shift = shift
                    flow_info = {
                        "inliers": 0,
                        "tracked": 0,
                        "absolute_anchor": True,
                        "anchor_line_error_px": round(float(anchor_line_error), 3),
                    }
                    flow_tracker.initialize(frame)
                else:
                    h_curr = h_prev
                    homography_source = "pnlcalib_rejected_fallback"
                    flow_p95_shift = shift
                    flow_info = {
                        "inliers": 0,
                        "tracked": 0,
                        "absolute_anchor": False,
                        "anchor_line_error_px": round(float(anchor_line_error), 3),
                    }
            else:
                h_candidate, flow_info = flow_tracker.track(frame, h_prev)
                flow_p95_shift = homography_shift_p95(h_prev, h_candidate, dimensions)
                candidate_line_error = line_alignment_error(
                    h_candidate,
                    raw_mask,
                    dimensions,
                )
                if (
                    flow_p95_shift <= args.max_flow_p95_shift_px
                    and projected_pitch_is_sane(h_candidate, frame.shape[:2], dimensions)
                    and candidate_line_error <= args.max_line_error_px
                    and not flow_info.get("error")
                ):
                    h_curr = h_candidate
                    homography_source = "flow_guarded"
                    flow_info["candidate_line_error_px"] = round(
                        float(candidate_line_error),
                        3,
                    )
                else:
                    h_curr = h_prev
                    homography_source = "flow_rejected_prev_H"
                    flow_info["candidate_line_error_px"] = round(
                        float(candidate_line_error),
                        3,
                    )
                    flow_tracker.initialize(frame)

            h_curr, line_error_px, ecc_accepted = refine_homography_if_better(
                h_curr,
                raw_mask,
                frame.shape[:2],
                dimensions,
                args.max_line_error_px,
                args.min_line_improvement_px,
            )
            homography_source += "_line_snap" if ecc_accepted else "_line_rejected"

        transform = HomographyPixelToPitch.from_image_to_pitch_matrix(
            np.linalg.inv(h_curr),
            dimensions=dimensions,
            source=homography_source,
        )

        tracks, inference_ms = model_tracks_for_frame(model, frame, args)
        for track in tracks:
            jersey_team = team_classifier.classify_team_evidence(frame, track.bbox)
            force_player = track.label == "referee" and jersey_team is not None
            label_smoother.update(track, force_player=force_player)
            if force_player:
                track.team = jersey_team
        tracks = team_classifier.assign_teams(frame, tracks)
        video_time_s = frame_index / fps
        records = []
        for track in tracks:
            label = track.label.lower()
            box = (track.bbox.x1, track.bbox.y1, track.bbox.x2, track.bbox.y2)
            if label in {"player", "referee"}:
                image_point = bbox_footpoint(box)
            elif label == "ball":
                image_point = bbox_center(box)
            else:
                continue

            pitch_point = transform.pixel_to_pitch(image_point)
            if not pitch_point_is_valid(pitch_point, dimensions, margin_m=5.0):
                pitch_point = None

            display_name = label
            speed_mps = None
            team = track.team or "Unknown"
            if label == "player":
                team = team_smoother.update(track.track_id, team)
                if track.track_id not in player_stats:
                    player_stats[track.track_id] = PlayerAccumulator(
                        track_id=track.track_id,
                        display_name=f"P{len(player_stats) + 1}",
                    )
                display_name = player_stats[track.track_id].display_name
                if pitch_point is not None:
                    speed_mps = player_stats[track.track_id].add_position(
                        frame_index,
                        video_time_s,
                        pitch_point,
                        team,
                        args.max_step_speed_mps,
                    )
                else:
                    player_stats[track.track_id].add_team_vote(team)
            elif label == "referee":
                display_name = "Ref"
                team = "Referee"
            elif label == "ball":
                display_name = "Ball"
                team = ""

            records.append(
                {
                    "track_id": track.track_id,
                    "label": label,
                    "display_name": display_name,
                    "team": team,
                    "confidence": round(float(track.confidence), 4),
                    "bbox": [round(float(v), 2) for v in box],
                    "image_point": [round(float(v), 2) for v in image_point],
                    "pitch_point": None if pitch_point is None else [round(float(v), 3) for v in pitch_point],
                    "speed_mps": None if speed_mps is None else round(float(speed_mps), 2),
                }
            )

        annotated = frame.copy()
        try:
            draw_projected_pitch(annotated, h_curr, dimensions)
        except (TypeError, cv2.error, OverflowError):
            homography_source = f"{homography_source}_draw_skipped"
        for record in records:
            draw_track_box(annotated, record)
        overlay_panel = letterbox(annotated, 960, 540)
        overlay_path = None
        if args.save_overlay_frames:
            overlay_path = overlay_dir / f"frame_{frame_index:06d}.jpg"
            cv2.imwrite(str(overlay_path), overlay_panel, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        minimap, mapped_count = build_minimap(records, dimensions)
        composite = np.hstack([overlay_panel, letterbox(minimap, 960, 540)])
        cv2.rectangle(composite, (0, 0), (composite.shape[1], 40), (0, 0, 0), -1)
        caption = (
            f"video2 frame {frame_index} | H={homography_source} | "
            f"flow_inliers={flow_info.get('inliers', 0)} p95={flow_p95_shift:.1f}px | "
            f"tracks={len(records)} mapped={mapped_count} | YOLO={inference_ms:.1f}ms"
        )
        cv2.putText(composite, caption, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(composite)
        if offset in {
            0,
            max(0, frames_to_process // 4 - 1),
            max(0, frames_to_process // 2 - 1),
            max(0, (frames_to_process * 3) // 4 - 1),
            frames_to_process - 1,
        }:
            cv2.imwrite(str(debug_dir / f"frame_{frame_index:06d}.jpg"), composite)
            sample_frames.append(composite)

        frames.append(
            {
                "cache_index": offset,
                "frame_index": frame_index,
                "video_time_s": round(video_time_s, 3),
                "homography_source": homography_source,
                "flow_info": flow_info,
                "flow_p95_shift_px": round(float(flow_p95_shift), 3),
                "line_alignment_error_px": round(
                    float(line_alignment_error(h_curr, raw_mask, dimensions)), 3
                ),
                "inference_ms": round(float(inference_ms), 2),
                "mapped_count": mapped_count,
                "overlay_image": None if overlay_path is None else str(overlay_path),
                "pitch_to_image_homography": h_curr.tolist(),
                "tracks": records,
            }
        )
        h_prev = h_curr
        should_log = (
            offset < 5
            or offset + 1 == frames_to_process
            or (args.log_every > 0 and (offset + 1) % args.log_every == 0)
        )
        if should_log:
            print(
                f"frame {offset + 1}/{frames_to_process} video_frame={frame_index} "
                f"H={homography_source} tracks={len(records)} mapped={mapped_count}"
            )

    cap.release()
    writer.release()
    preview_path = transcode_to_browser_mp4(
        raw_writer_path,
        final_writer_path,
        preview_fps,
        args.preview_crf,
        args.keep_raw_preview,
    )

    summaries = [acc.to_summary() for acc in player_stats.values()]
    summaries.sort(key=lambda item: (-item["distance_m"], item["track_id"]))
    team_totals: dict[str, dict] = defaultdict(lambda: {"players": 0, "distance_m": 0.0})
    for item in summaries:
        team = item["team"]
        team_totals[team]["players"] += 1
        team_totals[team]["distance_m"] += item["distance_m"]
    team_stats = [
        {
            "team": team,
            "players": values["players"],
            "distance_m": round(float(values["distance_m"]), 2),
        }
        for team, values in sorted(team_totals.items())
    ]

    payload = {
        "video": args.video,
        "start_frame": args.start_frame,
        "end_frame": args.start_frame + len(frames) - 1 if frames else args.start_frame,
        "anchor_frame": resolved_anchor_frame,
        "requested_anchor_frame": args.anchor_frame,
        "frames_requested": frames_to_process,
        "frames_cached": len(frames),
        "fps": fps,
        "preview_fps": preview_fps,
        "source_width": source_width,
        "source_height": source_height,
        "weights": args.weights,
        "device": args.device,
        "compute_device": compute_device,
        "imgsz": args.imgsz,
        "detection_input": (
            f"Ultralytics letterbox to {args.imgsz}x{args.imgsz}; "
            f"{source_width}x{source_height} source keeps aspect ratio"
        ),
        "homography_tracking": "guarded pitch-masked optical flow + accepted line snap + absolute PnLCalib anchors",
        "pitch_dimensions": {"length": dimensions.length, "width": dimensions.width},
        "preview_video": str(preview_path),
        "overlay_dir": str(overlay_dir) if args.save_overlay_frames else None,
        "save_overlay_frames": bool(args.save_overlay_frames),
        "built_seconds": round(time.perf_counter() - started_at, 2),
        "player_stats": summaries,
        "team_stats": team_stats,
        "frames": frames,
    }
    cache_path = output_dir / "analysis_cache.json"
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_contact_sheet(sample_frames, output_dir / "contact_sheet.jpg")
    print(f"wrote_cache={cache_path}")
    print(f"wrote_preview={preview_path}")
    print(f"wrote_contact_sheet={output_dir / 'contact_sheet.jpg'}")
    print(f"elapsed_s={payload['built_seconds']}")


if __name__ == "__main__":
    main()
