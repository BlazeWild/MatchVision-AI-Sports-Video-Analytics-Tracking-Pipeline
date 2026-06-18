"""Streamlit dashboard for precomputed projected pitch tracks."""

from __future__ import annotations

import base64
import html as html_lib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.pitch_geometry import PitchDimensions
from src.calibration.pitch_projection import draw_projected_pitch
from src.visualization.minimap import MinimapPoint, draw_pitch, pitch_to_canvas


TEAM_COLORS = {
    "player": (245, 245, 245),
    "team_1": (255, 50, 50),
    "team_2": (50, 50, 255),
    "Team_A": (255, 50, 50), # Blue (BGR)
    "Team_B": (50, 50, 255), # Red (BGR)
    "Unknown": (230, 230, 230),
    "unknown": (230, 230, 230),
    "U": (230, 230, 230),
    "ball": (40, 220, 240),
    "referee": (0, 210, 255),
    "Referee": (0, 210, 255),
    "faint": (120, 140, 130),
}

PANEL_WIDTH = 960
PANEL_HEIGHT = 540
DISPLAY_WIDTH = 780
MAX_SEGMENT_FRAMES = 3000
PNL_KEYFRAME_STRIDE = 30
DEFAULT_VIDEO = "data/video2.mp4"
DEFAULT_START_FRAME = 5000
DEFAULT_END_FRAME = 7999
DEFAULT_ANCHOR_FRAME = 5000
DEFAULT_IMGSZ = 960
DEFAULT_PREVIEW_FPS = 24.0
DEFAULT_CACHE = "outputs/pitch_registration/video2_player_metrics_5000_7999_img960_fps24/analysis_cache.json"
DEFAULT_WEIGHTS = "outputs/training_runs_soccana_ball_focus_v2/best/weights/best.pt"
DEFAULT_MODEL_METRICS = "mAP50 0.83655 | mAP50-95 0.51356 | P 0.84932 | R 0.80271"
TEAM_NAMES = {"Team_A": "Blue", "Team_B": "Red", "Unknown": "Unknown"}


@st.cache_data(show_spinner=False)
def load_cache(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as fp:
        return json.load(fp)


@st.cache_data(show_spinner=False, max_entries=512)
def read_image(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    return image


@st.cache_data(show_spinner=False, max_entries=128)
def read_frame(video_path: str | Path, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_index}")
    return frame


@st.cache_data(show_spinner=False)
def video_metadata(video_path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"fps": 24.0, "frames": 0, "width": 0, "height": 0}
    payload = {
        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 24.0),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
    }
    cap.release()
    return payload


@st.cache_data(show_spinner=False, max_entries=8)
def video_data_uri(video_path: str | Path) -> str:
    data = Path(video_path).read_bytes()
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:video/mp4;base64,{encoded}"


def browser_preview_path(preview_path: str | Path) -> Path:
    path = Path(preview_path)
    h264_sibling = path.with_name(f"{path.stem}_h264{path.suffix}")
    if h264_sibling.exists():
        return h264_sibling
    return path


def segment_output_dir(video_path: str | Path, start_frame: int, end_frame: int, imgsz: int, preview_fps: float) -> str:
    stem = Path(video_path).stem or "video"
    fps_label = f"{preview_fps:g}".replace(".", "p")
    return str(
        Path("outputs")
        / "pitch_registration"
        / f"{stem}_player_metrics_{start_frame}_{end_frame}_img{imgsz}_fps{fps_label}"
    )


def run_precompute_segment(
    video_path: str,
    start_frame: int,
    end_frame: int,
    anchor_frame: int,
    imgsz: int,
    preview_fps: float,
    output_dir: str,
    progress_bar,
    weights: str = DEFAULT_WEIGHTS,
) -> tuple[int, str]:
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    env.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
    env["PYTHONUNBUFFERED"] = "1"
    output_path = Path(output_dir)
    keyframe_source = output_path / "pnlcalib_keyframes" / "source"
    keyframe_results = output_path / "pnlcalib_keyframes" / "calibration"
    keyframe_source.mkdir(parents=True, exist_ok=True)
    keyframe_results.mkdir(parents=True, exist_ok=True)

    keyframes = list(range(start_frame, end_frame + 1, PNL_KEYFRAME_STRIDE))
    if not keyframes or keyframes[-1] != end_frame:
        keyframes.append(end_frame)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 1, f"Could not open video for PnLCalib keyframes: {video_path}\n"
    for frame_index in keyframes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if ok:
            cv2.imwrite(
                str(keyframe_source / f"frame_{frame_index:06d}.jpg"),
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )
    cap.release()

    if progress_bar is not None:
        progress_bar.progress(
            0.01,
            text=f"Running absolute PnLCalib on {len(keyframes)} keyframes...",
        )
    pnl_cmd = [
        sys.executable,
        "scripts/run_pnlcalib_image_folder.py",
        "--images-path",
        str(keyframe_source),
        "--output-dir",
        str(keyframe_results),
        "--device",
        "cuda:0",
        "--pnl-refine",
        "--refit-from-keypoints",
        "--use-keypoint-refit",
    ]
    pnl_result = subprocess.run(
        pnl_cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    full_output = ["PnLCalib keyframes:\n", pnl_result.stdout]
    anchor_json = keyframe_results / "per_sample_output.json"
    if pnl_result.returncode != 0 or not anchor_json.exists():
        return pnl_result.returncode or 1, "".join(full_output)

    cmd = [
        sys.executable,
        "scripts/precompute_video_player_metrics.py",
        "--video",
        video_path,
        "--start-frame",
        str(start_frame),
        "--end-frame",
        str(end_frame),
        "--max-frames",
        str(MAX_SEGMENT_FRAMES),
        "--anchor-frame",
        str(anchor_frame),
        "--anchor-json",
        str(anchor_json),
        "--weights",
        weights,
        "--device",
        "0",
        "--imgsz",
        str(imgsz),
        "--preview-fps",
        f"{preview_fps:g}",
        "--output-dir",
        output_dir,
    ]
    process = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    started_at = time.perf_counter()
    for line in process.stdout:
        full_output.append(line)
        if line.startswith("frame ") and progress_bar is not None:
            try:
                parts = line.split(" ")[1].split("/")
                current = int(parts[0])
                total = int(parts[1])
                progress = min(1.0, current / total)
                elapsed = max(0.001, time.perf_counter() - started_at)
                rate = current / elapsed
                eta_seconds = max(0.0, (total - current) / max(rate, 1e-6))
                progress_bar.progress(
                    min(0.99, progress),
                    text=(
                        f"GPU precompute {current}/{total} ({progress * 100:.1f}%) | "
                        f"{rate:.1f} fps | elapsed {elapsed / 60:.1f} min | "
                        f"ETA {eta_seconds / 60:.1f} min"
                    ),
                )
            except Exception:
                pass
    process.wait()
    if process.returncode == 0 and progress_bar is not None:
        progress_bar.progress(1.0, text="Precompute complete. H.264 preview and cache are ready.")
    return process.returncode, "".join(full_output)


def render_precise_video_player(video_path: str | Path, preview_fps: float) -> None:
    path = Path(video_path)
    if not path.exists():
        return
    uri = video_data_uri(path)
    fps = max(1.0, float(preview_fps or DEFAULT_PREVIEW_FPS))
    escaped_name = html_lib.escape(path.name)
    components.html(
        f"""
        <style>
          .player-shell {{
            background: #111711;
            border: 1px solid #2d3b31;
            border-radius: 8px;
            padding: 10px;
            color: #eef4ec;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          }}
          video {{
            width: 100%;
            display: block;
            background: #050805;
            border-radius: 6px;
          }}
          .controls {{
            display: flex;
            gap: 8px;
            align-items: center;
            flex-wrap: wrap;
            margin-top: 10px;
          }}
          button, select {{
            background: #1d2a21;
            color: #eef4ec;
            border: 1px solid #4d6253;
            border-radius: 6px;
            padding: 7px 10px;
            font-size: 13px;
          }}
          input[type=range] {{
            width: 100%;
            margin-top: 5px;
            accent-color: #3c8f57;
          }}
          .timeline-label {{
            margin-top: 10px;
            font-size: 12px;
            color: #b9c8bb;
          }}
          .readout {{
            margin-left: auto;
            font-size: 13px;
            color: #b9c8bb;
          }}
          .name {{
            margin-top: 7px;
            font-size: 12px;
            color: #91a395;
          }}
        </style>
        <div class="player-shell">
          <video id="trackingVideo" controls preload="auto" playsinline>
            <source src="{uri}" type="video/mp4">
          </video>
          <div class="timeline-label">Timeline</div>
          <input id="frameRange" type="range" min="0" max="0" value="0" step="1">
          <div class="controls">
            <button onclick="stepFrame(-10)">-10</button>
            <button onclick="stepFrame(-1)">-1</button>
            <button onclick="togglePlayback()">Play/Pause</button>
            <button onclick="stepFrame(1)">+1</button>
            <button onclick="stepFrame(10)">+10</button>
            <select id="rateSelect" onchange="setRate(this.value)">
              <option value="0.25">0.25x</option>
              <option value="0.5">0.5x</option>
              <option value="1" selected>1x</option>
              <option value="2">2x</option>
              <option value="4">4x</option>
            </select>
            <span class="readout" id="readout">Frame 0</span>
          </div>
          <div class="name">{escaped_name}</div>
        </div>
        <script>
          const fps = {fps:.6f};
          const video = document.getElementById("trackingVideo");
          const frameRange = document.getElementById("frameRange");
          const readout = document.getElementById("readout");

          function currentFrame() {{
            return Math.max(0, Math.round(video.currentTime * fps));
          }}
          function setFrame(frame) {{
            const maxFrame = Number(frameRange.max || 0);
            const clamped = Math.max(0, Math.min(Number(frame), maxFrame));
            video.currentTime = clamped / fps;
            frameRange.value = clamped;
            updateReadout();
          }}
          function stepFrame(delta) {{
            video.pause();
            setFrame(currentFrame() + Number(delta));
          }}
          function togglePlayback() {{
            if (video.paused) {{
              video.play();
            }} else {{
              video.pause();
            }}
          }}
          function setRate(value) {{
            video.playbackRate = Number(value);
          }}
          function updateReadout() {{
            const frame = currentFrame();
            frameRange.value = frame;
            readout.textContent = "Frame " + frame + " / " + frameRange.max;
          }}
          video.addEventListener("loadedmetadata", () => {{
            frameRange.max = Math.max(0, Math.round(video.duration * fps) - 1);
            updateReadout();
          }});
          video.addEventListener("timeupdate", updateReadout);
          video.addEventListener("seeked", updateReadout);
          frameRange.addEventListener("input", () => {{
            video.pause();
            setFrame(frameRange.value);
          }});
        </script>
        """,
        height=520,
    )


def player_aliases(cache: dict) -> dict[int, str]:
    if "player_stats" in cache:
        return {
            int(player["track_id"]): str(player.get("display_name") or f"P{index + 1}")
            for index, player in enumerate(cache["player_stats"])
        }
    aliases: dict[int, str] = {}
    for frame in cache["frames"]:
        for track in frame["tracks"]:
            if track["label"] == "player" and track["track_id"] not in aliases:
                aliases[track["track_id"]] = f"p{len(aliases) + 1}"
    return aliases


def player_options(aliases: dict[int, str]) -> list[tuple[str, int]]:
    return sorted(
        ((name, track_id) for track_id, name in aliases.items()),
        key=lambda item: int(item[0][1:]) if item[0][1:].isdigit() else 9999,
    )


def player_select_options(cache: dict, aliases: dict[int, str]) -> list[tuple[str, int]]:
    rows = cache.get("player_stats", [])
    if not rows:
        return player_options(aliases)
    options = []
    for player in rows:
        name = player.get("display_name") or aliases.get(int(player["track_id"]), "P?")
        team = TEAM_NAMES.get(player.get("team", "Unknown"), player.get("team", "Unknown"))
        distance = float(player.get("distance_m") or 0.0)
        options.append((f"{name} | {team} | {distance:.1f}m", int(player["track_id"])))
    return options


def display_name(track: dict, aliases: dict[int, str]) -> str:
    if track["label"] == "player":
        return track.get("display_name") or aliases.get(track["track_id"], "P?")
    if track["label"] == "ball":
        return "ball"
    if track["label"] == "referee":
        return "ref"
    return track.get("display_name", track["label"])


def stable_team_by_track(cache: dict) -> dict[int, str]:
    return {
        int(player["track_id"]): str(player.get("team") or "Unknown")
        for player in cache.get("player_stats", [])
    }


def track_team(track: dict, stable_teams: dict[int, str] | None = None) -> str:
    if track.get("label") != "player":
        return str(track.get("team") or "Unknown")
    if stable_teams:
        stable_team = stable_teams.get(int(track.get("track_id", -1)))
        if stable_team and stable_team != "Unknown":
            return stable_team
    return str(track.get("team") or "Unknown")


def draw_video_overlay(
    frame: np.ndarray,
    frame_payload: dict,
    aliases: dict[int, str],
    stable_teams: dict[int, str] | None = None,
) -> np.ndarray:
    canvas = frame.copy()
    if frame_payload.get("pitch_to_image_homography") is not None:
        draw_projected_pitch(
            canvas,
            np.asarray(frame_payload["pitch_to_image_homography"], dtype=np.float64),
            PitchDimensions(),
        )
    for track in frame_payload["tracks"]:
        label = track["label"]
        if label == "player":
            color = TEAM_COLORS.get(track_team(track, stable_teams), TEAM_COLORS["player"])
        elif label == "ball":
            color = TEAM_COLORS["ball"]
        else:
            color = TEAM_COLORS["Referee"]

        x1, y1, x2, y2 = [int(round(v)) for v in track["bbox"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        text = display_name(track, aliases)
        cv2.putText(
            canvas,
            text,
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            text,
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def draw_minimap(
    frame_payload: dict,
    aliases: dict[int, str],
    cache: dict | None = None,
    cache_pos: int | None = None,
    selected_track_id: int | None = None,
    trail_frames: int = 50,
    show_reference_line: bool = False,
    stable_teams: dict[int, str] | None = None,
):
    dimensions = PitchDimensions()
    points = []
    for track in frame_payload["tracks"]:
        if track.get("pitch_point") is None:
            continue
        label = track["label"]
        if label == "player":
            color = TEAM_COLORS.get(track_team(track, stable_teams), TEAM_COLORS["player"])
            radius = 7
        elif label == "ball":
            color = TEAM_COLORS["ball"]
            radius = 7
        else:
            color = TEAM_COLORS["Referee"]
            radius = 7
        points.append(
            MinimapPoint(
                position=tuple(track["pitch_point"]),
                color=color,
                label=display_name(track, aliases),
                radius=radius,
            )
        )

    pitch = draw_pitch(1050, 680, dimensions, points)
    draw_goal_mouths(pitch, dimensions)
    if cache is not None and cache_pos is not None and selected_track_id is not None:
        draw_selected_player_trace(
            pitch,
            cache,
            cache_pos,
            selected_track_id,
            dimensions,
            trail_frames,
            show_reference_line,
        )
    return pitch


def draw_goal_mouths(canvas: np.ndarray, dimensions: PitchDimensions) -> None:
    height, width = canvas.shape[:2]
    goal_top = (dimensions.width - dimensions.goal_width) / 2.0
    goal_bottom = (dimensions.width + dimensions.goal_width) / 2.0
    left_top = pitch_to_canvas((0.0, goal_top), width, height, dimensions)
    left_bottom = pitch_to_canvas((0.0, goal_bottom), width, height, dimensions)
    right_top = pitch_to_canvas((dimensions.length, goal_top), width, height, dimensions)
    right_bottom = pitch_to_canvas((dimensions.length, goal_bottom), width, height, dimensions)
    color = (255, 255, 255)
    post_color = (20, 20, 20)
    cv2.line(canvas, left_top, left_bottom, color, 8, cv2.LINE_AA)
    cv2.line(canvas, right_top, right_bottom, color, 8, cv2.LINE_AA)
    for point in (left_top, left_bottom, right_top, right_bottom):
        cv2.circle(canvas, point, 7, post_color, -1, cv2.LINE_AA)
        cv2.circle(canvas, point, 4, color, -1, cv2.LINE_AA)


def draw_selected_player_trace(
    canvas: np.ndarray,
    cache: dict,
    cache_pos: int,
    selected_track_id: int,
    dimensions: PitchDimensions,
    trail_frames: int,
    show_reference_line: bool,
) -> None:
    height, width = canvas.shape[:2]
    start = max(0, cache_pos - trail_frames + 1)
    trace_points = []
    current_point = None
    for frame in cache["frames"][start : cache_pos + 1]:
        for track in frame["tracks"]:
            if int(track.get("track_id", -1)) != selected_track_id:
                continue
            if track.get("pitch_point") is None:
                continue
            point = tuple(float(v) for v in track["pitch_point"])
            trace_points.append(pitch_to_canvas(point, width, height, dimensions))
            current_point = point
            break

    if len(trace_points) >= 2:
        pts = np.asarray(trace_points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, (8, 20, 8), 9, cv2.LINE_AA)
        cv2.polylines(canvas, [pts], False, (0, 230, 255), 5, cv2.LINE_AA)
        dot_stride = max(1, len(trace_points) // 250)
        for idx, point in enumerate(trace_points):
            if idx % dot_stride != 0 and idx != len(trace_points) - 1:
                continue
            alpha = (idx + 1) / max(1, len(trace_points))
            radius = max(3, int(round(3 + alpha * 4)))
            cv2.circle(canvas, point, radius + 2, (8, 20, 8), -1, cv2.LINE_AA)
            cv2.circle(canvas, point, radius, (0, 230, 255), -1, cv2.LINE_AA)

    if current_point is None:
        return

    if show_reference_line:
        # A football offside/reference line is cross-field: same x metre, full pitch width.
        x_m = float(current_point[0])
        top = pitch_to_canvas((x_m, 0.0), width, height, dimensions)
        bottom = pitch_to_canvas((x_m, dimensions.width), width, height, dimensions)
        cv2.line(canvas, top, bottom, (40, 235, 255), 2, cv2.LINE_AA)
    current_canvas = pitch_to_canvas(current_point, width, height, dimensions)
    cv2.circle(canvas, current_canvas, 14, (12, 18, 12), -1, cv2.LINE_AA)
    cv2.circle(canvas, current_canvas, 10, (40, 235, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, current_canvas, 10, (245, 248, 245), 2, cv2.LINE_AA)


def resize_with_letterbox(image: np.ndarray, width: int, height: int) -> np.ndarray:
    src_h, src_w = image.shape[:2]
    scale = min(width / src_w, height / src_h)
    resized_w = max(1, int(round(src_w * scale)))
    resized_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), (18, 24, 20), dtype=np.uint8)
    x0 = (width - resized_w) // 2
    y0 = (height - resized_h) // 2
    canvas[y0 : y0 + resized_h, x0 : x0 + resized_w] = resized
    return canvas


def stats_dataframe(cache: dict) -> pd.DataFrame:
    rows = cache.get("player_stats", [])
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "team" in df.columns:
        df["team"] = df["team"].map(lambda value: TEAM_NAMES.get(value, value))
    preferred = [
        "display_name",
        "team",
        "frames_seen",
        "distance_m",
        "avg_speed_mps",
        "max_speed_mps",
        "active_seconds",
        "track_id",
    ]
    return df[[column for column in preferred if column in df.columns]]


def team_dataframe(cache: dict) -> pd.DataFrame:
    rows = cache.get("team_stats", [])
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "team" in df.columns:
        df["team"] = df["team"].map(lambda value: TEAM_NAMES.get(value, value))
    return df


def overlay_for_frame(
    video_path: str | Path,
    frame_payload: dict,
    aliases: dict[int, str],
    stable_teams: dict[int, str] | None = None,
) -> np.ndarray:
    overlay_path = frame_payload.get("overlay_image")
    if stable_teams is None and overlay_path and Path(overlay_path).exists():
        return read_image(overlay_path)
    frame = read_frame(video_path, frame_payload["frame_index"])
    overlay = draw_video_overlay(frame, frame_payload, aliases, stable_teams)
    return resize_with_letterbox(overlay, PANEL_WIDTH, PANEL_HEIGHT)


def main() -> None:
    st.set_page_config(page_title="Video2 Player Metrics", layout="wide")
    st.title("Video2 Player Metrics")

    if "cache_path" not in st.session_state:
        st.session_state["cache_path"] = DEFAULT_CACHE

    st.sidebar.subheader("Segment")
    video_path = st.sidebar.text_input("Video", DEFAULT_VIDEO)
    metadata = video_metadata(video_path)
    max_video_frame = max(0, int(metadata.get("frames") or 0) - 1)
    default_end = min(DEFAULT_END_FRAME, max_video_frame) if max_video_frame else DEFAULT_END_FRAME
    start_frame = int(
        st.sidebar.number_input(
            "Start frame",
            min_value=0,
            max_value=max_video_frame if max_video_frame else 1_000_000,
            value=min(DEFAULT_START_FRAME, max_video_frame) if max_video_frame else DEFAULT_START_FRAME,
            step=1,
        )
    )
    end_frame = int(
        st.sidebar.number_input(
            "End frame",
            min_value=start_frame,
            max_value=max_video_frame if max_video_frame else 1_000_000,
            value=max(start_frame, default_end),
            step=1,
        )
    )
    requested_frames = end_frame - start_frame + 1
    compute_end_frame = min(end_frame, start_frame + MAX_SEGMENT_FRAMES - 1)
    compute_frames = compute_end_frame - start_frame + 1
    if requested_frames > MAX_SEGMENT_FRAMES:
        st.sidebar.warning(f"Calculation capped at {MAX_SEGMENT_FRAMES} frames: {start_frame}-{compute_end_frame}.")

    anchor_frame = start_frame
    st.sidebar.caption(
        f"Absolute PnLCalib anchor every {PNL_KEYFRAME_STRIDE} frames, "
        f"starting at frame {start_frame}."
    )
    preview_fps = float(st.sidebar.number_input("Preview FPS", min_value=1.0, max_value=60.0, value=DEFAULT_PREVIEW_FPS, step=1.0))
    imgsz_options = [640, 960, 1280]
    imgsz = int(st.sidebar.selectbox("Detection size", imgsz_options, index=imgsz_options.index(DEFAULT_IMGSZ)))
    weights = st.sidebar.text_input("YOLO weights", DEFAULT_WEIGHTS)
    st.sidebar.caption(
        f"Fine-tuned Soccana model | trained at 960 px | "
        f"{DEFAULT_MODEL_METRICS} | GPU device 0"
    )
    output_dir_default = segment_output_dir(video_path, start_frame, compute_end_frame, imgsz, preview_fps)
    output_dir = st.sidebar.text_input("Output directory", output_dir_default)

    if st.sidebar.button("Precompute Segment"):
        progress_bar = st.sidebar.progress(0.0, text="Initializing precompute on GPU...")
        returncode, output_log = run_precompute_segment(
            video_path,
            start_frame,
            compute_end_frame,
            anchor_frame,
            imgsz,
            preview_fps,
            output_dir,
            progress_bar,
            weights,
        )
        if returncode == 0:
            st.session_state["cache_path"] = str(Path(output_dir) / "analysis_cache.json")
            load_cache.clear()
            read_image.clear()
            video_data_uri.clear()
            st.sidebar.success("Segment cache ready.")
        else:
            st.sidebar.error("Precompute failed.")
            with st.expander("Precompute log", expanded=True):
                st.code(output_log[-4000:])

    cache_path = st.sidebar.text_input("Precomputed cache", key="cache_path")

    if not Path(cache_path).exists():
        st.warning("Build the precomputed cache first, then reload this app.")
        st.code(
            "MPLCONFIGDIR=/tmp/matplotlib YOLO_CONFIG_DIR=/tmp/Ultralytics "
            ".venv/bin/python scripts/precompute_video_player_metrics.py "
            "--video data/video2.mp4 --start-frame 5000 --end-frame 7999 "
            "--anchor-frame 5000 --device 0 --imgsz 960 --preview-fps 24 "
            "--output-dir outputs/pitch_registration/video2_player_metrics_5000_7999_img960_fps24_3k"
        )
        return

    cache = load_cache(cache_path)
    frames = cache["frames"]
    if not frames:
        st.error("Cache has no frames.")
        return

    aliases = player_aliases(cache)
    options = player_select_options(cache, aliases)
    selected_track_id = options[0][1] if options else None
    if options:
        selected_label = st.sidebar.selectbox(
            "Trace player",
            [label for label, _track_id in options],
            index=0,
        )
        selected_track_id = dict(options)[selected_label]
    trail_frames = int(st.sidebar.number_input("Trace frames", min_value=5, max_value=3000, value=50, step=50))
    show_reference_line = st.sidebar.checkbox("Show reference line", value=False)

    preview_path = cache.get("preview_video")
    if preview_path and Path(preview_path).exists():
        st.subheader("Playback")
        browser_path = browser_preview_path(preview_path)
        render_precise_video_player(
            browser_path,
            float(cache.get("preview_fps") or cache.get("fps") or DEFAULT_PREVIEW_FPS),
        )

    frame_key = "pitch_tracking_frame_pos"
    if frame_key not in st.session_state:
        st.session_state[frame_key] = 0
    st.session_state[frame_key] = min(max(int(st.session_state[frame_key]), 0), len(frames) - 1)

    def jump(delta: int) -> None:
        st.session_state[frame_key] = min(
            max(int(st.session_state[frame_key]) + delta, 0),
            len(frames) - 1,
        )

    st.session_state[frame_key] = st.slider(
        "Live Frame Explorer",
        min_value=0,
        max_value=len(frames) - 1,
        value=int(st.session_state[frame_key]),
        step=1,
    )

    nav_col1, nav_col2, nav_col3, nav_col4 = st.columns([1, 1, 1, 1])
    with nav_col1:
        st.button("-50 Frames", on_click=jump, args=(-50,), use_container_width=True)
    with nav_col2:
        st.button("-1 Frame", on_click=jump, args=(-1,), use_container_width=True)
    with nav_col3:
        st.button("+1 Frame", on_click=jump, args=(1,), use_container_width=True)
    with nav_col4:
        st.button("+50 Frames", on_click=jump, args=(50,), use_container_width=True)

    cache_pos = int(st.session_state[frame_key])
    frame_payload = frames[cache_pos]
    overlay_panel = overlay_for_frame(video_path, frame_payload, aliases)
    minimap = draw_minimap(
        frame_payload,
        aliases,
        cache=cache,
        cache_pos=cache_pos,
        selected_track_id=selected_track_id,
        trail_frames=trail_frames,
        show_reference_line=show_reference_line,
    )
    minimap_panel = resize_with_letterbox(minimap, PANEL_WIDTH, PANEL_HEIGHT)

    source = frame_payload.get(
        "homography_source",
        frame_payload.get("calibration_source", cache.get("homography_mode", "fixed")),
    )
    flow_shift = frame_payload.get("flow_p95_shift_px")
    flow_text = "" if flow_shift is None else f" | flow p95 {flow_shift:.1f}px"
    line_error = frame_payload.get("line_alignment_error_px")
    line_text = "" if line_error is None else f" | line error {line_error:.1f}px"
    st.caption(
        f"Video frame {frame_payload['frame_index']} | "
        f"time {frame_payload['video_time_s']:.2f}s | "
        f"source FPS {cache['fps']:.1f} | "
        f"cache frame {cache_pos + 1}/{len(frames)} | "
        f"homography {source}"
        f"{flow_text}"
        f"{line_text}"
    )
    if line_error is not None and float(line_error) > 18.0:
        st.warning("Calibration quality is low on this frame; mapped positions may be inaccurate.")

    video_col, analysis_col = st.columns([1.0, 1.0])
    with video_col:
        st.subheader("Video")
        st.image(cv2.cvtColor(overlay_panel, cv2.COLOR_BGR2RGB), width=DISPLAY_WIDTH)
    with analysis_col:
        st.subheader("2D Pitch")
        st.image(cv2.cvtColor(minimap_panel, cv2.COLOR_BGR2RGB), width=DISPLAY_WIDTH)

    st.divider()
    player_count = sum(1 for track in frame_payload["tracks"] if track["label"] == "player")
    projected_count = sum(1 for track in frame_payload["tracks"] if track.get("pitch_point"))
    metric_col1, metric_col2, metric_col3, metric_col4, metric_col5, metric_col6 = st.columns(6)
    metric_col1.metric("Cached Frames", cache.get("frames_cached", len(frames)))
    metric_col2.metric("Video FPS", f"{cache['fps']:.1f}")
    metric_col3.metric("Build Time", f"{cache.get('built_seconds', 0):.1f}s")
    metric_col4.metric("Players Tracked", len(cache.get("player_stats", [])))
    metric_col5.metric("Frame Players", player_count)
    metric_col6.metric("Frame Mapped", projected_count)

    st.subheader("Team Totals")
    team_df = team_dataframe(cache)
    if team_df.empty:
        st.info("No team totals in cache.")
    else:
        st.dataframe(team_df, hide_index=True, use_container_width=True)

    st.subheader("Player Distance & Speed")
    stats_df = stats_dataframe(cache)
    if stats_df.empty:
        st.info("This cache does not include player stats.")
    else:
        st.dataframe(
            stats_df,
            hide_index=True,
            use_container_width=True,
            column_config={
                "display_name": "Player",
                "team": "Team",
                "frames_seen": "Frames",
                "distance_m": st.column_config.NumberColumn("Distance (m)", format="%.2f"),
                "avg_speed_mps": st.column_config.NumberColumn("Avg speed (m/s)", format="%.2f"),
                "max_speed_mps": st.column_config.NumberColumn("Max speed (m/s)", format="%.2f"),
                "active_seconds": st.column_config.NumberColumn("Active (s)", format="%.2f"),
                "track_id": "Track ID",
            },
        )


if __name__ == "__main__":
    main()
