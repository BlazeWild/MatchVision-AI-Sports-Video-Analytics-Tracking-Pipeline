"""End-to-end frame processing engine for MatchVision AI."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from src.analytics.possession import PossessionEstimator
from src.analytics.rule_engine import RuleEngine
from src.analytics.team_classifier import TeamClassifier
from src.analytics.zone_mapper import ZoneMapper
from src.common.schemas import Detection, Track
from src.common.settings import AppConfig
from src.events.event_logger import EventLogger
from src.inference.mock_detector import MockDetector
from src.inference.onnx_detector import ONNXDetector
from src.inference.pytorch_detector import PyTorchDetector
from src.tracking.tracker import IoUTracker

LOGGER = logging.getLogger(__name__)


class MatchVisionEngine:
    def __init__(self, app_config: AppConfig, zones_path: str | None = None):
        self.config = app_config
        self.detector = self._create_detector()
        self.tracker = IoUTracker(
            iou_match_threshold=app_config.tracking.iou_match_threshold,
            max_missed_frames=app_config.tracking.max_missed_frames,
        )
        self.team_classifier = TeamClassifier(
            enabled=app_config.team.enabled,
            min_crop_height=app_config.team.min_crop_height,
        )
        self.possession_estimator = PossessionEstimator(
            distance_threshold_px=app_config.possession.distance_threshold_px,
            stable_frames=app_config.possession.stable_frames,
            smoothing_window=app_config.possession.smoothing_window,
        )
        self.rule_engine = RuleEngine(
            cooldown_seconds=app_config.rules.cooldown_seconds,
            high_latency_ms=app_config.rules.high_latency_ms,
            shot_speed_px_per_frame=app_config.rules.shot_speed_px_per_frame,
        )

        self.zone_mapper = self._create_zone_mapper(zones_path)
        self.event_logger = EventLogger(
            db_path=app_config.event_store.sqlite_path,
            evidence_dir=app_config.event_store.evidence_dir,
        )
        self.backend_name = app_config.inference.backend

    def _create_detector(self):
        backend = self.config.inference.backend.lower()
        model_path = Path(self.config.inference.model_path)

        if backend == "onnx":
            if not model_path.exists():
                LOGGER.warning("ONNX model not found at %s. Falling back to mock detector.", model_path)
                return MockDetector()

            return ONNXDetector(
                model_path=str(model_path),
                class_names=self.config.class_names,
                conf_thresholds=self.config.inference.conf_thresholds,
                iou_threshold=self.config.inference.iou_threshold,
                input_size=self.config.inference.model_input_size,
            )

        if backend == "pytorch":
            if not model_path.exists():
                LOGGER.warning("PyTorch model not found at %s. Falling back to mock detector.", model_path)
                return MockDetector()

            return PyTorchDetector(
                model_path=str(model_path),
                conf_thresholds=self.config.inference.conf_thresholds,
                device=self.config.inference.device,
                input_size=self.config.inference.model_input_size,
                iou_threshold=self.config.inference.iou_threshold,
            )

        LOGGER.warning("Unknown backend=%s. Falling back to mock detector.", backend)
        return MockDetector()

    def _create_zone_mapper(self, zones_path: str | None) -> ZoneMapper:
        path = Path(zones_path) if zones_path else Path("configs/zones.yaml")
        if path.exists():
            return ZoneMapper.from_yaml(path)

        LOGGER.warning("Zone config not found at %s. Starting with no zones.", path)
        return ZoneMapper(zones=[])

    @staticmethod
    def _draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        canvas = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = map(int, [det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2])
            color = (40, 220, 70) if det.label != "ball" else (0, 165, 255)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"{det.label}:{det.confidence:.2f}"
            cv2.putText(canvas, label, (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        return canvas

    @staticmethod
    def _draw_tracks(frame: np.ndarray, tracks: list[Track]) -> np.ndarray:
        canvas = frame
        for track in tracks:
            x1, y1, _, _ = map(int, [track.bbox.x1, track.bbox.y1, track.bbox.x2, track.bbox.y2])
            team_tag = f" {track.team}" if track.team else ""
            text = f"ID {track.track_id} {track.label}{team_tag}"
            cv2.putText(canvas, text, (x1, max(20, y1 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            traj = track.metadata.get("trajectory", [])
            if len(traj) >= 2:
                for i in range(1, len(traj)):
                    p1 = (int(traj[i - 1][0]), int(traj[i - 1][1]))
                    p2 = (int(traj[i][0]), int(traj[i][1]))
                    cv2.line(canvas, p1, p2, (255, 200, 0), 1)
        return canvas

    @staticmethod
    def _draw_zones(frame: np.ndarray, zone_mapper: ZoneMapper) -> np.ndarray:
        canvas = frame
        for zone in zone_mapper.zones:
            if len(zone.points) < 3:
                continue
            pts = np.array(zone.points, dtype=np.int32)
            cv2.polylines(canvas, [pts], True, (130, 80, 255), 2)
            x, y = pts[0]
            cv2.putText(canvas, zone.name, (int(x), int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (130, 80, 255), 1, cv2.LINE_AA)
        return canvas

    def process_frame(self, frame: np.ndarray, frame_index: int, video_time: float) -> tuple[np.ndarray, dict]:
        stage_timings: dict[str, float] = {}

        start_total = time.perf_counter()
        detect_out, detector_timings = self.detector.infer(frame)
        if isinstance(detector_timings, float):
            stage_timings["inference_total_ms"] = detector_timings
        else:
            stage_timings.update(detector_timings)

        start = time.perf_counter()
        tracks = self.tracker.update(detect_out)
        stage_timings["tracking_ms"] = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        tracks = self.team_classifier.assign_teams(frame, tracks)
        zone_entries = self.zone_mapper.detect_entries(tracks)
        possession_snapshot = self.possession_estimator.update(tracks)

        pipeline_latency_so_far = sum(stage_timings.values())
        events = self.rule_engine.evaluate(
            frame_index=frame_index,
            video_time=video_time,
            tracks=tracks,
            zone_entries=zone_entries,
            possession=possession_snapshot,
            pipeline_latency_ms=pipeline_latency_so_far,
            model_backend=self.backend_name,
        )

        for event in events:
            if event.event_type not in {"HIGH_LATENCY_WARNING", "TRACK_LOST"}:
                event.frame_path = self.event_logger.save_evidence_frame(frame, frame_index, event.event_type)
            self.event_logger.log_event(event)

        stage_timings["analytics_ms"] = (time.perf_counter() - start) * 1000.0
        stage_timings["total_ms"] = (time.perf_counter() - start_total) * 1000.0

        annotated = self._draw_detections(frame, detect_out)
        annotated = self._draw_tracks(annotated, tracks)
        annotated = self._draw_zones(annotated, self.zone_mapper)

        fps = 1000.0 / stage_timings["total_ms"] if stage_timings["total_ms"] > 0 else 0.0
        cv2.putText(
            annotated,
            f"FPS: {fps:.1f} | Latency: {stage_timings['total_ms']:.1f}ms",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (20, 230, 20),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            f"Possession Team_A {possession_snapshot.percentages['Team_A']:.1f}% | Team_B {possession_snapshot.percentages['Team_B']:.1f}%",
            (12, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        result = {
            "detections": detect_out,
            "tracks": tracks,
            "events": events,
            "possession": possession_snapshot,
            "timings": stage_timings,
            "fps": fps,
        }
        return annotated, result
