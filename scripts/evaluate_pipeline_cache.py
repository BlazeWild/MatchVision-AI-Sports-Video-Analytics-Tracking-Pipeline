"""Evaluate diagnostics stored in a MatchVision analysis cache.

This evaluates calibration quality, mapping coverage, label stability, tracking
continuity proxies, and runtime. It does not claim HOTA/MOTA/IDF1 because those
metrics require frame-level ground-truth identities.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, help="Path to analysis_cache.json")
    parser.add_argument("--output", default="", help="Optional JSON report path")
    parser.add_argument("--max-line-error-px", type=float, default=18.0)
    return parser.parse_args()


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction)))
    return round(float(ordered[index]), 3)


def evaluate(cache: dict, max_line_error_px: float) -> dict:
    frames = cache.get("frames", [])
    detections = [track for frame in frames for track in frame.get("tracks", [])]
    label_counts = Counter(track.get("label", "unknown") for track in detections)
    mapped = [track for track in detections if track.get("pitch_point") is not None]

    line_errors = [
        float(frame["line_alignment_error_px"])
        for frame in frames
        if frame.get("line_alignment_error_px") is not None
    ]
    latencies = [
        float(frame["inference_ms"])
        for frame in frames
        if frame.get("inference_ms") is not None
    ]
    source_counts = Counter(frame.get("homography_source", "unknown") for frame in frames)

    labels_by_track: dict[int, Counter[str]] = defaultdict(Counter)
    frames_by_track: dict[int, list[int]] = defaultdict(list)
    for frame in frames:
        frame_index = int(frame.get("frame_index", 0))
        for track in frame.get("tracks", []):
            track_id = int(track["track_id"])
            labels_by_track[track_id][track.get("label", "unknown")] += 1
            frames_by_track[track_id].append(frame_index)

    mixed_player_referee = sum(
        1 for counts in labels_by_track.values() if counts["player"] and counts["referee"]
    )
    track_gaps = []
    for seen_frames in frames_by_track.values():
        ordered = sorted(set(seen_frames))
        track_gaps.extend(
            current - previous - 1
            for previous, current in zip(ordered, ordered[1:])
            if current - previous > 1
        )

    report = {
        "cache": {
            "video": cache.get("video"),
            "start_frame": cache.get("start_frame"),
            "end_frame": cache.get("end_frame"),
            "frames": len(frames),
            "source_resolution": [cache.get("source_width"), cache.get("source_height")],
            "detector_imgsz": cache.get("imgsz"),
            "weights": cache.get("weights"),
        },
        "detection_and_mapping": {
            "detections": len(detections),
            "labels": dict(sorted(label_counts.items())),
            "mapped": len(mapped),
            "mapping_coverage": round(len(mapped) / max(1, len(detections)), 4),
            "mean_detections_per_frame": round(len(detections) / max(1, len(frames)), 3),
        },
        "calibration": {
            "frames_with_line_error": len(line_errors),
            "line_error_median_px": percentile(line_errors, 0.5),
            "line_error_p95_px": percentile(line_errors, 0.95),
            "line_error_max_px": round(max(line_errors), 3) if line_errors else None,
            "frames_over_threshold": sum(error > max_line_error_px for error in line_errors),
            "threshold_px": max_line_error_px,
            "homography_sources": dict(source_counts.most_common()),
        },
        "tracking_diagnostics": {
            "unique_track_ids": len(frames_by_track),
            "mixed_player_referee_tracks": mixed_player_referee,
            "gap_events": len(track_gaps),
            "gap_frames_median": percentile([float(gap) for gap in track_gaps], 0.5),
            "gap_frames_max": max(track_gaps) if track_gaps else 0,
            "note": "Continuity proxies only; HOTA/MOTA/IDF1 require ground-truth track IDs.",
        },
        "runtime": {
            "yolo_latency_median_ms": percentile(latencies, 0.5),
            "yolo_latency_p95_ms": percentile(latencies, 0.95),
            "cache_build_seconds": cache.get("built_seconds"),
        },
    }
    return report


def main() -> None:
    args = parse_args()
    cache_path = Path(args.cache)
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    report = evaluate(cache, args.max_line_error_px)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
        print(f"wrote={output}")


if __name__ == "__main__":
    main()
