"""Offline video inspection script for Phase 1 acceptance verification."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import yaml

from analyst.adapters.video_adapter import VideoAdapter
from analyst.perception.zones import is_zone_restricted, load_zones


def _draw_pill(
    frame_bgr,
    text: str,
    x: int,
    y: int,
    bg_bgr: tuple[int, int, int],
    fg_bgr: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.45,
    placed: list[tuple[int, int, int, int]] | None = None,
    swatch_bgr: tuple[int, int, int] | None = None,
) -> None:
    """Draw a filled label pill with optional RGB swatch and collision avoidance."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, 1)
    pad_x, pad_y = 5, 4
    swatch_w = (th + 6) if swatch_bgr is not None else 0
    box_w = tw + pad_x * 2 + swatch_w
    box_h = th + pad_y * 2 + baseline

    h_img, w_img = frame_bgr.shape[:2]
    px = max(2, min(w_img - box_w - 2, x))
    py = max(2, min(h_img - box_h - 2, y))

    if placed is not None:
        for _ in range(8):
            overlap = any(
                not (px + box_w < ox1 or px > ox2 or py + box_h < oy1 or py > oy2)
                for ox1, oy1, ox2, oy2 in placed
            )
            if not overlap:
                break
            py = max(2, py - box_h - 3)
        placed.append((px, py, px + box_w, py + box_h))

    cv2.rectangle(frame_bgr, (px, py), (px + box_w, py + box_h), bg_bgr, -1)
    text_x = px + pad_x
    if swatch_bgr is not None:
        cv2.rectangle(
            frame_bgr,
            (px + 3, py + 3),
            (px + 3 + th, py + 3 + th),
            swatch_bgr,
            -1,
        )
        cv2.rectangle(
            frame_bgr,
            (px + 3, py + 3),
            (px + 3 + th, py + 3 + th),
            (255, 255, 255),
            1,
        )
        text_x += swatch_w
    cv2.putText(
        frame_bgr,
        text,
        (text_x, py + pad_y + th),
        font,
        scale,
        fg_bgr,
        1,
        cv2.LINE_AA,
    )


def _draw_annotations(
    frame_bgr,
    detections,
    zones,
    ts: datetime,
) -> None:
    """Draw zone polygons and detection bboxes (red in restricted zones, green otherwise)."""
    h_img, w_img = frame_bgr.shape[:2]
    placed: list[tuple[int, int, int, int]] = []
    for z in zones:
        pts = [(int(px * w_img), int(py * h_img)) for px, py in z.polygon]
        restricted_now = is_zone_restricted(z.name, ts, zones)
        line_col = (40, 120, 255) if restricted_now else (255, 200, 40)
        for i in range(len(pts)):
            cv2.line(frame_bgr, pts[i], pts[(i + 1) % len(pts)], line_col, 2)
        if pts:
            label = f"{z.name.upper()} [RESTRICTED]" if restricted_now else z.name.upper()
            _draw_pill(
                frame_bgr, label, pts[0][0] + 4, pts[0][1] + 4, (20, 26, 36), line_col, scale=0.45, placed=placed
            )

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        in_restricted = is_zone_restricted(det.zone, ts, zones)
        box_col = (45, 45, 255) if in_restricted else (50, 235, 90)
        txt_col = (110, 110, 255) if in_restricted else (110, 255, 140)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), box_col, 2)
        parts = [f"#{det.track_id}"]
        if det.color:
            parts.append(det.color)
        parts.append(det.cls)
        if det.rgb:
            parts.append(f"rgb({det.rgb[0]},{det.rgb[1]},{det.rgb[2]})")
        if det.zone:
            parts.append(f"@{det.zone}")
        if in_restricted:
            parts.append("[RESTRICTED]")
        label = " ".join(parts)
        swatch = (det.rgb[2], det.rgb[1], det.rgb[0]) if det.rgb else None
        _draw_pill(
            frame_bgr,
            label,
            x1,
            max(4, y1 - 24),
            (18, 24, 32),
            txt_col,
            scale=0.42,
            placed=placed,
            swatch_bgr=swatch,
        )


def run_dump(
    scenario_cfg: Path = Path("config/scenario.yaml"),
    debug_dir: Path = Path("data/debug"),
    max_debug_frames: int = 5,
) -> dict[str, object]:
    """Process the configured video clip on CPU and save 5 annotated debug frames."""
    cfg = yaml.safe_load(scenario_cfg.read_text(encoding="utf-8"))
    start_time = datetime.fromisoformat(cfg["start_time"])
    video_path = Path(cfg["video"])
    zones_path = Path(cfg.get("zones_config", "config/zones.yaml"))
    stride_fps = float(cfg.get("stride_fps", 5.0))
    thumbs_dir = Path(cfg.get("thumbs_dir", "data/thumbs"))

    debug_dir.mkdir(parents=True, exist_ok=True)
    zones = load_zones(zones_path)
    adapter = VideoAdapter(
        video_path=video_path,
        start_time=start_time,
        zones_path=zones_path,
        stride_fps=stride_fps,
        thumbs_dir=thumbs_dir,
    )

    class_counts: Counter[str] = Counter()
    unique_tracks: set[int] = set()
    frames_with_dets: list[tuple[int, list]] = []

    t0 = time.perf_counter()
    frames_processed = 0
    for frame, detections in adapter.iter_frames():
        frames_processed += 1
        for det in detections:
            class_counts[det.cls] += 1
            unique_tracks.add(det.track_id)
        if detections:
            frames_with_dets.append((frame.frame_id, frame.ts, detections))
    total_ms = (time.perf_counter() - t0) * 1000.0
    mean_ms = total_ms / frames_processed if frames_processed else 0.0

    # Save up to `max_debug_frames` evenly spaced frames with detections for visual check.
    saved_paths: list[str] = []
    if frames_with_dets:
        chosen_indices = sorted(
            {
                int(i * (len(frames_with_dets) - 1) / max(1, min(max_debug_frames, len(frames_with_dets)) - 1))
                for i in range(min(max_debug_frames, len(frames_with_dets)))
            }
        )
        chosen_map = {frames_with_dets[i][0]: (frames_with_dets[i][1], frames_with_dets[i][2]) for i in chosen_indices}

        cap = cv2.VideoCapture(str(video_path))
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(native_fps / max(stride_fps, 0.1))))
        raw_idx = 0
        proc_idx = 0
        try:
            while len(saved_paths) < len(chosen_map):
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if raw_idx % step == 0:
                    if proc_idx in chosen_map:
                        ts_val, dets_val = chosen_map[proc_idx]
                        _draw_annotations(frame_bgr, dets_val, zones, ts_val)
                        out_path = debug_dir / f"debug_frame_{proc_idx:06d}.jpg"
                        cv2.imwrite(str(out_path), frame_bgr)
                        saved_paths.append(out_path.as_posix())
                    proc_idx += 1
                raw_idx += 1
        finally:
            cap.release()

    summary = {
        "frames_processed": frames_processed,
        "total_sec": round(total_ms / 1000.0, 2),
        "mean_ms_per_frame": round(mean_ms, 2),
        "count_per_class": dict(class_counts),
        "unique_track_ids": sorted(unique_tracks),
        "debug_frames": saved_paths,
    }
    print(f"Frames processed : {summary['frames_processed']}")
    print(f"Total time (s)   : {summary['total_sec']}")
    print(f"Mean ms/frame    : {summary['mean_ms_per_frame']}")
    print(f"Count per class  : {summary['count_per_class']}")
    print(f"Unique track IDs : {len(unique_tracks)} -> {summary['unique_track_ids']}")
    print(f"Debug frames     : {summary['debug_frames']}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dump YOLOv8n video detections on CPU.")
    parser.add_argument("--config", type=Path, default=Path("config/scenario.yaml"))
    parser.add_argument("--debug-dir", type=Path, default=Path("data/debug"))
    args = parser.parse_args()
    run_dump(scenario_cfg=args.config, debug_dir=args.debug_dir)
