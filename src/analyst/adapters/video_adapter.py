"""Video input adapter combining OpenCV decode, YOLOv8n tracking, zones, and color."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import cv2

from analyst.adapters.text_adapter import format_frame_description
from analyst.perception.color import VEHICLE_CLASSES, extract_vehicle_color_rgb
from analyst.perception.detector import Detector
from analyst.perception.zones import ZoneConfig, assign_zone, load_zones
from analyst.schemas import Detection, Frame
from analyst.sim.telemetry import TelemetrySimulator


class VideoAdapter:
    """Reads a video clip, applies frame stride, and yields (Frame, list[Detection])."""

    def __init__(
        self,
        video_path: str | Path,
        start_time: datetime,
        zones_path: str | Path,
        stride_fps: float = 5.0,
        detector: Detector | None = None,
        thumbs_dir: str | Path = "data/thumbs",
        telemetry_sim: TelemetrySimulator | None = None,
    ) -> None:
        self.video_path = Path(video_path)
        self.start_time = start_time
        self.zones: list[ZoneConfig] = load_zones(zones_path)
        self.stride_fps = stride_fps
        self.detector = detector or Detector()
        self.thumbs_dir = Path(thumbs_dir)
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        self.telemetry_sim = telemetry_sim or TelemetrySimulator(start_time=start_time)

    def iter_frames(self) -> Iterator[tuple[Frame, list[Detection]]]:
        """Yield processed (Frame, list[Detection]) tuples at ~`stride_fps`."""
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video file: {self.video_path}")

        try:
            native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            step = max(1, int(round(native_fps / max(self.stride_fps, 0.1))))

            seen_tracks: set[int] = set()
            prev_signature: tuple[tuple[int, str, str | None], ...] | None = None
            raw_idx = 0
            proc_idx = 0

            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                if raw_idx % step != 0:
                    raw_idx += 1
                    continue

                t_sec = raw_idx / native_fps
                h_img, w_img = frame_bgr.shape[:2]

                detections = self.detector.track_frame(frame_bgr, frame_id=proc_idx)
                enriched: list[Detection] = []
                for det in detections:
                    zone_name = assign_zone(det.bbox, self.zones, img_w=w_img, img_h=h_img)
                    if det.cls in VEHICLE_CLASSES:
                        color_name, rgb_val = extract_vehicle_color_rgb(frame_bgr, det.bbox)
                    else:
                        color_name, rgb_val = None, None
                    enriched.append(
                        det.model_copy(update={"zone": zone_name, "color": color_name, "rgb": rgb_val})
                    )

                signature = tuple(
                    sorted((d.track_id, d.cls, d.zone) for d in enriched)
                )
                has_new_track = any(d.track_id not in seen_tracks for d in enriched)
                has_change = prev_signature is not None and signature != prev_signature

                thumb_path: str | None = None
                if has_new_track or has_change:
                    thumb_file = self.thumbs_dir / f"frame_{proc_idx:06d}.jpg"
                    cv2.imwrite(str(thumb_file), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                    thumb_path = thumb_file.as_posix()

                seen_tracks.update(d.track_id for d in enriched)
                prev_signature = signature

                telemetry = self.telemetry_sim.at(t_sec)
                primary_zone = enriched[0].zone if enriched else telemetry.zone
                if enriched:
                    ts_hms = telemetry.ts.strftime("%H:%M:%S")
                    phrases = []
                    for d in enriched:
                        col_txt = f"{d.color.capitalize()} " if d.color else ""
                        rgb_txt = f" (RGB {d.rgb[0]}, {d.rgb[1]}, {d.rgb[2]})" if d.rgb else ""
                        phrases.append(f"{col_txt}{d.cls}{rgb_txt} passed at {d.zone} at {ts_hms}")
                    desc = "; ".join(phrases)
                else:
                    desc = format_frame_description(enriched, primary_zone)
                frame = Frame(
                    frame_id=proc_idx,
                    ts=telemetry.ts,
                    t_sec=round(t_sec, 3),
                    telemetry=telemetry,
                    source="video",
                    thumb_path=thumb_path,
                    description=desc,
                )
                yield frame, enriched

                raw_idx += 1
                proc_idx += 1
        finally:
            cap.release()
