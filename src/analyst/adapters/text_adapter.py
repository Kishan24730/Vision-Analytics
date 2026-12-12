"""Text scenario adapter emitting validated Frame and Detection objects."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path

from analyst.perception.color import VEHICLE_CLASSES
from analyst.schemas import Detection, Frame, ObjectClass
from analyst.sim.telemetry import TelemetrySimulator

_ZONE_BBOX_CENTERS: dict[str, tuple[float, float]] = {
    "main gate": (0.25, 0.75),
    "garage": (0.72, 0.72),
    "dock": (0.35, 0.25),
    "perimeter": (0.78, 0.25),
}


def format_frame_description(detections: Sequence[Detection], zone: str | None) -> str:
    """Build a concise template description like '2 persons, 1 blue truck at main gate'."""
    if not detections:
        return f"No objects detected at {zone}" if zone else "No objects detected"

    grouped: Counter[tuple[str | None, str, str | None]] = Counter()
    for det in detections:
        grouped[(det.color, det.cls, det.zone)] += 1

    parts: list[str] = []
    zones_seen: list[str] = []
    for (color, cls_name, det_zone), count in grouped.items():
        noun = cls_name if count == 1 else (f"{cls_name}es" if cls_name == "bus" else f"{cls_name}s")
        label = f"{count} {color} {noun}" if color else f"{count} {noun}"
        parts.append(label)
        if det_zone and det_zone not in zones_seen:
            zones_seen.append(det_zone)

    loc = zone or (zones_seen[0] if len(zones_seen) == 1 else ", ".join(zones_seen))
    summary = ", ".join(parts)
    return f"{summary} at {loc}" if loc else summary


class TextAdapter:
    """Reads a text-sim scenario JSON file and yields (Frame, list[Detection])."""

    def __init__(
        self,
        scenario_path: str | Path,
        telemetry_sim: TelemetrySimulator | None = None,
    ) -> None:
        self.scenario_path = Path(scenario_path)
        raw = json.loads(self.scenario_path.read_text(encoding="utf-8"))
        self.start_time = datetime.fromisoformat(raw["start_time"])
        self._raw_frames = sorted(raw.get("frames", []), key=lambda item: float(item["t"]))
        self.telemetry_sim = telemetry_sim or TelemetrySimulator(start_time=self.start_time)

    def iter_frames(self) -> Iterator[tuple[Frame, list[Detection]]]:
        """Yield time-ordered (Frame, list[Detection]) tuples."""
        for idx, item in enumerate(self._raw_frames):
            t_sec = float(item["t"])
            frame_zone: str | None = item.get("zone")
            telemetry = self.telemetry_sim.at(t_sec, zone_override=frame_zone)

            detections: list[Detection] = []
            for obj_idx, obj in enumerate(item.get("objects", [])):
                cls_name: ObjectClass = obj["cls"]
                det_zone = obj.get("zone", frame_zone)
                cx, cy = _ZONE_BBOX_CENTERS.get(det_zone or "perimeter", (0.5, 0.5))
                offset = obj_idx * 0.01
                bbox = obj.get(
                    "bbox",
                    [
                        round(max(0.0, cx - 0.04 + offset), 4),
                        round(max(0.0, cy - 0.08), 4),
                        round(min(1.0, cx + 0.04 + offset), 4),
                        round(min(1.0, cy), 4),
                    ],
                )
                color = obj.get("color")
                if color is None and cls_name not in VEHICLE_CLASSES:
                    color = None
                detections.append(
                    Detection(
                        frame_id=idx,
                        track_id=int(obj["track"]),
                        cls=cls_name,
                        conf=float(obj.get("conf", 0.99)),
                        bbox=bbox,
                        zone=det_zone,
                        color=color,
                    )
                )

            frame = Frame(
                frame_id=idx,
                ts=telemetry.ts,
                t_sec=t_sec,
                telemetry=telemetry,
                source="text",
                thumb_path=None,
                description=format_frame_description(detections, frame_zone),
            )
            yield frame, detections


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to print frames emitted by a text scenario."""
    parser = argparse.ArgumentParser(description="Inspect frames emitted by TextAdapter.")
    parser.add_argument("scenario", type=Path, help="Path to scenario JSON file.")
    args = parser.parse_args(argv)

    adapter = TextAdapter(args.scenario)
    for frame, detections in adapter.iter_frames():
        objs = ", ".join(
            f"track={d.track_id} {d.color + ' ' if d.color else ''}{d.cls}@{d.zone}"
            for d in detections
        )
        print(
            f"[{frame.ts.isoformat()}] t={frame.t_sec:.1f}s zone={frame.telemetry.zone} "
            f"desc='{frame.description}' objs=[{objs}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
