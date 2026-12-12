"""Source-agnostic pipeline: adapter frames -> events -> rules -> SQLite store."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import yaml

from analyst.events import EventTracker
from analyst.rules import RuleEngine
from analyst.schemas import Alert, Detection, Event, Frame
from analyst.store import AnalystStore


class FrameAdapter(Protocol):
    """Protocol satisfied by both TextAdapter and VideoAdapter."""

    def iter_frames(self): ...


def run(
    adapter: FrameAdapter,
    store: AnalystStore,
    rules_path: str | Path = Path("config/rules.yaml"),
    zones_path: str | Path = Path("config/zones.yaml"),
) -> dict[str, object]:
    """Run the full deterministic pipeline and persist results idempotently."""
    raw_rules = yaml.safe_load(Path(rules_path).read_text(encoding="utf-8")) or {}
    settings = raw_rules.get("settings", {})
    dwell_thr = float(settings.get("dwell_threshold_sec", 30.0))
    lost_thr = float(settings.get("lost_timeout_sec", 10.0))

    tracker = EventTracker(dwell_threshold_sec=dwell_thr, lost_timeout_sec=lost_thr)
    engine = RuleEngine(rules_path=rules_path, zones_path=zones_path)

    store.clear()

    all_events: list[Event] = []
    all_alerts: list[Alert] = []
    frames_processed = 0

    for frame, detections in adapter.iter_frames():
        assert isinstance(frame, Frame)
        assert all(isinstance(d, Detection) for d in detections)
        events = tracker.process_frame(frame, detections)
        alerts = engine.evaluate(frame, detections, events, tracker.track_states())
        store.save_frame_bundle(frame, detections, events, alerts)
        all_events.extend(events)
        all_alerts.extend(alerts)
        frames_processed += 1

    store.upsert_tracks(tracker.track_states())
    return {
        "frames_processed": frames_processed,
        "events": all_events,
        "alerts": all_alerts,
        "stats": store.summary_stats(),
    }
