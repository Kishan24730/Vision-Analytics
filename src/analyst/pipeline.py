"""Source-agnostic pipeline: adapter frames -> events -> rules -> SQLite store."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import yaml

from analyst.events import EventTracker
from analyst.evidence import populate_alert_evidence
from analyst.familiarity import VehicleFamiliarityMonitor
from analyst.features import FeatureFlags, load_features
from analyst.rules import RuleEngine
from analyst.schemas import Alert, Detection, Event, Frame
from analyst.severity_llm import rescore_alerts_with_llm
from analyst.store import AnalystStore
from analyst.vlm import enrich_keyframes_vlm


class FrameAdapter(Protocol):
    """Protocol satisfied by both TextAdapter and VideoAdapter."""

    def iter_frames(self): ...


def run(
    adapter: FrameAdapter,
    store: AnalystStore,
    rules_path: str | Path = Path("config/rules.yaml"),
    zones_path: str | Path = Path("config/zones.yaml"),
    features_path: str | Path | None = None,
    features: FeatureFlags | None = None,
) -> dict[str, object]:
    """Run the full deterministic pipeline and persist results idempotently."""
    flags = features if features is not None else (
        load_features(features_path) if features_path is not None else load_features()
    )
    raw_rules = yaml.safe_load(Path(rules_path).read_text(encoding="utf-8")) or {}
    settings = raw_rules.get("settings", {})
    dwell_thr = float(settings.get("dwell_threshold_sec", 30.0))
    lost_thr = float(settings.get("lost_timeout_sec", 10.0))

    tracker = EventTracker(dwell_threshold_sec=dwell_thr, lost_timeout_sec=lost_thr)
    engine = RuleEngine(
        rules_path=rules_path,
        zones_path=zones_path,
        include_trace=flags.alert_evidence,
    )

    fam_monitor: VehicleFamiliarityMonitor | None = None
    if flags.vehicle_familiarity:
        rules_by_id = {r["id"]: r for r in raw_rules.get("rules", []) if r.get("enabled", True)}
        unk_rule = rules_by_id.get("UNKNOWN_VEHICLE_NIGHT")
        unk_params = (unk_rule or {}).get("params", {})
        fam_monitor = VehicleFamiliarityMonitor(
            store=store,
            night_start_hour=int(unk_params.get("start_hour", 22)),
            night_end_hour=int(unk_params.get("end_hour", 5)),
            enable_night_alert=unk_rule is not None,
            include_trace=flags.alert_evidence,
        )

    store.clear()

    all_events: list[Event] = []
    all_alerts: list[Alert] = []
    frames_processed = 0

    for frame, detections in adapter.iter_frames():
        assert isinstance(frame, Frame)
        assert all(isinstance(d, Detection) for d in detections)
        events = tracker.process_frame(frame, detections)
        alerts = engine.evaluate(frame, detections, events, tracker.track_states())
        if fam_monitor is not None:
            fam_evts, fam_alerts = fam_monitor.process_frame(frame, detections)
            events = [*events, *fam_evts]
            alerts = [*alerts, *fam_alerts]
        store.save_frame_bundle(frame, detections, events, alerts)
        all_events.extend(events)
        all_alerts.extend(alerts)
        frames_processed += 1

    store.upsert_tracks(tracker.track_states())
    if flags.alert_evidence:
        populate_alert_evidence(store.db_path)
        all_alerts = store.alerts()
    if flags.vlm_captions:
        enrich_keyframes_vlm(store, root_dir=Path(__file__).resolve().parents[2])
    if flags.llm_severity:
        rescore_alerts_with_llm(store)
        all_alerts = store.alerts()
    return {
        "frames_processed": frames_processed,
        "events": all_events,
        "alerts": all_alerts,
        "stats": store.summary_stats(),
    }
