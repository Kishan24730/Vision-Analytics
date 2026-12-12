"""Phase 2 tests written first from PROJECT_PLAN.md test table."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from analyst.adapters.text_adapter import TextAdapter
from analyst.events import EventTracker
from analyst.pipeline import run as run_pipeline
from analyst.rules import RuleEngine
from analyst.schemas import Detection, Frame, Telemetry
from analyst.sim.telemetry import TelemetrySimulator
from analyst.store import AnalystStore

RULES_PATH = Path("config/rules.yaml")
ZONES_PATH = Path("config/zones.yaml")


def _make_frame(
    frame_id: int,
    ts: datetime,
    t_sec: float,
    zone: str = "main gate",
    alt_m: float = 45.0,
    battery_pct: float = 90.0,
) -> Frame:
    tel = Telemetry(
        ts=ts,
        t_sec=t_sec,
        lat=18.5204,
        lon=73.8567,
        alt_m=alt_m,
        heading_deg=90.0,
        speed_mps=5.0,
        battery_pct=battery_pct,
        zone=zone,
    )
    return Frame(
        frame_id=frame_id,
        ts=ts,
        t_sec=t_sec,
        telemetry=tel,
        source="text",
        thumb_path=None,
        description=f"frame {frame_id}",
    )


def _make_det(
    frame_id: int,
    track_id: int,
    cls: str,
    zone: str = "main gate",
    color: str | None = None,
) -> Detection:
    return Detection(
        frame_id=frame_id,
        track_id=track_id,
        cls=cls,  # type: ignore[arg-type]
        conf=0.95,
        bbox=[0.2, 0.6, 0.3, 0.8],
        zone=zone,
        color=color,
    )


def test_truck_logged_correctly() -> None:
    tracker = EventTracker()
    ts = datetime(2026, 12, 12, 12, 0, 0)
    frame = _make_frame(0, ts, 0.0, zone="garage")
    det = _make_det(0, track_id=1, cls="truck", zone="garage", color="blue")

    events = tracker.process_frame(frame, [det])
    assert len(events) == 1
    assert events[0].type == "appeared"
    assert events[0].message == "Blue truck spotted at garage, 12:00."


def test_midnight_person_alert() -> None:
    tracker = EventTracker()
    engine = RuleEngine(RULES_PATH, ZONES_PATH)
    ts = datetime(2026, 12, 13, 0, 1, 0)
    frame = _make_frame(0, ts, 0.0, zone="main gate")
    det = _make_det(0, track_id=2, cls="person", zone="main gate")

    events = tracker.process_frame(frame, [det])
    alerts = engine.evaluate(frame, [det], events, tracker.track_states())

    night_alerts = [a for a in alerts if a.rule_id == "NIGHT_PERSON"]
    assert len(night_alerts) == 1
    assert night_alerts[0].severity == "HIGH"


def test_no_alert_daytime_person() -> None:
    tracker = EventTracker()
    engine = RuleEngine(RULES_PATH, ZONES_PATH)
    ts = datetime(2026, 12, 12, 12, 0, 0)
    frame = _make_frame(0, ts, 0.0, zone="main gate")
    det = _make_det(0, track_id=2, cls="person", zone="main gate")

    events = tracker.process_frame(frame, [det])
    alerts = engine.evaluate(frame, [det], events, tracker.track_states())

    assert [a for a in alerts if a.rule_id == "NIGHT_PERSON"] == []
    assert alerts == []


def test_loitering_fires_after_threshold() -> None:
    start = datetime(2026, 12, 12, 12, 0, 0)

    # 45 s in same zone -> one LOITERING alert
    tracker_long = EventTracker()
    engine_long = RuleEngine(RULES_PATH, ZONES_PATH)
    loiter_alerts_45 = []
    for idx, t in enumerate(range(0, 50, 5)):
        frame = _make_frame(idx, start + timedelta(seconds=t), float(t), zone="main gate")
        det = _make_det(idx, track_id=10, cls="person", zone="main gate")
        events = tracker_long.process_frame(frame, [det])
        alerts = engine_long.evaluate(frame, [det], events, tracker_long.track_states())
        loiter_alerts_45.extend(a for a in alerts if a.rule_id == "LOITERING")
    assert len(loiter_alerts_45) == 1
    assert loiter_alerts_45[0].severity == "MEDIUM"

    # 20 s in same zone -> zero LOITERING alerts
    tracker_short = EventTracker()
    engine_short = RuleEngine(RULES_PATH, ZONES_PATH)
    loiter_alerts_20 = []
    for idx, t in enumerate(range(0, 25, 5)):
        frame = _make_frame(idx, start + timedelta(seconds=t), float(t), zone="main gate")
        det = _make_det(idx, track_id=11, cls="person", zone="main gate")
        events = tracker_short.process_frame(frame, [det])
        alerts = engine_short.evaluate(frame, [det], events, tracker_short.track_states())
        loiter_alerts_20.extend(a for a in alerts if a.rule_id == "LOITERING")
    assert loiter_alerts_20 == []


def test_loitering_deduped() -> None:
    start = datetime(2026, 12, 12, 12, 0, 0)
    tracker = EventTracker()
    engine = RuleEngine(RULES_PATH, ZONES_PATH)

    loiter_alerts = []
    # 300 s continuous at 5 s intervals (61 frames)
    for idx, t in enumerate(range(0, 305, 5)):
        frame = _make_frame(idx, start + timedelta(seconds=t), float(t), zone="main gate")
        det = _make_det(idx, track_id=20, cls="person", zone="main gate")
        events = tracker.process_frame(frame, [det])
        alerts = engine.evaluate(frame, [det], events, tracker.track_states())
        loiter_alerts.extend(a for a in alerts if a.rule_id == "LOITERING")

    # Cooldown is 120s: at most 1 + (300 // 120) = 3 alerts, never 55+ per-frame alerts.
    assert 1 <= len(loiter_alerts) <= 3


def test_repeat_vehicle() -> None:
    start = datetime(2026, 12, 12, 12, 0, 0)
    tracker = EventTracker()
    engine = RuleEngine(RULES_PATH, ZONES_PATH)

    all_events = []
    all_alerts = []
    # Seen at t=0, unseen at t=10..20 (>10s timeout), returns at t=25
    steps = [
        (0, 0.0, [_make_det(0, 1, "truck", zone="main gate", color="blue")]),
        (1, 15.0, []),
        (2, 25.0, [_make_det(2, 1, "truck", zone="main gate", color="blue")]),
    ]
    for fid, t, dets in steps:
        frame = _make_frame(fid, start + timedelta(seconds=t), t, zone="main gate")
        events = tracker.process_frame(frame, dets)
        alerts = engine.evaluate(frame, dets, events, tracker.track_states())
        all_events.extend(events)
        all_alerts.extend(alerts)

    assert any(e.type == "reappeared" and e.track_id == 1 for e in all_events)
    assert tracker.track_states()[1].visit_count == 2
    repeat_alerts = [a for a in all_alerts if a.rule_id == "REPEAT_VEHICLE"]
    assert len(repeat_alerts) == 1
    assert repeat_alerts[0].severity == "LOW"


def test_restricted_zone_night_only() -> None:
    # Garage at 23:00 -> HIGH RESTRICTED_ZONE alert
    tracker_night = EventTracker()
    engine_night = RuleEngine(RULES_PATH, ZONES_PATH)
    f_night = _make_frame(0, datetime(2026, 12, 12, 23, 0, 0), 0.0, zone="garage")
    d_night = _make_det(0, 1, "car", zone="garage", color="white")
    e_night = tracker_night.process_frame(f_night, [d_night])
    a_night = engine_night.evaluate(f_night, [d_night], e_night, tracker_night.track_states())
    restricted_night = [a for a in a_night if a.rule_id == "RESTRICTED_ZONE"]
    assert len(restricted_night) == 1
    assert restricted_night[0].severity == "HIGH"

    # Garage at 12:00 -> zero RESTRICTED_ZONE alerts
    tracker_day = EventTracker()
    engine_day = RuleEngine(RULES_PATH, ZONES_PATH)
    f_day = _make_frame(0, datetime(2026, 12, 12, 12, 0, 0), 0.0, zone="garage")
    d_day = _make_det(0, 1, "car", zone="garage", color="white")
    e_day = tracker_day.process_frame(f_day, [d_day])
    a_day = engine_day.evaluate(f_day, [d_day], e_day, tracker_day.track_states())
    assert [a for a in a_day if a.rule_id == "RESTRICTED_ZONE"] == []


def test_low_battery_alert() -> None:
    start = datetime(2026, 12, 12, 12, 0, 0)

    # Fault at 15% -> MEDIUM
    sim_med = TelemetrySimulator(start)
    sim_med.inject_fault("low_battery", at_t=5.0, value=15.0)
    tel_med = sim_med.at(5.0)
    frame_med = Frame(
        frame_id=0, ts=tel_med.ts, t_sec=tel_med.t_sec, telemetry=tel_med, source="text", description="low batt"
    )
    engine_med = RuleEngine(RULES_PATH, ZONES_PATH)
    alerts_med = [a for a in engine_med.evaluate(frame_med, [], [], {}) if a.rule_id == "LOW_BATTERY"]
    assert len(alerts_med) == 1
    assert alerts_med[0].severity == "MEDIUM"

    # Fault at 8% -> HIGH
    sim_high = TelemetrySimulator(start)
    sim_high.inject_fault("low_battery", at_t=5.0, value=8.0)
    tel_high = sim_high.at(5.0)
    frame_high = Frame(
        frame_id=0, ts=tel_high.ts, t_sec=tel_high.t_sec, telemetry=tel_high, source="text", description="crit batt"
    )
    engine_high = RuleEngine(RULES_PATH, ZONES_PATH)
    alerts_high = [a for a in engine_high.evaluate(frame_high, [], [], {}) if a.rule_id == "LOW_BATTERY"]
    assert len(alerts_high) == 1
    assert alerts_high[0].severity == "HIGH"


def test_altitude_breach() -> None:
    start = datetime(2026, 12, 12, 12, 0, 0)
    sim = TelemetrySimulator(start)
    sim.inject_fault("altitude_breach", at_t=10.0, value=130.0)
    tel = sim.at(10.0)
    frame = Frame(frame_id=0, ts=tel.ts, t_sec=tel.t_sec, telemetry=tel, source="text", description="alt breach")

    engine = RuleEngine(RULES_PATH, ZONES_PATH)
    alt_alerts = [a for a in engine.evaluate(frame, [], [], {}) if a.rule_id == "ALTITUDE_BREACH"]
    assert len(alt_alerts) == 1
    assert alt_alerts[0].severity == "MEDIUM"


def test_query_by_time(tmp_path: Path) -> None:
    store = AnalystStore(tmp_path / "test.db")
    run_pipeline(TextAdapter(Path("data/scenarios/daytime_normal.json")), store, RULES_PATH, ZONES_PATH)

    t0 = datetime(2026, 12, 12, 12, 0, 10)
    t1 = datetime(2026, 12, 12, 12, 0, 25)
    frames = store.frames_between(t0, t1)
    assert len(frames) == 1
    assert frames[0].ts == datetime(2026, 12, 12, 12, 0, 15)


def test_query_by_object(tmp_path: Path) -> None:
    store = AnalystStore(tmp_path / "test.db")
    run_pipeline(TextAdapter(Path("data/scenarios/repeat_truck.json")), store, RULES_PATH, ZONES_PATH)

    truck_events = store.events_by_object("truck")
    assert len(truck_events) >= 2
    assert all(e.cls == "truck" for e in truck_events)


def test_track_memory_persists() -> None:
    start = datetime(2026, 12, 12, 12, 0, 0)
    tracker = EventTracker(dwell_threshold_sec=30.0, lost_timeout_sec=10.0)

    # Gap of 5s (< 10s timeout) preserves visit_count=1 and emits no reappeared event.
    e0 = tracker.process_frame(_make_frame(0, start, 0.0), [_make_det(0, 5, "car", color="red")])
    e1 = tracker.process_frame(
        _make_frame(1, start + timedelta(seconds=5), 5.0),
        [_make_det(1, 5, "car", color="red")],
    )
    # Gap of 15s (> 10s timeout) for track 5 -> reappeared, visit_count=2; new track 6 -> visit_count=1
    e2 = tracker.process_frame(
        _make_frame(2, start + timedelta(seconds=20), 20.0),
        [_make_det(2, 5, "car", color="red"), _make_det(2, 6, "person")],
    )

    states = tracker.track_states()
    assert len(e0) == 1 and e0[0].type == "appeared"
    assert not any(e.type == "reappeared" for e in e1)
    assert any(e.type == "reappeared" and e.track_id == 5 for e in e2)
    assert any(e.type == "appeared" and e.track_id == 6 for e in e2)
    assert states[5].visit_count == 2
    assert states[6].visit_count == 1


def test_pipeline_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "idempotent.db"
    store = AnalystStore(db_path)
    scenario = Path("data/scenarios/repeat_truck.json")

    run_pipeline(TextAdapter(scenario), store, RULES_PATH, ZONES_PATH)
    first_stats = store.summary_stats()

    run_pipeline(TextAdapter(scenario), store, RULES_PATH, ZONES_PATH)
    second_stats = store.summary_stats()

    assert first_stats == second_stats


def test_empty_night_no_false_alert(tmp_path: Path) -> None:
    scenario = {
        "start_time": "2026-12-12T23:58:00",
        "frames": [
            {"t": 0, "zone": "main gate", "objects": []},
            {"t": 120, "zone": "garage", "objects": []},
            {"t": 240, "zone": "dock", "objects": []},
        ],
    }
    p = tmp_path / "empty_night.json"
    p.write_text(json.dumps(scenario), encoding="utf-8")

    store = AnalystStore(tmp_path / "empty.db")
    run_pipeline(TextAdapter(p), store, RULES_PATH, ZONES_PATH)

    assert store.alerts() == []


def test_video_rgb_passed_sentence() -> None:
    tracker = EventTracker()
    ts = datetime(2026, 12, 12, 23, 58, 12)
    frame = _make_frame(0, ts, 12.0, zone="main gate")
    det = Detection(
        frame_id=0,
        track_id=71,
        cls="car",
        conf=0.88,
        bbox=[100.0, 200.0, 180.0, 260.0],
        zone="main gate",
        color="red",
        rgb=(192, 44, 52),
    )
    events = tracker.process_frame(frame, [det])
    assert len(events) == 1
    assert events[0].message == "Red car (RGB 192, 44, 52) passed at main gate, 23:58:12."
