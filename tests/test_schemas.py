from datetime import datetime

import pytest
from pydantic import ValidationError

from analyst.schemas import Alert, Detection, Event, Frame, Telemetry


def _sample_telemetry(**overrides: object) -> Telemetry:
    data: dict[str, object] = {
        "ts": datetime(2026, 12, 12, 12, 0, 0),
        "t_sec": 0.0,
        "lat": 18.5204,
        "lon": 73.8567,
        "alt_m": 45.0,
        "heading_deg": 90.0,
        "speed_mps": 5.0,
        "battery_pct": 85.0,
        "zone": "main gate",
    }
    data.update(overrides)
    return Telemetry(**data)


def test_valid_models() -> None:
    tel = _sample_telemetry()
    frame = Frame(
        frame_id=1,
        ts=tel.ts,
        t_sec=0.0,
        telemetry=tel,
        source="text",
        thumb_path=None,
        description="1 blue truck at main gate",
    )
    det = Detection(
        frame_id=1,
        track_id=1,
        cls="truck",
        conf=0.92,
        bbox=[10.0, 20.0, 110.0, 120.0],
        zone="main gate",
        color="blue",
    )
    evt = Event(
        event_id="evt-1",
        ts=tel.ts,
        frame_id=1,
        track_id=1,
        cls="truck",
        color="blue",
        type="appeared",
        zone="main gate",
        message="Blue truck spotted at main gate, 12:00.",
    )
    alert = Alert(
        alert_id="alt-1",
        ts=tel.ts,
        rule_id="NIGHT_PERSON",
        severity="HIGH",
        zone="main gate",
        track_id=2,
        message="Person loitering at main gate, 00:01.",
        frame_ids=[1, 2],
        recommendation="Dispatch patrol to main gate; review footage",
    )
    assert frame.source == "text"
    assert det.cls == "truck"
    assert evt.type == "appeared"
    assert alert.severity == "HIGH"


@pytest.mark.parametrize("bad_battery", [-0.1, 100.1])
def test_telemetry_battery_bounds(bad_battery: float) -> None:
    with pytest.raises(ValidationError):
        _sample_telemetry(battery_pct=bad_battery)


@pytest.mark.parametrize("bad_conf", [-0.01, 1.01])
def test_detection_conf_bounds(bad_conf: float) -> None:
    with pytest.raises(ValidationError):
        Detection(
            frame_id=1,
            track_id=1,
            cls="car",
            conf=bad_conf,
            bbox=[0.0, 0.0, 10.0, 10.0],
        )


@pytest.mark.parametrize(
    "bad_bbox",
    [
        [10.0, 10.0, 5.0, 20.0],   # x1 > x2
        [10.0, 20.0, 30.0, 10.0],  # y1 > y2
        [0.0, 0.0, 10.0],          # wrong length
    ],
)
def test_detection_bbox_validation(bad_bbox: list[float]) -> None:
    with pytest.raises(ValidationError):
        Detection(
            frame_id=1,
            track_id=1,
            cls="person",
            conf=0.8,
            bbox=bad_bbox,
        )


def test_detection_invalid_class_rejected() -> None:
    with pytest.raises(ValidationError):
        Detection(
            frame_id=1,
            track_id=1,
            cls="airplane",  # type: ignore[arg-type]
            conf=0.9,
            bbox=[0.0, 0.0, 10.0, 10.0],
        )
