import json
from datetime import datetime
from pathlib import Path

from analyst.adapters.text_adapter import TextAdapter


def test_text_adapter_emits_sorted_frames_across_midnight(tmp_path: Path) -> None:
    scenario = {
        "start_time": "2026-12-12T23:58:00",
        "frames": [
            {
                "t": 180,
                "zone": "main gate",
                "objects": [{"cls": "person", "track": 2}],
            },
            {
                "t": 0,
                "zone": "garage",
                "objects": [{"cls": "truck", "color": "blue", "track": 1}],
            },
        ],
    }
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario), encoding="utf-8")

    items = list(TextAdapter(path).iter_frames())
    assert len(items) == 2

    f0, d0 = items[0]
    f1, d1 = items[1]

    assert f0.t_sec == 0.0
    assert f0.ts == datetime(2026, 12, 12, 23, 58, 0)
    assert f0.source == "text"
    assert f0.telemetry.zone == "garage"
    assert len(d0) == 1
    assert d0[0].track_id == 1
    assert d0[0].cls == "truck"
    assert d0[0].color == "blue"
    assert d0[0].zone == "garage"
    assert "blue truck" in f0.description.lower()

    assert f1.t_sec == 180.0
    assert f1.ts == datetime(2026, 12, 13, 0, 1, 0)
    assert len(d1) == 1
    assert d1[0].track_id == 2
    assert d1[0].cls == "person"
    assert d1[0].color is None
    assert "person" in f1.description.lower()


def test_text_adapter_reads_repo_repeat_truck() -> None:
    items = list(TextAdapter(Path("data/scenarios/repeat_truck.json")).iter_frames())
    assert len(items) == 4
    times = [frame.t_sec for frame, _ in items]
    assert times == sorted(times)
    assert items[0][1][0].zone == "garage"
    assert items[-1][1][1].cls == "car"
    assert items[-1][1][1].color == "red"
