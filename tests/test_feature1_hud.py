"""Tests for Feature 1: Battery HUD on recorded video & battery series chart."""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))

from analyst.hud import battery_bar_visible, battery_color_rgb, extract_battery_series
from analyst.schemas import Frame, Telemetry
from analyst.store import AnalystStore
from render_video import render_annotated_video


def test_battery_color_thresholds_and_blink() -> None:
    """Color thresholds for 80/35/15/5% and <10% blink cadence."""
    assert battery_color_rgb(80.0)[0] == "green"
    assert battery_color_rgb(35.0)[0] == "amber"
    assert battery_color_rgb(15.0)[0] == "red"
    assert battery_color_rgb(5.0)[0] == "red"

    # Above 10% stays solid; below 10% alternates visible / hidden.
    assert all(battery_bar_visible(15.0, i) for i in range(6))
    blinks = [battery_bar_visible(5.0, i) for i in range(6)]
    assert any(blinks) and not all(blinks)


def test_rendered_frame_count_matches_processed_frames(tmp_path: Path) -> None:
    """Rendered HUD video contains exact frame count matching processed DB frames."""
    video_path = tmp_path / "mini.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (320, 240))
    for i in range(6):
        frame = np.full((240, 320, 3), 40 + i * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    zones_path = tmp_path / "zones.yaml"
    zones_path.write_text(
        yaml.safe_dump({"zones": [{"name": "dock", "restricted": False, "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}]}),
        encoding="utf-8",
    )
    scen_path = tmp_path / "scenario.yaml"
    scen_path.write_text(
        yaml.safe_dump({"start_time": "2026-12-12T23:58:00", "stride_fps": 5}),
        encoding="utf-8",
    )

    db_path = tmp_path / "mini.db"
    store = AnalystStore(db_path)
    store.init_schema()
    base_ts = datetime(2026, 12, 12, 23, 58, 0)
    batts = [80.0, 60.0, 35.0, 25.0, 15.0, 5.0]
    for idx, batt in enumerate(batts):
        ts = base_ts + timedelta(seconds=idx * 0.2)
        fr = Frame(
            frame_id=idx,
            ts=ts,
            t_sec=idx * 0.2,
            telemetry=Telemetry(
                ts=ts,
                t_sec=idx * 0.2,
                lat=51.83,
                lon=-8.31,
                alt_m=42.0,
                heading_deg=90.0,
                speed_mps=4.5,
                battery_pct=batt,
                zone="dock",
            ),
            source="video",
            thumb_path=None,
            description="clear dock",
        )
        store.save_frame_bundle(fr, [], [], [])

    out_mp4 = tmp_path / "mini_hud.mp4"
    info = render_annotated_video(
        db_path=db_path,
        video_path=video_path,
        zones_path=zones_path,
        scenario_cfg=scen_path,
        out_path=out_mp4,
    )
    assert info["rendered_frames"] == 6
    assert out_mp4.exists()

    cap = cv2.VideoCapture(str(out_mp4))
    count = 0
    while cap.isOpened():
        ok, _ = cap.read()
        if not ok:
            break
        count += 1
    cap.release()
    assert count == 6


def test_chart_data_equals_db_values() -> None:
    """Battery chart series and markers exactly match rows stored in SQLite."""
    db_path = ROOT_DIR / "data" / "analyst.db"
    series, markers = extract_battery_series(db_path)

    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        db_frames = conn.execute("SELECT frame_id, t_sec, telemetry_json FROM frames ORDER BY frame_id ASC").fetchall()
        db_alerts = conn.execute("SELECT alert_id FROM alerts WHERE rule_id = 'LOW_BATTERY'").fetchall()

    assert len(series) == len(db_frames)
    assert len(markers) == len(db_alerts)
    for row_chart, row_db in zip(series, db_frames):
        tel = json.loads(str(row_db["telemetry_json"]))
        assert row_chart["frame_id"] == int(row_db["frame_id"])
        assert row_chart["t_sec"] == float(row_db["t_sec"])
        assert row_chart["battery_pct"] == float(tel["battery_pct"])
