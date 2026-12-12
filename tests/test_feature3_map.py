"""Tests for Feature 3: Zone map + drone path + zone-filtered alert pins."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from analyst.schemas import Alert, Frame, Telemetry
from analyst.store import AnalystStore
from analyst.zonemap import extract_zone_map_data, render_zone_map_image

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_zone_map_path_count_matches_telemetry_rows() -> None:
    """Path point count must equal stored telemetry frame rows."""
    db_path = ROOT_DIR / "data" / "analyst.db"
    zones_path = ROOT_DIR / "config" / "zones.yaml"
    data = extract_zone_map_data(db_path, zones_path)

    with sqlite3.connect(str(db_path)) as conn:
        row_count = int(conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0])

    assert len(data["path_points"]) == row_count  # type: ignore[arg-type]
    assert len(data["zones"]) == 4  # type: ignore[arg-type]
    img = render_zone_map_image(data, cursor_idx=0)
    assert img.size == (760, 440)


def test_zone_map_pins_only_for_alerts_with_valid_zone(tmp_path: Path) -> None:
    """Alerts lacking a valid zone must not produce map pins."""
    db_path = tmp_path / "map.db"
    store = AnalystStore(db_path)
    store.init_schema()
    base_ts = datetime(2026, 12, 12, 23, 58, 0)
    for i in range(3):
        ts = base_ts + timedelta(seconds=i)
        fr = Frame(
            frame_id=i,
            ts=ts,
            t_sec=float(i),
            telemetry=Telemetry(
                ts=ts,
                t_sec=float(i),
                lat=18.520 + i * 0.0002,
                lon=73.856 + i * 0.0003,
                alt_m=45.0,
                heading_deg=90.0,
                speed_mps=6.0,
                battery_pct=90.0 - i,
                zone="dock",
            ),
            source="video",
            thumb_path=None,
            description="clear",
        )
        alerts = []
        if i == 0:
            alerts.append(
                Alert(
                    alert_id="alt-valid",
                    ts=ts,
                    rule_id="RESTRICTED_ZONE",
                    severity="HIGH",
                    zone="dock",
                    message="Truck in restricted zone at dock, 23:58.",
                    frame_ids=[0],
                    recommendation="Verify.",
                )
            )
        elif i == 1:
            alerts.append(
                Alert(
                    alert_id="alt-empty-zone",
                    ts=ts,
                    rule_id="LOW_BATTERY",
                    severity="MEDIUM",
                    zone="",
                    message="Empty zone alert",
                    frame_ids=[1],
                    recommendation="RTH.",
                )
            )
        elif i == 2:
            alerts.append(
                Alert(
                    alert_id="alt-unknown-zone",
                    ts=ts,
                    rule_id="ALTITUDE_BREACH",
                    severity="MEDIUM",
                    zone="offsite_unknown",
                    message="Unknown zone alert",
                    frame_ids=[2],
                    recommendation="Descend.",
                )
            )
        store.save_frame_bundle(fr, [], [], alerts)

    data = extract_zone_map_data(db_path, ROOT_DIR / "config" / "zones.yaml")
    pins = data["alert_pins"]
    assert len(data["path_points"]) == 3  # type: ignore[arg-type]
    assert len(pins) == 1  # type: ignore[arg-type]
    assert pins[0]["alert_id"] == "alt-valid"  # type: ignore[index]
    assert pins[0]["zone"] == "dock"  # type: ignore[index]
