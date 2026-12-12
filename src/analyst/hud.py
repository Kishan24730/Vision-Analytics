"""Battery HUD color helpers and DB battery-vs-time series extractor."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path


def battery_color_rgb(battery_pct: float) -> tuple[str, tuple[int, int, int]]:
    """Return `(color_name, (R, G, B))` for a battery percentage."""
    if battery_pct > 50.0:
        return "green", (50, 220, 80)
    if battery_pct >= 20.0:
        return "amber", (255, 185, 0)
    return "red", (255, 45, 40)


def battery_color_bgr(battery_pct: float) -> tuple[str, tuple[int, int, int]]:
    """Return `(color_name, (B, G, R))` for OpenCV drawing."""
    name, (r, g, b) = battery_color_rgb(battery_pct)
    return name, (b, g, r)


def battery_bar_visible(battery_pct: float, frame_idx: int) -> bool:
    """Blink battery fill bar below 10% (every alternate frame group)."""
    if battery_pct >= 10.0:
        return True
    return (frame_idx // 2) % 2 == 0


def extract_battery_series(
    db_path: str | Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Read battery-vs-time rows and LOW_BATTERY alert markers directly from SQLite."""
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        frame_rows = conn.execute(
            "SELECT frame_id, ts, t_sec, telemetry_json FROM frames ORDER BY frame_id ASC"
        ).fetchall()
        alert_rows = conn.execute(
            "SELECT alert_id, ts, severity, zone, message, frame_ids_json "
            "FROM alerts WHERE rule_id = 'LOW_BATTERY' ORDER BY ts ASC"
        ).fetchall()

    series: list[dict[str, object]] = []
    t_by_fid: dict[int, float] = {}
    batt_by_fid: dict[int, float] = {}
    for row in frame_rows:
        tel = json.loads(str(row["telemetry_json"]))
        fid = int(row["frame_id"])
        t_sec = float(row["t_sec"])
        batt = float(tel["battery_pct"])
        t_by_fid[fid] = t_sec
        batt_by_fid[fid] = batt
        color_name, _ = battery_color_rgb(batt)
        series.append(
            {
                "frame_id": fid,
                "t_sec": t_sec,
                "ts": str(row["ts"]),
                "battery_pct": batt,
                "alt_m": float(tel["alt_m"]),
                "speed_mps": float(tel["speed_mps"]),
                "zone": str(tel.get("zone") or "perimeter"),
                "color": color_name,
            }
        )

    markers: list[dict[str, object]] = []
    for arow in alert_rows:
        fids = json.loads(str(arow["frame_ids_json"]))
        fid = int(fids[0]) if fids else 0
        markers.append(
            {
                "alert_id": str(arow["alert_id"]),
                "frame_id": fid,
                "t_sec": t_by_fid.get(fid, 0.0),
                "battery_pct": batt_by_fid.get(fid, 0.0),
                "severity": str(arow["severity"]),
                "message": str(arow["message"]),
            }
        )
    return series, markers
