"""2D normalized site-plan zone map, drone flight path, and alert pins (no map tiles)."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

from PIL import Image, ImageDraw

from analyst.perception.zones import ZoneConfig, load_zones

ALERT_PIN_COLORS: dict[str, tuple[int, int, int]] = {
    "HIGH": (239, 68, 68),
    "MEDIUM": (245, 158, 11),
    "LOW": (56, 189, 248),
}


def _polygon_centroid(poly: list[tuple[float, float]]) -> tuple[float, float]:
    if not poly:
        return (0.5, 0.5)
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def extract_zone_map_data(
    db_path: str | Path,
    zones_path: str | Path,
) -> dict[str, object]:
    """Build site-plan zone polygons, normalized drone path, and zone-scoped alert pins."""
    zones: list[ZoneConfig] = load_zones(zones_path)
    centroids: dict[str, tuple[float, float]] = {
        z.name: _polygon_centroid(z.polygon) for z in zones
    }

    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        frame_rows = conn.execute(
            "SELECT frame_id, t_sec, ts, telemetry_json FROM frames ORDER BY frame_id ASC"
        ).fetchall()
        alert_rows = conn.execute(
            "SELECT alert_id, rule_id, severity, zone, message, ts FROM alerts ORDER BY ts ASC"
        ).fetchall()

    lats: list[float] = []
    lons: list[float] = []
    parsed_frames: list[tuple[int, float, str, dict[str, object]]] = []
    for row in frame_rows:
        tel = json.loads(str(row["telemetry_json"]))
        lat = float(tel["lat"])
        lon = float(tel["lon"])
        lats.append(lat)
        lons.append(lon)
        parsed_frames.append((int(row["frame_id"]), float(row["t_sec"]), str(row["ts"]), tel))

    lat_min, lat_max = (min(lats), max(lats)) if lats else (0.0, 0.0)
    lon_min, lon_max = (min(lons), max(lons)) if lons else (0.0, 0.0)
    lat_span = lat_max - lat_min
    lon_span = lon_max - lon_min

    path_points: list[dict[str, object]] = []
    for fid, t_sec, ts, tel in parsed_frames:
        zname = str(tel.get("zone") or "").strip()
        if lon_span > 1e-9 and lat_span > 1e-9:
            x_norm = 0.12 + 0.76 * ((float(tel["lon"]) - lon_min) / lon_span)
            # Invert latitude so higher latitude sits nearer the top of the 2D plan.
            y_norm = 0.88 - 0.76 * ((float(tel["lat"]) - lat_min) / lat_span)
        else:
            x_norm, y_norm = centroids.get(zname, (0.5, 0.5))

        path_points.append(
            {
                "frame_id": fid,
                "t_sec": t_sec,
                "ts": ts,
                "x": round(x_norm, 4),
                "y": round(y_norm, 4),
                "zone": zname or "perimeter",
                "battery_pct": float(tel["battery_pct"]),
                "alt_m": float(tel["alt_m"]),
            }
        )

    zone_pin_counts: dict[str, int] = {}
    pins: list[dict[str, object]] = []
    for arow in alert_rows:
        z_raw = arow["zone"]
        zname = str(z_raw).strip() if z_raw is not None else ""
        if not zname or zname not in centroids:
            continue
        cx, cy = centroids[zname]
        idx_in_zone = zone_pin_counts.get(zname, 0)
        zone_pin_counts[zname] = idx_in_zone + 1
        angle = idx_in_zone * 0.9
        radius = min(0.08, 0.018 * (1 + idx_in_zone // 5)) if idx_in_zone > 0 else 0.0
        px = max(0.04, min(0.96, cx + radius * math.cos(angle)))
        py = max(0.06, min(0.94, cy + radius * math.sin(angle)))
        pins.append(
            {
                "alert_id": str(arow["alert_id"]),
                "rule_id": str(arow["rule_id"]),
                "severity": str(arow["severity"]),
                "zone": zname,
                "message": str(arow["message"]),
                "x": round(px, 4),
                "y": round(py, 4),
            }
        )

    return {
        "zones": [
            {"name": z.name, "restricted": z.restricted, "polygon": z.polygon}
            for z in zones
        ],
        "path_points": path_points,
        "alert_pins": pins,
    }


def render_zone_map_image(
    map_data: dict[str, object],
    cursor_idx: int = 0,
    width: int = 760,
    height: int = 440,
) -> Image.Image:
    """Render a crisp 2D tactical site plan image with zones, flight path, alert pins, and drone marker."""
    img = Image.new("RGBA", (width, height), (11, 18, 32, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    # Subtle tactical grid.
    for gx in range(40, width, 40):
        draw.line([(gx, 0), (gx, height)], fill=(30, 41, 59, 130), width=1)
    for gy in range(40, height, 40):
        draw.line([(0, gy), (width, gy)], fill=(30, 41, 59, 130), width=1)

    # Zone polygons.
    zones: list[dict[str, object]] = map_data.get("zones", [])  # type: ignore[assignment]
    for z in zones:
        poly = z["polygon"]  # type: ignore[index]
        pts = [(int(px * width), int(py * height)) for px, py in poly]  # type: ignore[misc]
        rest = bool(z["restricted"])
        fill_col = (239, 68, 68, 36) if rest else (56, 189, 248, 28)
        edge_col = (249, 115, 22, 220) if rest else (56, 189, 248, 210)
        if len(pts) >= 3:
            draw.polygon(pts, fill=fill_col, outline=edge_col)
            draw.line([*pts, pts[0]], fill=edge_col, width=2)
            lbl = f"{str(z['name']).upper()} {'[RESTRICTED]' if rest else '[OPEN]'}"
            draw.text((pts[0][0] + 8, pts[0][1] + 6), lbl, fill=edge_col)

    # Drone flight path polyline.
    path_pts: list[dict[str, object]] = map_data.get("path_points", [])  # type: ignore[assignment]
    if len(path_pts) >= 2:
        xy = [(int(float(p["x"]) * width), int(float(p["y"]) * height)) for p in path_pts]
        draw.line(xy, fill=(56, 189, 248, 190), width=3)

    # Alert pins (colored by severity).
    pins: list[dict[str, object]] = map_data.get("alert_pins", [])  # type: ignore[assignment]
    for pin in pins:
        px = int(float(pin["x"]) * width)
        py = int(float(pin["y"]) * height)
        col = ALERT_PIN_COLORS.get(str(pin["severity"]), (56, 189, 248))
        draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(*col, 220), outline=(255, 255, 255, 230), width=1)

    # Active drone marker synced to timeline cursor.
    if path_pts:
        idx = max(0, min(cursor_idx, len(path_pts) - 1))
        cur = path_pts[idx]
        dx = int(float(cur["x"]) * width)
        dy = int(float(cur["y"]) * height)
        draw.ellipse([dx - 13, dy - 13, dx + 13, dy + 13], fill=(34, 197, 94, 70), outline=(34, 197, 94, 255), width=2)
        draw.ellipse([dx - 5, dy - 5, dx + 5, dy + 5], fill=(255, 255, 255, 255))
        tag = f"UAV #{cur['frame_id']} @{cur['zone']} ({float(cur['alt_m']):.0f}m)"
        tx = min(width - 180, max(6, dx + 14))
        ty = max(6, dy - 18)
        draw.rectangle([tx - 4, ty - 2, tx + len(tag) * 6 + 6, ty + 14], fill=(15, 23, 42, 230))
        draw.text((tx, ty), tag, fill=(248, 250, 252, 255))

    return img.convert("RGB")
