"""Zone polygon loading and point-in-polygon assignment."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import yaml
from pydantic import BaseModel


class ZoneConfig(BaseModel):
    """Named normalized polygon zone with optional restricted schedule."""

    name: str
    polygon: list[tuple[float, float]]
    restricted: bool = False
    restricted_hours: tuple[int, int] | None = None


def load_zones(path: str | Path) -> list[ZoneConfig]:
    """Load zone definitions from a YAML config file."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw_zones = data.get("zones", [])
    return [ZoneConfig(**item) for item in raw_zones]


def bbox_bottom_center(
    bbox: Sequence[float],
    img_w: int = 1,
    img_h: int = 1,
) -> tuple[float, float]:
    """Return normalized (x, y) bottom-center coordinates for a bbox."""
    x1, _, x2, y2 = bbox
    w = max(float(img_w), 1.0)
    h = max(float(img_h), 1.0)
    return ((x1 + x2) / (2.0 * w), y2 / h)


def point_in_polygon(
    point: tuple[float, float],
    polygon: Sequence[tuple[float, float]],
) -> bool:
    """Ray-casting point-in-polygon test in 2D coordinates."""
    if len(polygon) < 3:
        return False
    px, py = point
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > py) != (yj > py):
            x_intersect = (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi
            if px < x_intersect:
                inside = not inside
        j = i
    return inside


def assign_zone(
    bbox: Sequence[float],
    zones: Sequence[ZoneConfig],
    img_w: int = 1,
    img_h: int = 1,
    default_zone: str = "perimeter",
) -> str:
    """Assign a detection bbox to the matching zone polygon, or `default_zone`."""
    pt = bbox_bottom_center(bbox, img_w=img_w, img_h=img_h)
    for zone in zones:
        if point_in_polygon(pt, zone.polygon):
            return zone.name
    return default_zone
