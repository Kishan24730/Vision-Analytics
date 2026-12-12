from datetime import datetime
from pathlib import Path

from analyst.perception.zones import (
    assign_zone,
    bbox_bottom_center,
    is_zone_restricted,
    load_zones,
    point_in_polygon,
)


def test_load_zones_from_config() -> None:
    zones = load_zones(Path("config/zones.yaml"))
    by_name = {z.name: z for z in zones}
    assert {"main gate", "garage", "dock", "perimeter"} <= set(by_name)
    assert by_name["garage"].restricted is True
    assert by_name["dock"].restricted is True
    assert by_name["main gate"].restricted is False


def test_bbox_bottom_center_normalized() -> None:
    cx, by = bbox_bottom_center([100.0, 200.0, 300.0, 400.0], img_w=1000, img_h=500)
    assert abs(cx - 0.2) < 1e-6
    assert abs(by - 0.8) < 1e-6


def test_point_in_polygon() -> None:
    square = [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]
    assert point_in_polygon((0.25, 0.25), square) is True
    assert point_in_polygon((0.75, 0.25), square) is False


def test_assign_zone_and_fallback_perimeter() -> None:
    zones = load_zones(Path("config/zones.yaml"))
    # Bottom center = (0.25, 0.75) -> inside main gate
    assert assign_zone([0.20, 0.60, 0.30, 0.75], zones) == "main gate"
    # Bottom center = (0.70, 0.80) -> inside garage
    assert assign_zone([0.65, 0.60, 0.75, 0.80], zones) == "garage"
    # Outside all defined zones -> perimeter fallback
    assert assign_zone([0.0, 0.0, 0.02, 0.02], zones) == "perimeter"


def test_is_zone_restricted_respects_hours() -> None:
    zones = load_zones(Path("config/zones.yaml"))
    assert is_zone_restricted("garage", datetime(2026, 12, 12, 23, 30), zones) is True
    assert is_zone_restricted("garage", datetime(2026, 12, 12, 12, 0), zones) is False
    assert is_zone_restricted("main gate", datetime(2026, 12, 12, 23, 30), zones) is False
