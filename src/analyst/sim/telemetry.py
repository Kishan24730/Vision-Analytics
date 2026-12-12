"""Deterministic drone patrol telemetry simulator with fault injection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from analyst.schemas import Telemetry

DEFAULT_ROUTE: list[tuple[str, float, float]] = [
    ("dock", 18.5200, 73.8560),
    ("main gate", 18.5206, 73.8565),
    ("garage", 18.5210, 73.8572),
    ("perimeter", 18.5203, 73.8575),
]


@dataclass(frozen=True)
class FaultInjection:
    """Scheduled telemetry fault starting at `at_t` seconds."""

    kind: Literal["low_battery", "altitude_breach"]
    at_t: float
    value: float


class TelemetrySimulator:
    """Generates a deterministic patrol track looping through property zones."""

    def __init__(
        self,
        start_time: datetime,
        route: list[tuple[str, float, float]] | None = None,
        leg_duration_sec: float = 20.0,
        base_alt_m: float = 45.0,
        alt_amplitude_m: float = 15.0,
        start_battery_pct: float = 95.0,
        drain_per_min: float = 1.5,
        speed_mps: float = 6.0,
    ) -> None:
        self.start_time = start_time
        self.route = route or list(DEFAULT_ROUTE)
        if not self.route:
            raise ValueError("route must contain at least one waypoint")
        self.leg_duration_sec = leg_duration_sec
        self.base_alt_m = base_alt_m
        self.alt_amplitude_m = alt_amplitude_m
        self.start_battery_pct = start_battery_pct
        self.drain_per_min = drain_per_min
        self.speed_mps = speed_mps
        self._faults: list[FaultInjection] = []

    def inject_fault(
        self,
        kind: Literal["low_battery", "altitude_breach"],
        at_t: float,
        value: float | None = None,
    ) -> None:
        """Schedule a deterministic fault starting at `at_t` seconds."""
        default_val = 15.0 if kind == "low_battery" else 130.0
        self._faults.append(
            FaultInjection(kind=kind, at_t=float(at_t), value=default_val if value is None else float(value))
        )
        self._faults.sort(key=lambda f: f.at_t)

    def at(self, t_sec: float, zone_override: str | None = None) -> Telemetry:
        """Compute deterministic telemetry at `t_sec` seconds from scenario start."""
        t = max(0.0, float(t_sec))
        n = len(self.route)
        total_cycle = self.leg_duration_sec * n
        cycle_pos = t % total_cycle if total_cycle > 0 else 0.0
        leg_idx = int(cycle_pos // self.leg_duration_sec) % n
        next_idx = (leg_idx + 1) % n
        frac = (cycle_pos % self.leg_duration_sec) / self.leg_duration_sec if self.leg_duration_sec > 0 else 0.0

        zone_a, lat_a, lon_a = self.route[leg_idx]
        _, lat_b, lon_b = self.route[next_idx]

        lat = lat_a + (lat_b - lat_a) * frac
        lon = lon_a + (lon_b - lon_a) * frac
        dlat = lat_b - lat_a
        dlon = lon_b - lon_a
        heading_deg = (math.degrees(math.atan2(dlon, dlat)) + 360.0) % 360.0

        # Smooth patrol altitude bounded within [30, 60] m for default params.
        alt_m = self.base_alt_m + self.alt_amplitude_m * math.sin(2.0 * math.pi * t / max(total_cycle, 1.0))
        battery_pct = max(0.0, min(100.0, self.start_battery_pct - (t / 60.0) * self.drain_per_min))

        for fault in self._faults:
            if t >= fault.at_t:
                if fault.kind == "low_battery":
                    battery_pct = max(0.0, min(100.0, fault.value))
                elif fault.kind == "altitude_breach":
                    alt_m = fault.value

        return Telemetry(
            ts=self.start_time + timedelta(seconds=t),
            t_sec=t,
            lat=round(lat, 6),
            lon=round(lon, 6),
            alt_m=round(alt_m, 2),
            heading_deg=round(heading_deg, 1),
            speed_mps=self.speed_mps,
            battery_pct=round(battery_pct, 2),
            zone=zone_override if zone_override is not None else zone_a,
        )

    def generate_track(self, duration_sec: float, hz: float = 1.0) -> list[Telemetry]:
        """Generate a sequence of telemetry samples over `duration_sec` at `hz`."""
        if hz <= 0:
            raise ValueError("hz must be > 0")
        step = 1.0 / hz
        samples: list[Telemetry] = []
        t = 0.0
        while t <= duration_sec + 1e-9:
            samples.append(self.at(round(t, 6)))
            t += step
        return samples
