"""YAML-driven deterministic rule engine with cooldown deduplication."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

import yaml

from analyst.events import TrackState
from analyst.perception.color import VEHICLE_CLASSES
from analyst.perception.zones import ZoneConfig, in_hour_window, is_zone_restricted, load_zones
from analyst.schemas import Alert, AlertSeverity, Detection, Event, Frame

_SEVERITY_RANK: dict[AlertSeverity, int] = {
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
}


def format_alert_message(cls_label: str, behaviour: str, zone: str, ts: datetime) -> str:
    """Format exact alert message, e.g. 'Person loitering at main gate, 00:01.'."""
    hh_mm = ts.strftime("%H:%M")
    return f"{cls_label.capitalize()} {behaviour} at {zone}, {hh_mm}."


class RuleEngine:
    """Evaluates YAML-configured rules over detections, events, track states, and telemetry."""

    def __init__(
        self,
        rules_path: str | Path,
        zones_path: str | Path | None = None,
        *,
        include_trace: bool = False,
    ) -> None:
        raw = yaml.safe_load(Path(rules_path).read_text(encoding="utf-8")) or {}
        self.settings: dict[str, object] = raw.get("settings", {})
        self.include_trace = include_trace
        self._rules: dict[str, dict[str, object]] = {
            r["id"]: r for r in raw.get("rules", []) if r.get("enabled", True)
        }
        self._zones: dict[str, ZoneConfig] = (
            {z.name: z for z in load_zones(zones_path)} if zones_path is not None else {}
        )
        self._last_fired: dict[tuple[str, int | None, str], tuple[datetime, AlertSeverity]] = {}
        self._alert_seq = 0

    def _next_alert_id(self) -> str:
        self._alert_seq += 1
        return f"alt-{self._alert_seq:06d}"

    def _can_fire(
        self,
        rule_id: str,
        track_id: int | None,
        zone: str,
        ts: datetime,
        severity: AlertSeverity,
        cooldown_sec: float,
    ) -> bool:
        key = (rule_id, track_id, zone)
        prev = self._last_fired.get(key)
        if prev is not None:
            prev_ts, prev_sev = prev
            elapsed = (ts - prev_ts).total_seconds()
            escalated = _SEVERITY_RANK[severity] > _SEVERITY_RANK[prev_sev]
            if elapsed < cooldown_sec and not escalated:
                return False
        self._last_fired[key] = (ts, severity)
        return True

    def _make_alert(
        self,
        *,
        rule_id: str,
        severity: AlertSeverity,
        zone: str,
        track_id: int | None,
        ts: datetime,
        message: str,
        frame_id: int,
        recommendation: str,
        rule_trace: str | None = None,
        why_it_matters: str | None = None,
    ) -> Alert:
        return Alert(
            alert_id=self._next_alert_id(),
            ts=ts,
            rule_id=rule_id,
            severity=severity,
            zone=zone,
            track_id=track_id,
            message=message,
            frame_ids=[frame_id],
            recommendation=recommendation.format(zone=zone),
            rule_trace=rule_trace if self.include_trace else None,
            why_it_matters=why_it_matters if self.include_trace else None,
        )

    def evaluate(
        self,
        frame: Frame,
        detections: Sequence[Detection],
        events: Sequence[Event],
        track_states: Mapping[int, TrackState],
    ) -> list[Alert]:
        """Evaluate all enabled rules for one frame and return deduplicated alerts."""
        alerts: list[Alert] = []
        dwell_events_by_track = {e.track_id: e for e in events if e.type == "dwell"}
        reappeared_tracks = {e.track_id for e in events if e.type == "reappeared"}

        for det in detections:
            zone = det.zone or frame.telemetry.zone or "perimeter"
            state = track_states.get(det.track_id)

            # 1. NIGHT_PERSON
            if det.cls == "person" and "NIGHT_PERSON" in self._rules:
                rule = self._rules["NIGHT_PERSON"]
                params: dict = rule.get("params", {})  # type: ignore[assignment]
                start_h = int(params["start_hour"])
                end_h = int(params["end_hour"])
                if in_hour_window(frame.ts.hour, start_h, end_h):
                    sev: AlertSeverity = rule["severity"]  # type: ignore[assignment]
                    if self._can_fire("NIGHT_PERSON", det.track_id, zone, frame.ts, sev, float(params["cooldown_sec"])):
                        alerts.append(
                            self._make_alert(
                                rule_id="NIGHT_PERSON",
                                severity=sev,
                                zone=zone,
                                track_id=det.track_id,
                                ts=frame.ts,
                                message=format_alert_message("person", "detected at night", zone, frame.ts),
                                frame_id=frame.frame_id,
                                recommendation=str(rule["recommendation"]),
                                rule_trace=f"person hour {frame.ts.hour:02d} in [{start_h:02d}:00-{end_h:02d}:00], {zone}, {frame.ts.strftime('%H:%M')}",
                                why_it_matters="After-hours foot traffic on site requires verification against patrol rosters.",
                            )
                        )

            # 2. LOITERING
            if det.cls == "person" and "LOITERING" in self._rules:
                rule = self._rules["LOITERING"]
                params = rule.get("params", {})  # type: ignore[assignment]
                dwell_thr = float(params["dwell_threshold_sec"])
                measured_dwell = (
                    (frame.ts - state.zone_entered_at).total_seconds()
                    if state is not None and state.current_zone == zone
                    else dwell_thr
                )
                in_dwell = det.track_id in dwell_events_by_track or (
                    state is not None and state.current_zone == zone and measured_dwell >= dwell_thr
                )
                if in_dwell:
                    is_night = in_hour_window(
                        frame.ts.hour,
                        int(params["night_start_hour"]),
                        int(params["night_end_hour"]),
                    )
                    sev = (
                        rule["night_severity"] if is_night else rule["severity"]  # type: ignore[assignment]
                    )
                    if self._can_fire("LOITERING", det.track_id, zone, frame.ts, sev, float(params["cooldown_sec"])):
                        alerts.append(
                            self._make_alert(
                                rule_id="LOITERING",
                                severity=sev,
                                zone=zone,
                                track_id=det.track_id,
                                ts=frame.ts,
                                message=format_alert_message("person", "loitering", zone, frame.ts),
                                frame_id=frame.frame_id,
                                recommendation=str(rule["recommendation"]),
                                rule_trace=f"dwell {measured_dwell:.0f} s >= {dwell_thr:.0f} s, {zone}, {frame.ts.strftime('%H:%M')}",
                                why_it_matters=f"Prolonged stationary presence at {zone} elevates tailgating and intrusion risk.",
                            )
                        )

            # 3. RESTRICTED_ZONE
            if "RESTRICTED_ZONE" in self._rules and is_zone_restricted(zone, frame.ts, self._zones):
                rule = self._rules["RESTRICTED_ZONE"]
                params = rule.get("params", {})  # type: ignore[assignment]
                sev = rule["severity"]  # type: ignore[assignment]
                if self._can_fire(
                    "RESTRICTED_ZONE", det.track_id, zone, frame.ts, sev, float(params["cooldown_sec"])
                ):
                    alerts.append(
                        self._make_alert(
                            rule_id="RESTRICTED_ZONE",
                            severity=sev,
                            zone=zone,
                            track_id=det.track_id,
                            ts=frame.ts,
                            message=format_alert_message(det.cls, "in restricted zone", zone, frame.ts),
                            frame_id=frame.frame_id,
                            recommendation=str(rule["recommendation"]),
                            rule_trace=f"{det.cls} conf={det.conf:.2f} in restricted {zone}, {frame.ts.strftime('%H:%M')}",
                            why_it_matters=f"Zone '{zone}' is access-controlled during restricted hours.",
                        )
                    )

            # 4. REPEAT_VEHICLE
            if det.cls in VEHICLE_CLASSES and "REPEAT_VEHICLE" in self._rules and state is not None:
                rule = self._rules["REPEAT_VEHICLE"]
                params = rule.get("params", {})  # type: ignore[assignment]
                min_visits = int(params["min_visits"])
                if state.visit_count >= min_visits or (
                    det.track_id in reappeared_tracks and state.visit_count >= min_visits
                ):
                    sev = rule["severity"]  # type: ignore[assignment]
                    if self._can_fire(
                        "REPEAT_VEHICLE", det.track_id, zone, frame.ts, sev, float(params["cooldown_sec"])
                    ):
                        alerts.append(
                            self._make_alert(
                                rule_id="REPEAT_VEHICLE",
                                severity=sev,
                                zone=zone,
                                track_id=det.track_id,
                                ts=frame.ts,
                                message=format_alert_message(det.cls, "revisited", zone, frame.ts),
                                frame_id=frame.frame_id,
                                recommendation=str(rule["recommendation"]),
                                rule_trace=f"visits {state.visit_count} >= {min_visits}, {zone}, {frame.ts.strftime('%H:%M')}",
                                why_it_matters="Repeated vehicle re-entries in one patrol window may indicate perimeter probing.",
                            )
                        )

        tel_zone = frame.telemetry.zone or "perimeter"

        # 5. LOW_BATTERY
        if "LOW_BATTERY" in self._rules:
            rule = self._rules["LOW_BATTERY"]
            params = rule.get("params", {})  # type: ignore[assignment]
            med_thr = float(params["medium_threshold_pct"])
            high_thr = float(params["high_threshold_pct"])
            batt = frame.telemetry.battery_pct
            if batt < med_thr:
                is_crit = batt < high_thr
                sev = (
                    rule["critical_severity"] if is_crit else rule["severity"]  # type: ignore[assignment]
                )
                thr_used = high_thr if is_crit else med_thr
                if self._can_fire("LOW_BATTERY", None, tel_zone, frame.ts, sev, float(params["cooldown_sec"])):
                    alerts.append(
                        self._make_alert(
                            rule_id="LOW_BATTERY",
                            severity=sev,
                            zone=tel_zone,
                            track_id=None,
                            ts=frame.ts,
                            message=format_alert_message("drone", f"low battery ({batt:.0f}%)", tel_zone, frame.ts),
                            frame_id=frame.frame_id,
                            recommendation=str(rule["recommendation"]),
                            rule_trace=f"battery {batt:.1f}% < {thr_used:.0f}%, {tel_zone}, {frame.ts.strftime('%H:%M')}",
                            why_it_matters="Insufficient reserve battery risks mid-air power loss before reaching dock.",
                        )
                    )

        # 6. ALTITUDE_BREACH
        if "ALTITUDE_BREACH" in self._rules:
            rule = self._rules["ALTITUDE_BREACH"]
            params = rule.get("params", {})  # type: ignore[assignment]
            min_alt = float(params["min_alt_m"])
            max_alt = float(params["max_alt_m"])
            alt = frame.telemetry.alt_m
            if alt > max_alt or alt < min_alt:
                sev = rule["severity"]  # type: ignore[assignment]
                if self._can_fire("ALTITUDE_BREACH", None, tel_zone, frame.ts, sev, float(params["cooldown_sec"])):
                    alerts.append(
                        self._make_alert(
                            rule_id="ALTITUDE_BREACH",
                            severity=sev,
                            zone=tel_zone,
                            track_id=None,
                            ts=frame.ts,
                            message=format_alert_message("drone", f"altitude breach ({alt:.0f}m)", tel_zone, frame.ts),
                            frame_id=frame.frame_id,
                            recommendation=str(rule["recommendation"]),
                            rule_trace=f"altitude {alt:.1f} m outside [{min_alt:.0f}, {max_alt:.0f}] m, {tel_zone}, {frame.ts.strftime('%H:%M')}",
                            why_it_matters="Departing patrol altitude corridor creates obstacle clearance or airspace violations.",
                        )
                    )

        return alerts
