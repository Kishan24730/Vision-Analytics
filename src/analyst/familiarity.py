"""Cross-scenario vehicle familiarity tracking (`class + dominant color`)."""

from __future__ import annotations

from analyst.perception.color import VEHICLE_CLASSES
from analyst.perception.zones import in_hour_window
from analyst.schemas import Alert, Detection, Event, Frame
from analyst.store import AnalystStore


class VehicleFamiliarityMonitor:
    """Tracks distinct vehicle signatures across scenarios in SQLite."""

    def __init__(
        self,
        store: AnalystStore,
        *,
        night_start_hour: int = 22,
        night_end_hour: int = 5,
        enable_night_alert: bool = True,
        include_trace: bool = False,
    ) -> None:
        self.store = store
        self.night_start_hour = night_start_hour
        self.night_end_hour = night_end_hour
        self.enable_night_alert = enable_night_alert
        self.include_trace = include_trace
        self._seen_tracks_in_run: set[int] = set()
        self._evt_seq = 0
        self._alt_seq = 0

    def process_frame(
        self, frame: Frame, detections: list[Detection] | tuple[Detection, ...]
    ) -> tuple[list[Event], list[Alert]]:
        """Emit `new_vehicle` or `known_vehicle` events (plus optional UNKNOWN_VEHICLE_NIGHT alert)."""
        events: list[Event] = []
        alerts: list[Alert] = []
        hh_mm = frame.ts.strftime("%H:%M")

        for det in detections:
            if det.cls not in VEHICLE_CLASSES:
                continue
            if det.track_id in self._seen_tracks_in_run:
                continue
            self._seen_tracks_in_run.add(det.track_id)

            color_label = (det.color or "unknown").strip().lower()
            signature = f"{color_label} {det.cls}"
            zone = det.zone or frame.telemetry.zone or "perimeter"
            is_new, count = self.store.record_vehicle_sighting(
                signature=signature,
                cls=det.cls,
                color=det.color,
                ts=frame.ts,
            )

            self._evt_seq += 1
            if is_new:
                events.append(
                    Event(
                        event_id=f"fam-{self._evt_seq:06d}",
                        ts=frame.ts,
                        frame_id=frame.frame_id,
                        track_id=det.track_id,
                        cls=det.cls,
                        color=det.color,
                        type="new_vehicle",
                        zone=zone,
                        message=f"New vehicle ({signature}) at {zone}, {hh_mm}.",
                    )
                )
                if self.enable_night_alert and in_hour_window(
                    frame.ts.hour, self.night_start_hour, self.night_end_hour
                ):
                    self._alt_seq += 1
                    alerts.append(
                        Alert(
                            alert_id=f"alt-fam-{self._alt_seq:06d}",
                            ts=frame.ts,
                            rule_id="UNKNOWN_VEHICLE_NIGHT",
                            severity="LOW",
                            zone=zone,
                            track_id=det.track_id,
                            message=f"Unknown {signature} detected at night at {zone}, {hh_mm}.",
                            frame_ids=[frame.frame_id],
                            recommendation=f"Verify unfamiliar night vehicle in {zone} against shift log.",
                            rule_trace=(
                                f"signature '{signature}' sighting #1 at {hh_mm} (night {self.night_start_hour:02d}:00-{self.night_end_hour:02d}:00), {zone}"
                                if self.include_trace
                                else None
                            ),
                            why_it_matters=(
                                "First-time vehicle signature entering site during after-hours patrol."
                                if self.include_trace
                                else None
                            ),
                        )
                    )
            else:
                events.append(
                    Event(
                        event_id=f"fam-{self._evt_seq:06d}",
                        ts=frame.ts,
                        frame_id=frame.frame_id,
                        track_id=det.track_id,
                        cls=det.cls,
                        color=det.color,
                        type="known_vehicle",
                        zone=zone,
                        message=f"Known vehicle returned ({signature}, sighting #{count}) at {zone}, {hh_mm}.",
                    )
                )
        return events, alerts
