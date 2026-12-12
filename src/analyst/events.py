"""Per-track state machine converting frame detections into semantic events."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import datetime

from pydantic import BaseModel, Field

from analyst.schemas import Detection, Event, EventType, Frame, ObjectClass


def format_log_message(
    cls_name: str,
    color: str | None,
    zone: str,
    ts: datetime,
    verb: str = "spotted",
    rgb: tuple[int, int, int] | None = None,
) -> str:
    """Format log message; uses RGB + seconds when RGB is available, else exact HH:MM template."""
    subject = f"{color.capitalize()} {cls_name}" if color else cls_name.capitalize()
    if rgb is not None:
        r, g, b = rgb
        hh_mm_ss = ts.strftime("%H:%M:%S")
        return f"{subject} (RGB {r}, {g}, {b}) {verb} at {zone}, {hh_mm_ss}."
    hh_mm = ts.strftime("%H:%M")
    return f"{subject} {verb} at {zone}, {hh_mm}."


class TrackState(BaseModel):
    """Whole-video memory for a single tracked object ID."""

    track_id: int
    cls: ObjectClass
    color: str | None = None
    first_seen: datetime
    last_seen: datetime
    current_zone: str
    zone_entered_at: datetime
    zones_visited: list[str] = Field(default_factory=list)
    visit_count: int = 1
    dwell_emitted: bool = False
    color_counts: dict[str, int] = Field(default_factory=dict)
    last_rgb: tuple[int, int, int] | None = None

    def majority_color(self) -> str | None:
        """Return the most frequently observed color for this track."""
        if not self.color_counts:
            return self.color
        return max(self.color_counts.items(), key=lambda kv: kv[1])[0]


class EventTracker:
    """Maintains per-track memory and emits lifecycle and zone events."""

    def __init__(
        self,
        dwell_threshold_sec: float = 30.0,
        lost_timeout_sec: float = 10.0,
    ) -> None:
        self.dwell_threshold_sec = float(dwell_threshold_sec)
        self.lost_timeout_sec = float(lost_timeout_sec)
        self._tracks: dict[int, TrackState] = {}
        self._event_seq = 0

    def _next_event_id(self) -> str:
        self._event_seq += 1
        return f"evt-{self._event_seq:06d}"

    def _emit(
        self,
        *,
        ts: datetime,
        frame_id: int,
        track_id: int,
        cls_name: ObjectClass,
        color: str | None,
        event_type: EventType,
        zone: str,
        message: str,
    ) -> Event:
        return Event(
            event_id=self._next_event_id(),
            ts=ts,
            frame_id=frame_id,
            track_id=track_id,
            cls=cls_name,
            color=color,
            type=event_type,
            zone=zone,
            message=message,
        )

    def track_states(self) -> dict[int, TrackState]:
        """Return a snapshot dictionary of per-track states."""
        return dict(self._tracks)

    def process_frame(self, frame: Frame, detections: Sequence[Detection]) -> list[Event]:
        """Advance track state machine for one frame and return emitted events."""
        events: list[Event] = []
        # Deduplicate multiple boxes with the same track_id in one frame (keep highest conf).
        best_by_track: dict[int, Detection] = {}
        for det in detections:
            prev = best_by_track.get(det.track_id)
            if prev is None or det.conf > prev.conf:
                best_by_track[det.track_id] = det

        for track_id, det in best_by_track.items():
            zone = det.zone or frame.telemetry.zone or "perimeter"
            state = self._tracks.get(track_id)

            if state is None:
                counts: dict[str, int] = {det.color: 1} if det.color else {}
                state = TrackState(
                    track_id=track_id,
                    cls=det.cls,
                    color=det.color,
                    first_seen=frame.ts,
                    last_seen=frame.ts,
                    current_zone=zone,
                    zone_entered_at=frame.ts,
                    zones_visited=[zone],
                    visit_count=1,
                    dwell_emitted=False,
                    color_counts=counts,
                    last_rgb=det.rgb,
                )
                self._tracks[track_id] = state
                verb = "passed" if det.rgb is not None else "spotted"
                events.append(
                    self._emit(
                        ts=frame.ts,
                        frame_id=frame.frame_id,
                        track_id=track_id,
                        cls_name=det.cls,
                        color=state.color,
                        event_type="appeared",
                        zone=zone,
                        message=format_log_message(det.cls, state.color, zone, frame.ts, verb, rgb=det.rgb),
                    )
                )
                continue

            # Update majority color, latest RGB, and class if needed.
            if det.rgb is not None:
                state.last_rgb = det.rgb
            if det.color:
                counter = Counter(state.color_counts)
                counter[det.color] += 1
                state.color_counts = dict(counter)
                state.color = state.majority_color()

            gap_sec = (frame.ts - state.last_seen).total_seconds()
            reappeared = gap_sec > self.lost_timeout_sec
            state.last_seen = frame.ts

            if reappeared:
                state.visit_count += 1
                state.current_zone = zone
                state.zone_entered_at = frame.ts
                state.dwell_emitted = False
                if zone not in state.zones_visited:
                    state.zones_visited.append(zone)
                events.append(
                    self._emit(
                        ts=frame.ts,
                        frame_id=frame.frame_id,
                        track_id=track_id,
                        cls_name=state.cls,
                        color=state.color,
                        event_type="reappeared",
                        zone=zone,
                        message=format_log_message(
                            state.cls, state.color, zone, frame.ts, "reappeared", rgb=state.last_rgb
                        ),
                    )
                )
                continue

            if zone != state.current_zone:
                old_zone = state.current_zone
                events.append(
                    self._emit(
                        ts=frame.ts,
                        frame_id=frame.frame_id,
                        track_id=track_id,
                        cls_name=state.cls,
                        color=state.color,
                        event_type="exited_zone",
                        zone=old_zone,
                        message=format_log_message(
                            state.cls, state.color, old_zone, frame.ts, "exited", rgb=state.last_rgb
                        ),
                    )
                )
                state.current_zone = zone
                state.zone_entered_at = frame.ts
                state.dwell_emitted = False
                if zone not in state.zones_visited:
                    state.zones_visited.append(zone)
                events.append(
                    self._emit(
                        ts=frame.ts,
                        frame_id=frame.frame_id,
                        track_id=track_id,
                        cls_name=state.cls,
                        color=state.color,
                        event_type="entered_zone",
                        zone=zone,
                        message=format_log_message(
                            state.cls, state.color, zone, frame.ts, "entered", rgb=state.last_rgb
                        ),
                    )
                )
            else:
                dwell_sec = (frame.ts - state.zone_entered_at).total_seconds()
                if not state.dwell_emitted and dwell_sec >= self.dwell_threshold_sec:
                    state.dwell_emitted = True
                    events.append(
                        self._emit(
                            ts=frame.ts,
                            frame_id=frame.frame_id,
                            track_id=track_id,
                            cls_name=state.cls,
                            color=state.color,
                            event_type="dwell",
                            zone=zone,
                            message=format_log_message(
                                state.cls, state.color, zone, frame.ts, "dwelling", rgb=state.last_rgb
                            ),
                        )
                    )

        return events
