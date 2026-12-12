"""Core Pydantic v2 data schemas (single source of truth)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ObjectClass = Literal["person", "car", "truck", "bus", "motorcycle", "bicycle"]
FrameSource = Literal["text", "video"]
EventType = Literal[
    "appeared",
    "entered_zone",
    "exited_zone",
    "dwell",
    "reappeared",
    "new_vehicle",
    "known_vehicle",
]
AlertSeverity = Literal["LOW", "MEDIUM", "HIGH"]


class Telemetry(BaseModel):
    """Point-in-time drone telemetry sample."""

    ts: datetime
    t_sec: float = Field(ge=0.0)
    lat: float
    lon: float
    alt_m: float
    heading_deg: float
    speed_mps: float = Field(ge=0.0)
    battery_pct: float = Field(ge=0.0, le=100.0)
    zone: str | None = None


class Frame(BaseModel):
    """Source-agnostic frame record emitted by adapters."""

    frame_id: int = Field(ge=0)
    ts: datetime
    t_sec: float = Field(ge=0.0)
    telemetry: Telemetry
    source: FrameSource
    thumb_path: str | None = None
    description: str = ""
    description_vlm: str | None = None


class Detection(BaseModel):
    """Single tracked object detection within a frame."""

    frame_id: int = Field(ge=0)
    track_id: int
    cls: ObjectClass
    conf: float = Field(ge=0.0, le=1.0)
    bbox: list[float]
    zone: str | None = None
    color: str | None = None
    rgb: tuple[int, int, int] | None = None

    @field_validator("rgb")
    @classmethod
    def validate_rgb(cls, value: tuple[int, int, int] | None) -> tuple[int, int, int] | None:
        """Ensure RGB channels are integers in [0, 255] when present."""
        if value is None:
            return None
        r, g, b = value
        if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
            raise ValueError(f"RGB channels must be in [0, 255], got {value}")
        return (int(r), int(g), int(b))

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, value: list[float]) -> list[float]:
        """Ensure bbox is [x1, y1, x2, y2] with x1 <= x2 and y1 <= y2."""
        if len(value) != 4:
            raise ValueError("bbox must contain exactly 4 coordinates [x1, y1, x2, y2]")
        x1, y1, x2, y2 = value
        if x1 > x2 or y1 > y2:
            raise ValueError(f"bbox coordinates must be ordered (x1<=x2, y1<=y2), got {value}")
        return [float(x1), float(y1), float(x2), float(y2)]


class Event(BaseModel):
    """Per-track state-machine event derived from detections."""

    event_id: str
    ts: datetime
    frame_id: int = Field(ge=0)
    track_id: int
    cls: ObjectClass
    color: str | None = None
    type: EventType
    zone: str
    message: str


class Alert(BaseModel):
    """Security or drone-health alert produced by the rule engine."""

    alert_id: str
    ts: datetime
    rule_id: str
    severity: AlertSeverity
    zone: str
    track_id: int | None = None
    message: str
    frame_ids: list[int] = Field(default_factory=list)
    recommendation: str
    evidence_frame_ids: list[int] = Field(default_factory=list)
    rule_trace: str | None = None
    why_it_matters: str | None = None
    rule_severity: AlertSeverity | None = None
    llm_severity: AlertSeverity | None = None
    llm_recommendation: str | None = None
