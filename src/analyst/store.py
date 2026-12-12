"""SQLite + FTS5 persistence and typed query API."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

from analyst.events import TrackState
from analyst.schemas import Alert, Detection, Event, Frame, Telemetry


class AnalystStore:
    """Manages SQLite schema, idempotent writes, and typed queries."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self) -> None:
        """Create tables, FTS5 index, and secondary indexes if absent."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS frames (
                    frame_id INTEGER PRIMARY KEY,
                    ts TEXT NOT NULL,
                    t_sec REAL NOT NULL,
                    telemetry_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    thumb_path TEXT,
                    description TEXT NOT NULL,
                    description_vlm TEXT
                );

                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    frame_id INTEGER NOT NULL,
                    track_id INTEGER NOT NULL,
                    cls TEXT NOT NULL,
                    conf REAL NOT NULL,
                    bbox_json TEXT NOT NULL,
                    zone TEXT,
                    color TEXT,
                    rgb_json TEXT
                );

                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    ts TEXT NOT NULL,
                    frame_id INTEGER NOT NULL,
                    track_id INTEGER NOT NULL,
                    cls TEXT NOT NULL,
                    color TEXT,
                    type TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    message TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    ts TEXT NOT NULL,
                    rule_id TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    track_id INTEGER,
                    message TEXT NOT NULL,
                    frame_ids_json TEXT NOT NULL,
                    recommendation TEXT NOT NULL,
                    evidence_frame_ids_json TEXT,
                    rule_trace TEXT,
                    why_it_matters TEXT,
                    rule_severity TEXT,
                    llm_severity TEXT,
                    llm_recommendation TEXT
                );

                CREATE TABLE IF NOT EXISTS tracks (
                    track_id INTEGER PRIMARY KEY,
                    cls TEXT NOT NULL,
                    color TEXT,
                    first_seen TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    current_zone TEXT NOT NULL,
                    zones_visited_json TEXT NOT NULL,
                    visit_count INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS vehicle_signatures (
                    signature TEXT PRIMARY KEY,
                    cls TEXT NOT NULL,
                    color TEXT,
                    first_seen TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    sighting_count INTEGER NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
                    frame_id UNINDEXED,
                    description,
                    description_vlm
                );

                CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames(ts);
                CREATE INDEX IF NOT EXISTS idx_detections_cls ON detections(cls);
                CREATE INDEX IF NOT EXISTS idx_detections_track_id ON detections(track_id);
                CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
                CREATE INDEX IF NOT EXISTS idx_alerts_severity_ts ON alerts(severity, ts);
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(detections)").fetchall()}
            if "rgb_json" not in cols:
                conn.execute("ALTER TABLE detections ADD COLUMN rgb_json TEXT")
            frame_cols = {r["name"] for r in conn.execute("PRAGMA table_info(frames)").fetchall()}
            if "description_vlm" not in frame_cols:
                conn.execute("ALTER TABLE frames ADD COLUMN description_vlm TEXT")
            fts_cols = {r["name"] for r in conn.execute("PRAGMA table_info(frames_fts)").fetchall()}
            if "description_vlm" not in fts_cols:
                conn.execute("DROP TABLE frames_fts")
                conn.execute(
                    "CREATE VIRTUAL TABLE frames_fts USING fts5(frame_id UNINDEXED, description, description_vlm)"
                )
                conn.execute(
                    "INSERT INTO frames_fts (frame_id, description, description_vlm) "
                    "SELECT frame_id, description, COALESCE(description_vlm, '') FROM frames"
                )
            alert_cols = {r["name"] for r in conn.execute("PRAGMA table_info(alerts)").fetchall()}
            if "evidence_frame_ids_json" not in alert_cols:
                conn.execute("ALTER TABLE alerts ADD COLUMN evidence_frame_ids_json TEXT")
            if "rule_trace" not in alert_cols:
                conn.execute("ALTER TABLE alerts ADD COLUMN rule_trace TEXT")
            if "why_it_matters" not in alert_cols:
                conn.execute("ALTER TABLE alerts ADD COLUMN why_it_matters TEXT")
            if "rule_severity" not in alert_cols:
                conn.execute("ALTER TABLE alerts ADD COLUMN rule_severity TEXT")
            if "llm_severity" not in alert_cols:
                conn.execute("ALTER TABLE alerts ADD COLUMN llm_severity TEXT")
            if "llm_recommendation" not in alert_cols:
                conn.execute("ALTER TABLE alerts ADD COLUMN llm_recommendation TEXT")

    def clear(self) -> None:
        """Delete all rows across tables for clean idempotent rebuilds."""
        with self._connect() as conn:
            conn.executescript(
                """
                DELETE FROM detections;
                DELETE FROM events;
                DELETE FROM alerts;
                DELETE FROM tracks;
                DELETE FROM frames;
                DELETE FROM frames_fts;
                DELETE FROM metadata;
                """
            )

    def save_frame_bundle(
        self,
        frame: Frame,
        detections: Sequence[Detection],
        events: Sequence[Event],
        alerts: Sequence[Alert],
    ) -> None:
        """Persist one frame along with its detections, events, alerts, and FTS entry."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO frames
                (frame_id, ts, t_sec, telemetry_json, source, thumb_path, description, description_vlm)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame.frame_id,
                    frame.ts.isoformat(),
                    frame.t_sec,
                    frame.telemetry.model_dump_json(),
                    frame.source,
                    frame.thumb_path,
                    frame.description,
                    frame.description_vlm,
                ),
            )
            conn.execute("DELETE FROM frames_fts WHERE frame_id = ?", (frame.frame_id,))
            conn.execute(
                "INSERT INTO frames_fts (frame_id, description, description_vlm) VALUES (?, ?, ?)",
                (frame.frame_id, frame.description, frame.description_vlm or ""),
            )

            conn.execute("DELETE FROM detections WHERE frame_id = ?", (frame.frame_id,))
            conn.executemany(
                """
                INSERT INTO detections (frame_id, track_id, cls, conf, bbox_json, zone, color, rgb_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        d.frame_id,
                        d.track_id,
                        d.cls,
                        d.conf,
                        json.dumps(d.bbox),
                        d.zone,
                        d.color,
                        json.dumps(list(d.rgb)) if d.rgb is not None else None,
                    )
                    for d in detections
                ],
            )

            conn.executemany(
                """
                INSERT OR REPLACE INTO events
                (event_id, ts, frame_id, track_id, cls, color, type, zone, message)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        e.event_id,
                        e.ts.isoformat(),
                        e.frame_id,
                        e.track_id,
                        e.cls,
                        e.color,
                        e.type,
                        e.zone,
                        e.message,
                    )
                    for e in events
                ],
            )

            conn.executemany(
                """
                INSERT OR REPLACE INTO alerts
                (alert_id, ts, rule_id, severity, zone, track_id, message, frame_ids_json, recommendation,
                 evidence_frame_ids_json, rule_trace, why_it_matters, rule_severity, llm_severity, llm_recommendation)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        a.alert_id,
                        a.ts.isoformat(),
                        a.rule_id,
                        a.severity,
                        a.zone,
                        a.track_id,
                        a.message,
                        json.dumps(a.frame_ids),
                        a.recommendation,
                        json.dumps(a.evidence_frame_ids) if a.evidence_frame_ids else None,
                        a.rule_trace,
                        a.why_it_matters,
                        a.rule_severity,
                        a.llm_severity,
                        a.llm_recommendation,
                    )
                    for a in alerts
                ],
            )

    def upsert_tracks(self, tracks: Mapping[int, TrackState]) -> None:
        """Persist final per-track memory snapshots."""
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO tracks
                (track_id, cls, color, first_seen, last_seen, current_zone, zones_visited_json, visit_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        t.track_id,
                        t.cls,
                        t.color,
                        t.first_seen.isoformat(),
                        t.last_seen.isoformat(),
                        t.current_zone,
                        json.dumps(t.zones_visited),
                        t.visit_count,
                    )
                    for t in tracks.values()
                ],
            )

    def record_vehicle_sighting(
        self,
        signature: str,
        cls: str,
        color: str | None,
        ts: datetime,
    ) -> tuple[bool, int]:
        """Insert or update persistent vehicle signature across scenarios. Returns `(is_new, count)`."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT sighting_count FROM vehicle_signatures WHERE signature = ?",
                (signature,),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO vehicle_signatures (signature, cls, color, first_seen, last_seen, sighting_count)
                    VALUES (?, ?, ?, ?, ?, 1)
                    """,
                    (signature, cls, color, ts.isoformat(), ts.isoformat()),
                )
                return True, 1
            new_count = int(row["sighting_count"]) + 1
            conn.execute(
                "UPDATE vehicle_signatures SET last_seen = ?, sighting_count = ? WHERE signature = ?",
                (ts.isoformat(), new_count, signature),
            )
            return False, new_count

    def list_vehicle_signatures(self) -> list[dict[str, object]]:
        """Return persistent known vehicle signatures stored in the DB."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM vehicle_signatures ORDER BY sighting_count DESC, first_seen ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def update_frame_vlm_caption(self, frame_id: int, caption: str) -> None:
        """Cache VLM caption on `frames.description_vlm` and refresh its FTS5 entry."""
        with self._connect() as conn:
            row = conn.execute("SELECT description FROM frames WHERE frame_id = ?", (frame_id,)).fetchone()
            if row is None:
                return
            conn.execute("UPDATE frames SET description_vlm = ? WHERE frame_id = ?", (caption, frame_id))
            conn.execute("DELETE FROM frames_fts WHERE frame_id = ?", (frame_id,))
            conn.execute(
                "INSERT INTO frames_fts (frame_id, description, description_vlm) VALUES (?, ?, ?)",
                (frame_id, str(row["description"]), caption),
            )

    def update_alert_llm_scoring(
        self,
        alert_id: str,
        rule_severity: str,
        llm_severity: str,
        llm_recommendation: str,
    ) -> None:
        """Persist rule vs LLM severity scoring and tailored recommendation for an alert."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE alerts
                SET rule_severity = ?, llm_severity = ?, llm_recommendation = ?
                WHERE alert_id = ?
                """,
                (rule_severity, llm_severity, llm_recommendation, alert_id),
            )

    def set_metadata(self, key: str, value: str) -> None:
        """Store a key-value metadata string (e.g., cached summary)."""
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                (key, value),
            )

    def get_metadata(self, key: str) -> str | None:
        """Retrieve a stored metadata value by key, or None."""
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else None

    @staticmethod
    def _row_to_frame(row: sqlite3.Row) -> Frame:
        keys = set(row.keys())
        return Frame(
            frame_id=int(row["frame_id"]),
            ts=datetime.fromisoformat(row["ts"]),
            t_sec=float(row["t_sec"]),
            telemetry=Telemetry.model_validate_json(row["telemetry_json"]),
            source=row["source"],
            thumb_path=row["thumb_path"],
            description=row["description"],
            description_vlm=row["description_vlm"] if "description_vlm" in keys else None,
        )

    @staticmethod
    def _row_to_detection(row: sqlite3.Row) -> Detection:
        raw_rgb = row["rgb_json"] if "rgb_json" in row.keys() else None
        rgb_tuple = tuple(json.loads(raw_rgb)) if raw_rgb else None
        return Detection(
            frame_id=int(row["frame_id"]),
            track_id=int(row["track_id"]),
            cls=row["cls"],
            conf=float(row["conf"]),
            bbox=json.loads(row["bbox_json"]),
            zone=row["zone"],
            color=row["color"],
            rgb=rgb_tuple,  # type: ignore[arg-type]
        )

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> Event:
        return Event(
            event_id=row["event_id"],
            ts=datetime.fromisoformat(row["ts"]),
            frame_id=int(row["frame_id"]),
            track_id=int(row["track_id"]),
            cls=row["cls"],
            color=row["color"],
            type=row["type"],
            zone=row["zone"],
            message=row["message"],
        )

    @staticmethod
    def _row_to_alert(row: sqlite3.Row) -> Alert:
        keys = set(row.keys())
        raw_ev = row["evidence_frame_ids_json"] if "evidence_frame_ids_json" in keys else None
        ev_ids = json.loads(raw_ev) if raw_ev else []
        return Alert(
            alert_id=row["alert_id"],
            ts=datetime.fromisoformat(row["ts"]),
            rule_id=row["rule_id"],
            severity=row["severity"],
            zone=row["zone"],
            track_id=int(row["track_id"]) if row["track_id"] is not None else None,
            message=row["message"],
            frame_ids=json.loads(row["frame_ids_json"]),
            recommendation=row["recommendation"],
            evidence_frame_ids=[int(fid) for fid in ev_ids],
            rule_trace=row["rule_trace"] if "rule_trace" in keys else None,
            why_it_matters=row["why_it_matters"] if "why_it_matters" in keys else None,
            rule_severity=row["rule_severity"] if "rule_severity" in keys else None,
            llm_severity=row["llm_severity"] if "llm_severity" in keys else None,
            llm_recommendation=row["llm_recommendation"] if "llm_recommendation" in keys else None,
        )

    def frames_between(self, t_start: datetime, t_end: datetime) -> list[Frame]:
        """Return frames within [t_start, t_end] ordered chronologically."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM frames
                WHERE ts >= ? AND ts <= ?
                ORDER BY ts ASC, frame_id ASC
                """,
                (t_start.isoformat(), t_end.isoformat()),
            ).fetchall()
        return [self._row_to_frame(r) for r in rows]

    def detections_by_class(
        self,
        cls: str,
        t_start: datetime | None = None,
        t_end: datetime | None = None,
    ) -> list[Detection]:
        """Return detections matching `cls` and optional [t_start, t_end] frame window."""
        sql = """
            SELECT d.* FROM detections d
            JOIN frames f ON d.frame_id = f.frame_id
            WHERE d.cls = ?
        """
        params: list[object] = [cls]
        if t_start is not None:
            sql += " AND f.ts >= ?"
            params.append(t_start.isoformat())
        if t_end is not None:
            sql += " AND f.ts <= ?"
            params.append(t_end.isoformat())
        sql += " ORDER BY f.ts ASC, d.frame_id ASC, d.track_id ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_detection(r) for r in rows]

    def events_by_object(
        self,
        cls: str,
        color: str | None = None,
        zone: str | None = None,
        *,
        include_familiarity: bool = False,
    ) -> list[Event]:
        """Return events filtered by object class, optional color, and optional zone."""
        sql = "SELECT * FROM events WHERE cls = ?"
        params: list[object] = [cls]
        if not include_familiarity:
            sql += " AND type NOT IN ('new_vehicle', 'known_vehicle')"
        if color is not None:
            sql += " AND color = ?"
            params.append(color)
        if zone is not None:
            sql += " AND zone = ?"
            params.append(zone)
        sql += " ORDER BY ts ASC, event_id ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_event(r) for r in rows]

    def track_history(self, track_id: int) -> dict[str, object]:
        """Return track summary plus chronological events and detections for `track_id`."""
        with self._connect() as conn:
            trow = conn.execute("SELECT * FROM tracks WHERE track_id = ?", (track_id,)).fetchone()
            erows = conn.execute(
                "SELECT * FROM events WHERE track_id = ? ORDER BY ts ASC, event_id ASC",
                (track_id,),
            ).fetchall()
            drows = conn.execute(
                "SELECT * FROM detections WHERE track_id = ? ORDER BY frame_id ASC",
                (track_id,),
            ).fetchall()
        track_info = (
            {
                "track_id": int(trow["track_id"]),
                "cls": trow["cls"],
                "color": trow["color"],
                "first_seen": trow["first_seen"],
                "last_seen": trow["last_seen"],
                "current_zone": trow["current_zone"],
                "zones_visited": json.loads(trow["zones_visited_json"]),
                "visit_count": int(trow["visit_count"]),
            }
            if trow
            else None
        )
        return {
            "track": track_info,
            "events": [self._row_to_event(r) for r in erows],
            "detections": [self._row_to_detection(r) for r in drows],
        }

    def alerts(
        self,
        severity: str | None = None,
        since: datetime | None = None,
    ) -> list[Alert]:
        """Return alerts optionally filtered by severity and start timestamp."""
        sql = "SELECT * FROM alerts WHERE 1=1"
        params: list[object] = []
        if severity is not None:
            sql += " AND severity = ?"
            params.append(severity)
        if since is not None:
            sql += " AND ts >= ?"
            params.append(since.isoformat())
        sql += " ORDER BY ts ASC, alert_id ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_alert(r) for r in rows]

    def search_frames(self, text: str) -> list[Frame]:
        """Search frame descriptions using SQLite FTS5."""
        tokens = re.findall(r"[A-Za-z0-9_]+", text)
        if not tokens:
            return []
        fts_query = " AND ".join(tokens)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.* FROM frames f
                JOIN frames_fts fts ON f.frame_id = fts.frame_id
                WHERE frames_fts MATCH ?
                ORDER BY f.ts ASC, f.frame_id ASC
                """,
                (fts_query,),
            ).fetchall()
        return [self._row_to_frame(r) for r in rows]

    def summary_stats(self) -> dict[str, object]:
        """Compute aggregate counts per class, zone, hour, and alert severity."""
        with self._connect() as conn:
            frame_rows = conn.execute("SELECT frame_id, ts, t_sec FROM frames ORDER BY ts ASC").fetchall()
            track_rows = conn.execute("SELECT track_id, cls, color, visit_count FROM tracks").fetchall()
            det_rows = conn.execute("SELECT cls, zone FROM detections").fetchall()
            event_count = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
            alert_rows = conn.execute("SELECT severity, rule_id, zone FROM alerts").fetchall()

        counts_per_class = Counter(str(r["cls"]) for r in track_rows)
        detection_counts = Counter(str(r["cls"]) for r in det_rows)
        counts_per_zone = Counter(str(r["zone"] or "perimeter") for r in det_rows)
        counts_per_hour = Counter(datetime.fromisoformat(str(r["ts"])).strftime("%H:00") for r in frame_rows)
        alert_counts = Counter(str(r["severity"]) for r in alert_rows)

        duration_sec = 0.0
        if frame_rows:
            duration_sec = round(float(frame_rows[-1]["t_sec"]) - float(frame_rows[0]["t_sec"]), 2)

        return {
            "total_frames": len(frame_rows),
            "duration_sec": duration_sec,
            "total_tracks": len(track_rows),
            "total_events": event_count,
            "total_alerts": len(alert_rows),
            "counts_per_class": dict(counts_per_class),
            "detection_counts_per_class": dict(detection_counts),
            "counts_per_zone": dict(counts_per_zone),
            "counts_per_hour": dict(counts_per_hour),
            "alert_counts_by_severity": {
                "HIGH": alert_counts.get("HIGH", 0),
                "MEDIUM": alert_counts.get("MEDIUM", 0),
                "LOW": alert_counts.get("LOW", 0),
            },
            "repeat_tracks": [
                {"track_id": int(r["track_id"]), "cls": r["cls"], "color": r["color"], "visit_count": int(r["visit_count"])}
                for r in track_rows
                if int(r["visit_count"]) >= 2
            ],
        }
