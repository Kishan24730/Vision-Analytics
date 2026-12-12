"""Post-pass alert evidence selection (first / peak / last frames)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path


def _pick_first_peak_last(candidates: list[tuple[int, float]], anchor_fid: int) -> list[int]:
    """Select up to 3 unique frame_ids representing [first, peak, last] evidence."""
    if not candidates:
        return [anchor_fid] if anchor_fid >= 0 else []
    candidates_sorted = sorted(candidates, key=lambda item: item[0])
    first_fid = candidates_sorted[0][0]
    last_fid = candidates_sorted[-1][0]
    peak_fid = max(candidates_sorted, key=lambda item: item[1])[0]
    chosen: list[int] = []
    for fid in (first_fid, peak_fid, last_fid):
        if fid not in chosen:
            chosen.append(fid)
    if not chosen and anchor_fid >= 0:
        chosen.append(anchor_fid)
    return chosen[:3]


def populate_alert_evidence(db_path: str | Path) -> int:
    """Compute up to 3 evidence frame_ids (first/peak/last) per alert and persist to SQLite."""
    updated = 0
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        alert_rows = conn.execute(
            "SELECT alert_id, ts, rule_id, zone, track_id, frame_ids_json FROM alerts ORDER BY ts ASC"
        ).fetchall()
        if not alert_rows:
            return 0

        frame_rows = conn.execute(
            "SELECT frame_id, ts, t_sec, telemetry_json, thumb_path FROM frames ORDER BY frame_id ASC"
        ).fetchall()
        det_rows = conn.execute(
            "SELECT frame_id, track_id, conf, zone FROM detections ORDER BY frame_id ASC"
        ).fetchall()

        frames_by_id: dict[int, dict[str, object]] = {}
        for fr in frame_rows:
            fid = int(fr["frame_id"])
            frames_by_id[fid] = {
                "frame_id": fid,
                "ts": datetime.fromisoformat(str(fr["ts"])),
                "t_sec": float(fr["t_sec"]),
                "telemetry": json.loads(str(fr["telemetry_json"])),
                "thumb_path": fr["thumb_path"],
            }

        dets_by_track: dict[int, list[tuple[int, float, str | None]]] = {}
        for dr in det_rows:
            dets_by_track.setdefault(int(dr["track_id"]), []).append(
                (int(dr["frame_id"]), float(dr["conf"]), dr["zone"])
            )

        for ar in alert_rows:
            fids = json.loads(str(ar["frame_ids_json"]))
            anchor_fid = int(fids[0]) if fids else 0
            alert_ts = datetime.fromisoformat(str(ar["ts"]))
            track_id = int(ar["track_id"]) if ar["track_id"] is not None else None
            rule_id = str(ar["rule_id"])
            zone = str(ar["zone"])

            candidates: list[tuple[int, float]] = []
            if track_id is not None and track_id in dets_by_track:
                for fid, conf, dzone in dets_by_track[track_id]:
                    finfo = frames_by_id.get(fid)
                    if finfo is None:
                        continue
                    dt = abs((finfo["ts"] - alert_ts).total_seconds())  # type: ignore[operator]
                    if dt <= 45.0 and (dzone == zone or rule_id == "REPEAT_VEHICLE"):
                        candidates.append((fid, conf))
                if not candidates:
                    candidates = [(fid, conf) for fid, conf, _ in dets_by_track[track_id]]
            else:
                for fid, finfo in frames_by_id.items():
                    dt = abs((finfo["ts"] - alert_ts).total_seconds())  # type: ignore[operator]
                    if dt <= 8.0:
                        tel = finfo["telemetry"]  # type: ignore[assignment]
                        if rule_id == "LOW_BATTERY":
                            score = 100.0 - float(tel["battery_pct"])
                        else:
                            score = abs(float(tel["alt_m"]) - 50.0)
                        candidates.append((fid, score))

            ev_ids = _pick_first_peak_last(candidates, anchor_fid)
            conn.execute(
                "UPDATE alerts SET evidence_frame_ids_json = ? WHERE alert_id = ?",
                (json.dumps(ev_ids), str(ar["alert_id"])),
            )
            updated += 1
    return updated
