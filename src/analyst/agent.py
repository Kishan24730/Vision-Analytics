"""Grounded Q&A agent and one-sentence video summary with deterministic no-API-key fallback."""

from __future__ import annotations

import json
import re
from datetime import datetime

from analyst.llm import LLMUnavailable, complete
from analyst.store import AnalystStore

_KNOWN_CLASSES = ("person", "car", "truck", "bus", "motorcycle", "bicycle")
_KNOWN_COLORS = ("black", "white", "gray", "red", "orange", "yellow", "green", "blue")
_KNOWN_ZONES = ("main gate", "garage", "dock", "perimeter")


def _extract_class(q_lower: str) -> str | None:
    for cls_name in _KNOWN_CLASSES:
        if re.search(rf"\b{cls_name}(?:s|es)?\b", q_lower) or (
            cls_name == "person" and re.search(r"\bpeople\b", q_lower)
        ):
            return cls_name
    return None


def _extract_color(q_lower: str) -> str | None:
    for color in _KNOWN_COLORS:
        if re.search(rf"\b{color}\b", q_lower):
            return color
    return None


def _extract_zone(q_lower: str) -> str | None:
    for zone in _KNOWN_ZONES:
        if zone in q_lower:
            return zone
    return None


# --- Thin tool wrappers over AnalystStore ---


def get_alerts(
    store: AnalystStore,
    severity: str | None = None,
    since: datetime | None = None,
) -> list[dict[str, object]]:
    """Return alert dicts optionally filtered by severity and start timestamp."""
    return [a.model_dump(mode="json") for a in store.alerts(severity=severity, since=since)]


def query_events(
    store: AnalystStore,
    cls: str | None = None,
    color: str | None = None,
    zone: str | None = None,
    t_start: datetime | None = None,
    t_end: datetime | None = None,
) -> list[dict[str, object]]:
    """Query events filtered by class, color, zone, and optional time window."""
    if cls is not None:
        events = store.events_by_object(cls, color=color, zone=zone)
    else:
        events = []
        for c in _KNOWN_CLASSES:
            events.extend(store.events_by_object(c, color=color, zone=zone))
        events.sort(key=lambda e: (e.ts, e.event_id))

    if t_start is not None:
        events = [e for e in events if e.ts >= t_start]
    if t_end is not None:
        events = [e for e in events if e.ts <= t_end]
    return [e.model_dump(mode="json") for e in events]


def track_history(store: AnalystStore, track_id: int) -> dict[str, object]:
    """Return full track history dictionary for `track_id`."""
    hist = store.track_history(track_id)
    return {
        "track": hist["track"],
        "events": [e.model_dump(mode="json") for e in hist["events"]],  # type: ignore[union-attr]
        "detection_count": len(hist["detections"]),  # type: ignore[arg-type]
    }


def search_frames(store: AnalystStore, text: str) -> list[dict[str, object]]:
    """Run FTS5 keyword search over frame descriptions."""
    return [f.model_dump(mode="json") for f in store.search_frames(text)]


def list_objects(store: AnalystStore) -> dict[str, object]:
    """Return distinct object classes, counts, zones, and repeat tracks."""
    stats = store.summary_stats()
    return {
        "total_tracks": stats["total_tracks"],
        "counts_per_class": stats["counts_per_class"],
        "counts_per_zone": stats["counts_per_zone"],
        "repeat_tracks": stats["repeat_tracks"],
    }


def build_summary_fallback(store: AnalystStore) -> str:
    """Build a deterministic one-sentence summary from store statistics."""
    stats = store.summary_stats()
    dur = float(stats["duration_sec"])  # type: ignore[arg-type]
    cls_counts: dict[str, int] = stats["counts_per_class"]  # type: ignore[assignment]
    alert_counts: dict[str, int] = stats["alert_counts_by_severity"]  # type: ignore[assignment]
    repeat_tracks: list[dict[str, object]] = stats["repeat_tracks"]  # type: ignore[assignment]

    if not cls_counts and int(stats["total_alerts"]) == 0:  # type: ignore[arg-type]
        return f"Over {dur:.0f} s of patrol, no objects or security alerts were recorded."

    obj_parts = [
        f"{cnt} {cls_name if cnt == 1 else ('people' if cls_name == 'person' else ('buses' if cls_name == 'bus' else cls_name + 's'))}"
        for cls_name, cnt in cls_counts.items()
    ]
    obj_str = ", ".join(obj_parts) if obj_parts else "0 objects"

    extras: list[str] = []
    if repeat_tracks:
        extras.append(f"{len(repeat_tracks)} repeat vehicle{'s' if len(repeat_tracks) != 1 else ''} returned")
    total_alerts = int(stats["total_alerts"])  # type: ignore[arg-type]
    if total_alerts > 0:
        sev_parts = [f"{v} {k}" for k, v in alert_counts.items() if v > 0]
        extras.append(f"{', '.join(sev_parts)} alert{'s' if total_alerts != 1 else ''} raised")
    else:
        extras.append("no security alerts were raised")

    return f"Over {dur:.0f} s the drone tracked {obj_str}; {'; '.join(extras)}."


def summarize_video(store: AnalystStore, use_llm: bool = True) -> str:
    """Return cached one-sentence video summary (uses LLM if available, else template)."""
    cached = store.get_metadata("video_summary")
    if cached:
        return cached

    fallback = build_summary_fallback(store)
    summary = fallback
    if use_llm:
        stats = store.summary_stats()
        alerts_list = get_alerts(store)[:5]
        prompt = (
            "Write exactly one concise sentence summarizing this drone security patrol.\n"
            f"Stats: {json.dumps(stats)}\n"
            f"Top alerts: {json.dumps(alerts_list)}"
        )
        try:
            candidate = complete(
                prompt,
                system="You are a concise drone security analyst. Reply with one grounded sentence only.",
            )
            if candidate:
                summary = candidate.splitlines()[0].strip()
        except LLMUnavailable:
            summary = fallback

    store.set_metadata("video_summary", summary)
    return summary


def _fallback_answer(question: str, store: AnalystStore) -> dict[str, object]:
    q_lower = question.lower().strip()
    cls_name = _extract_class(q_lower)
    color = _extract_color(q_lower)
    zone = _extract_zone(q_lower)

    # 1. "when did ... come back" / repeat / reappear
    if any(kw in q_lower for kw in ("come back", "return", "reappear", "repeat")):
        events = query_events(store, cls=cls_name or "truck", color=color, zone=zone)
        reappears = [e for e in events if e["type"] == "reappeared"]
        if not reappears:
            # Check repeat_tracks in summary_stats as well
            stats = store.summary_stats()
            repeats = stats["repeat_tracks"]
            if not repeats:
                return {
                    "answer": f"No returning {cls_name or 'vehicle'} was seen in this video.",
                    "tool_used": "query_events",
                    "data": [],
                }
            return {
                "answer": f"Repeat tracks recorded: {repeats}.",
                "tool_used": "list_objects",
                "data": repeats,
            }
        msgs = [f"{e['ts']} ({e['message']})" for e in reappears]
        return {
            "answer": f"The {cls_name or 'vehicle'} came back at: " + "; ".join(msgs),
            "tool_used": "query_events",
            "data": reappears,
        }

    # 2. "alerts" / "midnight"
    if any(kw in q_lower for kw in ("alert", "midnight", "night", "restricted", "loiter", "battery", "altitude")):
        all_alerts = get_alerts(store)
        if "midnight" in q_lower:
            filtered = [a for a in all_alerts if datetime.fromisoformat(str(a["ts"])).hour < 5]
        elif "high" in q_lower:
            filtered = [a for a in all_alerts if a["severity"] == "HIGH"]
        else:
            filtered = all_alerts
        if not filtered:
            return {
                "answer": "No matching alerts were raised in this video.",
                "tool_used": "get_alerts",
                "data": [],
            }
        preview = "; ".join(f"[{a['severity']}] {a['message']}" for a in filtered[:5])
        suffix = f" (+{len(filtered) - 5} more)" if len(filtered) > 5 else ""
        return {
            "answer": f"Found {len(filtered)} alert(s): {preview}{suffix}",
            "tool_used": "get_alerts",
            "data": filtered,
        }

    # 3. "what objects" / "how many"
    if any(kw in q_lower for kw in ("what object", "how many", "list object", "count")):
        objs = list_objects(store)
        counts: dict[str, int] = objs["counts_per_class"]  # type: ignore[assignment]
        if cls_name:
            cnt = counts.get(cls_name, 0)
            if cnt == 0:
                return {
                    "answer": f"0 {cls_name}s were seen in this video (not seen in this video).",
                    "tool_used": "list_objects",
                    "data": objs,
                }
            return {
                "answer": f"Saw {cnt} tracked {cls_name}(s) in this video.",
                "tool_used": "list_objects",
                "data": objs,
            }
        if not counts:
            return {"answer": "No objects were seen in this video.", "tool_used": "list_objects", "data": objs}
        parts = [f"{v} {k}(s)" for k, v in counts.items()]
        return {
            "answer": f"Tracked {objs['total_tracks']} object(s): " + ", ".join(parts) + ".",
            "tool_used": "list_objects",
            "data": objs,
        }

    # 4. "show all <class>" / event queries
    if cls_name or color or zone or "event" in q_lower or "show" in q_lower:
        events = query_events(store, cls=cls_name, color=color, zone=zone)
        if not events:
            return {
                "answer": "Not seen in this video.",
                "tool_used": "query_events",
                "data": [],
            }
        preview = "; ".join(str(e["message"]) for e in events[:6])
        suffix = f" (+{len(events) - 6} more)" if len(events) > 6 else ""
        return {
            "answer": f"Found {len(events)} event(s): {preview}{suffix}",
            "tool_used": "query_events",
            "data": events,
        }

    # 5. Track ID lookup
    track_match = re.search(r"#?(\d+)", q_lower)
    if "track" in q_lower and track_match:
        tid = int(track_match.group(1))
        hist = track_history(store, tid)
        if not hist["track"]:
            return {"answer": f"Track #{tid} was not seen in this video.", "tool_used": "track_history", "data": hist}
        return {
            "answer": f"Track #{tid}: {hist['track']} ({len(hist['events'])} events).",
            "tool_used": "track_history",
            "data": hist,
        }

    # 6. FTS5 frame search fallback
    frames = search_frames(store, question)
    if not frames:
        return {"answer": "Not seen in this video.", "tool_used": "search_frames", "data": []}
    preview = "; ".join(f"Frame {f['frame_id']}: {f['description']}" for f in frames[:3])
    return {
        "answer": f"Matched {len(frames)} frame(s): {preview}",
        "tool_used": "search_frames",
        "data": frames,
    }


def answer_question(
    question: str,
    store: AnalystStore,
    use_llm: bool = True,
) -> dict[str, object]:
    """Answer a user question strictly from store tool results (with no-key fallback)."""
    result = _fallback_answer(question, store)
    if not use_llm or not result["data"]:
        return result

    data_preview = result["data"][:8] if isinstance(result["data"], list) else result["data"]
    prompt = (
        f"User question: {question}\n"
        f"Tool ({result['tool_used']}) output: {json.dumps(data_preview, default=str)}\n"
        "Answer the question concisely in 1-2 sentences using ONLY the tool output above."
    )
    try:
        phrased = complete(
            prompt,
            system="You are a drone security analyst. Cite only facts present in the tool output.",
        )
        if phrased:
            result["answer"] = phrased
    except LLMUnavailable:
        pass
    return result
