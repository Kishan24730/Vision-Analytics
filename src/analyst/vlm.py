"""Optional keyframe VLM captioner with DB caching and deterministic template fallback."""

from __future__ import annotations

import base64
import json
import os
import sqlite3
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from analyst.store import AnalystStore

CaptionCallable = Callable[[Path, str], str | None]


def has_vlm_api_key() -> bool:
    """Return True if an OpenAI or Gemini API key is configured in env."""
    return bool(os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY"))


def caption_keyframe_api(image_path: Path, fallback_description: str) -> str | None:
    """Call OpenAI or Gemini vision API on a single keyframe JPEG; returns None if unavailable."""
    if not image_path.exists():
        return None
    prompt = (
        f"Describe this aerial drone security frame in one concise factual sentence "
        f"(<=20 words). Deterministic context: {fallback_description}"
    )
    img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")

    openai_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")

    if openai_key:
        model = os.getenv("VLM_MODEL", os.getenv("LLM_MODEL", "gpt-4o-mini"))
        base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    ],
                }
            ],
            "max_tokens": 80,
            "temperature": 0.1,
        }
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {openai_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"]).strip()
        except (urllib.error.URLError, KeyError, IndexError, TimeoutError, ValueError):
            return None

    if gemini_key:
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                    ]
                }
            ]
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()
        except (urllib.error.URLError, KeyError, IndexError, TimeoutError, ValueError):
            return None

    return None


def select_keyframe_ids(db_path: str | Path, every_n_sec: float = 15.0) -> list[int]:
    """Select only keyframes: new tracks (`appeared`), alert triggers, and every N s samples."""
    selected: set[int] = set()
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        for er in conn.execute("SELECT frame_id FROM events WHERE type = 'appeared'").fetchall():
            selected.add(int(er["frame_id"]))
        for ar in conn.execute("SELECT frame_ids_json FROM alerts").fetchall():
            for fid in json.loads(str(ar["frame_ids_json"])):
                selected.add(int(fid))
        last_bucket = -1
        for fr in conn.execute("SELECT frame_id, t_sec FROM frames ORDER BY t_sec ASC").fetchall():
            bucket = int(float(fr["t_sec"]) // max(1.0, every_n_sec))
            if bucket != last_bucket:
                selected.add(int(fr["frame_id"]))
                last_bucket = bucket
    return sorted(selected)


def enrich_keyframes_vlm(
    store: AnalystStore,
    root_dir: str | Path = Path("."),
    *,
    every_n_sec: float = 15.0,
    captioner: CaptionCallable | None = None,
) -> int:
    """Caption uncached keyframes via VLM API (or fallback cleanly when API unavailable)."""
    if captioner is None and not has_vlm_api_key():
        return 0
    fn = captioner or caption_keyframe_api
    base_dir = Path(root_dir)
    key_ids = select_keyframe_ids(store.db_path, every_n_sec=every_n_sec)
    if not key_ids:
        return 0

    updated = 0
    with sqlite3.connect(str(store.db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT frame_id, thumb_path, description, description_vlm FROM frames ORDER BY frame_id ASC"
        ).fetchall()
    row_map = {int(r["frame_id"]): r for r in rows}

    for fid in key_ids:
        row = row_map.get(fid)
        if row is None or row["description_vlm"]:
            continue
        tp = row["thumb_path"]
        if not tp:
            continue
        img_path = Path(str(tp))
        if not img_path.is_absolute():
            img_path = base_dir / img_path
        caption = fn(img_path, str(row["description"]))
        if caption:
            store.update_frame_vlm_caption(fid, caption)
            updated += 1
    return updated
