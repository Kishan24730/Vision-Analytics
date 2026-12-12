"""Tests for one-sentence video summary fallback and DB caching."""

from __future__ import annotations

from pathlib import Path

from analyst.adapters.text_adapter import TextAdapter
from analyst.agent import summarize_video
from analyst.pipeline import run as run_pipeline
from analyst.store import AnalystStore


def test_summary_fallback_night_loiter(tmp_path: Path) -> None:
    db_path = tmp_path / "nl.db"
    store = AnalystStore(db_path)
    run_pipeline(
        TextAdapter(Path("data/scenarios/night_loiter.json")),
        store,
        Path("config/rules.yaml"),
        Path("config/zones.yaml"),
    )
    summary = summarize_video(store, use_llm=False)
    assert "1 truck" in summary
    assert "1 person" in summary
    assert "HIGH" in summary
    assert store.get_metadata("video_summary") == summary


def test_summary_fallback_repeat_truck(tmp_path: Path) -> None:
    db_path = tmp_path / "rt.db"
    store = AnalystStore(db_path)
    run_pipeline(
        TextAdapter(Path("data/scenarios/repeat_truck.json")),
        store,
        Path("config/rules.yaml"),
        Path("config/zones.yaml"),
    )
    summary = summarize_video(store, use_llm=False)
    assert "repeat vehicle" in summary.lower()
    assert "LOW" in summary
