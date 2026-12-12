"""Tests for deterministic agent Q&A fallback (no API key required)."""

from __future__ import annotations

from pathlib import Path

from analyst.agent import answer_question, list_objects
from analyst.store import AnalystStore


def test_agent_what_objects_matches_store() -> None:
    store = AnalystStore(Path("data/scenarios/repeat_truck.db"))
    truth = list_objects(store)
    res = answer_question("What objects were in the video?", store, use_llm=False)
    assert res["tool_used"] == "list_objects"
    assert str(truth["total_tracks"]) in str(res["answer"])
    assert "truck" in str(res["answer"]).lower()
    assert "car" in str(res["answer"]).lower()


def test_agent_how_many_trucks() -> None:
    store = AnalystStore(Path("data/scenarios/repeat_truck.db"))
    res = answer_question("How many trucks were seen?", store, use_llm=False)
    assert "1" in str(res["answer"])
    assert "truck" in str(res["answer"]).lower()


def test_agent_show_all_truck_events() -> None:
    store = AnalystStore(Path("data/scenarios/repeat_truck.db"))
    res = answer_question("Show all truck events", store, use_llm=False)
    assert res["tool_used"] == "query_events"
    assert len(res["data"]) == 4  # type: ignore[arg-type]
    assert all(e["cls"] == "truck" for e in res["data"])  # type: ignore[union-attr]


def test_agent_alerts_after_midnight() -> None:
    store = AnalystStore(Path("data/scenarios/night_loiter.db"))
    res = answer_question("Any alerts after midnight?", store, use_llm=False)
    assert res["tool_used"] == "get_alerts"
    assert len(res["data"]) == 2  # type: ignore[arg-type]
    assert "HIGH" in str(res["answer"])


def test_agent_when_did_truck_come_back() -> None:
    store = AnalystStore(Path("data/scenarios/repeat_truck.db"))
    res = answer_question("When did the truck come back?", store, use_llm=False)
    assert res["tool_used"] == "query_events"
    assert len(res["data"]) == 1  # type: ignore[arg-type]
    assert "reappeared" in str(res["answer"]).lower()


def test_agent_unseen_object_reports_not_seen() -> None:
    store = AnalystStore(Path("data/scenarios/daytime_normal.db"))
    res = answer_question("Show all motorcycle events", store, use_llm=False)
    assert "not seen" in str(res["answer"]).lower()
