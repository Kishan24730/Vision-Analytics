"""Tests for Feature 7: LLM severity re-scoring + tailored recommendation with fallback."""

from __future__ import annotations

import json
from pathlib import Path

from analyst.adapters.text_adapter import TextAdapter
from analyst.features import FeatureFlags
from analyst.llm import LLMUnavailable
from analyst.pipeline import run as run_pipeline
from analyst.severity_llm import rescore_alerts_with_llm
from analyst.store import AnalystStore

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_llm_severity_fallback_without_api_key(tmp_path: Path, monkeypatch) -> None:
    """When API key is missing / LLMUnavailable raised, llm_severity equals rule_severity."""
    for var in ("OPENAI_API_KEY", "LLM_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    db_path = tmp_path / "fallback.db"
    store = AnalystStore(db_path)
    run_pipeline(
        TextAdapter(ROOT_DIR / "data" / "scenarios" / "night_loiter.json"),
        store,
        rules_path=ROOT_DIR / "config" / "rules.yaml",
        zones_path=ROOT_DIR / "config" / "zones.yaml",
        features=FeatureFlags(llm_severity=True),
    )

    alerts = store.alerts()
    assert len(alerts) >= 1
    for a in alerts:
        assert a.rule_severity == a.severity
        assert a.llm_severity == a.rule_severity
        assert a.llm_recommendation == a.recommendation

    def always_unavailable(prompt: str, system: str) -> str:
        raise LLMUnavailable("offline")

    assert rescore_alerts_with_llm(store, completer=always_unavailable) == len(alerts)


def test_llm_severity_mocked_rescores_with_track_history(tmp_path: Path) -> None:
    """Mocked LLM receives track history context, re-scores severity, and persists both values."""
    scen = tmp_path / "repeat.json"
    scen.write_text(
        json.dumps(
            {
                "start_time": "2026-12-12T12:00:00",
                "frames": [
                    {"t": 0, "zone": "main gate", "objects": [{"cls": "truck", "color": "blue", "track": 7}]},
                    {"t": 20, "zone": "main gate", "objects": [{"cls": "truck", "color": "blue", "track": 7}]},
                ],
            }
        ),
        encoding="utf-8",
    )
    db_path = tmp_path / "mocked.db"
    store = AnalystStore(db_path)
    run_pipeline(
        TextAdapter(scen),
        store,
        rules_path=ROOT_DIR / "config" / "rules.yaml",
        zones_path=ROOT_DIR / "config" / "zones.yaml",
        features=FeatureFlags(llm_severity=False),
    )

    seen_prompts: list[str] = []

    def fake_llm(prompt: str, system: str) -> str:
        seen_prompts.append(prompt)
        return json.dumps(
            {
                "severity": "HIGH",
                "recommendation": "Verify repeat blue truck #7 plates at main gate via security log.",
            }
        )

    updated = rescore_alerts_with_llm(store, completer=fake_llm)
    assert updated >= 1
    assert any("Track Summary:" in p for p in seen_prompts)

    refetched = store.alerts()
    repeat = [a for a in refetched if a.rule_id == "REPEAT_VEHICLE"]
    assert len(repeat) == 1
    assert repeat[0].rule_severity == "LOW"
    assert repeat[0].llm_severity == "HIGH"
    assert "Verify repeat blue truck #7 plates" in (repeat[0].llm_recommendation or "")
