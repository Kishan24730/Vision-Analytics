"""Tests for Feature 2: Alert evidence thumbnails & reasoning trace."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from analyst.adapters.text_adapter import TextAdapter
from analyst.features import FeatureFlags
from analyst.pipeline import run as run_pipeline
from analyst.store import AnalystStore

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_alert_evidence_flag_off_keeps_legacy_nulls(tmp_path: Path) -> None:
    """When alert_evidence=False, alerts match legacy MVP fields cleanly."""
    db_path = tmp_path / "off.db"
    store = AnalystStore(db_path)
    adapter = TextAdapter(ROOT_DIR / "data" / "scenarios" / "night_loiter.json")
    flags = FeatureFlags(alert_evidence=False)
    res = run_pipeline(
        adapter,
        store,
        rules_path=ROOT_DIR / "config" / "rules.yaml",
        zones_path=ROOT_DIR / "config" / "zones.yaml",
        features=flags,
    )
    alerts = res["alerts"]
    assert len(alerts) >= 1
    assert all(a.evidence_frame_ids == [] for a in alerts)  # type: ignore[attr-defined]
    assert all(a.rule_trace is None for a in alerts)  # type: ignore[attr-defined]


def test_alert_evidence_frame_ids_exist_and_trace_has_values(tmp_path: Path) -> None:
    """When alert_evidence=True, evidence_frame_ids exist in frames and trace shows threshold+measured value."""
    scen_path = tmp_path / "loiter.json"
    scen_path.write_text(
        json.dumps(
            {
                "start_time": "2026-12-12T00:00:00",
                "frames": [
                    {"t": 0, "zone": "main gate", "objects": [{"cls": "person", "track": 10, "conf": 0.72}]},
                    {"t": 9, "zone": "main gate", "objects": [{"cls": "person", "track": 10, "conf": 0.81}]},
                    {"t": 18, "zone": "main gate", "objects": [{"cls": "person", "track": 10, "conf": 0.91}]},
                    {"t": 27, "zone": "main gate", "objects": [{"cls": "person", "track": 10, "conf": 0.85}]},
                    {"t": 36, "zone": "main gate", "objects": [{"cls": "person", "track": 10, "conf": 0.82}]},
                    {"t": 45, "zone": "main gate", "objects": [{"cls": "person", "track": 10, "conf": 0.80}]},
                ],
            }
        ),
        encoding="utf-8",
    )

    db_path = tmp_path / "on.db"
    store = AnalystStore(db_path)
    flags = FeatureFlags(alert_evidence=True)
    run_pipeline(
        TextAdapter(scen_path),
        store,
        rules_path=ROOT_DIR / "config" / "rules.yaml",
        zones_path=ROOT_DIR / "config" / "zones.yaml",
        features=flags,
    )

    with sqlite3.connect(str(db_path)) as conn:
        valid_fids = {int(r[0]) for r in conn.execute("SELECT frame_id FROM frames").fetchall()}

    alerts = store.alerts()
    loiter_alerts = [a for a in alerts if a.rule_id == "LOITERING"]
    assert len(loiter_alerts) == 1
    loiter = loiter_alerts[0]
    assert 1 <= len(loiter.evidence_frame_ids) <= 3
    assert all(fid in valid_fids for fid in loiter.evidence_frame_ids)
    assert loiter.rule_trace is not None
    assert "main gate" in loiter.rule_trace
    assert "36 s" in loiter.rule_trace and ">= 30 s" in loiter.rule_trace
    assert loiter.why_it_matters is not None and len(loiter.why_it_matters) > 10
