"""Tests for Feature 5: Cross-scenario vehicle familiarity & UNKNOWN_VEHICLE_NIGHT alert."""

from __future__ import annotations

import json
from pathlib import Path

from analyst.adapters.text_adapter import TextAdapter
from analyst.features import FeatureFlags
from analyst.pipeline import run as run_pipeline
from analyst.store import AnalystStore

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_vehicle_familiarity_first_new_second_known_and_night_alert(tmp_path: Path) -> None:
    """First sighting is new (+LOW night alert); second across scenarios is known (no alert)."""
    db_path = tmp_path / "familiar.db"
    store = AnalystStore(db_path)
    flags = FeatureFlags(vehicle_familiarity=True, alert_evidence=True)

    # Scenario 1 at night (23:59): white car first sighting -> new vehicle + UNKNOWN_VEHICLE_NIGHT.
    scen1 = tmp_path / "scen1.json"
    scen1.write_text(
        json.dumps(
            {
                "start_time": "2026-12-12T23:59:00",
                "frames": [
                    {"t": 0, "zone": "main gate", "objects": [{"cls": "car", "color": "white", "track": 1}]},
                ],
            }
        ),
        encoding="utf-8",
    )
    res1 = run_pipeline(
        TextAdapter(scen1),
        store,
        rules_path=ROOT_DIR / "config" / "rules.yaml",
        zones_path=ROOT_DIR / "config" / "zones.yaml",
        features=flags,
    )
    evts1 = res1["events"]
    alerts1 = res1["alerts"]
    assert any(e.type == "new_vehicle" and "new vehicle" in e.message.lower() for e in evts1)  # type: ignore[attr-defined]
    unk1 = [a for a in alerts1 if a.rule_id == "UNKNOWN_VEHICLE_NIGHT"]  # type: ignore[attr-defined]
    assert len(unk1) == 1
    assert unk1[0].severity == "LOW"

    # Scenario 2 on same DB with different track_id -> known vehicle returned, zero UNKNOWN_VEHICLE_NIGHT.
    scen2 = tmp_path / "scen2.json"
    scen2.write_text(
        json.dumps(
            {
                "start_time": "2026-12-13T00:15:00",
                "frames": [
                    {"t": 0, "zone": "main gate", "objects": [{"cls": "car", "color": "white", "track": 42}]},
                ],
            }
        ),
        encoding="utf-8",
    )
    res2 = run_pipeline(
        TextAdapter(scen2),
        store,
        rules_path=ROOT_DIR / "config" / "rules.yaml",
        zones_path=ROOT_DIR / "config" / "zones.yaml",
        features=flags,
    )
    evts2 = res2["events"]
    alerts2 = res2["alerts"]
    assert any(e.type == "known_vehicle" and "known vehicle returned" in e.message.lower() for e in evts2)  # type: ignore[attr-defined]
    assert [a for a in alerts2 if a.rule_id == "UNKNOWN_VEHICLE_NIGHT"] == []  # type: ignore[attr-defined]
    sigs = store.list_vehicle_signatures()
    assert len(sigs) == 1
    assert sigs[0]["signature"] == "white car"
    assert sigs[0]["sighting_count"] == 2
