"""Tests for Feature 6: Keyframe VLM captions (DB cached & FTS5 searchable) with fallback."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image

from analyst.adapters.text_adapter import TextAdapter
from analyst.features import FeatureFlags
from analyst.pipeline import run as run_pipeline
from analyst.schemas import Frame, Telemetry
from analyst.store import AnalystStore
from analyst.vlm import enrich_keyframes_vlm

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_vlm_api_off_keeps_output_identical_to_baseline(tmp_path: Path, monkeypatch) -> None:
    """When API keys are unset (or flag off), frames match deterministic template output."""
    for var in ("OPENAI_API_KEY", "LLM_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    scen = ROOT_DIR / "data" / "scenarios" / "night_loiter.json"
    db_off = tmp_path / "off.db"
    db_on_nokey = tmp_path / "on_nokey.db"

    run_pipeline(
        TextAdapter(scen),
        AnalystStore(db_off),
        rules_path=ROOT_DIR / "config" / "rules.yaml",
        zones_path=ROOT_DIR / "config" / "zones.yaml",
        features=FeatureFlags(vlm_captions=False),
    )
    run_pipeline(
        TextAdapter(scen),
        AnalystStore(db_on_nokey),
        rules_path=ROOT_DIR / "config" / "rules.yaml",
        zones_path=ROOT_DIR / "config" / "zones.yaml",
        features=FeatureFlags(vlm_captions=True),
    )

    s_off = AnalystStore(db_off)
    s_nokey = AnalystStore(db_on_nokey)
    assert [f.description for f in s_off.frames_between(datetime(2020, 1, 1), datetime(2030, 1, 1))] == [
        f.description for f in s_nokey.frames_between(datetime(2020, 1, 1), datetime(2030, 1, 1))
    ]
    assert all(f.description_vlm is None for f in s_nokey.frames_between(datetime(2020, 1, 1), datetime(2030, 1, 1)))


def test_mocked_vlm_captions_stored_cached_and_searchable(tmp_path: Path) -> None:
    """Mocked VLM captions run on keyframes only, persist to DB, and are FTS5 searchable."""
    db_path = tmp_path / "vlm.db"
    store = AnalystStore(db_path)
    store.init_schema()
    base_ts = datetime(2026, 12, 12, 23, 58, 0)

    for idx in range(5):
        thumb = tmp_path / f"thumb_{idx}.jpg"
        Image.new("RGB", (64, 48), (15, 25, 45)).save(thumb)
        ts = base_ts + timedelta(seconds=idx * 20)
        fr = Frame(
            frame_id=idx,
            ts=ts,
            t_sec=float(idx * 20),
            telemetry=Telemetry(
                ts=ts,
                t_sec=float(idx * 20),
                lat=18.52,
                lon=73.85,
                alt_m=45.0,
                heading_deg=90.0,
                speed_mps=6.0,
                battery_pct=85.0 - idx,
                zone="dock",
            ),
            source="video",
            thumb_path=str(thumb),
            description=f"dock overview frame {idx}",
        )
        store.save_frame_bundle(fr, [], [], [])

    calls: list[int] = []

    def fake_vlm(img_path: Path, fallback: str) -> str:
        calls.append(1)
        if "thumb_2" in img_path.name:
            return "Yellow forklift loading shipping container near berth lighting."
        return f"Night dock perimeter clear ({fallback})."

    updated = enrich_keyframes_vlm(store, root_dir=tmp_path, every_n_sec=20.0, captioner=fake_vlm)
    assert updated == 5
    # Re-running uses DB cache without calling the mocked VLM again.
    updated_again = enrich_keyframes_vlm(store, root_dir=tmp_path, every_n_sec=20.0, captioner=fake_vlm)
    assert updated_again == 0
    assert len(calls) == 5

    hits = store.search_frames("forklift")
    assert len(hits) == 1
    assert hits[0].frame_id == 2
    assert "Yellow forklift" in (hits[0].description_vlm or "")
