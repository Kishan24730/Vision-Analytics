# AI Usage Log

Transparent log of what the AI coding agent (Antigravity) generated vs. what Kishan directed, reviewed, and changed.

## Phase 1: Foundation, Ingest, Perception
- **Agent generated:** Repo scaffolding (`drone_analyst/`), `PROJECT_RULES.md`, stdlib bootstrap runner (`run.py`), Pydantic v2 schemas (`schemas.py`), `TelemetrySimulator` (`sim/telemetry.py`), `TextAdapter`, `VideoAdapter`, `Detector` (`yolov8n.pt` + ByteTrack), `zones.py`, `color.py`, `dump_video.py`, and Phase 1 unit tests (`test_schemas.py`, `test_text_adapter.py`, `test_zones.py`, `test_color.py`).
- **Kishan's direction & iterations:**
  - Specified `drone_analyst/` directory, small incremental git commits, and automatic dependency/venv bootstrap (`run.py`).
  - Requested switching from an initial nadir top-down clip (which severely under-detected objects) to an oblique clip, and then to a night-time port/dock/parking drone clip (*Cork Container Terminal*, CC BY 3.0) matching the `dock`/`main gate`/`garage`/`perimeter` security scenario.
  - Directed tuning ByteTrack (`config/bytetrack.yaml`) for 5-fps stride so moving vehicles retain tracking IDs, adding RGB extraction + `"passed"` log sentences, and rendering **red** bounding boxes in restricted zones.

## Phase 2: Events, Rules, SQLite Index
- **Agent generated:** 14 Phase 2 tests written first (`tests/test_phase2.py`), `config/rules.yaml`, `events.py` (`EventTracker`), `rules.py` (`RuleEngine` with cooldown deduplication), `store.py` (SQLite + FTS5 + indexes), `pipeline.py`, `scripts/build_index.py`, and built SQLite DBs (`data/analyst.db`, `data/scenarios/*.db`).
- **Kishan's direction & iterations:** Requested a combined Phase 1 + Phase 2 annotated walkthrough video (`data/debug/phase1_2_walkthrough.mp4`) and verified zone/box visuals on the rendered frames.

## Phase 3: Agent, Dashboard, Docs, Verification
- **Agent generated:** `llm.py`, `agent.py` (tool wrappers + deterministic keyword-router fallback + cached 1-sentence summary), `test_agent_fallback.py`, `test_summary_fallback.py`, `app/streamlit_app.py` (dark tactical command-center UI with scenario switcher, KPI cards, alert frame overlays, RGB event log, frame/telemetry inspector, and Ask Analyst chat), `.streamlit/config.toml`, and `docs/*.md`.
- **Kishan's direction & iterations:** Directed making the dashboard interactive, modern, and visually engaging while keeping `requirements-app.txt` free of heavy ML dependencies.

## Post-MVP Additional Features (Branch `additional-features`)
- **Feature 1 (Battery HUD on Recorded Video):**
  - **Agent wrote:** `src/analyst/hud.py` (battery RGB/BGR color thresholds, `<10%` blink state, DB battery series extractor), `scripts/render_video.py` (CPU OpenCV HUD renderer writing browser-playable H.264 `data/video/hud_patrol.mp4` in 55 s), configurable telemetry curve in `config/scenario.yaml` + `scripts/build_index.py`, `"📡 Live view"` tab with Altair battery-vs-time chart and synced cursor in `app/streamlit_app.py`, and `tests/test_feature1_hud.py` (`52 passed`).
  - **Kishan's direction:** Requested branch `additional-features`, feature gating via `config/features.yaml`, and real battery/alert HUD telemetry verification.
- **Feature 2 (Alert Evidence + Reasoning Trace):**
  - **Agent wrote:** `src/analyst/evidence.py` (post-pass `[first, peak, last]` evidence frame picker), extended `Alert` schema + `alerts` SQLite columns (`evidence_frame_ids_json`, `rule_trace`, `why_it_matters` via safe `ALTER TABLE` migration), `RuleEngine(include_trace=...)` exact measured-vs-threshold traces and rationale lines, expandable multi-thumbnail evidence cards in `app/streamlit_app.py`, and `tests/test_feature2_evidence.py` (`54 passed`).
  - **Kishan's direction:** Directed gating behind `alert_evidence` so flag-off remains identical to MVP.
- **Feature 3 (Zone Map + Drone Path):**
  - **Agent wrote:** `src/analyst/zonemap.py` (tile-free 2D normalized site plan from `config/zones.yaml`, projected telemetry path, zone-scoped alert pins, synced drone marker), `"🗺️ Zone Map"` tab in `app/streamlit_app.py`, and `tests/test_feature3_map.py` (`56 passed`).
  - **Kishan's direction:** Requested telemetry-synced drone marker and no external map tiles.
- **Feature 4 (Measured Evaluation):**
  - **Agent wrote:** `src/analyst/eval_metrics.py` (IoU matching, per-class detection P/R/F1, alert P/R, CPU latency markdown formatter), `scripts/eval.py` (compares baseline `yolov8n` vs `sahi_2x2_yolov8n` / `yolov8s` on CPU and fails clearly if `eval/labels.csv` is absent without fabricating labels), `"📊 Evaluation"` tab in `app/streamlit_app.py`, and `tests/test_feature4_eval.py` (`58 passed`).
  - **Kishan's direction:** Enforced zero fabricated labels (`eval/labels.csv` must be hand-labeled) and real CPU `ms/frame` comparison.
- **Feature 5 (Vehicle Familiarity):**
  - **Agent wrote:** `vehicle_signatures` persistent SQLite table in `src/analyst/store.py`, `VehicleFamiliarityMonitor` in `src/analyst/familiarity.py` emitting `new_vehicle` vs `known_vehicle` events + optional `LOW` `UNKNOWN_VEHICLE_NIGHT` alert, `config/rules.yaml` rule entry, `pipeline.py` flag gating, and `tests/test_feature5_familiarity.py` (`59 passed`).
  - **Kishan's direction:** Scoped signature to `class + dominant color` persisted across scenarios.
- **Feature 6 (Keyframe VLM Captions):**
  - **Agent wrote:** `src/analyst/vlm.py` (keyframe-only selector + OpenAI/Gemini vision API caller with no-key template fallback), `frames.description_vlm` column + FTS5 indexing in `src/analyst/store.py` & `schemas.py`, `pipeline.py` gating, Frames-tab badge in `app/streamlit_app.py`, and `tests/test_feature6_vlm.py` (`61 passed`).
  - **Kishan's direction:** Scoped API calls strictly to keyframes (`appeared`, alerts, periodic interval) with DB caching so deployment never calls the VLM.
- **Feature 7 (LLM Severity + Recommendation):**
  - **Agent wrote:** `src/analyst/severity_llm.py` (re-scores severity and writes tailored recommendation from alert + track history with `LLMUnavailable` -> `rule_severity` fallback), `rule_severity`/`llm_severity`/`llm_recommendation` SQLite columns & dual severity pills in `app/streamlit_app.py`, `pipeline.py` gating, and `tests/test_feature7_llm_severity.py` (`63 passed`).
  - **Kishan's direction:** Stored and rendered both deterministic `rule_severity` and `llm_severity` side by side with clean offline fallback.
- **Rebuilt Index, Browser Verification & Full Walkthrough Video:**
  - **Agent ran:** Rebuilt `data/analyst.db` (`0.39 MB`) + scenario DBs via `run.py build`, rendered `data/video/hud_patrol.mp4` (`8.69 MB`), preserved baseline `events_by_object` query compatibility in `src/analyst/store.py` (`63 passed in 14.87s`), verified all 7 dashboard tabs in a live browser (`http://localhost:8501`), and generated a synced `en-US-AndrewNeural` voiceover walkthrough (`data/debug/full_demo_with_voiceover.mp4` and `data/video/walkthrough.mp4`).
