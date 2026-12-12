# Drone Security Analyst Agent — Technical Report

**Author:** Kishan Patil  
**Project:** Vision Analytics — Drone Security Analyst Agent  
**Stack:** Python 3.11 · YOLOv8n + ByteTrack (CPU) · OpenCV HSV/RGB · Pydantic v2 · SQLite + FTS5 · Streamlit

---

## 1. Executive Summary

The **Drone Security Analyst Agent** is a CPU-only, deterministic-first security monitoring pipeline and interactive investigation dashboard. Heavy computer-vision inference runs **offline** on CPU and writes structured detections, per-track lifecycle events, rule-based alerts, and keyframe thumbnails into a compact SQLite + FTS5 index (`0.61 MB` DB + `7.22 MB` thumbnails). The deployed Streamlit dashboard reads **only** the SQLite index and never imports `torch` or `ultralytics`.

---

## 2. System Architecture

```mermaid
flowchart LR
    S1["Text Scenario JSON"] --> A1["TextAdapter"]
    S2["Drone Video Clip (.mp4)"] --> A2["VideoAdapter (YOLOv8n + ByteTrack + HSV/RGB + Zones)"]
    T["TelemetrySimulator"] --> A1
    T --> A2
    A1 --> F["Validated Frame + Detection Stream (Pydantic v2)"]
    A2 --> F
    F --> E["EventTracker (Per-Track State Machine)"]
    E --> R["RuleEngine (config/rules.yaml + Cooldown Dedup)"]
    R --> DB["SQLite + FTS5 Index (data/analyst.db) + Keyframe JPEGs"]
    DB --> AG["Grounded Agent (agent.py + llm.py / Template Fallback)"]
    DB --> UI["Streamlit Dashboard (app/streamlit_app.py)"]
    AG --> UI
```

### Core Design Choices
- **Source-Agnostic Pipeline (`TextAdapter` & `VideoAdapter`):** Both simulated JSON scenarios and real drone video clips emit identical Pydantic v2 `Frame` + `Detection` models (`src/analyst/schemas.py`). Downstream event tracking, rule evaluation, SQLite indexing, and Q&A work identically regardless of input source.
- **Simulated Clock:** Video frames have no wall-clock metadata, so `Frame.ts = scenario_start + frame_time` (`config/scenario.yaml`, default `2026-12-12T23:58:00`), enabling deterministic testing of midnight (`00:01`) and restricted-hour rules.
- **Deterministic Rules & Cooldown Deduplication:** `EventTracker` (`src/analyst/events.py`) maintains whole-video track memory (`first_seen`, `last_seen`, `zones_visited`, `visit_count`, majority color, latest RGB) and emits `appeared`, `entered_zone`, `exited_zone`, single-fire `dwell`, and `reappeared` events. `RuleEngine` (`src/analyst/rules.py`) evaluates 6 YAML-configured rules (`NIGHT_PERSON`, `LOITERING`, `RESTRICTED_ZONE`, `REPEAT_VEHICLE`, `LOW_BATTERY`, `ALTITUDE_BREACH`) with `(rule_id, track_id, zone)` cooldown deduplication (`120 s`) and severity escalation.
- **Zero-ML Serving + No-Key Fallback:** `requirements.txt` / `requirements-app.txt` contain only `streamlit`, `pydantic`, `PyYAML`, `pandas`, and `Pillow`. Both the one-sentence patrol summary (`summarize_video`) and Q&A agent (`answer_question`) work deterministically without any LLM API key via keyword-intent routing over `AnalystStore`.

---

## 3. Observed Results

### Video Benchmark (CPU)
- **Clip:** *Aerial views at night of Cork Container Terminal (CCT)* (`89.2 s`, 1280×720 H.264, CC BY 3.0 by FILMING CORK).
- **Throughput:** `447` sampled frames (~5 fps stride) processed in `125.03 s` (**279.71 ms/frame** on CPU).
- **Tracked Objects:** `29` unique tracks (`14` cars, `8` trucks, `4` buses, `3` persons), `285` total detections across `4` zones (`main gate`: 50, `garage`: 117, `dock`: 88, `perimeter`: 30).
- **Events & Alerts:** `75` events logged, `36` `HIGH` alerts raised (`RESTRICTED_ZONE` and `NIGHT_PERSON`).
- **Storage Footprint:** `data/analyst.db` = **0.61 MB** (< 50 MB), `data/thumbs/` (`127` JPEGs) = **7.22 MB** (< 30 MB).

### Sample Outputs
- **RGB Event Logs (Video):**
  - `"Gray truck (RGB 159, 148, 127) passed at main gate, 23:58:03."`
  - `"Red bus (RGB 83, 33, 27) passed at dock, 23:58:25."`
  - `"White car (RGB 255, 255, 255) passed at main gate, 23:58:39."`
- **Alerts:**
  - `[HIGH] (RESTRICTED_ZONE)` `Truck in restricted zone at dock, 23:58.`
  - `[HIGH] (NIGHT_PERSON)` `Person detected at night at main gate, 23:58.`
  - `[HIGH] (LOITERING)` `Person loitering at main gate, 00:01.` *(verified in `night_loiter.db`)*
  - `[LOW] (REPEAT_VEHICLE)` `Truck revisited at main gate, 12:00.` *(verified in `repeat_truck.db`)*
- **Verification:** `49/49` `pytest` tests passing (`test_schemas.py`, `test_text_adapter.py`, `test_zones.py`, `test_color.py`, `test_phase2.py`, `test_agent_fallback.py`, `test_summary_fallback.py`), plus full browser verification across all 4 Streamlit tabs and 4 suggested Q&A prompts.

---

## 4. Honest Perception Limitations

1. **Top-Down / Low-Light Recall:** Standard COCO-pretrained `yolov8n` (`imgsz=640`, `conf=0.18`, CPU) misses dark parked vehicles in low-light shadows and distant/small personnel in high-altitude container-yard segments. (An initial nadir top-down clip missed ~95% of objects in 10/20 sampled frames before switching to a night-time port/dock patrol clip and tuning `config/bytetrack.yaml` `match_thresh=0.95` for 5 fps stride.)
2. **Static 2D Zone Polygons:** `config/zones.yaml` defines normalized image-space polygons rather than geo-projected world coordinates, so camera pan shifts objects across polygon boundaries (map/homography projection is post-MVP).

---

## 5. Scaling Next Steps (Post-MVP)

1. **Multi-Drone Partitioning:** Partition frames, track state machines, events, and alerts by `(site_id, drone_id)`.
2. **Ingest Queue:** Buffer live RTSP/WebRTC streams via Kafka / Redis Streams between ingest and perception workers.
3. **Edge + Cloud Split:** Run quantized detection/tracking on the drone/dock edge box; stream compact metadata + keyframes to cloud reasoning.
4. **Database & Object Storage:** Migrate SQLite to PostgreSQL (time-partitioned tables + full-text search) and thumbnails to S3/GCS.
5. **Keyframe-Only VLM:** Run Vision-Language Models asynchronously only on `HIGH` alert keyframes.

---

## 6. AI Usage Summary

- **Agent-generated:** Repo scaffolding, `run.py` stdlib venv bootstrapper, Pydantic schemas, telemetry simulator, perception modules, event/rule/SQLite backend, unit tests (`49` tests), grounded Q&A agent, Streamlit dashboard, and docs.
- **Human-directed & refined:** Enforced CPU-only / zero-`torch` serving constraints, iterated clip selection (from nadir top-down → oblique highway → night-time Cork Container Terminal dock/parking clip), directed 5-fps ByteTrack tuning, added RGB extraction + `"passed"` log sentences, and added red bounding boxes for restricted zones.
