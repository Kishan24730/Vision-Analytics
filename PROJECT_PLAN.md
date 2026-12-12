# Drone Security Analyst Agent: MVP Plan (CPU-only, 3 phases)

Target: Vision Analytics — Drone Security Analyst Agent. Built and verified by an AI coding agent (Antigravity), directed by Kishan.

## 0. Global constraints (put a copy in `PROJECT_RULES.md` at repo root; tell the agent to read it first)

1. **CPU only.** No CUDA, no GPU libs. Must run on a laptop with 8 GB RAM and on free CPU hosting.
2. **MVP scope.** Only what is listed. No semantic/vector search, no map, no pattern-of-life, no NL rules, no fine-tuning.
3. **Two input adapters, one pipeline.** `TextAdapter` (simulated frames) and `VideoAdapter` (real clip). Both emit the same `Frame` objects. Everything downstream is source-agnostic.
4. **Precompute, then serve.** Heavy perception runs offline and writes to SQLite plus a few JPEG thumbnails. The deployed app never imports torch/ultralytics.
5. **Deterministic first.** Rules, events and the index are pure Python and fully testable. LLM is used only for: one-sentence video summary, and follow-up Q&A phrasing. Both must have a no-API-key fallback.
6. **Python 3.11.** Type hints, pydantic v2 models, `pytest`, no global state.
7. **Simulated clock.** Video has no wall-clock, so `Frame.ts` = `scenario_start + frame_time`. Start time is a config value (this is how "midnight" alerts get tested).
8. **Every phase ends with a verification checklist the agent must run and paste the output of.** No phase is "done" on claims alone.

### Tech stack (fixed)
| Concern | Choice |
|---|---|
| Detection + tracking | `ultralytics` YOLOv8n (COCO) + built-in ByteTrack, `imgsz=640`, frame stride so ~5 fps effective |
| Color attribute | OpenCV HSV dominant color on bbox crop (CPU, cheap) |
| Storage + index | SQLite (`sqlite3` stdlib) with FTS5 on frame descriptions |
| Models/validation | pydantic v2 |
| Rules | YAML file, evaluated by a small engine |
| Dashboard | Streamlit |
| LLM (optional) | Any API LLM via one `llm.py` wrapper; fallback to templates |
| Tests | pytest |
| Deploy | Hugging Face Spaces (CPU basic) or Streamlit Community Cloud |

### Repo layout
```
drone-analyst/
  PROJECT_RULES.md
  README.md
  config/
    zones.yaml          # zone polygons (normalized 0-1) + restricted flags
    rules.yaml          # alert rules
    scenario.yaml       # start_time, fps stride, video path
  data/
    scenarios/*.json    # text-sim scenarios
    video/clip.mp4
    analyst.db          # generated, committed for deploy
    thumbs/             # generated keyframe jpgs
  src/analyst/
    schemas.py
    sim/telemetry.py
    adapters/text_adapter.py
    adapters/video_adapter.py
    perception/detector.py
    perception/color.py
    perception/zones.py
    pipeline.py          # frames -> detections -> events -> alerts -> db
    events.py
    rules.py
    store.py             # sqlite schema + queries
    agent.py             # Phase 3
    llm.py               # Phase 3
  scripts/
    build_index.py       # offline run: adapter -> pipeline -> db
  app/streamlit_app.py
  tests/
  requirements-pipeline.txt   # ultralytics, opencv, torch CPU
  requirements-app.txt        # streamlit, pydantic, pyyaml, pandas, pillow (NO torch)
```

### Core schemas (`schemas.py`, single source of truth)
- **Telemetry**: `ts: datetime`, `t_sec: float`, `lat: float`, `lon: float`, `alt_m: float`, `heading_deg: float`, `speed_mps: float`, `battery_pct: float`, `zone: str | None`
- **Frame**: `frame_id: int`, `ts`, `t_sec`, `telemetry: Telemetry`, `source: "text"|"video"`, `thumb_path: str | None`, `description: str`
- **Detection**: `frame_id`, `track_id: int`, `cls: "person"|"car"|"truck"|"bus"|"motorcycle"|"bicycle"`, `conf: float`, `bbox: [x1,y1,x2,y2]`, `zone: str | None`, `color: str | None`
- **Event**: `event_id`, `ts`, `frame_id`, `track_id`, `cls`, `color`, `type: "appeared"|"entered_zone"|"exited_zone"|"dwell"|"reappeared"`, `zone`, `message`
- **Alert**: `alert_id`, `ts`, `rule_id`, `severity: "LOW"|"MEDIUM"|"HIGH"`, `zone`, `track_id | None`, `message`, `frame_ids: list[int]`, `recommendation: str`

Message formats (exact, tests assert on them):
- Log: `"Blue truck spotted at garage, 12:00."` (`{Color} {cls} spotted at {zone}, {HH:MM}.`)
- Alert: `"Person loitering at main gate, 00:01."` (`{Cls} {behaviour} at {zone}, {HH:MM}.`)

---

## PHASE 1: Foundation, ingest, perception (~4 h)

**Goal:** Both input paths produce validated `Frame` + `Detection` streams with tracking IDs, zones and colors. Nothing stored yet beyond JSON dumps.

### Deliverables
1. `schemas.py` as above, with validators (bbox ordered, conf in [0,1], battery in [0,100]).
2. `sim/telemetry.py`: generates a deterministic telemetry track for N seconds at given hz. A route loops through zones (e.g. dock → gate → garage → perimeter → dock), altitude 30–60 m, battery draining linearly. Supports `inject_fault(kind="low_battery"|"altitude_breach", at_t=...)`.
3. `adapters/text_adapter.py`: reads a scenario JSON like:
   ```json
   {"start_time":"2026-12-12T23:58:00","frames":[
     {"t":0,"zone":"main gate","objects":[{"cls":"truck","color":"blue","track":1}]},
     {"t":60,"zone":"main gate","objects":[{"cls":"person","track":2}]}]}
   ```
   Emits `Frame` + `Detection` objects directly (no model). Track IDs come from the file.
4. `perception/detector.py`: wraps YOLOv8n track mode on CPU. Class filter to the 6 classes above. Frame stride configurable (default: process ~5 fps). Returns `Detection` list per frame.
5. `perception/zones.py`: loads `zones.yaml`, `point_in_polygon(bbox_bottom_center)` to assign a zone. Unknown area → `"perimeter"`.
6. `perception/color.py`: crop bbox, convert to HSV, map hue/sat/val to one of `{black, white, gray, red, orange, yellow, green, blue, other}`. Vehicles only.
7. `adapters/video_adapter.py`: reads video with OpenCV, applies stride, calls detector, zones, color, attaches simulated telemetry, saves a thumbnail only for frames with a new track or a detection change (keeps repo small). Writes `description` per frame like `"2 persons, 1 blue truck at main gate"` (template-based, no LLM).
8. `data/`: one 60–120 s aerial/property clip (check license; note source in README) and 3 text scenarios: `night_loiter.json`, `daytime_normal.json`, `repeat_truck.json`.

### Config defaults
- `zones.yaml`: `main gate`, `garage`, `dock`, `perimeter` (restricted: `dock` and `garage` at night). Polygons normalized to the clip.
- `scenario.yaml`: `start_time: 2026-12-12T23:58:00`, `video: data/video/clip.mp4`, `stride_fps: 5`.

### Acceptance criteria (agent must run and show output)
- `pytest tests/test_schemas.py tests/test_text_adapter.py tests/test_zones.py tests/test_color.py` passes.
- `python -m analyst.adapters.text_adapter data/scenarios/repeat_truck.json` prints frames in time order with correct zones.
- `python scripts/dump_video.py` processes the clip on CPU, prints: frames processed, mean ms/frame, count per class, unique track IDs. Must finish a 90 s clip in under 10 minutes on CPU.
- Visual check: agent saves 5 annotated frames (bbox + track id + color + zone) to `data/debug/`; Kishan eyeballs them.
- Known honest limitation logged in README: COCO detector under-detects small top-down objects; record misses on 20 hand-checked frames (feeds the report).

### Phase 1 prompt to paste into Antigravity
> Read PROJECT_RULES.md and PROJECT_PLAN.md Phase 1. Implement only Phase 1. Start with an implementation plan listing files and function signatures, wait for my approval, then build. CPU only. Write tests first for schemas, text adapter, zones and color. At the end run the Phase 1 acceptance commands and paste real output, including mean ms/frame.

---

## PHASE 2: Events, rules, index, tests (~5 h)

**Goal:** Detections become human-readable logs and alerts, all stored in a queryable SQLite index. The backend is complete and tested.

### Deliverables
1. `events.py`: per-track state machine.
   - New `track_id` → `appeared` (message uses the log format).
   - Zone change → `exited_zone` + `entered_zone`.
   - Time in same zone ≥ `dwell_threshold_sec` (default 30) → one `dwell` event (not repeated per frame).
   - Track unseen > `lost_timeout_sec` (default 10) then seen again → `reappeared`, `visit_count += 1`.
   - Keeps per-track memory: first_seen, last_seen, zones visited, visit_count, class, majority color. This is the "context across the whole video".
2. `rules.py` + `config/rules.yaml`. Rule engine takes events plus telemetry, returns alerts. MVP rules:

   | rule_id | Condition | Severity |
   |---|---|---|
   | `NIGHT_PERSON` | person present anywhere between 22:00 and 05:00 | HIGH |
   | `LOITERING` | person dwell ≥ 30 s in one zone | MEDIUM (HIGH if night) |
   | `RESTRICTED_ZONE` | any person/vehicle in a restricted zone during restricted hours | HIGH |
   | `REPEAT_VEHICLE` | same vehicle track visits ≥ 2 times in a day | LOW |
   | `LOW_BATTERY` | drone battery < 20% | MEDIUM (HIGH < 10%) |
   | `ALTITUDE_BREACH` | altitude above 120 m or below 10 m | MEDIUM |

   Each rule has `id`, `enabled`, `params`, `recommendation` text. Recommendations are static strings per rule in MVP (e.g. "Dispatch patrol to main gate; review footage").
   - **Cooldown/dedup:** same `(rule_id, track_id, zone)` fires at most once per `cooldown_sec` (default 120). Required, otherwise tests flood.
3. `store.py`: SQLite schema and query API.
   - Tables: `frames`, `detections`, `events`, `alerts`, `tracks`, plus FTS5 table `frames_fts(description)`.
   - Indexes on `frames(ts)`, `detections(cls)`, `detections(track_id)`, `events(ts)`, `alerts(severity, ts)`.
   - Query functions (typed, return pydantic models):
     - `frames_between(t_start, t_end)`
     - `detections_by_class(cls, t_start=None, t_end=None)`
     - `events_by_object(cls, color=None, zone=None)`
     - `track_history(track_id)`
     - `alerts(severity=None, since=None)`
     - `search_frames(text)` (FTS5 keyword)
     - `summary_stats()` (counts per class, per zone, per hour, alert counts)
4. `pipeline.py`: `run(adapter, store)` = frames → detections → events → alerts → persisted. `scripts/build_index.py --source video|text --scenario ...` builds `data/analyst.db`.
5. Generate `data/analyst.db` from the video clip plus a second DB from each text scenario, commit the video DB for deploy.

### Test plan (`tests/`, agent writes, all must pass)
| Test | Asserts |
|---|---|
| `test_truck_logged_correctly` | blue truck at garage 12:00 → log string exactly `"Blue truck spotted at garage, 12:00."` |
| `test_midnight_person_alert` | person at 00:01 → `NIGHT_PERSON` HIGH raised |
| `test_no_alert_daytime_person` | same person at 12:00 → zero `NIGHT_PERSON` alerts |
| `test_loitering_fires_after_threshold` | person 45 s same zone → one `LOITERING`; 20 s → none |
| `test_loitering_deduped` | 300 s continuous → alert count within cooldown limit, not per frame |
| `test_repeat_vehicle` | truck leaves and returns → `reappeared` event, `visit_count == 2`, `REPEAT_VEHICLE` raised |
| `test_restricted_zone_night_only` | vehicle in garage 23:00 alerts; 12:00 does not |
| `test_low_battery_alert` | injected fault at 15% → MEDIUM; at 8% → HIGH |
| `test_altitude_breach` | 130 m → alert |
| `test_query_by_time` | `frames_between` returns only frames inside range, ordered |
| `test_query_by_object` | `events_by_object("truck")` returns only truck events |
| `test_track_memory_persists` | track context survives a gap < timeout; new ID after > timeout handled |
| `test_pipeline_idempotent` | running build twice does not duplicate rows |
| `test_empty_night_no_false_alert` | night scenario with zero people → zero alerts |

### Acceptance criteria
- `pytest -q` fully green, with output pasted.
- `python scripts/build_index.py --source text --scenario data/scenarios/night_loiter.json` prints a log list plus alert list matching expected strings.
- `python scripts/build_index.py --source video` produces `analyst.db`; agent prints `summary_stats()` and 3 sample queries ("all trucks", "frames 00:00 to 00:01", "HIGH alerts").
- DB size under 50 MB; thumbnails under 30 MB total.

### Phase 2 prompt to paste
> Read PROJECT_RULES.md and PROJECT_PLAN.md Phase 2. Phase 1 is merged. Write the Phase 2 test file first from the test table, show it to me, then implement events.py, rules.py, store.py and pipeline.py until all tests pass. Keep rules in YAML, no hardcoded thresholds. Paste final `pytest -q` output and the three sample queries.

---

## PHASE 3: Agent, dashboard, deploy, report assets (~5 h)

**Goal:** A public CPU-hosted app showing logs, alerts, indexed frames, a video summary and follow-up Q&A, plus the material for report and video.

### Deliverables
1. `llm.py`: single `complete(prompt, system)` function. Reads API key from env. If no key, raises `LLMUnavailable` and callers use fallbacks.
2. `agent.py`: tool-calling Q&A over the index. Tools (thin wrappers over `store.py`):
   - `get_alerts(severity, since)`
   - `query_events(cls, color, zone, t_start, t_end)`
   - `track_history(track_id)`
   - `search_frames(text)`
   - `list_objects()` (distinct classes/colors/counts)
   - Agent answers from tool results only; if tools return nothing it says "not seen in this video".
   - **Fallback without LLM:** keyword intent router (`what objects`, `how many`, `alerts`, `when did ... come back`, `show all <class>`) → direct store calls → templated sentence. App must remain useful with no key.
3. **Video summary:** one sentence. LLM path: feed `summary_stats()` + top events + alerts, ask for one sentence. Fallback: template, e.g. `"Over 90 s the drone saw 2 people and 3 vehicles; 1 truck returned twice and 1 HIGH loitering alert was raised at main gate."` Cache result in DB so it does not call the API per page load.
4. **Streamlit dashboard** (`app/streamlit_app.py`), reads only `analyst.db`:
   - Header: video summary sentence + KPI row (frames, objects, events, alerts by severity).
   - **Alerts** tab: severity-colored list, each with time, zone, recommendation, linked frame thumbnails.
   - **Event log** tab: filterable by class, color, zone, time range; shows the exact log strings.
   - **Frames** tab: time slider, thumbnail with bbox overlay, per-frame description, telemetry values, detections table.
   - **Ask** tab: chat box, 4 suggested questions as buttons ("What objects were in the video?", "Show all truck events", "Any alerts after midnight?", "When did the truck come back?").
   - **Scenario switcher:** replay the video DB or any text scenario DB (lets a reviewer see midnight/low-battery alerts instantly).
   - Clean styling: consistent palette, severity colors, no raw dataframes dumped without formatting.
5. **Deploy:** `requirements-app.txt` only (no torch). HF Spaces or Streamlit Cloud, public URL, committed `analyst.db` + thumbs. Test from a private/incognito window and phone.
6. **Report/video assets** (generated alongside, not extra features):
   - `docs/architecture.md` with a diagram (mermaid): source → adapter → perception → events → rules → SQLite → agent/dashboard.
   - `docs/scale.md`: short section on how this scales (multi-drone partitioning by `drone_id`, message queue between ingest and perception, edge perception + cloud reasoning, SQLite → Postgres + object storage, keyframe-only VLM later). Written as "next steps", not built.
   - `docs/results.md`: example frame descriptions, logs, alerts, Q&A transcripts, perception limitations and the 20-frame hand-check numbers from Phase 1.
   - `docs/ai_usage.md`: running log of what the agent wrote vs what Kishan changed. Seeded now, appended every phase.

### Acceptance criteria
- Cold start: `pip install -r requirements-app.txt && streamlit run app/streamlit_app.py` works on a clean venv.
- Agent verifies in the browser: all five tabs load, alerts tab shows a HIGH night alert, event log filter by `truck` returns only trucks, Ask tab answers the 4 suggested questions correctly vs ground truth from `store.py`. Save screenshots.
- Q&A with no API key still answers all 4 suggested questions (fallback path).
- Tests: add `test_agent_fallback.py` (intent routing returns correct counts) and `test_summary_fallback.py`. Full `pytest -q` green.
- Deployed URL opens in incognito and loads under 10 s.

### Phase 3 prompt to paste
> Read PROJECT_RULES.md and PROJECT_PLAN.md Phase 3. Phases 1 and 2 are merged and tests pass. Build the agent with a no-API-key fallback first, then the Streamlit dashboard reading only analyst.db, then deploy prep with requirements-app.txt. Use the browser to verify each tab and the four suggested questions, and save screenshots. Update docs/ai_usage.md. Do not add features outside the plan.

---

## Cross-phase rules for the agent
- Always: plan first, wait for approval, then implement. Small commits per deliverable.
- Never: add cherry-on-top features, GPU code, or heavy deps to `requirements-app.txt`.
- Each phase end: paste real command output (tests, timings), not summaries.
- If a decision is ambiguous, ask a short question instead of guessing.

## Kishan's own checklist (for the 20% process part of the video and the report)
- Save your first prompt and the prompts above untouched; note what you edited and why.
- Hand-check 20 frames of detector output (Phase 1) and write down misses.
- After each phase, explain one component in your own words (for round 2).
- Keep screen recording on from the start.

## Out of scope until after MVP (listed only so nobody sneaks them in)
VLM captions, semantic/vector search, map overlay, severity scoring by LLM, natural-language rules, pattern-of-life baseline, fine-tuned detector, GPU/TensorRT.
