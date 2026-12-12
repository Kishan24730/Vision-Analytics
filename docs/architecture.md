# Architecture

The Drone Security Analyst Agent separates **offline CPU perception/indexing** from the **lightweight serving dashboard**, keeping both `TextAdapter` and `VideoAdapter` strictly source-agnostic downstream of `Frame` + `Detection`.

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

## Key Design Decisions
- **CPU-Only Precomputation:** Heavy inference (`torch`, `ultralytics`, `opencv-python`) runs offline via `scripts/build_index.py` and writes to SQLite + compact JPEG keyframes (`data/thumbs/`).
- **Zero-ML Serving Layer:** `requirements-app.txt` excludes `torch` and `ultralytics`. `app/streamlit_app.py` reads only SQLite + YAML + JPEGs.
- **Deterministic First:** Events, rules, FTS5 search, and Q&A fallback execute deterministically without requiring an external LLM API key.
