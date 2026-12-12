# Scaling Next Steps (Post-MVP Architecture)

These items are intentionally **not built** in the CPU-only MVP, and outline how the system scales to a production multi-drone fleet:

1. **Multi-Drone Partitioning (`drone_id`):** Partition all frames, tracks, events, and alerts by `(site_id, drone_id)` so per-track state machines run independently per airframe without cross-drone ID collisions.
2. **Ingest-to-Perception Queue:** Decouple live RTSP/WebRTC drone video ingest from inference workers using a message queue (e.g., Kafka / Redis Streams / SQS) so frame bursts buffer cleanly without dropping telemetry.
3. **Edge Perception + Cloud Reasoning:** Run lightweight quantized detection/tracking (ONNX/TensorRT or Hailo/Jetson) onboard the drone or dock edge box, streaming compact metadata + keyframe thumbnails to cloud storage while keeping rule evaluation and Q&A centralized.
4. **Storage Migration (SQLite → Postgres + Object Storage):** Replace single-file SQLite with PostgreSQL (with `pg_trgm` / full-text indexes and time-partitioned tables) and move `data/thumbs/` to S3/GCS with signed URLs.
5. **Keyframe-Only VLM Enrichment:** Trigger a Vision-Language Model asynchronously *only* on alert keyframes (`HIGH` severity or novel tracks) rather than every frame, keeping inference cost bounded while adding rich scene context.
