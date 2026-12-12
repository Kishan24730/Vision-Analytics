# Drone Security Analyst Agent (CPU-Only MVP)

CPU-only drone security analyst pipeline built for the FlytBase Agentic AI Engineer assignment.

## Quickstart (Auto-Bootstrap Runner)

`run.py` uses Python's standard library only. It checks whether required dependencies are installed in the active Python or `.venv/`; if missing, it creates `.venv/`, installs the matching requirements (`requirements-pipeline.txt` or `requirements-app.txt`), and runs the requested command:

```bash
# Run full test suite (Phase 1 + Phase 2)
python run.py test -q

# Inspect text scenario adapter
python run.py text data/scenarios/repeat_truck.json

# Run CPU YOLOv8n + ByteTrack video inspection and save 5 debug frames
python run.py dump

# Build SQLite + FTS5 index from video or text scenario
python run.py build --source video
python run.py build --source text --scenario data/scenarios/night_loiter.json
```

## Video Source & License

- **Clip:** `data/video/clip.mp4` (60.6 s, 1280x720 H.264, transcoded from original 1920x1080 WebM)
- **Original Title:** *Distribuidor Vial San Antonio* (oblique aerial drone footage of highway overpass traffic in Mexico City)
- **Author:** ProtoplasmaKid (Wikimedia Commons)
- **Source URL:** https://commons.wikimedia.org/wiki/File:Distribuidor_Vial_San_Antonio.webm
- **License:** CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0)

## Known Honest Perception Limitations

- Standard COCO-pretrained `yolov8n` (`imgsz=640`, `conf=0.18`, CPU) with tuned 5-fps ByteTrack (`config/bytetrack.yaml`) reliably tracks foreground/midground vehicles at an oblique drone FOV, while still missing small distant vehicles on the upper overpass (~10-15 px) and occasional motorcycles/vehicles under tree shadow.
- **20-frame hand-check (`frame_id` 0, 15, 30, ..., 285 at 3.0 s intervals across `clip.mp4`):**
  - **18 / 20 frames** produced tracked detections (**62 total detections** across the 20 sampled frames; up to 7 simultaneous tracks per frame).
  - **2 / 20 frames** (`frame_id` 45 and 255) returned 0 tracked detections when the foreground ramps briefly cleared while distant background vehicles remained too small for `imgsz=640`.
  - **Takeaway:** Switching from a nadir top-down clip to an oblique aerial FOV and tuning ByteTrack `match_thresh=0.95` for 5 fps stride raised tracked detections from 183 to 967 (`305.61 ms/frame` on CPU), while production deployment for far-field targets would add VisDrone-fine-tuned weights or tiled inference (SAHI) — out of scope for this MVP.
