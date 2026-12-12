# Drone Security Analyst Agent (CPU-Only MVP)

CPU-only drone security analyst pipeline built for the FlytBase Agentic AI Engineer assignment.

## Quickstart (Auto-Bootstrap Runner)

`run.py` uses Python's standard library only. It checks whether required dependencies are installed in the active Python or `.venv/`; if missing, it creates `.venv/`, installs the matching requirements (`requirements-pipeline.txt` or `requirements-app.txt`), and runs the requested command:

```bash
# Run Phase 1 unit tests
python run.py test -v tests/test_schemas.py tests/test_text_adapter.py tests/test_zones.py tests/test_color.py

# Inspect text scenario adapter
python run.py text data/scenarios/repeat_truck.json

# Run CPU YOLOv8n + ByteTrack video inspection and save 5 debug frames
python run.py dump
```

## Video Source & License

- **Clip:** `data/video/clip.mp4` (60.6 s, 1280×720 H.264, transcoded from original 1920×1080 WebM)
- **Original Title:** *Cruce de Eje 3 y Avenida Cuauhtémoc* (drone aerial footage of intersection traffic & pedestrians in Mexico City)
- **Author:** ProtoplasmaKid (Wikimedia Commons)
- **Source URL:** https://commons.wikimedia.org/wiki/File:Cruce_de_Eje_3_y_Avenida_Cuauhtemoc.webm
- **License:** CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0)

## Known Honest Perception Limitations

- Standard COCO-pretrained `yolov8n` (`imgsz=640`, CPU) is trained mostly on eye-level/oblique views and severely under-detects small nadir top-down objects from aerial drone altitude (~20-40 px cars, <15 px pedestrians).
- **20-frame hand-check (`frame_id` 0, 15, 30, ..., 285 at 3.0 s intervals across `clip.mp4`):**
  - Every frame in the intersection scene contains ~30+ visible vehicles and pedestrians.
  - `yolov8n` produced **0 detections in 10 of 20 frames** and only **1-2 detections/frame in the remaining 10 frames** (13 total detections across 20 frames; confidence `0.27-0.58`).
  - Missed objects: ~25-35 top-down cars, vans, and crosswalk pedestrians per frame were missed.
  - Observed errors on the 5 saved debug frames (`data/debug/`): frame 0 correctly boxed the articulated bus (`#2 bus @garage`, `conf=0.32`) though surrounding asphalt skewed its HSV crop to `black`; a static rooftop structure at the bottom-left corner repeatedly caused false-positive `car`/`truck`/`person` detections (`#1`, `#37`, `#234`, `#255`, `#399`).
  - **Takeaway:** Offline precomputation + deterministic downstream pipeline works cleanly on CPU (`171.61 ms/frame`), while production aerial deployment would require VisDrone-fine-tuned weights or tiled inference (SAHI) — out of scope for this MVP.
