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

- **Clip:** `data/video/clip.mp4` (89.2 s, 1280x720 H.264, transcoded from original 4K WebM)
- **Original Title:** *Aerial views at night of Cork Container Terminal (CCT) in Ringaskiddy, County Cork, Ireland* (night-time drone patrol over loading dock, gatehouse, and vehicle parking bays)
- **Author:** FILMING CORK (Wikimedia Commons)
- **Source URL:** https://commons.wikimedia.org/wiki/File:Aerial_views_at_night_of_Cork_Container_Terminal_(CCT)_in_Ringaskiddy,_County_Cork,_Ireland.webm
- **License:** CC BY 3.0 (https://creativecommons.org/licenses/by/3.0)

## Known Honest Perception Limitations

- Standard COCO-pretrained `yolov8n` (`imgsz=640`, `conf=0.18`, CPU) with tuned 5-fps ByteTrack (`config/bytetrack.yaml`) detects trucks, cars, buses, and occasional persons during night-time aerial patrols, while low-light shadows and high-altitude container-yard segments still cause missed detections on dark parked vehicles and distant personnel.
- Furthermore, static 2D normalized polygons in `config/zones.yaml` do not move with the drone's camera pan (full map/homography projection is out of scope for MVP).
