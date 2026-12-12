# Results & Observed Outputs

## Dataset & Runtime Summary
- **Video Clip:** *Aerial views at night of Cork Container Terminal (CCT)* (`89.2 s`, 1280×720 H.264, CC BY 3.0)
- **CPU Performance (`dump_video.py`):** `447` sampled frames (~5 fps stride) processed in `125.03 s` (**279.71 ms/frame** on CPU).
- **Detections & Tracks:** `29` unique tracks (`14` cars, `8` trucks, `4` buses, `3` persons), `285` total detections (`128` trucks, `130` cars, `16` buses, `11` persons).
- **Index & Assets Size:** `data/analyst.db` = **0.61 MB** (< 50 MB), `data/thumbs/` (`127` JPEGs) = **7.22 MB** (< 30 MB).

## Example Frame Descriptions & RGB Event Logs
- `"Gray truck (RGB 159, 148, 127) passed at main gate, 23:58:03."`
- `"Red bus (RGB 83, 33, 27) passed at dock, 23:58:25."`
- `"White car (RGB 255, 255, 255) passed at main gate, 23:58:39."`
- `"White truck (RGB 248, 247, 246) passed at main gate, 23:58:39."`

## Example Alerts (`data/analyst.db` & Text Scenarios)
- `[HIGH] (RESTRICTED_ZONE)` `Truck in restricted zone at dock, 23:58.`
- `[HIGH] (NIGHT_PERSON)` `Person detected at night at main gate, 23:58.`
- `[HIGH] (LOITERING)` `Person loitering at main gate, 00:01.` *(from `night_loiter.db`)*
- `[LOW] (REPEAT_VEHICLE)` `Truck revisited at main gate, 12:00.` *(from `repeat_truck.db`)*

## Grounded Q&A Transcripts (No-API-Key Fallback)
- **Q:** *"What objects were in the video?"* (`repeat_truck.db`) -> `"Tracked 2 object(s): 1 truck(s), 1 car(s)."` (`list_objects`)
- **Q:** *"Show all truck events"* (`repeat_truck.db`) -> `"Found 4 event(s): Blue truck spotted at garage, 12:00.; ..."` (`query_events`)
- **Q:** *"Any alerts after midnight?"* (`night_loiter.db`) -> `"Found 2 alert(s): [HIGH] Person detected at night at main gate, 00:01.; [HIGH] Person loitering at main gate, 00:01."` (`get_alerts`)
- **Q:** *"When did the truck come back?"* (`repeat_truck.db`) -> `"The truck came back at: 2026-12-12T12:00:45 (Blue truck reappeared at main gate, 12:00.)."` (`query_events`)

## Honest Perception Limitations
- Low-light shadows and high-altitude container-yard segments still cause missed detections on dark parked vehicles and distant personnel under COCO `yolov8n` (`imgsz=640`, `conf=0.18`).
- Static 2D normalized polygons in `config/zones.yaml` do not compensate for drone camera pan (world-coordinate homography is out of scope for MVP).
