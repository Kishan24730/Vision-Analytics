"""CPU-only YOLOv8n + ByteTrack object detector wrapper."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

import numpy as np

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parents[3] / ".cache" / "ultralytics"),
)
from ultralytics import YOLO

from analyst.schemas import Detection, ObjectClass

TARGET_CLASSES: Final[dict[int, ObjectClass]] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


_DEFAULT_BYTETRACK = Path(__file__).resolve().parents[3] / "config" / "bytetrack.yaml"


class Detector:
    """Runs YOLOv8n with ByteTrack tracking strictly on CPU."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        imgsz: int = 640,
        conf: float = 0.18,
        tracker: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.imgsz = imgsz
        self.conf = conf
        self.tracker = tracker or (
            str(_DEFAULT_BYTETRACK) if _DEFAULT_BYTETRACK.exists() else "bytetrack.yaml"
        )
        self._model = YOLO(model_name)

    def track_frame(self, frame_bgr: np.ndarray, frame_id: int) -> list[Detection]:
        """Run CPU detection + tracking on a single BGR frame."""
        results = self._model.track(
            source=frame_bgr,
            persist=True,
            tracker=self.tracker,
            imgsz=self.imgsz,
            conf=self.conf,
            classes=list(TARGET_CLASSES.keys()),
            device="cpu",
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return []

        xyxy_list = boxes.xyxy.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        id_list = boxes.id.cpu().tolist()

        detections: list[Detection] = []
        for bbox, cls_idx, conf_val, track_val in zip(xyxy_list, cls_list, conf_list, id_list):
            mapped_cls = TARGET_CLASSES.get(int(cls_idx))
            if mapped_cls is None:
                continue
            x1, y1, x2, y2 = [max(0.0, float(v)) for v in bbox]
            if x2 < x1 or y2 < y1:
                continue
            detections.append(
                Detection(
                    frame_id=frame_id,
                    track_id=int(track_val),
                    cls=mapped_cls,
                    conf=min(1.0, max(0.0, float(conf_val))),
                    bbox=[x1, y1, x2, y2],
                    zone=None,
                    color=None,
                )
            )
        return detections
