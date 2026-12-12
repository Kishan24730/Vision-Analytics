"""HSV dominant color classification for vehicle bounding boxes."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import cv2
import numpy as np

COLOR_NAMES: tuple[str, ...] = (
    "black",
    "white",
    "gray",
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "other",
)
VEHICLE_CLASSES: frozenset[str] = frozenset({"car", "truck", "bus", "motorcycle", "bicycle"})


def classify_hsv_pixel(h: int, s: int, v: int) -> str:
    """Map an OpenCV HSV pixel (H:0-179, S:0-255, V:0-255) to a color bucket."""
    if v < 45:
        return "black"
    if s < 40 and v >= 200:
        return "white"
    if s < 55:
        return "gray"
    if h <= 8 or h >= 165:
        return "red"
    if h <= 20:
        return "orange"
    if h <= 34:
        return "yellow"
    if h <= 85:
        return "green"
    if h <= 130:
        return "blue"
    return "other"


def classify_vehicle_color(frame_bgr: np.ndarray, bbox: Sequence[float]) -> str:
    """Estimate dominant color of a vehicle bbox crop using OpenCV HSV."""
    if frame_bgr.size == 0 or len(bbox) != 4:
        return "other"

    h_img, w_img = frame_bgr.shape[:2]
    x1 = max(0, min(w_img, int(round(bbox[0]))))
    y1 = max(0, min(h_img, int(round(bbox[1]))))
    x2 = max(0, min(w_img, int(round(bbox[2]))))
    y2 = max(0, min(h_img, int(round(bbox[3]))))
    if x2 <= x1 or y2 <= y1:
        return "other"

    # Focus on the center 60% when large enough to reduce background pavement bleed.
    bw = x2 - x1
    bh = y2 - y1
    if bw >= 10 and bh >= 10:
        dx = int(bw * 0.2)
        dy = int(bh * 0.2)
        x1, x2 = x1 + dx, max(x1 + dx + 1, x2 - dx)
        y1, y2 = y1 + dy, max(y1 + dy + 1, y2 - dy)

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return "other"

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Downsample large crops for fast CPU classification.
    if hsv.shape[0] * hsv.shape[1] > 1600:
        hsv = cv2.resize(hsv, (40, 40), interpolation=cv2.INTER_AREA)

    pixels = hsv.reshape(-1, 3)
    counts = Counter(
        classify_hsv_pixel(int(px[0]), int(px[1]), int(px[2]))
        for px in pixels
    )
    if not counts:
        return "other"
    return counts.most_common(1)[0][0]
