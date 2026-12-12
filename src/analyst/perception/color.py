"""HSV dominant color and median RGB extraction for vehicle bounding boxes."""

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
    if s < 65 and v >= 185:
        return "white"
    if s < 65:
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


def extract_vehicle_color_rgb(
    frame_bgr: np.ndarray,
    bbox: Sequence[float],
) -> tuple[str, tuple[int, int, int]]:
    """Return `(color_name, (R, G, B))` for a vehicle bbox crop using OpenCV."""
    if frame_bgr.size == 0 or len(bbox) != 4:
        return "other", (0, 0, 0)

    h_img, w_img = frame_bgr.shape[:2]
    x1 = max(0, min(w_img, int(round(bbox[0]))))
    y1 = max(0, min(h_img, int(round(bbox[1]))))
    x2 = max(0, min(w_img, int(round(bbox[2]))))
    y2 = max(0, min(h_img, int(round(bbox[3]))))
    if x2 <= x1 or y2 <= y1:
        return "other", (0, 0, 0)

    # Focus on the center 60% when large enough to reduce background pavement bleed.
    bw = x2 - x1
    bh = y2 - y1
    if bw >= 10 and bh >= 10:
        dx = int(bw * 0.2)
        dy = int(bh * 0.2)
        x1, x2 = x1 + dx, max(x1 + dx + 1, x2 - dx)
        y1, y2 = y1 + dy, max(y1 + dy + 1, y2 - dy)

    crop_bgr = frame_bgr[y1:y2, x1:x2]
    if crop_bgr.size == 0:
        return "other", (0, 0, 0)

    if crop_bgr.shape[0] * crop_bgr.shape[1] > 1600:
        crop_bgr = cv2.resize(crop_bgr, (40, 40), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hsv_pixels = hsv.reshape(-1, 3)
    bgr_pixels = crop_bgr.reshape(-1, 3)

    labels = [
        classify_hsv_pixel(int(px[0]), int(px[1]), int(px[2]))
        for px in hsv_pixels
    ]
    if not labels:
        return "other", (0, 0, 0)

    dominant_color = Counter(labels).most_common(1)[0][0]
    matching_bgr = np.array(
        [bgr_pixels[i] for i, lbl in enumerate(labels) if lbl == dominant_color],
        dtype=np.float32,
    )
    if matching_bgr.size == 0:
        matching_bgr = bgr_pixels.astype(np.float32)

    med_b, med_g, med_r = np.median(matching_bgr, axis=0)
    rgb = (
        int(max(0, min(255, round(float(med_r))))),
        int(max(0, min(255, round(float(med_g))))),
        int(max(0, min(255, round(float(med_b))))),
    )
    return dominant_color, rgb


def classify_vehicle_color(frame_bgr: np.ndarray, bbox: Sequence[float]) -> str:
    """Estimate dominant color name of a vehicle bbox crop using OpenCV HSV."""
    color_name, _ = extract_vehicle_color_rgb(frame_bgr, bbox)
    return color_name
