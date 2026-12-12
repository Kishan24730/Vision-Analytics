"""Measured evaluation CLI comparing baseline detector vs upgrade on hand-labeled eval/labels.csv."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import cv2
import numpy as np
import yaml

from analyst.eval_metrics import (
    MissingLabelsError,
    evaluate_predictions,
    format_results_markdown,
    load_ground_truth_csv,
)
from analyst.events import EventTracker
from analyst.perception.zones import assign_zone, load_zones
from analyst.rules import RuleEngine
from analyst.schemas import Detection, Frame, Telemetry


def _sahi_2x2_predict(detector, frame_bgr: np.ndarray, zones, fid: int, target_classes: dict, conf_thr: float = 0.20) -> list[Detection]:
    """Run 2x2 overlapping tiled inference (SAHI-style) on CPU to improve small-object recall."""
    h, w = frame_bgr.shape[:2]
    mw, mh = int(w * 0.58), int(h * 0.58)
    tiles = [
        (0, 0, mw, mh),
        (w - mw, 0, w, mh),
        (0, h - mh, mw, h),
        (w - mw, h - mh, w, h),
    ]
    raw_boxes: list[tuple[str, float, list[float]]] = []
    for tx1, ty1, tx2, ty2 in tiles:
        crop = frame_bgr[ty1:ty2, tx1:tx2]
        res = detector._model.predict(crop, imgsz=640, conf=conf_thr, classes=list(target_classes.keys()), device="cpu", verbose=False)
        if not res or res[0].boxes is None:
            continue
        boxes = res[0].boxes
        xyxy = boxes.xyxy.cpu().tolist()
        confs = boxes.conf.cpu().tolist()
        clss = boxes.cls.cpu().tolist()
        for idx, (bx1, by1, bx2, by2) in enumerate(xyxy):
            cls_name = target_classes.get(int(clss[idx]))
            if cls_name is None:
                continue
            raw_boxes.append((cls_name, float(confs[idx]), [bx1 + tx1, by1 + ty1, bx2 + tx1, by2 + ty1]))

    # Simple class-wise NMS across tile overlaps.
    raw_boxes.sort(key=lambda item: item[1], reverse=True)
    kept: list[Detection] = []
    for i, (cls_name, conf, box) in enumerate(raw_boxes):
        suppressed = False
        for k in kept:
            if k.cls != cls_name:
                continue
            ax1, ay1, ax2, ay2 = box
            bx1, by1, bx2, by2 = k.bbox
            inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
            area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
            if area > 0 and (inter / area) > 0.45:
                suppressed = True
                break
        if not suppressed:
            zname = assign_zone(box, zones, frame_width=w, frame_height=h)
            kept.append(
                Detection(
                    frame_id=fid,
                    track_id=i + 1,
                    cls=cls_name,  # type: ignore[arg-type]
                    conf=conf,
                    bbox=box,
                    zone=zname,
                )
            )
    return kept


def run_eval(
    *,
    labels_path: Path,
    db_path: Path,
    video_path: Path,
    zones_path: Path,
    rules_path: Path,
    scenario_path: Path,
    upgrade_mode: str,
    out_md: Path,
    out_json: Path,
) -> dict[str, object]:
    """Run measured evaluation against real hand-labeled eval/labels.csv."""
    gt_boxes, gt_alerts, labeled_fids = load_ground_truth_csv(labels_path)
    from analyst.perception.detector import TARGET_CLASSES, Detector

    zones = load_zones(zones_path)
    scen_cfg = yaml.safe_load(scenario_path.read_text(encoding="utf-8")) or {}
    stride_fps = float(scen_cfg.get("stride_fps", 5.0))

    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        db_frames = {int(r["frame_id"]): r for r in conn.execute("SELECT * FROM frames").fetchall()}
        db_dets_rows = conn.execute("SELECT frame_id, cls, conf, bbox_json FROM detections").fetchall()
        db_alert_rows = conn.execute("SELECT rule_id, frame_ids_json FROM alerts").fetchall()

    base_preds: dict[int, list[dict[str, object]]] = {}
    for dr in db_dets_rows:
        base_preds.setdefault(int(dr["frame_id"]), []).append(
            {"cls": str(dr["cls"]), "conf": float(dr["conf"]), "bbox": json.loads(str(dr["bbox_json"]))}
        )
    base_alerts: dict[int, set[str]] = {}
    for ar in db_alert_rows:
        for fid in json.loads(str(ar["frame_ids_json"])):
            base_alerts.setdefault(int(fid), set()).add(str(ar["rule_id"]))

    # Time baseline yolov8n & upgrade detector on the exact labeled video frames on CPU.
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(native_fps / max(stride_fps, 0.1))))

    sampled_images: dict[int, np.ndarray] = {}
    target_set = set(labeled_fids)
    raw_idx = 0
    proc_idx = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if raw_idx % step == 0:
                if proc_idx in target_set:
                    sampled_images[proc_idx] = frame_bgr
                    if len(sampled_images) == len(target_set):
                        break
                proc_idx += 1
            raw_idx += 1
    finally:
        cap.release()

    base_det = Detector(model_name="yolov8n.pt", imgsz=640, conf=0.20)
    t0 = time.perf_counter()
    for fid in labeled_fids:
        img = sampled_images.get(fid)
        if img is not None:
            base_det._model.predict(img, imgsz=640, conf=0.20, classes=list(TARGET_CLASSES.keys()), device="cpu", verbose=False)
    base_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(sampled_images))

    up_det = Detector(model_name=("yolov8s.pt" if upgrade_mode == "yolov8s" else "yolov8n.pt"), imgsz=640, conf=0.20)
    up_preds: dict[int, list[dict[str, object]]] = {}
    up_alerts: dict[int, set[str]] = {}
    tracker = EventTracker()
    engine = RuleEngine(rules_path=rules_path, zones_path=zones_path)

    t1 = time.perf_counter()
    for fid in labeled_fids:
        img = sampled_images.get(fid)
        if img is None:
            continue
        if upgrade_mode == "yolov8s":
            res = up_det._model.predict(img, imgsz=640, conf=0.20, classes=list(TARGET_CLASSES.keys()), device="cpu", verbose=False)
            dets: list[Detection] = []
            if res and res[0].boxes is not None:
                h_img, w_img = img.shape[:2]
                boxes = res[0].boxes
                xyxy = boxes.xyxy.cpu().tolist()
                confs = boxes.conf.cpu().tolist()
                clss = boxes.cls.cpu().tolist()
                for idx, box in enumerate(xyxy):
                    cname = TARGET_CLASSES.get(int(clss[idx]))
                    if cname:
                        dets.append(Detection(frame_id=fid, track_id=idx + 1, cls=cname, conf=float(confs[idx]), bbox=box, zone=assign_zone(box, zones, frame_width=w_img, frame_height=h_img)))  # type: ignore[arg-type]
        else:
            dets = _sahi_2x2_predict(up_det, img, zones, fid, TARGET_CLASSES)

        up_preds[fid] = [{"cls": d.cls, "conf": d.conf, "bbox": d.bbox} for d in dets]
        if fid in db_frames:
            fr_row = db_frames[fid]
            fr = Frame(
                frame_id=fid,
                ts=datetime.fromisoformat(str(fr_row["ts"])),
                t_sec=float(fr_row["t_sec"]),
                telemetry=Telemetry.model_validate_json(str(fr_row["telemetry_json"])),
                source="video",
            )
            evts = tracker.process_frame(fr, dets)
            als = engine.evaluate(fr, dets, evts, tracker.track_states())
            for a in als:
                up_alerts.setdefault(fid, set()).add(a.rule_id)
    up_ms = ((time.perf_counter() - t1) * 1000.0) / max(1, len(sampled_images))

    baseline_metrics = evaluate_predictions(labeled_fids, gt_boxes, base_preds, gt_alerts, base_alerts, ms_per_frame=base_ms)
    upgrade_metrics = evaluate_predictions(labeled_fids, gt_boxes, up_preds, gt_alerts, up_alerts, ms_per_frame=up_ms)
    up_name = "yolov8s (640)" if upgrade_mode == "yolov8s" else "sahi_2x2_yolov8n"

    md = format_results_markdown(baseline_metrics, upgrade_metrics, baseline_name="yolov8n (640)", upgrade_name=up_name)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    payload = {
        "baseline_name": "yolov8n (640)",
        "upgrade_name": up_name,
        "baseline": baseline_metrics,
        "upgrade": upgrade_metrics,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate baseline vs upgrade detector on eval/labels.csv")
    parser.add_argument("--labels", type=Path, default=Path("eval/labels.csv"))
    parser.add_argument("--db", type=Path, default=Path("data/analyst.db"))
    parser.add_argument("--video", type=Path, default=Path("data/video/clip.mp4"))
    parser.add_argument("--zones", type=Path, default=Path("config/zones.yaml"))
    parser.add_argument("--rules", type=Path, default=Path("config/rules.yaml"))
    parser.add_argument("--scenario", type=Path, default=Path("config/scenario.yaml"))
    parser.add_argument("--upgrade", choices=["sahi", "yolov8s"], default="sahi")
    parser.add_argument("--out-md", type=Path, default=Path("eval/results.md"))
    parser.add_argument("--out-json", type=Path, default=Path("eval/metrics.json"))
    args = parser.parse_args()
    try:
        res = run_eval(
            labels_path=args.labels,
            db_path=args.db,
            video_path=args.video,
            zones_path=args.zones,
            rules_path=args.rules,
            scenario_path=args.scenario,
            upgrade_mode=args.upgrade,
            out_md=args.out_md,
            out_json=args.out_json,
        )
        print(json.dumps(res, indent=2))
    except MissingLabelsError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
