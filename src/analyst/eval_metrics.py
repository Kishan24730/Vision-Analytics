"""Deterministic evaluation metrics for per-class detections, alerts, and CPU latency deltas."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

EXPECTED_CSV_HEADER = "frame_id,cls,x1,y1,x2,y2,expected_alert_rule"


class MissingLabelsError(FileNotFoundError):
    """Raised when ground-truth labels.csv has not been provided yet."""


def load_ground_truth_csv(
    labels_path: str | Path,
) -> tuple[dict[int, list[dict[str, object]]], dict[int, set[str]], list[int]]:
    """Load hand-labeled frame annotations from CSV without ever fabricating labels."""
    path = Path(labels_path)
    if not path.exists():
        raise MissingLabelsError(
            f"Ground-truth labels file not found: '{path}'. "
            f"Hand-label ~50 frames using CSV columns '{EXPECTED_CSV_HEADER}' and re-run."
        )

    gt_boxes: dict[int, list[dict[str, object]]] = defaultdict(list)
    gt_alerts: dict[int, set[str]] = defaultdict(set)
    labeled_frames: set[int] = set()

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "frame_id" not in reader.fieldnames:
            raise ValueError(f"Invalid CSV header in '{path}'. Expected: {EXPECTED_CSV_HEADER}")
        for row in reader:
            fid_raw = (row.get("frame_id") or "").strip()
            if not fid_raw:
                continue
            fid = int(fid_raw)
            labeled_frames.add(fid)

            cls_name = (row.get("cls") or "").strip().lower()
            if cls_name and cls_name not in {"none", "-"}:
                x1 = float((row.get("x1") or "0").strip() or 0.0)
                y1 = float((row.get("y1") or "0").strip() or 0.0)
                x2 = float((row.get("x2") or "0").strip() or 0.0)
                y2 = float((row.get("y2") or "0").strip() or 0.0)
                gt_boxes[fid].append({"cls": cls_name, "bbox": [x1, y1, x2, y2]})

            rule = (row.get("expected_alert_rule") or "").strip().upper()
            if rule and rule not in {"NONE", "-"}:
                gt_alerts[fid].add(rule)

    if not labeled_frames:
        raise ValueError(f"Ground-truth file '{path}' contains zero labeled frame rows.")
    return dict(gt_boxes), dict(gt_alerts), sorted(labeled_frames)


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute intersection-over-union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _prf(tp: int, fp: int, fn: int) -> dict[str, object]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def evaluate_predictions(
    labeled_frames: list[int],
    gt_boxes_by_frame: dict[int, list[dict[str, object]]],
    pred_boxes_by_frame: dict[int, list[dict[str, object]]],
    gt_alerts_by_frame: dict[int, set[str]],
    pred_alerts_by_frame: dict[int, set[str]],
    *,
    iou_threshold: float = 0.4,
    ms_per_frame: float = 0.0,
) -> dict[str, object]:
    """Compute per-class detection P/R and alert P/R across labeled frames."""
    classes: set[str] = set()
    for fid in labeled_frames:
        for b in gt_boxes_by_frame.get(fid, []):
            classes.add(str(b["cls"]))
        for b in pred_boxes_by_frame.get(fid, []):
            classes.add(str(b["cls"]))

    counts_cls: dict[str, list[int]] = {c: [0, 0, 0] for c in sorted(classes)}  # tp, fp, fn
    for fid in labeled_frames:
        gts = gt_boxes_by_frame.get(fid, [])
        preds = pred_boxes_by_frame.get(fid, [])
        for cls_name in classes:
            gt_cls = [b["bbox"] for b in gts if b["cls"] == cls_name]  # type: ignore[index]
            pr_cls = sorted(
                [b for b in preds if b["cls"] == cls_name],
                key=lambda b: float(b.get("conf", 1.0)),  # type: ignore[arg-type]
                reverse=True,
            )
            matched_gt: set[int] = set()
            tp = 0
            fp = 0
            for pred in pr_cls:
                pbox: list[float] = pred["bbox"]  # type: ignore[assignment]
                best_idx = -1
                best_iou = -1.0
                for idx, gbox in enumerate(gt_cls):
                    if idx in matched_gt:
                        continue
                    # Support box-less class annotations [0,0,0,0] as frame-level class match.
                    if gbox == [0.0, 0.0, 0.0, 0.0]:
                        iou = 1.0
                    else:
                        iou = compute_iou(pbox, gbox)  # type: ignore[arg-type]
                    if iou >= iou_threshold and iou > best_iou:
                        best_iou = iou
                        best_idx = idx
                if best_idx >= 0:
                    matched_gt.add(best_idx)
                    tp += 1
                else:
                    fp += 1
            fn = len(gt_cls) - len(matched_gt)
            counts_cls[cls_name][0] += tp
            counts_cls[cls_name][1] += fp
            counts_cls[cls_name][2] += fn

    per_class = {c: _prf(tp, fp, fn) for c, (tp, fp, fn) in counts_cls.items()}
    tot_tp = sum(v[0] for v in counts_cls.values())
    tot_fp = sum(v[1] for v in counts_cls.values())
    tot_fn = sum(v[2] for v in counts_cls.values())
    overall_det = _prf(tot_tp, tot_fp, tot_fn)

    # Alert precision/recall across labeled frames (by (frame_id, rule_id)).
    al_tp = 0
    al_fp = 0
    al_fn = 0
    for fid in labeled_frames:
        g_set = gt_alerts_by_frame.get(fid, set())
        p_set = pred_alerts_by_frame.get(fid, set())
        al_tp += len(g_set & p_set)
        al_fp += len(p_set - g_set)
        al_fn += len(g_set - p_set)
    alert_summary = _prf(al_tp, al_fp, al_fn)

    return {
        "labeled_frames": len(labeled_frames),
        "ms_per_frame": round(ms_per_frame, 2),
        "per_class": per_class,
        "overall_detection": overall_det,
        "alerts": alert_summary,
    }


def format_results_markdown(
    baseline_metrics: dict[str, object],
    upgrade_metrics: dict[str, object] | None = None,
    *,
    baseline_name: str = "yolov8n (640)",
    upgrade_name: str = "sahi_2x2_yolov8n",
) -> str:
    """Format benchmark tables and CPU latency deltas as Markdown."""
    lines: list[str] = [
        "# Measured Detection & Alert Evaluation",
        "",
        f"- **Evaluated frames:** {baseline_metrics['labeled_frames']}",
        f"- **Baseline:** `{baseline_name}` ({baseline_metrics['ms_per_frame']} ms/frame on CPU)",
    ]
    if upgrade_metrics is not None:
        base_ms = float(baseline_metrics["ms_per_frame"])  # type: ignore[arg-type]
        up_ms = float(upgrade_metrics["ms_per_frame"])  # type: ignore[arg-type]
        delta_ms = round(up_ms - base_ms, 2)
        lines.append(
            f"- **Upgrade:** `{upgrade_name}` ({up_ms} ms/frame on CPU, delta: `{delta_ms:+.2f} ms/frame`)"
        )

    lines.extend(["", "## Per-Class Detection Metrics (Baseline)", "", "| Class | Precision | Recall | F1 | TP / FP / FN |", "|---|---|---|---|---|"])
    per_cls: dict[str, dict[str, object]] = baseline_metrics["per_class"]  # type: ignore[assignment]
    for cls_name, m in per_cls.items():
        lines.append(
            f"| {cls_name} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['tp']} / {m['fp']} / {m['fn']} |"
        )

    ov_b: dict[str, object] = baseline_metrics["overall_detection"]  # type: ignore[assignment]
    al_b: dict[str, object] = baseline_metrics["alerts"]  # type: ignore[assignment]
    lines.extend(
        [
            "",
            "## Overall & Alert Comparison",
            "",
            "| Model | Det Precision | Det Recall | Alert Precision | Alert Recall | CPU ms/frame |",
            "|---|---|---|---|---|---|",
            f"| {baseline_name} | {ov_b['precision']:.3f} | {ov_b['recall']:.3f} | {al_b['precision']:.3f} | {al_b['recall']:.3f} | {baseline_metrics['ms_per_frame']:.2f} |",
        ]
    )
    if upgrade_metrics is not None:
        ov_u: dict[str, object] = upgrade_metrics["overall_detection"]  # type: ignore[assignment]
        al_u: dict[str, object] = upgrade_metrics["alerts"]  # type: ignore[assignment]
        d_prec = float(ov_u["precision"]) - float(ov_b["precision"])  # type: ignore[arg-type]
        d_rec = float(ov_u["recall"]) - float(ov_b["recall"])  # type: ignore[arg-type]
        d_aprec = float(al_u["precision"]) - float(al_b["precision"])  # type: ignore[arg-type]
        d_arec = float(al_u["recall"]) - float(al_b["recall"])  # type: ignore[arg-type]
        d_ms = float(upgrade_metrics["ms_per_frame"]) - float(baseline_metrics["ms_per_frame"])  # type: ignore[arg-type]
        lines.append(
            f"| {upgrade_name} | {ov_u['precision']:.3f} | {ov_u['recall']:.3f} | {al_u['precision']:.3f} | {al_u['recall']:.3f} | {upgrade_metrics['ms_per_frame']:.2f} |"
        )
        lines.append(
            f"| **Delta** | `{d_prec:+.3f}` | `{d_rec:+.3f}` | `{d_aprec:+.3f}` | `{d_arec:+.3f}` | `{d_ms:+.2f}` |"
        )
    lines.append("")
    return "\n".join(lines)
