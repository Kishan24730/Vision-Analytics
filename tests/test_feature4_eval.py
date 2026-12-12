"""Tests for Feature 4: Measured evaluation, missing-labels error handling, and upgrade deltas."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from analyst.eval_metrics import (
    evaluate_predictions,
    format_results_markdown,
    load_ground_truth_csv,
)

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_eval_script_fails_clearly_when_labels_missing(tmp_path: Path) -> None:
    """scripts/eval.py must never fabricate labels and must fail clearly when labels.csv is absent."""
    missing = tmp_path / "does_not_exist.csv"
    proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "scripts" / "eval.py"), "--labels", str(missing)],
        capture_output=True,
        text=True,
        cwd=str(ROOT_DIR),
    )
    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert "Ground-truth labels file not found" in combined
    assert "frame_id,cls,x1,y1,x2,y2,expected_alert_rule" in combined


def test_per_class_precision_recall_and_upgrade_delta(tmp_path: Path) -> None:
    """Per-class detection P/R, alert P/R, and upgrade delta compute cleanly from CSV."""
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text(
        "\n".join(
            [
                "frame_id,cls,x1,y1,x2,y2,expected_alert_rule",
                "0,truck,100,100,220,220,RESTRICTED_ZONE",
                "0,person,300,200,340,280,NIGHT_PERSON",
                "1,car,50,60,150,140,NONE",
            ]
        ),
        encoding="utf-8",
    )
    gt_boxes, gt_alerts, fids = load_ground_truth_csv(labels_csv)
    assert fids == [0, 1]

    # Baseline misses the small person on frame 0 and NIGHT_PERSON alert.
    base_preds = {
        0: [{"cls": "truck", "conf": 0.9, "bbox": [102, 102, 218, 218]}],
        1: [{"cls": "car", "conf": 0.85, "bbox": [52, 60, 148, 140]}],
    }
    base_alerts = {0: {"RESTRICTED_ZONE"}}

    # Upgrade catches both truck, person, car, and both alerts at higher CPU ms/frame.
    up_preds = {
        0: [
            {"cls": "truck", "conf": 0.92, "bbox": [100, 100, 220, 220]},
            {"cls": "person", "conf": 0.61, "bbox": [301, 202, 339, 279]},
        ],
        1: [{"cls": "car", "conf": 0.88, "bbox": [50, 60, 150, 140]}],
    }
    up_alerts = {0: {"RESTRICTED_ZONE", "NIGHT_PERSON"}}

    base_m = evaluate_predictions(fids, gt_boxes, base_preds, gt_alerts, base_alerts, ms_per_frame=180.0)
    up_m = evaluate_predictions(fids, gt_boxes, up_preds, gt_alerts, up_alerts, ms_per_frame=410.0)

    assert base_m["per_class"]["person"]["recall"] == 0.0  # type: ignore[index]
    assert up_m["per_class"]["person"]["recall"] == 1.0  # type: ignore[index]
    assert base_m["alerts"]["recall"] == 0.5  # type: ignore[index]
    assert up_m["alerts"]["recall"] == 1.0  # type: ignore[index]

    md = format_results_markdown(base_m, up_m)
    assert "+230.00 ms/frame" in md
    assert "sahi_2x2_yolov8n" in md
