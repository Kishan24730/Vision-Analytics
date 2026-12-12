"""Render an H.264 MP4 with OpenCV battery HUD, detections, and 2 s alert flash banners."""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import cv2
import yaml

from analyst.hud import battery_bar_visible, battery_color_bgr
from analyst.perception.zones import ZoneConfig, is_zone_restricted, load_zones


def _find_ffmpeg() -> str | None:
    """Locate ffmpeg executable from imageio_ffmpeg (venv or base Python) or PATH."""
    import sys

    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        base_bins = Path(sys.base_prefix) / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries"
        if base_bins.exists():
            exes = sorted(base_bins.glob("ffmpeg*.exe"))
            if exes:
                return str(exes[0])
        return "ffmpeg"


def _draw_hud_frame(
    frame_bgr,
    *,
    frame_idx: int,
    t_sec: float,
    ts: datetime,
    telemetry: dict[str, object],
    detections: list[dict[str, object]],
    zones: list[ZoneConfig],
    flash_alert: dict[str, object] | None,
) -> None:
    """Draw detections, top-left telemetry/battery HUD, and optional 2 s alert flash."""
    h_img, w_img = frame_bgr.shape[:2]

    # 1. Draw zones subtly + detections (red in restricted zones, green outside).
    for z in zones:
        pts = [(int(px * w_img), int(py * h_img)) for px, py in z.polygon]
        restricted_now = is_zone_restricted(z.name, ts, zones)
        z_col = (40, 120, 255) if restricted_now else (255, 200, 40)
        for i in range(len(pts)):
            cv2.line(frame_bgr, pts[i], pts[(i + 1) % len(pts)], z_col, 1)

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]  # type: ignore[misc]
        in_rest = is_zone_restricted(det["zone"], ts, zones)  # type: ignore[arg-type]
        b_col = (40, 45, 255) if in_rest else (50, 220, 80)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), b_col, 2)
        lbl = f"#{det['track_id']} {det['color'] or ''} {det['cls']} @{det['zone']}".strip()
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(4, y1 - th - 8)
        cv2.rectangle(frame_bgr, (x1, ty), (min(w_img - 2, x1 + tw + 8), ty + th + 6), (16, 20, 28), -1)
        cv2.putText(frame_bgr, lbl, (x1 + 4, ty + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, b_col, 1, cv2.LINE_AA)

    # 2. Top-left HUD panel.
    cv2.rectangle(frame_bgr, (14, 14), (360, 146), (14, 18, 26), -1)
    cv2.rectangle(frame_bgr, (14, 14), (360, 146), (70, 90, 120), 1)

    # Red REC dot + elapsed timer + simulated HH:MM:SS.
    rec_on = (frame_idx // 3) % 2 == 0
    if rec_on:
        cv2.circle(frame_bgr, (32, 34), 6, (40, 40, 255), -1)
    mins, secs = divmod(int(t_sec), 60)
    cv2.putText(
        frame_bgr,
        f"REC  {mins:02d}:{secs:02d}   SIM {ts.strftime('%H:%M:%S')}",
        (46, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 245, 255),
        1,
        cv2.LINE_AA,
    )

    batt = float(telemetry["battery_pct"])  # type: ignore[arg-type]
    _, batt_bgr = battery_color_bgr(batt)
    cv2.putText(
        frame_bgr,
        f"BAT {batt:5.1f}%",
        (26, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        batt_bgr,
        1,
        cv2.LINE_AA,
    )

    # Horizontal battery bar (blinks below 10%).
    bar_x1, bar_y1, bar_x2, bar_y2 = 136, 54, 342, 72
    cv2.rectangle(frame_bgr, (bar_x1, bar_y1), (bar_x2, bar_y2), (180, 190, 205), 1)
    fill_w = int(round((bar_x2 - bar_x1 - 4) * max(0.0, min(100.0, batt)) / 100.0))
    if fill_w > 0 and battery_bar_visible(batt, frame_idx):
        cv2.rectangle(frame_bgr, (bar_x1 + 2, bar_y1 + 2), (bar_x1 + 2 + fill_w, bar_y2 - 2), batt_bgr, -1)

    alt = float(telemetry["alt_m"])  # type: ignore[arg-type]
    spd = float(telemetry["speed_mps"])  # type: ignore[arg-type]
    zone = str(telemetry.get("zone") or "perimeter")
    cv2.putText(
        frame_bgr,
        f"ALT {alt:5.1f} m   SPD {spd:4.1f} m/s",
        (26, 102),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (190, 215, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame_bgr,
        f"ZONE: {zone.upper()}",
        (26, 128),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (56, 189, 248),
        1,
        cv2.LINE_AA,
    )

    # 3. 2-second alert banner flash for LOW_BATTERY or HIGH alerts.
    if flash_alert is not None and (frame_idx % 2 == 0 or True):
        banner_col = (35, 35, 225) if flash_alert["severity"] == "HIGH" else (0, 145, 235)
        cv2.rectangle(frame_bgr, (0, h_img - 44), (w_img, h_img), banner_col, -1)
        msg = f"ALERT [{flash_alert['severity']}] {flash_alert['rule_id']}: {flash_alert['message']}"
        cv2.putText(
            frame_bgr,
            msg[:95],
            (18, h_img - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def render_annotated_video(
    *,
    db_path: Path = Path("data/analyst.db"),
    video_path: Path = Path("data/video/clip.mp4"),
    zones_path: Path = Path("config/zones.yaml"),
    scenario_cfg: Path = Path("config/scenario.yaml"),
    out_path: Path = Path("data/video/hud_patrol.mp4"),
) -> dict[str, object]:
    """Render H.264 MP4 with battery HUD using telemetry/detections/alerts from SQLite."""
    cfg = yaml.safe_load(scenario_cfg.read_text(encoding="utf-8")) if scenario_cfg.exists() else {}
    stride_fps = float(cfg.get("stride_fps", 5.0))
    zones = load_zones(zones_path) if zones_path.exists() else []

    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        frame_rows = conn.execute(
            "SELECT frame_id, ts, t_sec, telemetry_json FROM frames ORDER BY frame_id ASC"
        ).fetchall()
        det_rows = conn.execute(
            "SELECT frame_id, track_id, cls, bbox_json, zone, color FROM detections ORDER BY frame_id ASC"
        ).fetchall()
        alert_rows = conn.execute(
            "SELECT rule_id, severity, message, frame_ids_json FROM alerts "
            "WHERE rule_id = 'LOW_BATTERY' OR severity = 'HIGH' ORDER BY ts ASC"
        ).fetchall()

    dets_by_fid: dict[int, list[dict[str, object]]] = {}
    for dr in det_rows:
        dets_by_fid.setdefault(int(dr["frame_id"]), []).append(
            {
                "track_id": int(dr["track_id"]),
                "cls": str(dr["cls"]),
                "bbox": json.loads(str(dr["bbox_json"])),
                "zone": dr["zone"],
                "color": dr["color"],
            }
        )

    t_by_fid = {int(fr["frame_id"]): float(fr["t_sec"]) for fr in frame_rows}
    flash_windows: list[tuple[float, float, dict[str, object]]] = []
    for ar in alert_rows:
        fids = json.loads(str(ar["frame_ids_json"]))
        if not fids:
            continue
        start_t = t_by_fid.get(int(fids[0]), 0.0)
        flash_windows.append(
            (
                start_t,
                start_t + 2.0,
                {
                    "rule_id": str(ar["rule_id"]),
                    "severity": str(ar["severity"]),
                    "message": str(ar["message"]),
                },
            )
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(native_fps / max(stride_fps, 0.1))))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_tmp = out_path.with_name(f"{out_path.stem}_raw.mp4")
    writer = cv2.VideoWriter(str(raw_tmp), cv2.VideoWriter_fourcc(*"mp4v"), stride_fps, (w, h))

    frame_map = {int(fr["frame_id"]): fr for fr in frame_rows}
    rendered = 0
    raw_idx = 0
    proc_idx = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if raw_idx % step != 0:
                raw_idx += 1
                continue
            if proc_idx not in frame_map:
                break

            fr = frame_map[proc_idx]
            t_sec = float(fr["t_sec"])
            ts = datetime.fromisoformat(str(fr["ts"]))
            tel = json.loads(str(fr["telemetry_json"]))
            dets = dets_by_fid.get(proc_idx, [])

            active_flash: dict[str, object] | None = None
            for w_start, w_end, a_info in flash_windows:
                if w_start <= t_sec <= w_end:
                    active_flash = a_info

            _draw_hud_frame(
                frame_bgr,
                frame_idx=proc_idx,
                t_sec=t_sec,
                ts=ts,
                telemetry=tel,
                detections=dets,
                zones=zones,
                flash_alert=active_flash,
            )
            writer.write(frame_bgr)
            rendered += 1
            raw_idx += 1
            proc_idx += 1
    finally:
        cap.release()
        writer.release()

    # Transcode mp4v -> browser-playable H.264.
    ff = _find_ffmpeg()
    try:
        subprocess.run(
            [
                ff or "ffmpeg",
                "-y",
                "-i",
                str(raw_tmp),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "25",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        raw_tmp.unlink(missing_ok=True)
    except Exception:
        raw_tmp.replace(out_path)

    return {
        "rendered_frames": rendered,
        "db_frames": len(frame_rows),
        "out_path": out_path.as_posix(),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render annotated H.264 MP4 with battery HUD.")
    parser.add_argument("--db", type=Path, default=Path("data/analyst.db"))
    parser.add_argument("--video", type=Path, default=Path("data/video/clip.mp4"))
    parser.add_argument("--zones", type=Path, default=Path("config/zones.yaml"))
    parser.add_argument("--scenario", type=Path, default=Path("config/scenario.yaml"))
    parser.add_argument("--out", type=Path, default=Path("data/video/hud_patrol.mp4"))
    args = parser.parse_args()
    info = render_annotated_video(
        db_path=args.db,
        video_path=args.video,
        zones_path=args.zones,
        scenario_cfg=args.scenario,
        out_path=args.out,
    )
    print(info)
