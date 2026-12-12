"""Interactive Drone Security Analyst Dashboard (SQLite-only, zero torch/ultralytics)."""

from __future__ import annotations

import importlib
import json
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import altair as alt
import pandas as pd
import streamlit as st
import yaml
from PIL import Image, ImageDraw

import analyst.schemas as _schemas
import analyst.store as _store

if "rule_severity" not in _schemas.Alert.model_fields:
    importlib.reload(_schemas)
    importlib.reload(_store)

from analyst.agent import answer_question, summarize_video
from analyst.features import load_features
from analyst.hud import battery_color_rgb, extract_battery_series
from analyst.perception.zones import ZoneConfig, is_zone_restricted, load_zones
from analyst.store import AnalystStore
from analyst.zonemap import extract_zone_map_data, render_zone_map_image

ROOT_DIR = Path(__file__).resolve().parents[1]
ZONES_PATH = ROOT_DIR / "config" / "zones.yaml"
HUD_VIDEO = ROOT_DIR / "data" / "video" / "hud_patrol.mp4"
WALKTHROUGH_VIDEO = ROOT_DIR / "data" / "video" / "walkthrough.mp4"
EVAL_RESULTS_MD = ROOT_DIR / "eval" / "results.md"
EVAL_METRICS_JSON = ROOT_DIR / "eval" / "metrics.json"
EVAL_LABELS_CSV = ROOT_DIR / "eval" / "labels.csv"

SCENARIOS: dict[str, Path] = {
    "Real Night Patrol (Cork Terminal)": ROOT_DIR / "data" / "analyst.db",
    "Night Loiter (Text Sim)": ROOT_DIR / "data" / "scenarios" / "night_loiter.db",
    "Repeat Truck (Text Sim)": ROOT_DIR / "data" / "scenarios" / "repeat_truck.db",
    "Daytime Normal (Text Sim)": ROOT_DIR / "data" / "scenarios" / "daytime_normal.db",
}

SUGGESTED_QUESTIONS: tuple[str, ...] = (
    "What objects were in the video?",
    "Show all truck events",
    "Any alerts after midnight?",
    "When did the truck come back?",
)

SEVERITY_COLORS: dict[str, str] = {
    "HIGH": "#EF4444",
    "MEDIUM": "#F59E0B",
    "LOW": "#38BDF8",
}

st.set_page_config(
    page_title="Drone Security Analyst",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at top right, #111C33 0%, #090E1A 55%);
}
.hero-card {
    background: linear-gradient(135deg, rgba(17, 24, 39, 0.96), rgba(15, 23, 42, 0.92));
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 14px;
    padding: 1.15rem 1.4rem;
    margin-bottom: 1rem;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
}
.hero-badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #38BDF8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    margin-bottom: 0.5rem;
}
.hero-summary {
    font-size: 1.05rem;
    color: #E2E8F0;
    line-height: 1.5;
    margin: 0.25rem 0 0 0;
}
.kpi-card {
    background: #111827;
    border: 1px solid #1F2937;
    border-top: 3px solid #38BDF8;
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.6rem;
}
.kpi-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin-bottom: 0.25rem;
}
.kpi-value {
    font-size: 1.7rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.15;
}
.kpi-sub {
    font-size: 0.78rem;
    color: #94A3B8;
    margin-top: 0.25rem;
}
.alert-card {
    background: #111827;
    border: 1px solid #1F2937;
    border-left: 4px solid #EF4444;
    border-radius: 10px;
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.65rem;
}
.pill {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    margin-right: 0.4rem;
}
.event-row {
    background: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 9px;
    padding: 0.6rem 0.9rem;
    margin-bottom: 0.45rem;
    display: flex;
    align-items: center;
    gap: 0.65rem;
}
.swatch {
    display: inline-block;
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 1px solid rgba(255, 255, 255, 0.5);
    vertical-align: middle;
}
[data-testid="stMetricValue"] {
    font-size: 1.25rem !important;
}
</style>
"""


def _load_zones_safe() -> list[ZoneConfig]:
    if ZONES_PATH.exists():
        return load_zones(ZONES_PATH)
    return []


def _get_all_frames(db_path: Path) -> list[dict[str, object]]:
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        cols = {c["name"] for c in conn.execute("PRAGMA table_info(frames)").fetchall()}
        rows = conn.execute("SELECT * FROM frames ORDER BY frame_id ASC").fetchall()
    out: list[dict[str, object]] = []
    for r in rows:
        out.append(
            {
                "frame_id": int(r["frame_id"]),
                "ts": datetime.fromisoformat(str(r["ts"])),
                "t_sec": float(r["t_sec"]),
                "telemetry": json.loads(str(r["telemetry_json"])),
                "source": str(r["source"]),
                "thumb_path": r["thumb_path"],
                "description": str(r["description"]),
                "description_vlm": r["description_vlm"] if "description_vlm" in cols else None,
            }
        )
    return out


def _get_frame_detections(db_path: Path, frame_id: int) -> list[dict[str, object]]:
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        cols = {c["name"] for c in conn.execute("PRAGMA table_info(detections)").fetchall()}
        rows = conn.execute(
            "SELECT * FROM detections WHERE frame_id = ? ORDER BY track_id ASC",
            (frame_id,),
        ).fetchall()
    dets: list[dict[str, object]] = []
    for r in rows:
        rgb_raw = r["rgb_json"] if "rgb_json" in cols else None
        dets.append(
            {
                "track_id": int(r["track_id"]),
                "cls": str(r["cls"]),
                "conf": float(r["conf"]),
                "bbox": json.loads(str(r["bbox_json"])),
                "zone": r["zone"],
                "color": r["color"],
                "rgb": json.loads(str(rgb_raw)) if rgb_raw else None,
            }
        )
    return dets


def _get_all_events(db_path: Path) -> list[dict[str, object]]:
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM events ORDER BY ts ASC, event_id ASC").fetchall()
    return [dict(r) for r in rows]


def _render_frame_overlay(
    frame_info: dict[str, object],
    detections: list[dict[str, object]],
    zones: list[ZoneConfig],
    nearest_thumb: Path | None,
    show_zones: bool = True,
    show_boxes: bool = True,
) -> Image.Image:
    """Render frame thumbnail (or synthetic schematic for text-sim) with zone & bbox overlays."""
    if nearest_thumb is not None and nearest_thumb.exists():
        img = Image.open(nearest_thumb).convert("RGB")
    else:
        img = Image.new("RGB", (960, 540), (15, 23, 42))

    w, h = img.size
    draw = ImageDraw.Draw(img)
    ts: datetime = frame_info["ts"]  # type: ignore[assignment]

    if show_zones:
        for z in zones:
            pts = [(int(px * w), int(py * h)) for px, py in z.polygon]
            restricted_now = is_zone_restricted(z.name, ts, zones)
            col = (255, 140, 40) if restricted_now else (56, 189, 248)
            if len(pts) >= 3:
                draw.line([*pts, pts[0]], fill=col, width=2)
                lbl = f"{z.name.upper()} [RESTRICTED]" if restricted_now else z.name.upper()
                lx, ly = pts[0][0] + 6, pts[0][1] + 6
                draw.rectangle([lx - 2, ly - 2, lx + len(lbl) * 6 + 6, ly + 14], fill=(15, 23, 42))
                draw.text((lx + 2, ly), lbl, fill=col)

    if show_boxes:
        is_norm = all(0.0 <= v <= 1.0 for d in detections for v in d["bbox"])  # type: ignore[attr-defined]
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]  # type: ignore[misc]
            if is_norm:
                x1, y1, x2, y2 = x1 * w, y1 * h, x2 * w, y2 * h
            restricted_now = is_zone_restricted(d["zone"], ts, zones)  # type: ignore[arg-type]
            box_col = (239, 68, 68) if restricted_now else (34, 197, 94)
            draw.rectangle([x1, y1, x2, y2], outline=box_col, width=3)
            lbl = f"#{d['track_id']} {d['color'] or ''} {d['cls']}".strip()
            if d["rgb"]:
                r, g, b = d["rgb"]  # type: ignore[misc]
                lbl += f" ({r},{g},{b})"
            lbl += f" @{d['zone']}"
            if restricted_now:
                lbl += " [RESTRICTED]"
            ty = max(4, int(y1) - 18)
            draw.rectangle([int(x1), ty, int(x1) + len(lbl) * 6 + 10, ty + 16], fill=(15, 23, 42))
            draw.text((int(x1) + 4, ty + 2), lbl, fill=box_col)

    return img


def _find_nearest_thumb(frames: list[dict[str, object]], target_idx: int) -> Path | None:
    for i in range(target_idx, -1, -1):
        tp = frames[i].get("thumb_path")
        if tp:
            p = ROOT_DIR / str(tp)
            if p.exists():
                return p
    return None


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    available = {name: p for name, p in SCENARIOS.items() if p.exists()}
    if not available:
        st.error("No SQLite index found. Run `python run.py build --source video` first.")
        return

    with st.sidebar:
        st.markdown("## 🛸 Drone Security Analyst")
        st.caption("CPU-only offline perception + deterministic SQLite index")
        selected_name = st.selectbox("Active Scenario", list(available.keys()), index=0)
        db_path = available[selected_name]
        st.divider()

        llm_ready = bool(os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY"))
        st.markdown(
            f"**Reasoning Engine:** {'🟢 LLM API Connected' if llm_ready else '🔵 Deterministic Fallback (No Key)'}"
        )

    flags = load_features()
    store = AnalystStore(db_path)
    stats = store.summary_stats()
    zones = _load_zones_safe()
    frames = _get_all_frames(db_path)
    summary_text = summarize_video(store, use_llm=True)

    max_pos = max(0, len(frames) - 1)
    if "timeline_pos" not in st.session_state:
        st.session_state["timeline_pos"] = 0
    elif int(st.session_state["timeline_pos"]) > max_pos:
        st.session_state["timeline_pos"] = 0

    with st.sidebar:
        st.markdown(f"**Patrol Duration:** `{stats['duration_sec']} s`")
        st.markdown("**Tracked Classes:**")
        cls_counts: dict[str, int] = stats["counts_per_class"]  # type: ignore[assignment]
        if cls_counts:
            for k, v in cls_counts.items():
                st.markdown(f"- `{k}`: **{v}**")
        else:
            st.caption("No objects tracked.")
        st.markdown("**Zone Activity (Detections):**")
        z_counts: dict[str, int] = stats["counts_per_zone"]  # type: ignore[assignment]
        for z in zones:
            cnt = z_counts.get(z.name, 0)
            tag = "🔒" if z.restricted else "🟢"
            st.markdown(f"- {tag} `{z.name}`: **{cnt}**")

    # Hero Summary Banner
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-badge">Patrol Intelligence Summary · {selected_name}</div>
            <p class="hero-summary">{summary_text}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # KPI Row
    sev_counts: dict[str, int] = stats["alert_counts_by_severity"]  # type: ignore[assignment]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""<div class="kpi-card" style="border-top-color:#38BDF8;">
            <div class="kpi-label">Indexed Frames</div>
            <div class="kpi-value">{stats['total_frames']}</div>
            <div class="kpi-sub">Duration: {stats['duration_sec']} s</div></div>""",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""<div class="kpi-card" style="border-top-color:#22C55E;">
            <div class="kpi-label">Tracked Objects</div>
            <div class="kpi-value">{stats['total_tracks']}</div>
            <div class="kpi-sub">{len(cls_counts)} active classes</div></div>""",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""<div class="kpi-card" style="border-top-color:#A855F7;">
            <div class="kpi-label">Events Logged</div>
            <div class="kpi-value">{stats['total_events']}</div>
            <div class="kpi-sub">Appeared, zone, dwell, repeat</div></div>""",
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""<div class="kpi-card" style="border-top-color:#EF4444;">
            <div class="kpi-label">Alerts (H / M / L)</div>
            <div class="kpi-value">{stats['total_alerts']}</div>
            <div class="kpi-sub">🔴 {sev_counts['HIGH']} HIGH · 🟠 {sev_counts['MEDIUM']} MED · 🔵 {sev_counts['LOW']} LOW</div></div>""",
            unsafe_allow_html=True,
        )

    tab_names = []
    if flags.battery_hud:
        tab_names.append("📡 Live view")
    if flags.zone_map:
        tab_names.append("🗺️ Zone Map")
    tab_names.extend(["🚨 Alerts", "📜 Event Log", "🎞️ Frames & Telemetry", "💬 Ask Analyst"])
    if flags.evaluation_tab:
        tab_names.append("📊 Evaluation")
    tabs = st.tabs(tab_names)
    tab_idx = 0
    if flags.battery_hud:
        tab_live = tabs[tab_idx]
        tab_idx += 1
        with tab_live:
            st.markdown("### 📡 Annotated Patrol Feed & Battery Telemetry")
            live_left, live_right = st.columns([3, 2])
            with live_left:
                if selected_name.startswith("Real Night Patrol") and HUD_VIDEO.exists():
                    st.video(str(HUD_VIDEO))
                    st.caption(
                        "Annotated H.264 feed with live REC HUD, simulated clock, battery gauge, "
                        "tracked bounding boxes, zones, and 2 s alert flash banners."
                    )
                elif selected_name.startswith("Real Night Patrol") and WALKTHROUGH_VIDEO.exists():
                    st.video(str(WALKTHROUGH_VIDEO))
                else:
                    st.info("HUD MP4 is generated for the recorded patrol video (`Real Night Patrol`). Showing synced telemetry below.")

            with live_right:
                batt_series, batt_markers = extract_battery_series(db_path)
                if not batt_series:
                    st.info("No telemetry points in this database.")
                else:
                    df_batt = pd.DataFrame(batt_series)
                    cur_pos = min(int(st.session_state.get("timeline_pos", 0)), len(df_batt) - 1)
                    cur_row = df_batt.iloc[cur_pos]
                    col_name, _ = battery_color_rgb(float(cur_row["battery_pct"]))
                    pill_col = {"green": "#22C55E", "amber": "#F59E0B", "red": "#EF4444"}.get(col_name, "#38BDF8")
                    st.markdown(
                        f"**Cursor:** Frame `{int(cur_row['frame_id'])}` (`t={cur_row['t_sec']:.1f}s`) · "
                        f"<span style='color:{pill_col};font-weight:700;'>Battery {cur_row['battery_pct']:.1f}% ({col_name.upper()})</span>",
                        unsafe_allow_html=True,
                    )
                    base = alt.Chart(df_batt).encode(
                        x=alt.X("t_sec:Q", title="Elapsed Patrol Time (s)"),
                        y=alt.Y("battery_pct:Q", title="Battery (%)", scale=alt.Scale(domain=[0, 100])),
                        tooltip=["frame_id:Q", "t_sec:Q", "battery_pct:Q", "zone:N"],
                    )
                    line = base.mark_line(color="#38BDF8", strokeWidth=2.5)
                    pts = base.mark_circle(size=24).encode(
                        color=alt.Color(
                            "color:N",
                            scale=alt.Scale(
                                domain=["green", "amber", "red"],
                                range=["#22C55E", "#F59E0B", "#EF4444"],
                            ),
                            legend=None,
                        )
                    )
                    cursor_df = pd.DataFrame([{"t_sec": float(cur_row["t_sec"]), "battery_pct": float(cur_row["battery_pct"])}])
                    cursor_rule = alt.Chart(cursor_df).mark_rule(color="#F8FAFC", strokeDash=[4, 4], strokeWidth=2).encode(x="t_sec:Q")
                    cursor_dot = alt.Chart(cursor_df).mark_point(color="#F8FAFC", size=110, filled=True).encode(x="t_sec:Q", y="battery_pct:Q")
                    layers = [line, pts, cursor_rule, cursor_dot]
                    if batt_markers:
                        df_mark = pd.DataFrame(batt_markers)
                        marker_pts = alt.Chart(df_mark).mark_point(
                            shape="triangle-down", size=160, color="#EF4444", filled=True
                        ).encode(
                            x="t_sec:Q",
                            y="battery_pct:Q",
                            tooltip=["severity:N", "t_sec:Q", "battery_pct:Q", "message:N"],
                        )
                        layers.append(marker_pts)
                    st.altair_chart(alt.layer(*layers).properties(height=300), use_container_width=True)
                    if batt_markers:
                        st.markdown("**LOW_BATTERY Triggers:**")
                        for m in batt_markers:
                            st.caption(f"🔴 {m['severity']} at t={m['t_sec']:.1f}s (Frame #{m['frame_id']}): {m['message']}")

    if flags.zone_map:
        tab_map = tabs[tab_idx]
        tab_idx += 1
        with tab_map:
            st.markdown("### 🗺️ 2D Site Plan, Zone Polygons & Drone Flight Path")
            map_data = extract_zone_map_data(db_path, ZONES_PATH)
            path_pts = map_data["path_points"]
            pins = map_data["alert_pins"]
            if not path_pts:
                st.info("No telemetry points available for this scenario.")
            else:
                def _sync_map_cursor() -> None:
                    st.session_state["timeline_pos"] = int(st.session_state["map_cursor"])

                cur_map_pos = min(int(st.session_state.get("timeline_pos", 0)), len(path_pts) - 1)
                m_pos = st.slider(
                    "Drone Position Along Patrol Path",
                    min_value=0,
                    max_value=len(path_pts) - 1,
                    value=cur_map_pos,
                    format="Frame %d",
                    key="map_cursor",
                    on_change=_sync_map_cursor,
                )
                m_left, m_right = st.columns([3, 2])
                with m_left:
                    map_img = render_zone_map_image(map_data, cursor_idx=m_pos)
                    st.image(map_img, use_container_width=True, caption="2D Normalized Site Plan (No Map Tiles) · Polygons + Telemetry Path + Alert Pins + Active UAV Marker")
                with m_right:
                    pt = path_pts[m_pos]
                    st.metric("Active UAV Zone", str(pt["zone"]).upper())
                    c_a, c_b = st.columns(2)
                    c_a.metric("Altitude", f"{pt['alt_m']:.1f} m")
                    c_b.metric("Battery", f"{pt['battery_pct']:.1f}%")
                    st.markdown(f"**Telemetry Points:** `{len(path_pts)}` · **Zone Alert Pins:** `{len(pins)}`")
                    if pins:
                        st.markdown("**Pinned Zone Alerts:**")
                        for pin in pins[:10]:
                            st.caption(f"{'🔴' if pin['severity']=='HIGH' else '🟠' if pin['severity']=='MEDIUM' else '🔵'} [{pin['severity']}] {pin['rule_id']} @{pin['zone']}: {pin['message']}")

    if flags.evaluation_tab:
        tab_alerts, tab_events, tab_frames, tab_ask, tab_eval = tabs[tab_idx:]
    else:
        tab_alerts, tab_events, tab_frames, tab_ask = tabs[tab_idx:]
        tab_eval = None

    # --- TAB 1: ALERTS ---
    with tab_alerts:
        all_alerts = store.alerts()
        if not all_alerts:
            st.success("Zero security or telemetry alerts raised in this scenario.")
        else:
            c_sev, c_zone = st.columns([1, 1])
            with c_sev:
                sev_filter = st.radio(
                    "Filter Severity",
                    ["ALL", "HIGH", "MEDIUM", "LOW"],
                    horizontal=True,
                )
            with c_zone:
                zone_opts = ["ALL", *sorted({a.zone for a in all_alerts})]
                zone_filter = st.selectbox("Filter Zone", zone_opts)

            filtered_alerts = [
                a
                for a in all_alerts
                if (sev_filter == "ALL" or a.severity == sev_filter)
                and (zone_filter == "ALL" or a.zone == zone_filter)
            ]
            st.caption(f"Showing {len(filtered_alerts)} of {len(all_alerts)} alerts")

            frame_idx_map = {f["frame_id"]: i for i, f in enumerate(frames)}
            for a in filtered_alerts:
                col = SEVERITY_COLORS.get(a.severity, "#38BDF8")
                a_rule_sev = getattr(a, "rule_severity", None)
                a_llm_sev = getattr(a, "llm_severity", None)
                a_llm_rec = getattr(a, "llm_recommendation", None)
                a_rule_trace = getattr(a, "rule_trace", None)
                a_why = getattr(a, "why_it_matters", None)
                a_ev_fids = getattr(a, "evidence_frame_ids", []) or []

                llm_sev_pill = ""
                if flags.llm_severity and (a_rule_sev or a_llm_sev):
                    r_sev = a_rule_sev or a.severity
                    l_sev = a_llm_sev or r_sev
                    l_col = SEVERITY_COLORS.get(l_sev, "#38BDF8")
                    llm_sev_pill = (
                        f'<span class="pill" style="background:{l_col}22;color:{l_col};border:1px dashed {l_col};">'
                        f'LLM: {l_sev} (Rule: {r_sev})</span>'
                    )
                rec_line = a.recommendation
                if flags.llm_severity and a_llm_rec and a_llm_rec != a.recommendation:
                    rec_line = f"{a_llm_rec} (Rule default: {a.recommendation})"
                trace_html = ""
                if flags.alert_evidence and a_rule_trace:
                    trace_html += (
                        f'<div style="font-size:0.82rem;color:#93C5FD;margin-top:0.35rem;">'
                        f'📐 <strong>Rule Trace:</strong> <code>{a_rule_trace}</code></div>'
                    )
                if flags.alert_evidence and a_why:
                    trace_html += (
                        f'<div style="font-size:0.82rem;color:#94A3B8;margin-top:0.2rem;">'
                        f'🎯 <strong>Why it matters:</strong> {a_why}</div>'
                    )
                st.markdown(
                    f"""
                    <div class="alert-card" style="border-left-color:{col};">
                        <div>
                            <span class="pill" style="background:{col}22;color:{col};border:1px solid {col};">{a.severity}</span>
                            {llm_sev_pill}
                            <span class="pill" style="background:#1E293B;color:#CBD5E1;">{a.rule_id}</span>
                            <span class="pill" style="background:#1E293B;color:#38BDF8;">@{a.zone}</span>
                            <span style="color:#94A3B8;font-size:0.82rem;">{a.ts.strftime('%Y-%m-%d %H:%M:%S')}</span>
                        </div>
                        <div style="font-size:1.0rem;font-weight:600;color:#F8FAFC;margin-top:0.45rem;">{a.message}</div>
                        <div style="font-size:0.86rem;color:#CBD5E1;margin-top:0.3rem;">💡 <strong>Recommendation:</strong> {rec_line}</div>
                        {trace_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                ev_fids = (a_ev_fids if (flags.alert_evidence and a_ev_fids) else a.frame_ids)[:3]
                valid_fids = [fid for fid in ev_fids if fid in frame_idx_map]
                if valid_fids:
                    exp_title = (
                        f"🔍 Evidence & Reasoning Trace ({len(valid_fids)} frame{'s' if len(valid_fids) > 1 else ''}: {a.rule_id})"
                        if flags.alert_evidence
                        else f"Inspect Frame #{valid_fids[0]} ({a.rule_id})"
                    )
                    with st.expander(exp_title):
                        if flags.alert_evidence and a_rule_trace:
                            st.info(f"**Rule Values:** `{a_rule_trace}`  \n**Why it matters:** {a_why or ''}")
                        labels = ["First", "Peak", "Last"] if len(valid_fids) == 3 else ["First", "Latest"] if len(valid_fids) == 2 else ["Trigger"]
                        cols_ev = st.columns(len(valid_fids))
                        for idx_c, (efid, lbl_ev) in enumerate(zip(valid_fids, labels)):
                            fpos = frame_idx_map[efid]
                            thumb = _find_nearest_thumb(frames, fpos)
                            with cols_ev[idx_c]:
                                if thumb is not None:
                                    dets = _get_frame_detections(db_path, efid)
                                    overlay = _render_frame_overlay(frames[fpos], dets, zones, thumb)
                                    st.image(overlay, use_container_width=True, caption=f"{lbl_ev} · Frame #{efid} ({frames[fpos]['ts'].strftime('%H:%M:%S')})")
                                else:
                                    st.caption(f"{lbl_ev} · Frame #{efid} (no image)")

    # --- TAB 2: EVENT LOG ---
    with tab_events:
        all_events = _get_all_events(db_path)
        if not all_events:
            st.info("No events recorded in this scenario.")
        else:
            f1, f2, f3, f4 = st.columns(4)
            with f1:
                cls_opts = ["ALL", *sorted({str(e["cls"]) for e in all_events})]
                f_cls = st.selectbox("Object Class", cls_opts)
            with f2:
                col_opts = ["ALL", *sorted({str(e["color"]) for e in all_events if e["color"]})]
                f_col = st.selectbox("Color", col_opts)
            with f3:
                z_opts = ["ALL", *sorted({str(e["zone"]) for e in all_events})]
                f_zone = st.selectbox("Zone", z_opts)
            with f4:
                f_kw = st.text_input("Search Log Text", placeholder="e.g. truck, RGB, dock")

            filtered_evts = [
                e
                for e in all_events
                if (f_cls == "ALL" or e["cls"] == f_cls)
                and (f_col == "ALL" or e["color"] == f_col)
                and (f_zone == "ALL" or e["zone"] == f_zone)
                and (not f_kw.strip() or f_kw.lower() in str(e["message"]).lower())
            ]
            st.caption(f"Showing {len(filtered_evts)} of {len(all_events)} events")

            for e in filtered_evts[:60]:
                st.markdown(
                    f"""
                    <div class="event-row">
                        <span class="pill" style="background:#1E293B;color:#38BDF8;">{str(e['type']).upper()}</span>
                        <span style="color:#94A3B8;font-size:0.8rem;min-width:70px;">#{e['track_id']} {e['cls']}</span>
                        <span style="color:#F1F5F9;font-size:0.92rem;flex:1;">{e['message']}</span>
                        <span class="pill" style="background:#1E293B;color:#CBD5E1;">@{e['zone']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with st.expander("Formatted Event Table"):
                df = pd.DataFrame(filtered_evts)[["ts", "track_id", "cls", "color", "type", "zone", "message"]]
                st.dataframe(df, use_container_width=True, hide_index=True)

    # --- TAB 3: FRAMES & TELEMETRY ---
    with tab_frames:
        if selected_name.startswith("Real Night Patrol") and WALKTHROUGH_VIDEO.exists():
            with st.expander("🎬 Watch Full Annotated Patrol Video (with Synced Voiceover)", expanded=False):
                st.video(str(WALKTHROUGH_VIDEO))
                st.caption(
                    "Full 89.2 s patrol summary (2x playback, 447 frames): red boxes indicate restricted zones "
                    "(`dock`, `garage`), green boxes indicate open zones (`main gate`, `perimeter`), synced with RGB event logs and alerts."
                )

        if not frames:
            st.info("No frames available.")
        else:
            ctrl1, ctrl2, ctrl3 = st.columns([3, 1, 1])
            with ctrl2:
                show_zones = st.toggle("Zones", value=True)
            with ctrl3:
                show_boxes = st.toggle("Boxes", value=True)
            with ctrl1:
                pos = st.slider(
                    "Timeline Frame",
                    min_value=0,
                    max_value=max_pos,
                    format="Frame %d",
                    key="timeline_pos",
                )

            cur_frame = frames[pos]
            fid = int(cur_frame["frame_id"])  # type: ignore[arg-type]
            dets = _get_frame_detections(db_path, fid)
            thumb = _find_nearest_thumb(frames, pos)

            left_col, right_col = st.columns([3, 2])
            with left_col:
                rendered = _render_frame_overlay(cur_frame, dets, zones, thumb, show_zones=show_zones, show_boxes=show_boxes)
                st.image(rendered, use_container_width=True)
                st.caption(f"**Scene Description:** {cur_frame['description']}")
                if flags.vlm_captions and cur_frame.get("description_vlm"):
                    st.info(f"🧠 **Keyframe VLM Caption:** {cur_frame['description_vlm']}")

            with right_col:
                tel: dict[str, object] = cur_frame["telemetry"]  # type: ignore[assignment]
                st.markdown("### 🛰️ Drone Telemetry")
                t1, t2 = st.columns(2)
                t1.metric("Simulated Clock", cur_frame["ts"].strftime("%H:%M:%S"))  # type: ignore[union-attr]
                t2.metric("Patrol Zone", str(tel.get("zone") or "perimeter"))
                t3, t4 = st.columns(2)
                t3.metric("Altitude", f"{tel['alt_m']} m")
                t4.metric("Speed", f"{tel['speed_mps']} m/s")
                batt = float(tel["battery_pct"])  # type: ignore[arg-type]
                st.progress(min(100, max(0, int(round(batt)))), text=f"Battery: {batt:.1f}%")

                st.markdown("### 🎯 Detections in Frame")
                if not dets:
                    st.caption("No tracked objects in this frame.")
                else:
                    for d in dets:
                        rgb_html = ""
                        if d["rgb"]:
                            r, g, b = d["rgb"]  # type: ignore[misc]
                            rgb_html = f'<span class="swatch" style="background:rgb({r},{g},{b});"></span> `RGB({r},{g},{b})` '
                        restricted_now = is_zone_restricted(d["zone"], cur_frame["ts"], zones)  # type: ignore[arg-type]
                        badge = "🔴 RESTRICTED" if restricted_now else "🟢 OPEN"
                        st.markdown(
                            f"- **#{d['track_id']} {d['color'] or ''} {d['cls']}** ({d['conf']:.2f}) · {rgb_html}@{d['zone']} · {badge}",
                            unsafe_allow_html=True,
                        )

    # --- TAB 4: ASK ANALYST ---
    with tab_ask:
        st.markdown("### 💬 Grounded Patrol Q&A")
        st.caption("Answers strictly from SQLite index tools (`get_alerts`, `query_events`, `list_objects`, `track_history`, `search_frames`).")

        btn_cols = st.columns(4)
        clicked_q: str | None = None
        for idx, q_text in enumerate(SUGGESTED_QUESTIONS):
            if btn_cols[idx].button(q_text, use_container_width=True):
                clicked_q = q_text

        chat_key = f"chat_history_{selected_name}"
        if chat_key not in st.session_state:
            st.session_state[chat_key] = []

        user_q = st.chat_input("Ask about objects, alerts, timestamps, or zones...")
        active_q = clicked_q or user_q

        if active_q:
            res = answer_question(active_q, store, use_llm=True)
            st.session_state[chat_key].append(
                {"question": active_q, "answer": res["answer"], "tool": res["tool_used"], "data": res["data"]}
            )

        for item in st.session_state[chat_key]:
            with st.chat_message("user"):
                st.write(item["question"])
            with st.chat_message("assistant"):
                st.write(item["answer"])
                st.caption(f"Tool used: `{item['tool']}`")
                if item["data"]:
                    with st.expander("View Grounded Tool Evidence"):
                        st.json(item["data"][:10] if isinstance(item["data"], list) else item["data"])

    if tab_eval is not None:
        with tab_eval:
            st.markdown("### 📊 Measured Evaluation (Hand-Labeled Ground Truth)")
            if EVAL_METRICS_JSON.exists():
                metrics = json.loads(EVAL_METRICS_JSON.read_text(encoding="utf-8"))
                base_m = metrics["baseline"]
                up_m = metrics["upgrade"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric(
                    "Det Recall",
                    f"{up_m['overall_detection']['recall']:.3f}",
                    delta=f"{up_m['overall_detection']['recall'] - base_m['overall_detection']['recall']:+.3f}",
                )
                c2.metric(
                    "Det Precision",
                    f"{up_m['overall_detection']['precision']:.3f}",
                    delta=f"{up_m['overall_detection']['precision'] - base_m['overall_detection']['precision']:+.3f}",
                )
                c3.metric(
                    "Alert Recall",
                    f"{up_m['alerts']['recall']:.3f}",
                    delta=f"{up_m['alerts']['recall'] - base_m['alerts']['recall']:+.3f}",
                )
                c4.metric(
                    "Upgrade CPU Latency",
                    f"{up_m['ms_per_frame']:.1f} ms/f",
                    delta=f"{up_m['ms_per_frame'] - base_m['ms_per_frame']:+.1f} ms/f",
                    delta_color="inverse",
                )
                if EVAL_RESULTS_MD.exists():
                    st.markdown(EVAL_RESULTS_MD.read_text(encoding="utf-8"))
            elif EVAL_RESULTS_MD.exists():
                st.markdown(EVAL_RESULTS_MD.read_text(encoding="utf-8"))
            else:
                labels_status = "found" if EVAL_LABELS_CSV.exists() else "not found"
                st.warning(
                    f"No evaluation results generated yet (`eval/labels.csv` is {labels_status}). "
                    "Labels are never fabricated automatically."
                )
                st.markdown(
                    """
                    To generate measured per-class precision/recall & CPU latency deltas:
                    1. Hand-label ~50 frames in `eval/labels.csv` with columns:
                       `frame_id,cls,x1,y1,x2,y2,expected_alert_rule`
                    2. Run offline:
                       ```bash
                       python scripts/eval.py --labels eval/labels.csv --upgrade sahi
                       ```
                    3. Refresh this dashboard to inspect `eval/results.md` and `eval/metrics.json`.
                    """
                )


if __name__ == "__main__":
    main()
