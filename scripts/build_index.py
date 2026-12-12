"""Offline index builder: adapter -> pipeline -> SQLite database."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import yaml

from analyst.adapters.text_adapter import TextAdapter
from analyst.adapters.video_adapter import VideoAdapter
from analyst.features import load_features
from analyst.pipeline import run as run_pipeline
from analyst.sim.telemetry import TelemetrySimulator
from analyst.store import AnalystStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build SQLite analyst index from video or text scenario.")
    parser.add_argument("--source", choices=["video", "text"], default="video")
    parser.add_argument("--scenario", type=Path, default=None, help="Scenario JSON (text) or YAML (video).")
    parser.add_argument("--db", type=Path, default=None, help="Output SQLite DB path.")
    parser.add_argument("--rules", type=Path, default=Path("config/rules.yaml"))
    parser.add_argument("--zones", type=Path, default=Path("config/zones.yaml"))
    args = parser.parse_args(argv)

    if args.source == "text":
        scenario_path = args.scenario or Path("data/scenarios/night_loiter.json")
        db_path = args.db or Path("data/scenarios") / f"{scenario_path.stem}.db"
        adapter = TextAdapter(scenario_path)
    else:
        cfg_path = args.scenario or Path("config/scenario.yaml")
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        db_path = args.db or Path("data/analyst.db")
        start_dt = datetime.fromisoformat(cfg["start_time"])
        flags = load_features()
        tel_sim: TelemetrySimulator | None = None
        if flags.battery_hud and "telemetry" in cfg:
            tcfg = cfg["telemetry"]
            tel_sim = TelemetrySimulator(
                start_time=start_dt,
                start_battery_pct=float(tcfg.get("start_battery_pct", 95.0)),
                drain_per_min=float(tcfg.get("drain_per_min", 1.5)),
            )
            for fault in tcfg.get("faults", []):
                tel_sim.inject_fault(
                    kind=fault["kind"],
                    at_t=float(fault["at_t"]),
                    value=float(fault["value"]) if fault.get("value") is not None else None,
                )
        adapter = VideoAdapter(
            video_path=Path(cfg["video"]),
            start_time=start_dt,
            zones_path=Path(cfg.get("zones_config", args.zones)),
            stride_fps=float(cfg.get("stride_fps", 5.0)),
            thumbs_dir=Path(cfg.get("thumbs_dir", "data/thumbs")),
            telemetry_sim=tel_sim,
        )
        args.zones = Path(cfg.get("zones_config", args.zones))

    store = AnalystStore(db_path)
    result = run_pipeline(adapter, store, rules_path=args.rules, zones_path=args.zones)
    events = result["events"]
    alerts = result["alerts"]
    stats = result["stats"]

    print(f"Built index: {db_path}")
    print(f"Summary stats: {stats}")
    print("Logs:")
    for e in events:
        print(f"  - [{e.type}] {e.message}")
    print("Alerts:")
    for a in alerts:
        print(f"  - [{a.severity}] ({a.rule_id}) {a.message} -> {a.recommendation}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
