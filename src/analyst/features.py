"""Feature flag loader for config/features.yaml (all flags default False if missing)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel

DEFAULT_FEATURES_PATH = Path(__file__).resolve().parents[2] / "config" / "features.yaml"


class FeatureFlags(BaseModel):
    """Boolean feature toggles; False preserves exact MVP baseline behaviour."""

    battery_hud: bool = False
    alert_evidence: bool = False
    zone_map: bool = False
    evaluation_tab: bool = False
    vehicle_familiarity: bool = False
    vlm_captions: bool = False
    llm_severity: bool = False


def load_features(path: str | Path | None = None) -> FeatureFlags:
    """Load feature flags from YAML; returns all-False defaults if file is absent."""
    cfg_path = Path(path) if path is not None else DEFAULT_FEATURES_PATH
    if not cfg_path.exists():
        return FeatureFlags()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return FeatureFlags(**raw.get("features", {}))
