"""Optional LLM severity re-scoring + tailored recommendation with rule fallback."""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from analyst.llm import LLMUnavailable, complete
from analyst.schemas import AlertSeverity
from analyst.store import AnalystStore

CompleterFn = Callable[[str, str], str]
_VALID_SEVS: set[str] = {"LOW", "MEDIUM", "HIGH"}


def _parse_llm_json(raw: str, fallback_sev: AlertSeverity, fallback_rec: str) -> tuple[AlertSeverity, str]:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    candidate = match.group(0) if match else raw
    try:
        data = json.loads(candidate)
        sev_raw = str(data.get("severity", fallback_sev)).strip().upper()
        sev: AlertSeverity = sev_raw if sev_raw in _VALID_SEVS else fallback_sev  # type: ignore[assignment]
        rec = str(data.get("recommendation", "")).strip() or fallback_rec
        return sev, rec
    except Exception:
        return fallback_sev, fallback_rec


def rescore_alerts_with_llm(
    store: AnalystStore,
    completer: CompleterFn | None = None,
) -> int:
    """Re-score alerts using alert + track history via LLM; fallback cleanly to rule severity."""
    fn = completer or complete
    alerts = store.alerts()
    updated = 0

    for a in alerts:
        rule_sev: AlertSeverity = a.rule_severity or a.severity
        hist = store.track_history(a.track_id) if a.track_id is not None else {"track": None, "events": []}
        track_info = hist.get("track")
        events = hist.get("events", [])
        prompt = (
            f"Alert: {a.rule_id} | Rule Severity: {rule_sev} | Zone: {a.zone} | "
            f"Time: {a.ts.isoformat()} | Message: {a.message}\n"
            f"Track Summary: {track_info}\n"
            f"Track Events Count: {len(events)}\n"  # type: ignore[arg-type]
            f"Rule Trace: {a.rule_trace or 'N/A'}\n"
            f'Respond ONLY as JSON: {{"severity": "LOW|MEDIUM|HIGH", "recommendation": "<specific 1-sentence action>"}}'
        )
        system = "You are a drone security triage analyst. Re-evaluate severity and tailor the dispatch action."
        try:
            raw = fn(prompt, system)
            llm_sev, llm_rec = _parse_llm_json(raw, rule_sev, a.recommendation)
        except LLMUnavailable:
            llm_sev = rule_sev
            llm_rec = a.recommendation
        except Exception:
            llm_sev = rule_sev
            llm_rec = a.recommendation

        store.update_alert_llm_scoring(
            alert_id=a.alert_id,
            rule_severity=rule_sev,
            llm_severity=llm_sev,
            llm_recommendation=llm_rec,
        )
        updated += 1
    return updated
