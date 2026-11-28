"""Dose outcomes -> caregiver-dashboard event records (behind a feature flag).

The record format is the dashboard's own import format (dashboard/README.md on
main, "Import format"): event_id, patient, timestamp, type, severity,
confidence, source, description, details. Text only: no frames, ever.

The dashboard does NOT accept ``type: "medication"`` yet. Its events table has
CHECK (type IN ('fall', 'gait_risk')) and sources.validate_event checks
queries.EVENT_TYPES. docs/MEDICATION_DASHBOARD_INTEGRATION.md lists the exact
change needed on the dashboard side. Until it is made, keep
``dashboard.mode: dry_run``: records are written to a local JSON-lines file.

``post`` mode sends only to a loopback dashboard URL (local_only.require_loopback).
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import requests

from .config import REPO_ROOT
from .events import DOUBLE_DOSE, LATE, MISSED, TAKEN, UNCONFIRMED, UNKNOWN
from .local_only import require_loopback

EVENT_TYPE = "medication"
SEVERITY = {MISSED: "high", DOUBLE_DOSE: "high", UNCONFIRMED: "medium", UNKNOWN: "medium",
            LATE: "low", TAKEN: "low"}
PLAIN = {
    TAKEN: "Medicine taken",
    LATE: "Medicine taken late",
    MISSED: "Dose missed: the medicine was not touched",
    UNCONFIRMED: "Could not confirm the dose; please check",
    DOUBLE_DOSE: "Possible double dose: please check",
    UNKNOWN: "Could not see the person during the dose window",
}
MAX_TEXT = {"event_id": 200, "patient": 64, "source": 200, "description": 500}
MAX_DETAILS_BYTES = 4000


def iso_utc(epoch_s):
    return datetime.fromtimestamp(epoch_s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def outcome_to_record(outcome, patient, source, occurred_at_epoch):
    method = outcome.method
    description = PLAIN[outcome.outcome]
    if outcome.outcome in (TAKEN, LATE) and outcome.form == "liquid":
        description += f" ({method.replace('_', ' ')}; amount not measured)"
    details = {
        "outcome": outcome.outcome,
        "dose_id": outcome.dose_id,
        "form": outcome.form,
        "method": method,
        "reason": outcome.reason,
        "visible_share": None if outcome.visible_share is None else round(outcome.visible_share, 3),
        "episodes": len(outcome.episodes),
        "provisional_rules": True,
    }
    if outcome.vlm:
        details["vlm"] = {k: outcome.vlm.get(k) for k in ("ok", "verdict", "confidence", "form_seen",
                                                          "description", "error", "prompt_version")}
    return {
        "event_id": f"med:{patient}:{outcome.dose_id}:{int(occurred_at_epoch)}",
        "patient": patient,
        "timestamp": iso_utc(occurred_at_epoch),
        "type": EVENT_TYPE,
        "severity": SEVERITY[outcome.outcome],
        "confidence": round(float(outcome.confidence), 3),
        "source": source,
        "description": description,
        "details": details,
    }


def validate_record(record):
    """Problems (list of str) against the dashboard's limits; [] if the record is fine."""
    problems = []
    for key in ("event_id", "patient", "timestamp", "type", "confidence", "source"):
        if key not in record or record[key] in (None, ""):
            problems.append(f"missing {key}")
    for key, limit in MAX_TEXT.items():
        if key in record and record[key] is not None and len(str(record[key])) > limit:
            problems.append(f"{key} longer than {limit}")
    conf = record.get("confidence")
    if not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
        problems.append("confidence must be 0..1")
    if record.get("severity") not in ("low", "medium", "high"):
        problems.append("bad severity")
    if len(json.dumps(record.get("details", {}), sort_keys=True).encode("utf-8")) > MAX_DETAILS_BYTES:
        problems.append("details too large")
    return problems


class DashboardSink:
    """Sends (or, in dry_run, writes locally) one record per dose outcome. Never raises."""

    def __init__(self, cfg, session=None, clock=None):
        d = cfg.dashboard
        self.enabled = bool(d.enabled)
        self.mode = d.mode
        if self.mode not in ("dry_run", "post"):
            raise ValueError(f"dashboard.mode must be dry_run or post, got {self.mode!r}")
        path = Path(d.dry_run_path)
        self.dry_run_path = path if path.is_absolute() else REPO_ROOT / path
        self.base_url = str(d.base_url).rstrip("/")
        if self.enabled and self.mode == "post":
            require_loopback(self.base_url, "dashboard post")
        self.api_key_env = d.api_key_env
        self.patient = d.patient
        self._session = session or requests.Session()
        self._clock = clock

    def send(self, outcome, source="live", occurred_at_epoch=None):
        if not self.enabled:
            return {"sent": False, "reason": "dashboard feature flag is off"}
        when = occurred_at_epoch if occurred_at_epoch is not None else (self._clock() if self._clock else
                                                                         datetime.now(timezone.utc).timestamp())
        record = outcome_to_record(outcome, self.patient, source, when)
        problems = validate_record(record)
        if problems:
            return {"sent": False, "reason": "invalid record", "problems": problems}
        if self.mode == "dry_run":
            self.dry_run_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.dry_run_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
            return {"sent": False, "dry_run": True, "path": str(self.dry_run_path), "record": record}
        key = os.environ.get(self.api_key_env, "")
        if not key:
            return {"sent": False, "reason": f"no API key in ${self.api_key_env}"}
        try:
            r = self._session.post(self.base_url + "/api/events", json=record,
                                   headers={"Authorization": f"Bearer {key}"}, timeout=(3, 10))
        except requests.RequestException as exc:
            return {"sent": False, "reason": f"connection: {type(exc).__name__}"}
        return {"sent": r.status_code in (200, 201), "status": r.status_code, "body": r.text[:500]}
