"""Dose outcomes -> caregiver-dashboard medication records (behind a feature flag).

The dashboard keeps medication results in its own, additive table
(``medication_doses``, dashboard/schema_medication.sql) and takes them on
``POST /api/medication`` (same API key as /api/events). The existing ``events``
table and its CHECK constraint are not touched. Text only: no frames, ever.

Each record carries the whole audit trail of one dose: the rule outcome, the
VLM answer and its reason, the policy row that fired and the final outcome.

Modes (configs/adherence.yaml ``dashboard:``):
  dry_run (default)  append JSON lines to a local file;
  post               send to the dashboard; loopback URLs only (local_only).
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import requests

from .config import REPO_ROOT
from .events import DOUBLE_DOSE, LATE, MISSED, OUTCOMES, TAKEN, UNCONFIRMED, UNKNOWN
from .local_only import require_loopback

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
VLM_ANSWERS = ("YES", "NO", "CANNOT_TELL", "NOT_ASKED")
MAX_TEXT = {"dose_key": 200, "patient": 64, "dose_id": 100, "source": 200, "reason": 300,
            "vlm_reason": 300, "description": 300}
MAX_DETAILS_BYTES = 4000


def iso_utc(epoch_s):
    return datetime.fromtimestamp(epoch_s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def outcome_to_record(outcome, patient, source, to_epoch, decided_at_epoch):
    """One medication record. ``to_epoch`` maps monitor-clock seconds to Unix time."""
    audit = outcome.audit or {}
    final = outcome.outcome
    description = PLAIN[final]
    if final in (TAKEN, LATE) and outcome.form == "liquid":
        description += f" ({outcome.method.replace('_', ' ')}; amount not measured)"
    details = {k: audit.get(k) for k in ("vlm_error", "prompt_version", "n_frames", "frame_gap_s", "cues_seen",
                                         "cues_missed", "queue_wait_s", "latency_s")}
    details.update(visible_share=None if outcome.visible_share is None else round(outcome.visible_share, 3),
                   episodes=len(outcome.episodes), provisional_rules=True)
    w0 = to_epoch(outcome.window_start)
    return {
        "dose_key": f"med:{patient}:{outcome.dose_id}:{int(w0)}",
        "patient": patient,
        "dose_id": outcome.dose_id,
        "window_start": iso_utc(w0),
        "window_end": iso_utc(to_epoch(outcome.window_end)),
        "decided_at": iso_utc(decided_at_epoch),
        "form": outcome.form,
        "method": outcome.method,
        "rule_outcome": outcome.rule_outcome or final,
        "final_outcome": final,
        "severity": SEVERITY[final],
        "confidence": round(float(outcome.confidence), 3),
        "reason": (outcome.reason or "")[:300],
        "vlm_answer": audit.get("vlm_answer", "NOT_ASKED"),
        "vlm_reason": (audit.get("vlm_reason") or "")[:300],
        "vlm_status": audit.get("vlm_status", "not_asked"),
        "policy_row": audit.get("policy_row", "not_asked"),
        "touch_seen": bool(audit.get("touch_seen")) if audit.get("touch_seen") is not None else None,
        "description": description,
        "source": source,
        "details": details,
    }


def validate_record(record):
    """Problems (list of str) against the dashboard's medication limits; [] if fine."""
    problems = []
    for key in ("dose_key", "patient", "dose_id", "window_start", "window_end", "decided_at", "form",
                "method", "rule_outcome", "final_outcome", "source"):
        if record.get(key) in (None, ""):
            problems.append(f"missing {key}")
    for key, limit in MAX_TEXT.items():
        if record.get(key) is not None and len(str(record[key])) > limit:
            problems.append(f"{key} longer than {limit}")
    for key in ("rule_outcome", "final_outcome"):
        if record.get(key) not in OUTCOMES:
            problems.append(f"{key} must be one of {OUTCOMES}")
    if record.get("vlm_answer") not in VLM_ANSWERS:
        problems.append(f"vlm_answer must be one of {VLM_ANSWERS}")
    if record.get("rule_outcome") in (MISSED, UNKNOWN) and record.get("final_outcome") != record.get("rule_outcome"):
        problems.append("a MISSED or UNKNOWN rule outcome can never be changed")
    conf = record.get("confidence")
    if not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
        problems.append("confidence must be 0..1")
    if len(json.dumps(record.get("details", {}), sort_keys=True, default=str).encode("utf-8")) > MAX_DETAILS_BYTES:
        problems.append("details too large")
    return problems


class DashboardSink:
    """Sends (or, in dry_run, writes locally) one record per final dose outcome. Never raises."""

    def __init__(self, cfg, session=None, clock=None, to_epoch=None):
        d = cfg.dashboard
        self.enabled = bool(d.enabled)
        self.mode = d.mode
        if self.mode not in ("dry_run", "post"):
            raise ValueError(f"dashboard.mode must be dry_run or post, got {self.mode!r}")
        path = Path(d.dry_run_path)
        self.dry_run_path = path if path.is_absolute() else REPO_ROOT / path
        self.base_url = str(d.base_url).rstrip("/")
        self.endpoint = d.get("endpoint", "/api/medication")
        if self.enabled and self.mode == "post":
            require_loopback(self.base_url, "dashboard post")
        self.api_key_env = d.api_key_env
        self.patient = d.patient
        self._session = session or requests.Session()
        self._clock = clock or (lambda: datetime.now(timezone.utc).timestamp())
        self._to_epoch = to_epoch or (lambda t: t)
        self.sent = []

    def send(self, outcome, source="live"):
        if not self.enabled:
            return {"sent": False, "reason": "dashboard feature flag is off"}
        try:
            record = outcome_to_record(outcome, self.patient, source, self._to_epoch, self._clock())
        except Exception as exc:
            return {"sent": False, "reason": f"could not build record: {type(exc).__name__}: {exc}"}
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
            r = self._session.post(self.base_url + self.endpoint, json=record,
                                   headers={"Authorization": f"Bearer {key}"}, timeout=(3, 10))
        except requests.RequestException as exc:
            return {"sent": False, "reason": f"connection: {type(exc).__name__}"}
        res = {"sent": r.status_code in (200, 201), "status": r.status_code, "body": r.text[:500]}
        self.sent.append(res)
        return res
