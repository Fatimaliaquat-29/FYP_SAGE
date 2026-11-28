# Medication events on the caregiver dashboard (Phase 6): what is built, what is left

## Built on `medical_adherence` (behind a feature flag, off by default)
- `src/adherence/dashboard_adapter.py` turns each dose outcome into a record in the dashboard's own import format (`event_id, patient, timestamp, type, severity, confidence, source, description, details`). Text only, no frames.
- `DashboardSink` sends it. Two modes, set in `configs/adherence.yaml` under `dashboard:`:
  - `dry_run` (default): appends JSON lines to `results/medication_adherence/dashboard_events.jsonl`.
  - `post`: `POST /api/events` with the dashboard API key from `$SAGE_DASHBOARD_API_KEY`. **Loopback URLs only**; any other host is refused.
- Severity: `MISSED` and `DOUBLE_DOSE` → `high`; `UNCONFIRMED` and `UNKNOWN` → `medium`; `TAKEN` and `LATE` → `low`.
- Syrup outcomes say the method (`from_bottle`, `spoon`, `cup`) and "amount not measured".
- `details.provisional_rules = true` on every record until the team signs off the rules.

## Example record
```json
{"event_id": "med:P001:morning_tablets:1795850000", "patient": "P001",
 "timestamp": "2026-11-29T03:13:20Z", "type": "medication", "severity": "high",
 "confidence": 0.93, "source": "live", "description": "Dose missed: the medicine was not touched",
 "details": {"outcome": "MISSED", "dose_id": "morning_tablets", "form": "tablet", "method": "tablet",
             "reason": "container not touched while person visible", "visible_share": 0.93,
             "episodes": 0, "provisional_rules": true}}
```

## Still needed on the dashboard side (the dashboard code lives on `main`, not on this branch)
The dashboard rejects `type: "medication"` today. To accept it:
1. `dashboard/schema.sql`: widen the check on `events.type` to `CHECK (type IN ('fall', 'gait_risk', 'medication'))`. SQLite cannot alter a CHECK in place, so add a migration step in `manage.py init-db`, the same way schema v4 upgraded v2/v3 databases without data loss.
2. `dashboard/sage_dashboard/queries.py`: add `"medication"` to `EVENT_TYPES`.
3. `presenters.py` / templates: a label and icon for medication events. Show `details.method`, and for `UNCONFIRMED` the VLM's advisory verdict (`details.vlm.verdict`), worded as a suggestion, never as a confirmation.
4. Tests: an ingestion test with the example record above.

Until then, keep `dashboard.mode: dry_run`.

## Wiring the monitor into the live demo (later)
`AdherenceMonitor.push(t, landmarks, world, frame)` takes the landmarks the fall pipeline already computed. A caller passes `on_outcome=DashboardSink(cfg).send`. It must be added **next to** the fall loop (e.g. in the dashboard's `demo_service`), behind `adherence.enabled`, and never inside `realtime_fall_detection.py`'s fall decision path.
