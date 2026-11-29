"""Caregiver settings from the dashboard (medicines, times, windows, medicine spot), with the
config files as the fallback.

    doses, zone, source = resolve(cfg, day_start)

* If the dashboard (loopback only) has medicines for ``cfg.dashboard.patient``, the day's doses
  come from them, each with its own window and grace minutes, and ``dose_id`` is
  ``plan<id>@HH:MM`` (the dashboard uses the same name to clear its due-time reminder).
* The medicine spot comes from the dashboard when one is saved there, otherwise from
  ``configs/adherence.yaml: zone.rect``.
* Anything missing or unreachable falls back to the files: the YAML schedule
  (configs/dose_schedule.example.yaml format) and the config zone. ``source`` says which was used.

The dashboard endpoint is GET /api/medication/setup?patient=<id> with the same API key as
/api/medication. Nothing but the patient id is sent.
"""

import os

from .decision import DoseEntry
from .local_only import require_loopback
from .schedule import load_schedule, parse_due
from .zones import MedicationZone

SETUP_ENDPOINT = "/api/medication/setup"


def fetch_dashboard_setup(base_url, patient, api_key, session=None, timeout_s=5.0):
    """The dashboard's settings JSON, or None if it is unreachable, refuses, or has none."""
    import requests
    base_url = str(base_url).rstrip("/")
    require_loopback(base_url, "dashboard settings")
    if not api_key:
        return None
    s = session or requests.Session()
    try:
        r = s.get(base_url + SETUP_ENDPOINT, params={"patient": patient},
                  headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout_s)
    except requests.RequestException:
        return None
    if r.status_code != 200:
        return None
    try:
        return r.json()
    except ValueError:
        return None


def person_overrides(setup):
    """Config overrides from the caregiver's per-person settings (dotted keys; {} = the defaults).

    lying_down_ok: the person may take medicine lying down, so the posture guard is off for them.
    """
    person = (setup or {}).get("person") or {}
    return {"contact.max_torso_tilt_deg": None} if person.get("lying_down_ok") else {}


def apply_person_settings(cfg, setup):
    """``cfg`` with the per-person overrides applied (the same object when there are none)."""
    from .config import Cfg, _dotted_to_nested, _merge
    overrides = person_overrides(setup)
    if not overrides:
        return cfg
    data = cfg.to_dict()
    _merge(data, _dotted_to_nested(overrides))
    return Cfg(data)


def doses_from_setup(setup, day_start):
    """DoseEntry list for one day from the dashboard's plans (``day_start`` = monitor clock at local midnight)."""
    out = []
    for plan in (setup or {}).get("plans") or []:
        for hhmm in plan.get("times") or []:
            out.append(DoseEntry(
                dose_id=f"plan{plan['plan_id']}@{hhmm}", due_t=parse_due(hhmm, day_start),
                form=plan["form"], method=plan["method"], n_expected=int(plan.get("n_per_dose", 1)),
                window_before_min=plan.get("window_before_min"), window_after_min=plan.get("window_after_min"),
                late_grace_min=plan.get("late_grace_min")))
    return sorted(out, key=lambda d: d.due_t)


def zone_from_setup(setup):
    spot = (setup or {}).get("spot")
    if not spot or not spot.get("rect"):
        return None
    return MedicationZone(spot["rect"])


def resolve(cfg, day_start, schedule_path=None, fetch=fetch_dashboard_setup, session=None):
    """(doses, zone, source) with the dashboard first and the config files as fallback."""
    d = cfg.dashboard
    setup = None
    if d.get("base_url"):
        setup = fetch(d.base_url, d.get("patient"), os.environ.get(d.get("api_key_env") or "", ""), session=session)
    doses = doses_from_setup(setup, day_start) if setup else []
    zone = zone_from_setup(setup) if setup else None
    source = {"doses": "dashboard" if doses else "file", "zone": "dashboard" if zone else "file"}
    if not doses:
        doses = load_schedule(schedule_path, day_start=day_start) if schedule_path else []
        if not schedule_path:
            source["doses"] = "none"
    if zone is None:
        rect = cfg.zone.get("rect") if hasattr(cfg.zone, "get") else cfg.zone.rect
        zone = MedicationZone(rect) if rect else None
        if zone is None:
            source["zone"] = "none"
    return doses, zone, source
