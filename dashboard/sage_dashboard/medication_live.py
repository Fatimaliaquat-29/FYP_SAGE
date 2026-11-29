"""Live medication check for the demo loop (only with MEDICATION_ENABLED).

``VideoProcessingService(..., medication=LiveMedicationHook(...))`` calls ``on_frame`` once per
frame, after fall detection has finished with that frame. The hook:

* reads the caregiver's medicines and medicine spot from this dashboard's own tables (the
  config files are the fallback: configs/adherence.yaml zone + no schedule means nothing to do);
* maps each medicine time ("HH:MM", local) onto the stream clock for today;
* feeds the pose the fall pipeline already computed (no second pose model) to the adherence
  monitor, which rate-limits itself (10 Hz) and costs well under a millisecond per frame;
* stores each decided dose like POST /api/medication would (validated, de-duplicated) and
  raises a missed-dose alert for MISSED only.

Every error is caught and counted (``errors``, ``last_error``): the medication check can never
stop or slow fall detection by raising. No frame or image is kept.
"""

import sys
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path

from . import live, queries

REPO_ROOT = Path(__file__).resolve().parents[2]


def _adherence():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.adherence import config, dashboard_adapter, dashboard_settings, monitor
    return config, dashboard_adapter, dashboard_settings, monitor


class LiveMedicationHook:
    def __init__(self, db_path, patient_external_id, cfg=None, now=None):
        self.db_path = db_path
        self.patient = patient_external_id
        self._now = now or (lambda: datetime.now().astimezone())
        self.cfg = cfg
        self.monitor = None
        self.status = "not started"
        self.errors = 0
        self.last_error = None
        self.stored = 0
        self._day = None
        self._stream_to_epoch = None

    # --- schedule ------------------------------------------------------------------
    def _setup(self, conn, patient_id):
        from .medication import PIPELINE_METHOD
        plans = []
        for r in queries.medication_plans_for_patient(conn, patient_id):
            plans.append({"plan_id": r["id"], "form": r["form"], "method": PIPELINE_METHOD[r["method"]],
                          "n_per_dose": r["n_per_dose"], "times": queries.medication_plan_times(conn, r["id"]),
                          "window_before_min": r["window_before_min"], "window_after_min": r["window_after_min"],
                          "late_grace_min": r["late_grace_min"]})
        spot = queries.get_medication_spot(conn, patient_id)
        return {"plans": plans, "person": queries.get_medication_person_settings(conn, patient_id),
                "spot": None if spot is None else {"rect": [spot["x_min"], spot["y_min"], spot["x_max"], spot["y_max"]]}}

    def _build(self, stream_t):
        self._day = self._now().date()          # tried today, even if it fails below: no retry per frame
        config, _, settings, monitor = _adherence()
        self.cfg = self.cfg or config.load_config()
        # A short-lived connection (once a day here, once per decided dose in _store): the service
        # never has to close anything for the hook.
        with closing(queries.connect(self.db_path)) as conn:
            self._build_with(conn, stream_t, settings, monitor)

    def _build_with(self, conn, stream_t, settings, monitor):
        if not queries.medication_setup_ready(conn):
            self.monitor, self.status = None, "medicine tables not set up (manage.py init-medication)"
            return
        patient_id = queries.get_patient_id_by_external(conn, self.patient)
        if patient_id is None:
            self.monitor, self.status = None, f"no person {self.patient!r}"
            return
        now = self._now()
        since_midnight = now.hour * 3600 + now.minute * 60 + now.second + now.microsecond / 1e6
        day_start = stream_t - since_midnight
        self._stream_to_epoch = now.timestamp() - stream_t
        setup = self._setup(conn, patient_id)
        doses = settings.doses_from_setup(setup, day_start)
        zone = settings.zone_from_setup(setup)
        if zone is None and self.cfg.zone.rect is not None:
            zone = monitor.MedicationZone(self.cfg.zone.rect)
        self._day = now.date()
        if not doses or zone is None:
            self.monitor = None
            self.status = "no medicines set up" if not doses else "no medicine spot marked"
            return
        cfg = settings.apply_person_settings(self.cfg, setup)      # e.g. lying down allowed: posture guard off
        self.monitor = monitor.AdherenceMonitor(cfg, doses, zone=zone, on_outcome=self._store)
        self.status = f"watching {len(doses)} dose(s) today" + (
            " (lying down allowed)" if setup["person"]["lying_down_ok"] else "")

    # --- per frame -----------------------------------------------------------------
    def on_frame(self, stream_t, landmarks, visibility, frame_size):
        try:
            if self._day != self._now().date():
                self._build(stream_t)               # once per day (and at the first frame)
            if self.monitor is None:
                return
            lm = None
            if landmarks:
                import numpy as np
                vis = list(visibility or [1.0] * len(landmarks))
                lm = np.array([[x, y, 0.0, v] for (x, y), v in zip(landmarks, vis)], dtype=float)
                if lm.shape[0] < 33:
                    lm = None
            self.monitor.push(float(stream_t), lm, frame_size=frame_size)
        except Exception as exc:   # never into the fall loop
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"

    def reload(self):
        """Pick up changed settings at the next frame."""
        self._day = None


    # --- output --------------------------------------------------------------------
    def _store(self, outcome):
        from .medication import RecordError, raise_missed_alert, validate
        _, adapter, _, _ = _adherence()
        offset = self._stream_to_epoch or 0.0
        rec = adapter.outcome_to_record(outcome, patient=self.patient, source="live",
                                        to_epoch=lambda t: t + offset, decided_at_epoch=time.time())
        try:
            row = validate(rec)
        except RecordError as exc:
            self.errors += 1
            self.last_error = f"record refused: {exc}"
            return
        with closing(queries.connect(self.db_path)) as conn:
            patient_id = queries.get_patient_id_by_external(conn, row.pop("patient"))
            if patient_id is not None and queries.insert_medication_dose(conn, row, patient_id):
                raise_missed_alert(conn, row, patient_id)
                conn.commit()
                self.stored += 1
                live.notify()
