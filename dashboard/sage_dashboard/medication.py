"""Medication adherence pages and API (ADDITIVE; only when MEDICATION_ENABLED).

Registered by create_app() only when ``MEDICATION_ENABLED`` is true
(environment variable ``SAGE_MEDICATION_ENABLED=1``, or ``manage.py run
--medication``). With the flag off none of these routes exist and every
existing page renders exactly as before.

Data lives in its own table (../schema_medication.sql), added by
``manage.py init-medication`` after a backup copy of the database. The core
schema, its tables and its version number are not changed.

    POST /api/medication                     pipeline -> dashboard (API key, like /api/events)
    GET  /api/patients/<id>/medication       JSON list
    GET  /patients/<id>/medication           dose outcomes per window, with the VLM answer and reason
    GET  /medication/review                  caregiver review list: UNCONFIRMED doses not yet checked
    POST /medication/<row id>/reviewed       mark as checked (and /unreviewed to undo)
    GET  /patients/<id>/medication/setup     caregiver setup: medicines, times, windows, medicine spot
    POST /patients/<id>/medication/plans[/<plan id>[/delete]]   add / change / remove a medicine
    POST /patients/<id>/medication/spot      save the medicine spot (fractions of the frame)
    POST /patients/<id>/medication/snapshot[/delete]            the one local snapshot used for marking
    GET  /api/medication/setup?patient=P001  pipeline <- dashboard settings (API key, like /api/medication)
    POST /medication/alerts/<id>/check       "I've checked" on a missed-dose alert

All SQL lives in queries.py (the dashboard's rule); this module only calls it.
Text only: no frames or images are ever stored.
"""

import io
import json
import re
import secrets
import sqlite3
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

from flask import (Blueprint, abort, current_app, flash, g, jsonify, redirect, render_template, request,
                   send_file, url_for)

from . import get_db, live, queries
from . import presenters as p
from .auth import safe_next

bp = Blueprint("medication", __name__)

OUTCOMES = ("TAKEN", "LATE", "MISSED", "UNCONFIRMED", "DOUBLE_DOSE", "UNKNOWN")
VLM_ANSWERS = ("YES", "NO", "CANNOT_TELL", "NOT_ASKED")
FORMS = ("tablet", "liquid")
METHODS = ("tablet", "from_bottle", "spoon", "cup")
SEVERITIES = ("low", "medium", "high")
MAX_TEXT = {"dose_key": 200, "patient": 64, "dose_id": 100, "reason": 300, "vlm_reason": 300,
            "vlm_status": 40, "policy_row": 60, "description": 300, "source": 200}
MAX_DETAILS_BYTES = 4000
MAX_BATCH = 200
LIST_LIMIT = 200

OUTCOME_LABEL = {
    "TAKEN": "Taken", "LATE": "Taken late", "MISSED": "Missed", "UNCONFIRMED": "Not confirmed",
    "DOUBLE_DOSE": "Possible double dose", "UNKNOWN": "Could not see",
}
OUTCOME_HELP = {
    "TAKEN": "The camera saw the medicine being taken.",
    "LATE": "Taken, but after the dose window.",
    "MISSED": "The medicine was not touched while the person was in view.",
    "UNCONFIRMED": "Something happened, but it could not be confirmed. Please check.",
    "DOUBLE_DOSE": "It looked like the dose was taken twice. Please check.",
    "UNKNOWN": "The person was not in view enough to tell.",
}
VLM_LABEL = {"YES": "Yes", "NO": "No", "CANNOT_TELL": "Could not tell", "NOT_ASKED": "Not asked"}
METHOD_LABEL = {"tablet": "Tablet", "from_bottle": "Syrup from the bottle", "spoon": "Syrup by spoon",
                "cup": "Syrup by cup"}


class RecordError(ValueError):
    pass


# --- setup (used by manage.py init-medication) -----------------------------------------

def backup_database(db_path):
    """Consistent copy of the database into instance/backups/. Returns the backup path."""
    return queries.backup_database(db_path, "before-medication")


def apply_schema(db_path):
    """Add the medication table (IF NOT EXISTS). Never touches existing tables or the schema version."""
    queries.create_medication_tables(db_path)


def tables_ready(conn):
    return queries.medication_tables_ready(conn)


def _require_tables():
    if not tables_ready(get_db()):
        if request.path.startswith("/api/"):
            abort(503, description="Medication tables are not set up. Run: python dashboard/manage.py init-medication")
        abort(503, description="The medicines page is not set up yet. The person who manages this dashboard "
                               "needs to run: python dashboard/manage.py init-medication")


# --- records --------------------------------------------------------------------------

def _text(rec, key, required=True):
    value = rec.get(key)
    if value is None or value == "":
        if required:
            raise RecordError(f'missing "{key}"')
        return None
    if not isinstance(value, str):
        raise RecordError(f'"{key}" must be text')
    if key in MAX_TEXT and len(value) > MAX_TEXT[key]:
        raise RecordError(f'"{key}" is longer than {MAX_TEXT[key]} characters')
    return value


def _utc(rec, key):
    value = _text(rec, key)
    try:
        return queries.to_utc_string(queries.parse_utc_string(value))
    except ValueError:
        raise RecordError(f'"{key}" must look like 2026-11-28T08:00:00Z') from None


def validate(rec):
    """One medication record (src/adherence/dashboard_adapter.py format) -> row values."""
    if not isinstance(rec, dict):
        raise RecordError("each record must be an object")
    row = {k: _text(rec, k) for k in ("dose_key", "patient", "dose_id", "source")}
    for k in ("window_start", "window_end", "decided_at"):
        row[k] = _utc(rec, k)
    if row["window_end"] < row["window_start"]:
        raise RecordError('"window_end" is before "window_start"')
    for k, allowed in (("form", FORMS), ("method", METHODS), ("rule_outcome", OUTCOMES),
                       ("final_outcome", OUTCOMES), ("severity", SEVERITIES)):
        if rec.get(k) not in allowed:
            raise RecordError(f'"{k}" must be one of: {", ".join(allowed)}')
        row[k] = rec[k]
    if row["rule_outcome"] in ("MISSED", "UNKNOWN") and row["final_outcome"] != row["rule_outcome"]:
        raise RecordError("a MISSED or UNKNOWN rule outcome can never be changed")
    answer = rec.get("vlm_answer", "NOT_ASKED")
    if answer not in VLM_ANSWERS:
        raise RecordError(f'"vlm_answer" must be one of: {", ".join(VLM_ANSWERS)}')
    row["vlm_answer"] = answer
    conf = rec.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
        raise RecordError('"confidence" must be a number from 0 to 1')
    row["confidence"] = float(conf)
    for k in ("reason", "vlm_reason", "description"):
        row[k] = _text(rec, k, required=False)
    row["vlm_status"] = _text(rec, "vlm_status", required=False) or "not_asked"
    row["policy_row"] = _text(rec, "policy_row", required=False) or "not_asked"
    touch = rec.get("touch_seen")
    if touch is not None and not isinstance(touch, bool):
        raise RecordError('"touch_seen" must be true, false or null')
    row["touch_seen"] = None if touch is None else int(touch)
    details = rec.get("details") or {}
    if not isinstance(details, dict):
        raise RecordError('"details" must be an object')
    for banned in ("frames", "images", "image", "frame"):
        if banned in details:
            raise RecordError("records must not contain frames or images")
    row["details_json"] = json.dumps(details, ensure_ascii=False, sort_keys=True)
    if len(row["details_json"].encode("utf-8")) > MAX_DETAILS_BYTES:
        raise RecordError(f'"details" is larger than {MAX_DETAILS_BYTES} bytes')
    return row


def insert_dose(conn, row, patient_id):
    return queries.insert_medication_dose(conn, row, patient_id)


def present_dose(row, tz):
    start = p.local(row["window_start"], tz)
    end = p.local(row["window_end"], tz)
    today = p.now_utc().astimezone(tz).date()
    try:
        details = json.loads(row["details_json"] or "{}")
    except ValueError:
        details = {}
    changed = row["rule_outcome"] != row["final_outcome"]
    help_text = OUTCOME_HELP[row["final_outcome"]]
    if changed and row["final_outcome"] in ("TAKEN", "LATE"):
        # Never claim the camera saw it when only the vision check said yes.
        help_text = ("The rules could not confirm this dose; the vision check said it was taken. "
                     "That is a suggestion: if in doubt, check.")
    return {
        "id": row["id"], "dose_id": row["dose_id"],
        "day_label": p.format_day(start, today), "window_label": f"{p.format_clock(start)} to {p.format_clock(end)}",
        "window_start_local": start.isoformat(),
        "outcome": row["final_outcome"], "outcome_label": OUTCOME_LABEL[row["final_outcome"]],
        "outcome_help": help_text,
        "rule_outcome": row["rule_outcome"], "rule_label": OUTCOME_LABEL[row["rule_outcome"]],
        "changed_by_vlm": changed,
        "severity": row["severity"], "method_label": METHOD_LABEL.get(row["method"], row["method"]),
        "reason": row["reason"] or "", "vlm_answer": row["vlm_answer"], "vlm_label": VLM_LABEL[row["vlm_answer"]],
        "vlm_reason": row["vlm_reason"] or "", "vlm_status": row["vlm_status"], "policy_row": row["policy_row"],
        "prompt_version": details.get("prompt_version"),
        "reviewed": row["reviewed_at"] is not None,
        "reviewed_label": p.when_label(row["reviewed_at"], tz) if row["reviewed_at"] else None,
        "needs_review": row["final_outcome"] == "UNCONFIRMED" and row["reviewed_at"] is None,
        "patient_name": row["patient_name"] if "patient_name" in row.keys() else None,
        "patient_id": row["patient_id"],
    }


# --- API --------------------------------------------------------------------------

def _sent_key():
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("X-API-Key", "").strip()


@bp.post("/api/medication")
def receive_doses():
    expected = current_app.config.get("API_KEY")
    if not expected:
        return jsonify(error="Service Unavailable", message="No API key is configured."), 503
    sent = _sent_key()
    if not sent or not secrets.compare_digest(sent.encode("utf-8"), expected.encode("utf-8")):
        resp = jsonify(error="Unauthorized", message="A valid API key is required.")
        resp.headers["WWW-Authenticate"] = 'Bearer realm="sage"'
        return resp, 401
    if request.mimetype != "application/json":
        abort(415, description="Send the dose record as application/json.")
    limit = current_app.config["API_MAX_BYTES"]
    raw = request.get_data(cache=False)
    if len(raw) > limit:
        abort(413, description=f"Payload larger than {limit} bytes.")
    _require_tables()
    try:
        data = json.loads(raw)
    except ValueError:
        return jsonify(error="Bad Request", message="The body is not valid JSON."), 400
    records = data.get("doses") if isinstance(data, dict) and "doses" in data else [data]
    if not isinstance(records, list) or len(records) > MAX_BATCH:
        return jsonify(error="Bad Request", message=f'"doses" must be a list of at most {MAX_BATCH}.'), 400
    conn = get_db()
    added = duplicates = 0
    problems = []
    for i, rec in enumerate(records):
        try:
            row = validate(rec)
            patient_id = queries.get_patient_id_by_external(conn, row.pop("patient"))
            if patient_id is None:
                raise RecordError(f'unknown patient "{rec.get("patient")}"; add the person first')
            if insert_dose(conn, row, patient_id):
                added += 1
                raise_missed_alert(conn, row, patient_id)
            else:
                duplicates += 1
        except RecordError as exc:
            problems.append({"where": f"record {i + 1}", "message": str(exc)})
        except sqlite3.IntegrityError as exc:
            problems.append({"where": f"record {i + 1}", "message": f"rejected by the database: {exc}"})
    conn.commit()
    if added:
        live.notify()
    body = {"added": added, "duplicates": duplicates, "rejected": len(problems), "problems": problems}
    if not added and not duplicates and problems:
        return jsonify(error="Unprocessable Entity", message="No valid records.", **body), 422
    return jsonify(body), (201 if added else 200)


@bp.get("/api/patients/<int:patient_id>/medication")
def api_patient_medication(patient_id):
    _require_tables()
    conn = get_db()
    if queries.get_patient(conn, patient_id) is None:
        abort(404, description=f"No patient with id {patient_id}.")
    tz = p.get_tz(current_app.config["TIMEZONE"])
    return jsonify(doses=[present_dose(r, tz) for r in queries.medication_doses_for_patient(conn, patient_id, LIST_LIMIT)])


# --- pages ------------------------------------------------------------------------

def _live_context():
    tz = p.get_tz(current_app.config["TIMEZONE"])
    return {"live": True, "revision": queries.get_revision(get_db()), "updated_at": p.clock_now(tz)}


@bp.get("/patients/<int:patient_id>/medication")
def patient_medication(patient_id):
    _require_tables()
    conn = get_db()
    row = queries.get_patient(conn, patient_id)
    if row is None:
        abort(404, description="We could not find that person. They may have been removed.")
    tz = p.get_tz(current_app.config["TIMEZONE"])
    doses = [present_dose(r, tz) for r in queries.medication_doses_for_patient(conn, patient_id, LIST_LIMIT)]
    counts = queries.medication_outcome_counts(conn, patient_id)
    return render_template("medication.html", patient=p.present_patient(row), doses=doses,
                           counts=[(o, OUTCOME_LABEL[o], counts.get(o, 0)) for o in OUTCOMES],
                           to_review=[d for d in doses if d["needs_review"]], **_live_context())


@bp.get("/medication/review")
def review_page():
    _require_tables()
    tz = p.get_tz(current_app.config["TIMEZONE"])
    items = [present_dose(r, tz) for r in queries.medication_review_list(get_db(), LIST_LIMIT)]
    return render_template("medication_review.html", items=items, **_live_context())


def _dose_or_404(dose_row_id):
    _require_tables()
    row = queries.get_medication_dose(get_db(), dose_row_id)
    if row is None:
        abort(404, description="We could not find that dose. It may have been removed.")
    return row


@bp.post("/medication/<int:dose_row_id>/reviewed")
def mark_reviewed(dose_row_id):
    row = _dose_or_404(dose_row_id)
    queries.set_medication_reviewed(get_db(), dose_row_id, g.user["id"])
    live.notify()
    flash("Thank you. This dose is now marked as checked.", "success")
    return redirect(safe_next(request.form.get("next"))
                    or url_for("medication.patient_medication", patient_id=row["patient_id"]))


@bp.post("/medication/<int:dose_row_id>/unreviewed")
def mark_unreviewed(dose_row_id):
    row = _dose_or_404(dose_row_id)
    queries.clear_medication_reviewed(get_db(), dose_row_id)
    live.notify()
    flash("Done. It is back on the list of doses to check.", "success")
    return redirect(safe_next(request.form.get("next"))
                    or url_for("medication.patient_medication", patient_id=row["patient_id"]))


# =====================================================================================
# Caregiver setup (medicines, times, windows, medicine spot) and missed-dose alerts.
# Added 2026-11-29; additive like everything above. Stored: the medicine name, dose
# type, pills or spoonfuls per dose, the scheduled times, the window and grace
# minutes, the reminder switch, the spot as four fractions of the frame, and ONE
# local snapshot file per person (instance/medication_snapshots/), replaced when a
# new one is uploaded and removable at any time. Nothing else, and no video.
# =====================================================================================

DOSE_TYPES = {   # form field -> (form, method)
    "tablet": ("tablet", "tablet"), "from_bottle": ("liquid", "from_bottle"),
    "spoon": ("liquid", "spoon"), "cup": ("liquid", "cup"),
}
PIPELINE_METHOD = {"tablet": "oral", "from_bottle": "direct", "spoon": "spoon", "cup": "cup"}
# Defaults mirror configs/adherence.yaml (decision: window_before_min, window_after_min, late_grace_min).
DEFAULT_WINDOW = {"window_before_min": 30, "window_after_min": 60, "late_grace_min": 60}
LIMITS = {"n_per_dose": (1, 10), "window_before_min": (0, 240), "window_after_min": (5, 240),
          "late_grace_min": (0, 240)}
MAX_TIMES = 8
MIN_SPOT = 0.02                       # smallest spot side, as a fraction of the frame
TIME_RE = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")
SNAPSHOT_MAX_BYTES = 5 * 1024 * 1024
MINUTES_PER_DAY = 24 * 60


def _setup_ready():
    _require_tables()
    if not queries.medication_setup_ready(get_db()):
        abort(503, description="The medicine setup is not ready yet. The person who manages this dashboard "
                               "needs to run: python dashboard/manage.py init-medication")


def parse_times(text):
    """'8:00, 20:00' -> (['08:00', '20:00'], problems)."""
    parts = [x for x in re.split(r"[,;\s]+", (text or "").strip()) if x]
    times, problems = [], []
    for x in parts:
        m = TIME_RE.match(x)
        if not m:
            problems.append(f'"{x}" is not a time. Use the 24-hour clock, like 08:00 or 20:30.')
            continue
        hhmm = f"{int(m.group(1)):02d}:{m.group(2)}"
        if hhmm not in times:
            times.append(hhmm)
    if not parts:
        problems.append("Enter at least one time, like 08:00.")
    if len(times) > MAX_TIMES:
        problems.append(f"At most {MAX_TIMES} times per medicine.")
    return sorted(times), problems


def parse_plan(form):
    """Form fields -> (plan, times, problems). Never raises on bad input."""
    problems = []
    name = " ".join((form.get("name") or "").split())
    if not name:
        problems.append("Give the medicine a name, for example 'Morning tablets'.")
    elif len(name) > 80:
        problems.append("The name is longer than 80 characters.")
    dose_type = form.get("dose_type")
    if dose_type not in DOSE_TYPES:
        problems.append("Choose how the medicine is taken.")
        dose_type = "tablet"
    plan = {"name": name, "form": DOSE_TYPES[dose_type][0], "method": DOSE_TYPES[dose_type][1],
            "reminder_enabled": 1 if form.get("reminder_enabled") in ("1", "on", "yes") else 0}
    labels = {"n_per_dose": "Pills or spoonfuls per dose", "window_before_min": "Minutes before",
              "window_after_min": "Minutes after", "late_grace_min": "Extra minutes for 'taken late'"}
    for key, (lo, hi) in LIMITS.items():
        raw = (form.get(key) or "").strip()
        default = 1 if key == "n_per_dose" else DEFAULT_WINDOW[key]
        try:
            value = int(raw) if raw else default
        except ValueError:
            problems.append(f"{labels[key]} must be a whole number.")
            value = default
        if not lo <= value <= hi:
            problems.append(f"{labels[key]} must be between {lo} and {hi}.")
        plan[key] = value
    times, time_problems = parse_times(form.get("times"))
    return plan, times, problems + time_problems


def _minutes(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def dose_windows(plan, times):
    """(start, end) minutes of the day for each time; end includes the late grace. May wrap midnight."""
    return [(_minutes(t) - plan["window_before_min"], _minutes(t) + plan["window_after_min"] + plan["late_grace_min"])
            for t in times]


def _overlap(a, b):
    """Two [start, end) minute intervals on a 24-hour circle overlap."""
    for shift in (-MINUTES_PER_DAY, 0, MINUTES_PER_DAY):
        if a[0] < b[1] + shift and b[0] + shift < a[1]:
            return True
    return False


def overlap_problems(plan, times, others):
    """Problems when this medicine's windows overlap each other or another medicine's windows.

    ``others``: [(name, plan_row_or_dict, times)] for the person's other medicines."""
    problems = []
    mine = list(zip(times, dose_windows(plan, times)))
    for i in range(len(mine)):
        for j in range(i + 1, len(mine)):
            if _overlap(mine[i][1], mine[j][1]):
                problems.append(f"The windows at {mine[i][0]} and {mine[j][0]} overlap. Move one time or "
                                "shorten the windows.")
    for other_name, other_plan, other_times in others:
        for t, w in mine:
            for ot, ow in zip(other_times, dose_windows(other_plan, other_times)):
                if _overlap(w, ow):
                    problems.append(f"The window at {t} overlaps '{other_name}' at {ot}. If they are taken "
                                    "together, enter them as one medicine with more pills per dose.")
    return problems


def parse_spot(form):
    """Four fractions of the frame -> (rect, problems)."""
    problems, vals = [], []
    for key in ("x_min", "y_min", "x_max", "y_max"):
        try:
            vals.append(float(form.get(key, "")))
        except ValueError:
            problems.append("Mark the spot on the picture first (or type four numbers between 0 and 1).")
            return None, problems
    x0, y0, x1, y1 = vals
    if not all(0.0 <= v <= 1.0 for v in vals):
        problems.append("The spot must be inside the picture.")
    elif x1 - x0 < MIN_SPOT or y1 - y0 < MIN_SPOT:
        problems.append("The spot is too small or upside down. Drag a box around where the medicine is kept.")
    return (round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)), problems


def image_size(data):
    """(kind, width, height) for a JPEG or PNG, read from its header; None if it is neither."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24 and data[12:16] == b"IHDR":
        return "png", int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data[:3] == b"\xff\xd8\xff":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                i += 2
                continue
            seg = int.from_bytes(data[i + 2:i + 4], "big")
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                h = int.from_bytes(data[i + 5:i + 7], "big")
                w = int.from_bytes(data[i + 7:i + 9], "big")
                return ("jpeg", w, h) if w and h else None
            i += 2 + seg
    return None


def snapshot_dir():
    return Path(current_app.instance_path) / "medication_snapshots"


def _snapshot_path(patient_id):
    for ext in ("jpg", "png"):
        f = snapshot_dir() / f"patient_{int(patient_id)}.{ext}"
        if f.is_file():
            return f
    return None


def _others(conn, patient_id, exclude_plan_id=None):
    return [(r["name"], r, queries.medication_plan_times(conn, r["id"]))
            for r in queries.medication_plans_for_patient(conn, patient_id) if r["id"] != exclude_plan_id]


def present_plan(row, times):
    return {"id": row["id"], "name": row["name"], "dose_type": "tablet" if row["form"] == "tablet" else row["method"],
            "method_label": METHOD_LABEL[row["method"]], "n_per_dose": row["n_per_dose"], "times": times,
            "times_text": ", ".join(times), "window_before_min": row["window_before_min"],
            "window_after_min": row["window_after_min"], "late_grace_min": row["late_grace_min"],
            "reminder_enabled": bool(row["reminder_enabled"])}


def _setup_page(patient_row, form=None, problems=None, edit_id=None, status=200):
    conn = get_db()
    plans = [present_plan(r, queries.medication_plan_times(conn, r["id"]))
             for r in queries.medication_plans_for_patient(conn, patient_row["id"])]
    spot = queries.get_medication_spot(conn, patient_row["id"])
    snap = _snapshot_path(patient_row["id"])
    return render_template("medication_setup.html", patient=p.present_patient(patient_row), plans=plans,
                           spot=dict(spot) if spot else None, has_snapshot=snap is not None,
                           person=queries.get_medication_person_settings(conn, patient_row["id"]),
                           form=form or {}, problems=problems or [], edit_id=edit_id,
                           dose_types=[(k, METHOD_LABEL[v[1]]) for k, v in DOSE_TYPES.items()],
                           defaults=DEFAULT_WINDOW), status


def _patient_or_404(patient_id):
    row = queries.get_patient(get_db(), patient_id)
    if row is None:
        abort(404, description="We could not find that person. They may have been removed.")
    return row


@bp.get("/patients/<int:patient_id>/medication/setup")
def setup_page(patient_id):
    _setup_ready()
    row = _patient_or_404(patient_id)
    edit_id = request.args.get("edit", type=int)
    form = None
    if edit_id:
        plan = queries.get_medication_plan(get_db(), edit_id)
        if plan is None or plan["patient_id"] != patient_id:
            abort(404, description="We could not find that medicine.")
        form = present_plan(plan, queries.medication_plan_times(get_db(), edit_id))
        form["times"] = form["times_text"]
    return _setup_page(row, form=form, edit_id=edit_id)


def _save_plan(patient_id, plan_id=None):
    _setup_ready()
    row = _patient_or_404(patient_id)
    conn = get_db()
    if plan_id is not None:
        existing = queries.get_medication_plan(conn, plan_id)
        if existing is None or existing["patient_id"] != patient_id:
            abort(404, description="We could not find that medicine.")
    plan, times, problems = parse_plan(request.form)
    if not problems:
        problems = overlap_problems(plan, times, _others(conn, patient_id, exclude_plan_id=plan_id))
    if problems:
        return _setup_page(row, form=request.form.to_dict(), problems=problems, edit_id=plan_id, status=422)
    queries.save_medication_plan(conn, patient_id, plan, times, g.user["id"], plan_id=plan_id)
    live.notify()
    flash(f"Saved: {plan['name']} at {', '.join(times)}.", "success")
    return redirect(url_for("medication.setup_page", patient_id=patient_id))


@bp.post("/patients/<int:patient_id>/medication/plans")
def add_plan(patient_id):
    return _save_plan(patient_id)


@bp.post("/patients/<int:patient_id>/medication/plans/<int:plan_id>")
def edit_plan(patient_id, plan_id):
    return _save_plan(patient_id, plan_id)


@bp.post("/patients/<int:patient_id>/medication/plans/<int:plan_id>/delete")
def delete_plan(patient_id, plan_id):
    _setup_ready()
    _patient_or_404(patient_id)
    plan = queries.get_medication_plan(get_db(), plan_id)
    if plan is None or plan["patient_id"] != patient_id:
        abort(404, description="We could not find that medicine.")
    queries.delete_medication_plan(get_db(), plan_id, patient_id)
    live.notify()
    flash(f"Removed: {plan['name']}.", "success")
    return redirect(url_for("medication.setup_page", patient_id=patient_id))


@bp.post("/patients/<int:patient_id>/medication/spot")
def save_spot(patient_id):
    _setup_ready()
    row = _patient_or_404(patient_id)
    rect, problems = parse_spot(request.form)
    if problems:
        return _setup_page(row, problems=problems, status=422)
    snap = _snapshot_path(patient_id)
    snapshot = None
    if snap is not None:
        info = image_size(snap.read_bytes()[:65536])
        snapshot = (snap.name, info[1], info[2]) if info else (snap.name, None, None)
    queries.save_medication_spot(get_db(), patient_id, rect, g.user["id"], snapshot=snapshot)
    live.notify()
    flash("Saved the medicine spot.", "success")
    return redirect(url_for("medication.setup_page", patient_id=patient_id))


@bp.post("/patients/<int:patient_id>/medication/person")
def save_person_settings(patient_id):
    _setup_ready()
    _patient_or_404(patient_id)
    lying = request.form.get("lying_down_ok") in ("1", "on", "true")
    queries.save_medication_person_settings(get_db(), patient_id, lying, g.user["id"])
    live.notify()
    flash("Saved: medicine may be taken lying down." if lying else "Saved: medicine is taken sitting or standing.",
          "success")
    return redirect(url_for("medication.setup_page", patient_id=patient_id) + "#person")


@bp.post("/patients/<int:patient_id>/medication/snapshot")
def upload_snapshot(patient_id):
    _setup_ready()
    row = _patient_or_404(patient_id)
    f = request.files.get("snapshot")
    data = f.read(SNAPSHOT_MAX_BYTES + 1) if f else b""
    if not data:
        return _setup_page(row, problems=["Choose a picture from the camera first."], status=422)
    if len(data) > SNAPSHOT_MAX_BYTES:
        return _setup_page(row, problems=["The picture is larger than 5 MB."], status=413)
    info = image_size(data)
    if info is None:
        return _setup_page(row, problems=["The picture must be a JPEG or PNG still from the camera."], status=415)
    folder = snapshot_dir()
    folder.mkdir(parents=True, exist_ok=True)
    old = _snapshot_path(patient_id)
    if old is not None:
        old.unlink()                  # keep only one snapshot per person
    ext = "png" if info[0] == "png" else "jpg"
    (folder / f"patient_{int(patient_id)}.{ext}").write_bytes(data)
    flash("Picture saved. Now drag a box around where the medicine is kept, then press Save the spot.", "success")
    return redirect(url_for("medication.setup_page", patient_id=patient_id) + "#spot")


@bp.post("/patients/<int:patient_id>/medication/snapshot/delete")
def delete_snapshot(patient_id):
    _setup_ready()
    _patient_or_404(patient_id)
    snap = _snapshot_path(patient_id)
    if snap is not None:
        snap.unlink()
    queries.clear_medication_snapshot(get_db(), patient_id)
    flash("The picture was deleted. The marked spot is kept.", "success")
    return redirect(url_for("medication.setup_page", patient_id=patient_id) + "#spot")


@bp.get("/patients/<int:patient_id>/medication/snapshot")
def snapshot(patient_id):
    _setup_ready()
    _patient_or_404(patient_id)
    snap = _snapshot_path(patient_id)
    if snap is None:
        abort(404, description="No picture has been added.")
    # Sent from memory so no file handle stays open (Windows could not replace or delete the file).
    resp = send_file(io.BytesIO(snap.read_bytes()), mimetype="image/png" if snap.suffix == ".png" else "image/jpeg",
                     max_age=0)
    resp.headers["Cache-Control"] = "no-store"
    return resp


def setup_for_pipeline_json(conn, patient_id, external_id):
    plans = []
    for r in queries.medication_plans_for_patient(conn, patient_id):
        plans.append({"plan_id": r["id"], "name": r["name"], "form": r["form"], "method": PIPELINE_METHOD[r["method"]],
                      "n_per_dose": r["n_per_dose"], "times": queries.medication_plan_times(conn, r["id"]),
                      "window_before_min": r["window_before_min"], "window_after_min": r["window_after_min"],
                      "late_grace_min": r["late_grace_min"], "reminder_enabled": bool(r["reminder_enabled"])})
    spot = queries.get_medication_spot(conn, patient_id)
    return {"patient": external_id, "timezone": current_app.config.get("TIMEZONE"), "plans": plans,
            "person": queries.get_medication_person_settings(conn, patient_id),
            "spot": None if spot is None else {
                "rect": [spot["x_min"], spot["y_min"], spot["x_max"], spot["y_max"]],
                "snapshot_w": spot["snapshot_w"], "snapshot_h": spot["snapshot_h"]}}


@bp.get("/api/medication/setup")
def setup_for_pipeline():
    expected = current_app.config.get("API_KEY")
    if not expected:
        return jsonify(error="Service Unavailable", message="No API key is configured."), 503
    sent = _sent_key()
    if not sent or not secrets.compare_digest(sent.encode("utf-8"), expected.encode("utf-8")):
        return jsonify(error="Unauthorized", message="A valid API key is required."), 401
    _setup_ready()
    external = request.args.get("patient", "")
    conn = get_db()
    patient_id = queries.get_patient_id_by_external(conn, external) if external else None
    if patient_id is None:
        return jsonify(error="Not Found", message=f'unknown patient "{external}"'), 404
    return jsonify(setup_for_pipeline_json(conn, patient_id, external))


# --- missed-dose alerts and reminders ---------------------------------------------------

ALERT_SEVERITY_LABEL = {"high": "Urgent", "medium": "Worth a look"}


def raise_missed_alert(conn, row, patient_id):
    """Called after a dose is stored: only MISSED (person in view, medicine not touched) raises an alert."""
    if row["final_outcome"] != "MISSED" or not queries.medication_setup_ready(conn):
        return False
    dose_row_id = queries.get_medication_dose_id_by_key(conn, row["dose_key"])
    severity = row["severity"] if row["severity"] in ("medium", "high") else "high"
    return queries.insert_medication_alert(conn, dose_row_id, patient_id, severity)


def present_alert(row, patient_row, tz):
    start = p.local(row["window_start"], tz)
    end = p.local(row["window_end"], tz)
    name = p.call_name(patient_row)
    return {"id": row["id"], "severity": row["severity"], "severity_label": ALERT_SEVERITY_LABEL[row["severity"]],
            "headline": f"Medicine missed: {row['dose_id']}",
            "day_label": p.format_day(start, p.now_utc().astimezone(tz).date()),
            "window_start_local": start.isoformat(),
            "description": (f"{name} was in view between {p.format_clock(start)} and {p.format_clock(end)}, "
                            "but the medicine was not touched."),
            "method_label": METHOD_LABEL.get(row["method"], row["method"]), "call_name": name}


def plan_dose_id(plan_id, hhmm):
    """The dose_id the pipeline uses for a dose made from dashboard settings."""
    return f"plan{plan_id}@{hhmm}"


def due_reminders(conn, patient_id, tz, now=None):
    """Medicines with the reminder switched on whose due time has come and whose window is still open,
    and for which no outcome has arrived yet."""
    now = (now or p.now_utc()).astimezone(tz)
    out = []
    for r in queries.medication_plans_for_patient(conn, patient_id):
        if not r["reminder_enabled"]:
            continue
        for hhmm in queries.medication_plan_times(conn, r["id"]):
            h, m = (int(x) for x in hhmm.split(":"))
            for day in (now.date() - timedelta(days=1), now.date()):
                due = datetime.combine(day, dtime(h, m), tzinfo=tz)
                if due <= now <= due + timedelta(minutes=r["window_after_min"]):
                    start_utc = queries.to_utc_string(due - timedelta(minutes=r["window_before_min"]))
                    decided = queries.medication_doses_decided_since(conn, patient_id, start_utc)
                    if plan_dose_id(r["id"], hhmm) not in decided:
                        out.append({"name": r["name"], "due_label": p.format_clock(due),
                                    "method_label": METHOD_LABEL[r["method"]], "n_per_dose": r["n_per_dose"]})
    return out


@bp.app_context_processor
def _medication_alerts_context():
    """Missed-dose alerts and reminders for the pages that show alerts. Registered only with the flag on."""
    if request.endpoint not in ("views.patient_overview", "views.home", "medication.patient_medication"):
        return {}
    try:
        conn = get_db()
        if not queries.medication_setup_ready(conn):
            return {}
        if request.endpoint == "views.home":
            return {"med_alert_counts": queries.open_medication_alert_counts(conn)}
        patient_id = (request.view_args or {}).get("patient_id")
        row = queries.get_patient(conn, patient_id) if patient_id else None
        if row is None:
            return {}
        tz = p.get_tz(current_app.config["TIMEZONE"])
        return {"med_alerts": [present_alert(a, row, tz) for a in queries.open_medication_alerts(conn, patient_id)],
                "med_reminders": due_reminders(conn, patient_id, tz)}
    except (sqlite3.Error, queries.DatabaseNotReady):
        return {}


@bp.post("/medication/alerts/<int:alert_id>/check")
def check_alert(alert_id):
    _setup_ready()
    row = queries.get_medication_alert(get_db(), alert_id)
    if row is None:
        abort(404, description="We could not find that alert. It may have been removed.")
    queries.set_medication_alert_checked(get_db(), alert_id, g.user["id"])
    live.notify()
    flash("Thank you. This missed dose is now marked as checked.", "success")
    return redirect(safe_next(request.form.get("next"))
                    or url_for("views.patient_overview", patient_id=row["patient_id"]))
