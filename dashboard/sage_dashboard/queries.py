"""Every SQL statement the dashboard runs lives in this module.

Rules kept here so they are easy to review:
- each statement is one fixed string; values are always passed as
  parameters, never joined into the SQL text;
- optional filters use "(:x IS NULL OR column = :x)" and lists are passed
  as a JSON array read with json_each(), so no SQL is built at run time;
- the table structure comes only from ../schema.sql.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_FILE = Path(__file__).resolve().parent.parent / "schema.sql"
SCHEMA_VERSION = 4

EVENT_TYPES = ("fall", "gait_risk")
SEVERITIES = ("low", "medium", "high")
ROLES = ("caregiver", "admin")
PIPELINE_EVENT_TYPES = ("person_detected", "person_left", "possible_fall", "fall_alert", "gait_risk")
# What the person can be doing (activity_log.activity). "fallen" is lying down
# after a fall alert; "unknown" is someone in view whose pose cannot be read.
ACTIVITIES = ("walking", "standing", "sitting", "lying", "fallen", "not_in_view", "unknown")
# Severities a caregiver is asked to check on. "low" is information only.
# (Mirrored in the open_only filter inside the SQL below.)
ATTENTION_SEVERITIES = ("medium", "high")

UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class DatabaseNotReady(Exception):
    """The database file is missing or was not set up with schema.sql."""


# --- time helpers --------------------------------------------------------------

def utc_now():
    return datetime.now(timezone.utc).strftime(UTC_FORMAT)


def to_utc_string(dt):
    if dt.tzinfo is None:
        raise ValueError("datetime must be timezone-aware")
    return dt.astimezone(timezone.utc).strftime(UTC_FORMAT)


def parse_utc_string(value):
    return datetime.strptime(value, UTC_FORMAT).replace(tzinfo=timezone.utc)


# --- connecting and setup --------------------------------------------------------

def create_database(path):
    """Apply schema.sql to `path`, creating the file if needed. Safe to repeat."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = SCHEMA_FILE.read_text(encoding="utf-8")
    conn = sqlite3.connect(path)
    try:
        conn.executescript(schema_sql)
        conn.commit()
    finally:
        conn.close()


def connect(path):
    """Open an existing, set-up database. Never creates a file."""
    path = Path(path)
    if not path.is_file():
        raise DatabaseNotReady(f"no database file at {path}")
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=rw", uri=True,
                           check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    if schema_version(conn) != SCHEMA_VERSION:
        conn.close()
        raise DatabaseNotReady(f"database at {path} is not set up with schema version {SCHEMA_VERSION}")
    return conn


def schema_version(conn):
    return conn.execute("PRAGMA user_version").fetchone()[0]


def list_tables(conn):
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
    return [r[0] for r in rows]


def list_indexes(conn):
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_%' ORDER BY name")
    return [r[0] for r in rows]


def get_revision(conn):
    return conn.execute("SELECT revision FROM data_version WHERE id = 1").fetchone()[0]


# --- patients ----------------------------------------------------------------------

def upsert_patient(conn, external_id, name, age=None, room=None, preferred_name=None):
    """Add a person, or update their details. Returns (patient_id, created)."""
    now = utc_now()
    existing = get_patient_id_by_external(conn, external_id)
    if existing is not None:
        conn.execute(
            "UPDATE patients SET name = :name, preferred_name = :preferred_name, age = :age,"
            " room = :room, updated_at = :now WHERE id = :id",
            {"name": name, "preferred_name": preferred_name, "age": age, "room": room,
             "now": now, "id": existing})
        return existing, False
    cur = conn.execute(
        "INSERT INTO patients (external_id, name, preferred_name, age, room, created_at, updated_at)"
        " VALUES (:external_id, :name, :preferred_name, :age, :room, :now, :now)",
        {"external_id": external_id, "name": name, "preferred_name": preferred_name,
         "age": age, "room": room, "now": now})
    return cur.lastrowid, True


def get_patient(conn, patient_id):
    return conn.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()


def get_patient_id_by_external(conn, external_id):
    row = conn.execute("SELECT id FROM patients WHERE external_id = ?", (external_id,)).fetchone()
    return row["id"] if row else None


def list_patients(conn):
    return conn.execute("SELECT * FROM patients ORDER BY name COLLATE NOCASE, id").fetchall()


def patient_summary(conn, patient_id):
    """Last event, number of events waiting to be checked, and whether any is urgent."""
    last = conn.execute(
        "SELECT * FROM events WHERE patient_id = ? ORDER BY occurred_at DESC, id DESC LIMIT 1",
        (patient_id,)).fetchone()
    counts = conn.execute(
        "SELECT COUNT(*) AS open_alerts,"
        " COALESCE(SUM(severity = 'high'), 0) AS urgent"
        " FROM events WHERE patient_id = ? AND checked_at IS NULL"
        " AND severity IN ('medium', 'high')",
        (patient_id,)).fetchone()
    return {"last_event": last, "open_alerts": counts["open_alerts"], "urgent": counts["urgent"]}


# --- events --------------------------------------------------------------------------

def insert_event(conn, event):
    """Store one validated event. Returns True if added, False if it was a duplicate.

    Only a repeated dedupe_key is skipped; any other constraint failure raises.
    """
    values = {"import_id": None, "description": None, "risk_score": None,
              "details_json": "{}", "created_at": utc_now(), **event}
    cur = conn.execute(
        "INSERT INTO events (patient_id, dedupe_key, occurred_at, type, severity, confidence,"
        " risk_score, source, description, details_json, import_id, created_at)"
        " VALUES (:patient_id, :dedupe_key, :occurred_at, :type, :severity, :confidence,"
        " :risk_score, :source, :description, :details_json, :import_id, :created_at)"
        " ON CONFLICT (dedupe_key) DO NOTHING",
        values)
    return cur.rowcount == 1


def _filter_params(patient_id, types=None, severities=None, start=None, end=None,
                   open_only=False):
    """Parameters for the shared event filter. start inclusive, end exclusive (UTC)."""
    return {"patient_id": patient_id,
            "types": json.dumps(list(types)) if types else None,
            "severities": json.dumps(list(severities)) if severities else None,
            "start": start, "end": end, "open_only": 1 if open_only else 0}


def query_events(conn, patient_id, limit=50, offset=0, **filters):
    params = _filter_params(patient_id, **filters)
    params.update(limit=limit, offset=offset)
    return conn.execute(
        "SELECT e.*, u.display_name AS checked_by_name"
        " FROM events e LEFT JOIN users u ON u.id = e.checked_by"
        " WHERE e.patient_id = :patient_id"
        " AND (:types IS NULL OR e.type IN (SELECT value FROM json_each(:types)))"
        " AND (:severities IS NULL OR e.severity IN (SELECT value FROM json_each(:severities)))"
        " AND (:start IS NULL OR e.occurred_at >= :start)"
        " AND (:end IS NULL OR e.occurred_at < :end)"
        " AND (:open_only = 0 OR (e.checked_at IS NULL AND e.severity IN ('medium', 'high')))"
        " ORDER BY e.occurred_at DESC, e.id DESC LIMIT :limit OFFSET :offset",
        params).fetchall()


def count_events(conn, patient_id, **filters):
    return conn.execute(
        "SELECT COUNT(*) FROM events e"
        " WHERE e.patient_id = :patient_id"
        " AND (:types IS NULL OR e.type IN (SELECT value FROM json_each(:types)))"
        " AND (:severities IS NULL OR e.severity IN (SELECT value FROM json_each(:severities)))"
        " AND (:start IS NULL OR e.occurred_at >= :start)"
        " AND (:end IS NULL OR e.occurred_at < :end)"
        " AND (:open_only = 0 OR (e.checked_at IS NULL AND e.severity IN ('medium', 'high')))",
        _filter_params(patient_id, **filters)).fetchone()[0]


def get_event(conn, event_id):
    return conn.execute(
        "SELECT e.*, u.display_name AS checked_by_name"
        " FROM events e LEFT JOIN users u ON u.id = e.checked_by WHERE e.id = ?",
        (event_id,)).fetchone()


def check_event(conn, event_id, user_id):
    """Mark as checked by this user. Keeps the first check if already checked."""
    cur = conn.execute(
        "UPDATE events SET checked_at = :now, checked_by = :user_id"
        " WHERE id = :id AND checked_at IS NULL",
        {"now": utc_now(), "user_id": user_id, "id": event_id})
    conn.commit()
    return cur.rowcount == 1


def uncheck_event(conn, event_id):
    """Undo "I've checked"."""
    cur = conn.execute(
        "UPDATE events SET checked_at = NULL, checked_by = NULL"
        " WHERE id = ? AND checked_at IS NOT NULL", (event_id,))
    conn.commit()
    return cur.rowcount == 1


def gait_trend(conn, patient_id, start=None):
    """Walking risk scores in time order, oldest first."""
    return conn.execute(
        "SELECT occurred_at, risk_score, severity FROM events"
        " WHERE patient_id = :patient_id AND type = 'gait_risk' AND risk_score IS NOT NULL"
        " AND (:start IS NULL OR occurred_at >= :start)"
        " ORDER BY occurred_at, id",
        {"patient_id": patient_id, "start": start}).fetchall()


# --- imports -------------------------------------------------------------------------

def start_import(conn, source, user_id=None):
    cur = conn.execute(
        "INSERT INTO imports (source, imported_at, imported_by) VALUES (?, ?, ?)",
        (source, utc_now(), user_id))
    return cur.lastrowid


def finish_import(conn, import_id, added, duplicates, rejected, error=None):
    conn.execute(
        "UPDATE imports SET added = ?, duplicates = ?, rejected = ?, error = ? WHERE id = ?",
        (added, duplicates, rejected, error, import_id))


def recent_imports(conn, limit=5):
    return conn.execute(
        "SELECT i.*, u.display_name AS imported_by_name"
        " FROM imports i LEFT JOIN users u ON u.id = i.imported_by"
        " ORDER BY i.imported_at DESC, i.id DESC LIMIT ?", (limit,)).fetchall()


# --- users ---------------------------------------------------------------------------

def create_user(conn, username, display_name, password_hash, role):
    cur = conn.execute(
        "INSERT INTO users (username, display_name, password_hash, role, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (username, display_name, password_hash, role, utc_now()))
    conn.commit()
    return cur.lastrowid


def get_user(conn, user_id):
    return conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def get_user_by_username(conn, username):
    return conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()


def list_users(conn):
    return conn.execute("SELECT * FROM users ORDER BY display_name COLLATE NOCASE, id").fetchall()


def count_users(conn):
    return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def count_admins(conn):
    return conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0]


def set_password_hash(conn, user_id, password_hash):
    cur = conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id))
    conn.commit()
    return cur.rowcount == 1


def delete_user(conn, user_id):
    cur = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    return cur.rowcount == 1


def record_login(conn, user_id):
    conn.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (utc_now(), user_id))
    conn.commit()


# --- failed sign-ins -------------------------------------------------------------------

def get_login_failure(conn, username):
    return conn.execute("SELECT * FROM login_failures WHERE username = ?", (username,)).fetchone()


def save_login_failure(conn, username, failures, first_failed_at, locked_until):
    conn.execute(
        "INSERT INTO login_failures (username, failures, first_failed_at, locked_until)"
        " VALUES (:username, :failures, :first, :locked)"
        " ON CONFLICT (username) DO UPDATE SET failures = :failures,"
        " first_failed_at = :first, locked_until = :locked",
        {"username": username, "failures": failures, "first": first_failed_at,
         "locked": locked_until})
    conn.commit()


def clear_login_failures(conn, username):
    conn.execute("DELETE FROM login_failures WHERE username = ?", (username,))
    conn.commit()


# --- live demo pipeline log ----------------------------------------------------------

def insert_pipeline_event(conn, event):
    """Store one event noticed by the live video processing. Returns its id."""
    values = {"confidence": None, "video_time": None, "frame": None, "loop_number": 1,
              "details_json": "{}", "occurred_at": utc_now(), **event}
    cur = conn.execute(
        "INSERT INTO pipeline_log (occurred_at, type, confidence, source, video_time, frame,"
        " loop_number, details_json)"
        " VALUES (:occurred_at, :type, :confidence, :source, :video_time, :frame,"
        " :loop_number, :details_json)",
        values)
    conn.commit()
    return cur.lastrowid


def pipeline_events_after(conn, after_id=0, limit=100):
    """Newest first; only events with an id above `after_id`."""
    return conn.execute(
        "SELECT * FROM pipeline_log WHERE id > ? ORDER BY id DESC LIMIT ?",
        (after_id, limit)).fetchall()


def pipeline_event_counts(conn):
    """{type: count} for every type that has occurred."""
    rows = conn.execute("SELECT type, COUNT(*) AS n FROM pipeline_log GROUP BY type").fetchall()
    return {r["type"]: r["n"] for r in rows}


def latest_pipeline_event(conn):
    return conn.execute("SELECT * FROM pipeline_log ORDER BY id DESC LIMIT 1").fetchone()


# --- activity log (what the person is doing) --------------------------------------------

def start_activity(conn, patient_id, activity, source, started_at=None, details_json="{}"):
    """Begin a new stretch of `activity`. Returns its id."""
    started_at = started_at or utc_now()
    cur = conn.execute(
        "INSERT INTO activity_log (patient_id, activity, started_at, last_seen_at, source, details_json)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (patient_id, activity, started_at, started_at, source, details_json))
    conn.commit()
    return cur.lastrowid


def touch_activity(conn, activity_id, duration_seconds, seen_at=None):
    """Heartbeat for the stretch still going on (does not refresh open pages)."""
    conn.execute("UPDATE activity_log SET last_seen_at = ?, duration_seconds = ? WHERE id = ?",
                 (seen_at or utc_now(), max(0.0, duration_seconds), activity_id))
    conn.commit()


def end_activity(conn, activity_id, duration_seconds, ended_at=None):
    ended_at = ended_at or utc_now()
    conn.execute(
        "UPDATE activity_log SET ended_at = ?, last_seen_at = ?, duration_seconds = ?"
        " WHERE id = ? AND ended_at IS NULL",
        (ended_at, ended_at, max(0.0, duration_seconds), activity_id))
    conn.commit()


def close_open_activities(conn):
    """End every stretch left open by processing that stopped without saying so.

    Each ends at the last moment it was confirmed. Returns how many were closed.
    """
    cur = conn.execute("UPDATE activity_log SET ended_at = last_seen_at WHERE ended_at IS NULL")
    conn.commit()
    return cur.rowcount


def current_activity(conn, patient_id):
    """The stretch still going on for this person, or None."""
    return conn.execute(
        "SELECT * FROM activity_log WHERE patient_id = ? AND ended_at IS NULL ORDER BY id DESC LIMIT 1",
        (patient_id,)).fetchone()


def activities_between(conn, patient_id, start, end, limit=2000):
    """Stretches that began in [start, end), newest first."""
    return conn.execute(
        "SELECT * FROM activity_log WHERE patient_id = ? AND started_at >= ? AND started_at < ?"
        " ORDER BY started_at DESC, id DESC LIMIT ?",
        (patient_id, start, end, limit)).fetchall()


def activity_totals(conn, patient_id, start, end):
    """{activity: {"seconds": total footage time, "times": number of stretches}} in [start, end)."""
    rows = conn.execute(
        "SELECT activity, SUM(duration_seconds) AS seconds, COUNT(*) AS times FROM activity_log"
        " WHERE patient_id = ? AND started_at >= ? AND started_at < ? GROUP BY activity",
        (patient_id, start, end)).fetchall()
    return {r["activity"]: {"seconds": r["seconds"] or 0.0, "times": r["times"]} for r in rows}


def activity_days(conn, patient_id, limit=60):
    """UTC timestamps of the first stretch of recent days (the caller groups them by local day)."""
    rows = conn.execute(
        "SELECT started_at FROM activity_log WHERE patient_id = ? ORDER BY started_at DESC LIMIT ?",
        (patient_id, limit * 500)).fetchall()
    return [r["started_at"] for r in rows]


def activities_after(conn, after_id=0, limit=100):
    """Newest first, any person; for the realtime (testing) view."""
    return conn.execute(
        "SELECT * FROM activity_log WHERE id > ? ORDER BY id DESC LIMIT ?", (after_id, limit)).fetchall()


def falls_between(conn, patient_id, start, end):
    return conn.execute(
        "SELECT COUNT(*) FROM events WHERE patient_id = ? AND type = 'fall'"
        " AND occurred_at >= ? AND occurred_at < ?", (patient_id, start, end)).fetchone()[0]


# --- medication adherence (ADDITIVE; used only by medication.py when MEDICATION_ENABLED) ---
# The table comes from ../schema_medication.sql, applied by `manage.py
# init-medication` after a backup. It never changes an existing table, and the
# schema version stays SCHEMA_VERSION.

MEDICATION_SCHEMA_FILE = Path(__file__).resolve().parent.parent / "schema_medication.sql"


def backup_database(path, label):
    """Consistent copy of the database into <folder>/backups/. Returns the backup path."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"no database at {src}")
    folder = src.parent / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dst = folder / f"{src.stem}.{label}.{stamp}{src.suffix}"
    with sqlite3.connect(src) as source, sqlite3.connect(dst) as target:
        source.backup(target)
    return dst


def create_medication_tables(path):
    """Apply schema_medication.sql (IF NOT EXISTS). Refuses if it would change the schema version."""
    schema_sql = MEDICATION_SCHEMA_FILE.read_text(encoding="utf-8")
    conn = sqlite3.connect(path)
    try:
        before = schema_version(conn)
        conn.executescript(schema_sql)
        conn.commit()
        after = schema_version(conn)
        if before != after:
            raise RuntimeError(f"schema_medication.sql changed the schema version {before} -> {after}")
    finally:
        conn.close()


def medication_tables_ready(conn):
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'medication_doses'").fetchone() is not None


def insert_medication_dose(conn, row, patient_id):
    """True if stored, False if this dose_key was already there."""
    cur = conn.execute(
        "INSERT OR IGNORE INTO medication_doses (patient_id, dose_key, dose_id, window_start, window_end,"
        " decided_at, form, method, rule_outcome, final_outcome, severity, confidence, reason, vlm_answer,"
        " vlm_reason, vlm_status, policy_row, touch_seen, description, source, details_json, created_at)"
        " VALUES (:patient_id, :dose_key, :dose_id, :window_start, :window_end, :decided_at, :form, :method,"
        " :rule_outcome, :final_outcome, :severity, :confidence, :reason, :vlm_answer, :vlm_reason, :vlm_status,"
        " :policy_row, :touch_seen, :description, :source, :details_json, :created_at)",
        {**row, "patient_id": patient_id, "created_at": utc_now()})
    return cur.rowcount == 1


def medication_doses_for_patient(conn, patient_id, limit):
    return conn.execute(
        "SELECT * FROM medication_doses WHERE patient_id = ? ORDER BY window_start DESC, id DESC LIMIT ?",
        (patient_id, limit)).fetchall()


def medication_outcome_counts(conn, patient_id):
    rows = conn.execute(
        "SELECT final_outcome, COUNT(*) AS n FROM medication_doses WHERE patient_id = ? GROUP BY final_outcome",
        (patient_id,)).fetchall()
    return {r["final_outcome"]: r["n"] for r in rows}


def medication_review_list(conn, limit):
    return conn.execute(
        "SELECT d.*, pt.name AS patient_name FROM medication_doses d JOIN patients pt ON pt.id = d.patient_id"
        " WHERE d.final_outcome = 'UNCONFIRMED' AND d.reviewed_at IS NULL"
        " ORDER BY d.window_start DESC, d.id DESC LIMIT ?", (limit,)).fetchall()


def get_medication_dose(conn, dose_row_id):
    return conn.execute("SELECT * FROM medication_doses WHERE id = ?", (dose_row_id,)).fetchone()


def set_medication_reviewed(conn, dose_row_id, user_id):
    conn.execute("UPDATE medication_doses SET reviewed_at = ?, reviewed_by = ? WHERE id = ? AND reviewed_at IS NULL",
                 (utc_now(), user_id, dose_row_id))
    conn.commit()


def clear_medication_reviewed(conn, dose_row_id):
    conn.execute("UPDATE medication_doses SET reviewed_at = NULL, reviewed_by = NULL WHERE id = ?", (dose_row_id,))
    conn.commit()


# --- medication setup and missed-dose alerts (ADDITIVE; medication.py only) ---

MEDICATION_PLAN_FIELDS = ("name", "form", "method", "n_per_dose", "window_before_min", "window_after_min",
                          "late_grace_min", "reminder_enabled")


def medication_setup_ready(conn):
    names = {r["name"] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN"
        " ('medication_plans', 'medication_plan_times', 'medication_spots', 'medication_alerts',"
        " 'medication_person_settings')")}
    return len(names) == 5


def medication_plans_for_patient(conn, patient_id):
    return conn.execute("SELECT * FROM medication_plans WHERE patient_id = ? ORDER BY name COLLATE NOCASE, id",
                        (patient_id,)).fetchall()


def medication_plan_times(conn, plan_id):
    return [r["time_local"] for r in conn.execute(
        "SELECT time_local FROM medication_plan_times WHERE plan_id = ? ORDER BY time_local", (plan_id,))]


def get_medication_plan(conn, plan_id):
    return conn.execute("SELECT * FROM medication_plans WHERE id = ?", (plan_id,)).fetchone()


def save_medication_plan(conn, patient_id, plan, times, user_id, plan_id=None):
    """Insert or update one medicine and replace its times, in one transaction. Returns the plan id."""
    now = utc_now()
    values = {k: plan[k] for k in MEDICATION_PLAN_FIELDS}
    with conn:
        if plan_id is None:
            cur = conn.execute(
                "INSERT INTO medication_plans (patient_id, name, form, method, n_per_dose, window_before_min,"
                " window_after_min, late_grace_min, reminder_enabled, created_at, updated_at, updated_by)"
                " VALUES (:patient_id, :name, :form, :method, :n_per_dose, :window_before_min, :window_after_min,"
                " :late_grace_min, :reminder_enabled, :now, :now, :user_id)",
                {**values, "patient_id": patient_id, "now": now, "user_id": user_id})
            plan_id = cur.lastrowid
        else:
            conn.execute(
                "UPDATE medication_plans SET name = :name, form = :form, method = :method, n_per_dose = :n_per_dose,"
                " window_before_min = :window_before_min, window_after_min = :window_after_min,"
                " late_grace_min = :late_grace_min, reminder_enabled = :reminder_enabled, updated_at = :now,"
                " updated_by = :user_id WHERE id = :plan_id AND patient_id = :patient_id",
                {**values, "now": now, "user_id": user_id, "plan_id": plan_id, "patient_id": patient_id})
            conn.execute("DELETE FROM medication_plan_times WHERE plan_id = ?", (plan_id,))
        conn.executemany("INSERT INTO medication_plan_times (plan_id, time_local) VALUES (?, ?)",
                         [(plan_id, t) for t in times])
    return plan_id


def delete_medication_plan(conn, plan_id, patient_id):
    with conn:
        conn.execute("DELETE FROM medication_plans WHERE id = ? AND patient_id = ?", (plan_id, patient_id))
        conn.execute("UPDATE data_version SET revision = revision + 1 WHERE id = 1")


def get_medication_spot(conn, patient_id):
    return conn.execute("SELECT * FROM medication_spots WHERE patient_id = ?", (patient_id,)).fetchone()


def save_medication_spot(conn, patient_id, rect, user_id, snapshot=None):
    """Store the spot (fractions of the frame). ``snapshot`` = (file name, w, h) to set it, else kept."""
    old = get_medication_spot(conn, patient_id)
    snap = snapshot if snapshot is not None else (
        (old["snapshot_file"], old["snapshot_w"], old["snapshot_h"]) if old is not None else (None, None, None))
    with conn:
        conn.execute(
            "INSERT INTO medication_spots (patient_id, x_min, y_min, x_max, y_max, snapshot_file, snapshot_w,"
            " snapshot_h, updated_at, updated_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (patient_id) DO UPDATE SET x_min = excluded.x_min, y_min = excluded.y_min,"
            " x_max = excluded.x_max, y_max = excluded.y_max, snapshot_file = excluded.snapshot_file,"
            " snapshot_w = excluded.snapshot_w, snapshot_h = excluded.snapshot_h, updated_at = excluded.updated_at,"
            " updated_by = excluded.updated_by",
            (patient_id, *rect, *snap, utc_now(), user_id))
        conn.execute("UPDATE data_version SET revision = revision + 1 WHERE id = 1")


def get_medication_person_settings(conn, patient_id):
    """{'lying_down_ok': bool}; the defaults when nothing is saved."""
    row = conn.execute("SELECT lying_down_ok FROM medication_person_settings WHERE patient_id = ?",
                       (patient_id,)).fetchone()
    return {"lying_down_ok": bool(row["lying_down_ok"]) if row else False}


def save_medication_person_settings(conn, patient_id, lying_down_ok, user_id):
    with conn:
        conn.execute(
            "INSERT INTO medication_person_settings (patient_id, lying_down_ok, updated_at, updated_by)"
            " VALUES (?, ?, ?, ?) ON CONFLICT (patient_id) DO UPDATE SET lying_down_ok = excluded.lying_down_ok,"
            " updated_at = excluded.updated_at, updated_by = excluded.updated_by",
            (patient_id, 1 if lying_down_ok else 0, utc_now(), user_id))
        conn.execute("UPDATE data_version SET revision = revision + 1 WHERE id = 1")


def clear_medication_snapshot(conn, patient_id):
    with conn:
        conn.execute("UPDATE medication_spots SET snapshot_file = NULL, snapshot_w = NULL, snapshot_h = NULL"
                     " WHERE patient_id = ?", (patient_id,))


def insert_medication_alert(conn, dose_row_id, patient_id, severity):
    """Raise a missed-dose alert for a stored MISSED dose (the database refuses any other outcome)."""
    cur = conn.execute(
        "INSERT OR IGNORE INTO medication_alerts (dose_row_id, patient_id, kind, severity, raised_at)"
        " VALUES (?, ?, 'missed', ?, ?)", (dose_row_id, patient_id, severity, utc_now()))
    return cur.rowcount == 1


def get_medication_dose_id_by_key(conn, dose_key):
    row = conn.execute("SELECT id FROM medication_doses WHERE dose_key = ?", (dose_key,)).fetchone()
    return row["id"] if row else None


def open_medication_alerts(conn, patient_id, limit=20):
    return conn.execute(
        "SELECT a.*, d.dose_id, d.window_start, d.window_end, d.method, d.reason, d.confidence"
        " FROM medication_alerts a JOIN medication_doses d ON d.id = a.dose_row_id"
        " WHERE a.patient_id = ? AND a.checked_at IS NULL ORDER BY d.window_start DESC, a.id DESC LIMIT ?",
        (patient_id, limit)).fetchall()


def open_medication_alert_counts(conn):
    return {r["patient_id"]: r["n"] for r in conn.execute(
        "SELECT patient_id, COUNT(*) AS n FROM medication_alerts WHERE checked_at IS NULL GROUP BY patient_id")}


def get_medication_alert(conn, alert_id):
    return conn.execute("SELECT * FROM medication_alerts WHERE id = ?", (alert_id,)).fetchone()


def set_medication_alert_checked(conn, alert_id, user_id):
    conn.execute("UPDATE medication_alerts SET checked_at = ?, checked_by = ? WHERE id = ? AND checked_at IS NULL",
                 (utc_now(), user_id, alert_id))
    conn.commit()


def medication_doses_decided_since(conn, patient_id, since_utc):
    return [r["dose_id"] for r in conn.execute(
        "SELECT dose_id FROM medication_doses WHERE patient_id = ? AND window_end >= ?", (patient_id, since_utc))]
