"""Caregiver medicine setup and missed-dose alerts (additive, behind MEDICATION_ENABLED).

Covers: the additive migration of the new tables; the setup form and its validation (names, times,
overlapping windows, ranges); the medicine spot (fractions of the frame, inside the frame) and the
single local snapshot; the pipeline settings API; missed-dose alerts for every outcome type (only
MISSED raises one; UNKNOWN never does); reminders (off by default); and that fall alerts are not
affected in any way.
"""
import json
import sqlite3
import struct
import zlib
from datetime import datetime, timedelta, timezone

import pytest

from conftest import API_KEY, CSRF, fall, load, make_app, payload, seed_events, sign_in
from sage_dashboard import medication, queries
from test_dash_medication import dose, post_doses


@pytest.fixture
def med_app(db_path, user_ids, monkeypatch):
    monkeypatch.delenv("SAGE_MEDICATION_ENABLED", raising=False)
    c = queries.connect(db_path)
    load(c, payload(seed_events()))
    c.close()
    medication.apply_schema(db_path)
    return make_app(db_path, MEDICATION_ENABLED=True)


@pytest.fixture
def mc(med_app, user_ids):
    return sign_in(med_app.test_client(), user_ids["caregiver"])


def plan_form(**kw):
    f = {"csrf_token": CSRF, "name": "Morning tablets", "dose_type": "tablet", "n_per_dose": "2",
         "times": "08:00", "window_before_min": "30", "window_after_min": "60", "late_grace_min": "60"}
    f.update(kw)
    return f


def tiny_png(w=4, h=3):
    raw = b"".join(b"\x00" + b"\x80\x80\x80" * w for _ in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def db(app):
    c = sqlite3.connect(app.config["DATABASE"])
    c.row_factory = sqlite3.Row
    return c


# --- migration ------------------------------------------------------------------------

def test_migration_adds_setup_tables_additively_and_repeatably(db_path, user_ids):
    c = queries.connect(db_path)
    load(c, payload(seed_events()))
    before_tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    version = queries.schema_version(c)
    n_events = c.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    c.close()
    backup = medication.backup_database(db_path)
    assert backup.is_file()
    medication.apply_schema(db_path)
    medication.apply_schema(db_path)                       # safe to repeat
    c = queries.connect(db_path)
    after = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert before_tables <= after
    assert {"medication_plans", "medication_plan_times", "medication_spots", "medication_alerts",
            "medication_person_settings"} <= after
    assert queries.schema_version(c) == version
    assert c.execute("SELECT COUNT(*) FROM events").fetchone()[0] == n_events
    assert queries.medication_setup_ready(c)


# --- setup form -----------------------------------------------------------------------

def test_setup_page_needs_sign_in_and_renders(med_app, mc):
    assert med_app.test_client().get("/patients/1/medication/setup").status_code == 302
    r = mc.get("/patients/1/medication/setup")
    assert r.status_code == 200
    html = r.data.decode()
    for text in ("Add a medicine", "Where the medicine is kept", "No video is ever stored"):
        assert text in html


def test_add_edit_delete_plan(med_app, mc):
    r = mc.post("/patients/1/medication/plans", data=plan_form(times="20:00, 8:00"))
    assert r.status_code == 302
    c = db(med_app)
    plan = c.execute("SELECT * FROM medication_plans").fetchone()
    assert plan["name"] == "Morning tablets" and plan["n_per_dose"] == 2 and plan["reminder_enabled"] == 0
    assert queries.medication_plan_times(c, plan["id"]) == ["08:00", "20:00"]
    r = mc.post(f"/patients/1/medication/plans/{plan['id']}",
                data=plan_form(name="Evening syrup", dose_type="spoon", times="21:00", reminder_enabled="1"))
    assert r.status_code == 302
    plan = c.execute("SELECT * FROM medication_plans").fetchone()
    assert (plan["form"], plan["method"], plan["reminder_enabled"]) == ("liquid", "spoon", 1)
    assert queries.medication_plan_times(c, plan["id"]) == ["21:00"]
    assert "Evening syrup" in mc.get("/patients/1/medication/setup").data.decode()
    assert mc.post(f"/patients/1/medication/plans/{plan['id']}/delete", data={"csrf_token": CSRF}).status_code == 302
    assert c.execute("SELECT COUNT(*) FROM medication_plans").fetchone()[0] == 0
    assert c.execute("SELECT COUNT(*) FROM medication_plan_times").fetchone()[0] == 0


@pytest.mark.parametrize("change, message", [
    ({"name": "   "}, "Give the medicine a name"),
    ({"times": "25:00"}, "is not a time"),
    ({"times": "8.00"}, "is not a time"),
    ({"times": ""}, "Enter at least one time"),
    ({"times": "08:00, 08:30"}, "overlap"),
    ({"times": "23:30, 00:15"}, "overlap"),                      # across midnight
    ({"dose_type": "injection"}, "Choose how the medicine is taken"),
    ({"window_after_min": "2"}, "between 5 and 240"),
    ({"n_per_dose": "0"}, "between 1 and 10"),
    ({"late_grace_min": "abc"}, "whole number"),
])
def test_plan_validation(med_app, mc, change, message):
    r = mc.post("/patients/1/medication/plans", data=plan_form(**change))
    assert r.status_code == 422
    assert message in r.data.decode()
    assert db(med_app).execute("SELECT COUNT(*) FROM medication_plans").fetchone()[0] == 0


def test_overlap_with_another_medicine_is_refused(med_app, mc):
    assert mc.post("/patients/1/medication/plans", data=plan_form(times="08:00")).status_code == 302
    r = mc.post("/patients/1/medication/plans", data=plan_form(name="Syrup", dose_type="cup", times="09:00"))
    assert r.status_code == 422 and "overlaps &#39;Morning tablets&#39;" in r.data.decode()   # escaped quote
    ok = mc.post("/patients/1/medication/plans", data=plan_form(name="Syrup", dose_type="cup", times="13:00"))
    assert ok.status_code == 302


def test_overlap_rule_unit():
    plan = {"window_before_min": 30, "window_after_min": 60, "late_grace_min": 60}
    assert medication.overlap_problems(plan, ["08:00", "20:00"], []) == []
    assert medication.overlap_problems(plan, ["08:00", "10:00"], [])            # 07:30-10:00 vs 09:30-12:00
    assert medication.overlap_problems(plan, ["23:00"], [("x", plan, ["00:30"])])
    assert medication.overlap_problems(plan, ["08:00"], [("x", plan, ["12:00"])]) == []


def test_database_refuses_bad_values_directly(med_app):
    c = db(med_app)
    with pytest.raises(sqlite3.IntegrityError):
        c.execute("INSERT INTO medication_plan_times (plan_id, time_local) VALUES (1, '24:00')")
    with pytest.raises(sqlite3.IntegrityError):
        c.execute("INSERT INTO medication_spots (patient_id, x_min, y_min, x_max, y_max, updated_at)"
                  " VALUES (1, 0.5, 0.5, 1.2, 0.9, 'x')")


# --- medicine spot and snapshot ---------------------------------------------------------

@pytest.mark.parametrize("spot, message", [
    ({"x_min": "0.1", "y_min": "0.1", "x_max": "1.4", "y_max": "0.5"}, "inside the picture"),
    ({"x_min": "0.5", "y_min": "0.5", "x_max": "0.505", "y_max": "0.9"}, "too small"),
    ({"x_min": "0.6", "y_min": "0.5", "x_max": "0.4", "y_max": "0.9"}, "too small"),
    ({"x_min": "", "y_min": "0.5", "x_max": "0.4", "y_max": "0.9"}, "Mark the spot"),
])
def test_spot_validation(med_app, mc, spot, message):
    r = mc.post("/patients/1/medication/spot", data={"csrf_token": CSRF, **spot})
    assert r.status_code == 422 and message in r.data.decode()
    assert db(med_app).execute("SELECT COUNT(*) FROM medication_spots").fetchone()[0] == 0


def test_snapshot_and_spot_round_trip(med_app, mc, tmp_path):
    r = mc.post("/patients/1/medication/snapshot", data={"csrf_token": CSRF, "snapshot": (
        __import__("io").BytesIO(tiny_png(640, 360)), "cam.png")}, content_type="multipart/form-data")
    assert r.status_code == 302
    with med_app.app_context():
        folder = medication.snapshot_dir()
    assert [f.name for f in folder.iterdir()] == ["patient_1.png"]
    img = mc.get("/patients/1/medication/snapshot")
    assert img.status_code == 200 and img.mimetype == "image/png" and img.headers["Cache-Control"] == "no-store"
    assert med_app.test_client().get("/patients/1/medication/snapshot").status_code == 302    # sign-in needed
    r = mc.post("/patients/1/medication/spot",
                data={"csrf_token": CSRF, "x_min": "0.70", "y_min": "0.55", "x_max": "0.85", "y_max": "0.70"})
    assert r.status_code == 302
    spot = db(med_app).execute("SELECT * FROM medication_spots WHERE patient_id = 1").fetchone()
    assert (spot["x_min"], spot["y_max"], spot["snapshot_w"], spot["snapshot_h"]) == (0.7, 0.7, 640, 360)
    # a second picture replaces the first: one snapshot per person, never more
    jpg = b"\xff\xd8\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x00" * 9 + \
        b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, 720, 1280, 1) + b"\x01\x11\x00" + b"\xff\xd9"
    assert medication.image_size(jpg) == ("jpeg", 1280, 720)
    mc.post("/patients/1/medication/snapshot", data={"csrf_token": CSRF, "snapshot": (
        __import__("io").BytesIO(jpg), "cam.jpg")}, content_type="multipart/form-data")
    assert [f.name for f in folder.iterdir()] == ["patient_1.jpg"]
    # delete: file gone, spot kept
    assert mc.post("/patients/1/medication/snapshot/delete", data={"csrf_token": CSRF}).status_code == 302
    assert list(folder.iterdir()) == []
    spot = db(med_app).execute("SELECT * FROM medication_spots WHERE patient_id = 1").fetchone()
    assert spot["x_min"] == 0.7 and spot["snapshot_file"] is None


def test_snapshot_must_be_an_image(med_app, mc):
    r = mc.post("/patients/1/medication/snapshot", data={"csrf_token": CSRF, "snapshot": (
        __import__("io").BytesIO(b"not an image at all"), "x.png")}, content_type="multipart/form-data")
    assert r.status_code == 415


# --- pipeline settings API ----------------------------------------------------------------

def test_pipeline_settings_api(med_app, mc):
    c = med_app.test_client()
    assert c.get("/api/medication/setup?patient=P001").status_code == 401
    mc.post("/patients/1/medication/plans", data=plan_form(dose_type="from_bottle", times="09:00"))
    mc.post("/patients/1/medication/spot",
            data={"csrf_token": CSRF, "x_min": "0.1", "y_min": "0.2", "x_max": "0.3", "y_max": "0.4"})
    h = {"Authorization": f"Bearer {API_KEY}"}
    assert c.get("/api/medication/setup?patient=NOPE", headers=h).status_code == 404
    body = c.get("/api/medication/setup?patient=P001", headers=h).get_json()
    assert body["plans"][0]["method"] == "direct" and body["plans"][0]["times"] == ["09:00"]
    assert body["spot"]["rect"] == [0.1, 0.2, 0.3, 0.4]


# --- missed-dose alerts ---------------------------------------------------------------------

@pytest.mark.parametrize("final, rule, alert", [
    ("MISSED", None, True),
    ("UNKNOWN", None, False),          # not in view: never shown as missed
    ("TAKEN", None, False),
    ("LATE", None, False),
    ("UNCONFIRMED", None, False),
    ("DOUBLE_DOSE", None, False),
    ("UNCONFIRMED", "TAKEN", False),
])
def test_only_missed_raises_an_alert(med_app, final, rule, alert):
    r = post_doses(med_app.test_client(), dose(1, final=final, rule=rule, answer="NOT_ASKED"))
    assert r.status_code == 201
    n = db(med_app).execute("SELECT COUNT(*) FROM medication_alerts").fetchone()[0]
    assert n == (1 if alert else 0)


def test_unknown_with_high_severity_still_never_alerts(med_app):
    post_doses(med_app.test_client(), dose(1, final="UNKNOWN", severity="high", answer="NOT_ASKED"))
    assert db(med_app).execute("SELECT COUNT(*) FROM medication_alerts").fetchone()[0] == 0


def test_database_refuses_an_alert_for_a_non_missed_dose(med_app):
    post_doses(med_app.test_client(), dose(1, final="UNKNOWN", answer="NOT_ASKED"))
    c = db(med_app)
    row_id = c.execute("SELECT id FROM medication_doses").fetchone()[0]
    with pytest.raises(sqlite3.IntegrityError, match="only a MISSED dose"):
        c.execute("INSERT INTO medication_alerts (dose_row_id, patient_id, kind, severity, raised_at)"
                  " VALUES (?, 1, 'missed', 'high', 'x')", (row_id,))


def test_missed_alert_shown_like_a_fall_alert_and_checkable(med_app, mc):
    post_doses(med_app.test_client(), dose(7, final="MISSED", answer="NOT_ASKED"))
    html = mc.get("/patients/1").data.decode()
    assert "Medicine missed: morning_7" in html
    assert 'class="card alert-card alert-high" data-medication-alert-id' in html
    assert "I’ve checked on" in html
    alert_id = db(med_app).execute("SELECT id FROM medication_alerts").fetchone()[0]
    assert mc.post(f"/medication/alerts/{alert_id}/check").status_code == 400          # CSRF needed
    assert mc.post(f"/medication/alerts/{alert_id}/check", data={"csrf_token": CSRF}).status_code == 302
    assert "Medicine missed: morning_7" not in mc.get("/patients/1").data.decode()


def test_home_shows_missed_medicine_line(med_app, user_ids, db_path):
    c = queries.connect(db_path)
    load(c, payload([fall(9, datetime.now(timezone.utc) - timedelta(hours=1), pid="P002")],
                    patients=[{"id": "P002", "name": "Bilal Khan", "age": 79, "room": "Lounge"}]))
    c.close()
    post_doses(med_app.test_client(), dose(1, final="MISSED", answer="NOT_ASKED"))
    html = sign_in(med_app.test_client(), user_ids["admin"]).get("/").data.decode()
    assert "Medicine missed" in html and "1 to check" in html


def test_fall_alerts_are_not_affected(med_app, mc, db_path):
    before = mc.get("/patients/1").data.decode()
    c = db(med_app)
    events_before = c.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    fall_cards_before = before.count('data-event-id="')
    status_before = queries.patient_summary(queries.connect(db_path), 1)["open_alerts"]
    post_doses(med_app.test_client(), {"doses": [dose(1, final="MISSED", answer="NOT_ASKED"),
                                                 dose(2, final="UNKNOWN", answer="NOT_ASKED")]})
    after = mc.get("/patients/1").data.decode()
    assert after.count('data-event-id="') == fall_cards_before         # same fall alert cards
    assert c.execute("SELECT COUNT(*) FROM events").fetchone()[0] == events_before
    assert queries.patient_summary(queries.connect(db_path), 1)["open_alerts"] == status_before
    r = med_app.test_client().post("/api/events", data=json.dumps(
        {"event_id": "fall-live-1", "patient": "P001", "timestamp": "2026-11-29T10:00:00Z", "type": "fall",
         "confidence": 0.9}), content_type="application/json", headers={"Authorization": f"Bearer {API_KEY}"})
    assert r.status_code == 201                                         # fall ingest still works
    fall_id = c.execute("SELECT id FROM events WHERE dedupe_key LIKE '%fall-live-1%'").fetchone()[0]
    assert mc.post(f"/events/{fall_id}/check", data={"csrf_token": CSRF}).status_code == 302


# --- reminders --------------------------------------------------------------------------------

def test_reminder_off_by_default_and_shown_only_when_on(med_app, mc):
    now = datetime.now(timezone.utc)
    due = (now - timedelta(minutes=5)).strftime("%H:%M")
    mc.post("/patients/1/medication/plans", data=plan_form(times=due))
    assert "Medicine due now" not in mc.get("/patients/1").data.decode()
    plan_id = db(med_app).execute("SELECT id FROM medication_plans").fetchone()[0]
    mc.post(f"/patients/1/medication/plans/{plan_id}", data=plan_form(times=due, reminder_enabled="1"))
    html = mc.get("/patients/1").data.decode()
    assert "Medicine due now" in html and "Time for Morning tablets" in html
    # once an outcome for that dose arrives, the reminder goes away
    win_start = (now - timedelta(minutes=35)).strftime("%Y-%m-%dT%H:%M:00Z")
    win_end = (now + timedelta(minutes=55)).strftime("%Y-%m-%dT%H:%M:00Z")
    post_doses(med_app.test_client(), dose(1, final="TAKEN", answer="NOT_ASKED",
                                           dose_id=medication.plan_dose_id(plan_id, due),
                                           window_start=win_start, window_end=win_end))
    assert "Medicine due now" not in mc.get("/patients/1").data.decode()


def test_new_routes_absent_when_flag_off(db_path, user_ids):
    client = sign_in(make_app(db_path, MEDICATION_ENABLED=False).test_client(), user_ids["admin"])
    for url in ("/patients/1/medication/setup", "/api/medication/setup?patient=P001",
                "/patients/1/medication/snapshot"):
        assert client.get(url).status_code in (401, 404), url


# --- per person: may take medicine lying down (posture guard off for them) -----------------------

def test_lying_down_setting_default_save_and_pipeline_json(med_app, mc):
    page = mc.get("/patients/1/medication/setup").data.decode()
    assert "takes medicine lying down or in bed" in page and 'name="lying_down_ok" value="1" >' in page
    assert queries.get_medication_person_settings(db(med_app), 1) == {"lying_down_ok": False}
    r = mc.post("/patients/1/medication/person", data={"csrf_token": CSRF, "lying_down_ok": "1"})
    assert r.status_code == 302 and r.headers["Location"].endswith("#person")
    assert queries.get_medication_person_settings(db(med_app), 1) == {"lying_down_ok": True}
    assert 'name="lying_down_ok" value="1" checked' in mc.get("/patients/1/medication/setup").data.decode()
    with med_app.app_context():
        setup = medication.setup_for_pipeline_json(db(med_app), 1, "P001")
    assert setup["person"] == {"lying_down_ok": True}
    mc.post("/patients/1/medication/person", data={"csrf_token": CSRF})          # unticked = off again
    assert queries.get_medication_person_settings(db(med_app), 1) == {"lying_down_ok": False}


def test_lying_down_setting_needs_csrf(med_app, mc):
    r = mc.post("/patients/1/medication/person", data={"lying_down_ok": "1"})
    assert r.status_code == 400
    assert queries.get_medication_person_settings(db(med_app), 1) == {"lying_down_ok": False}
