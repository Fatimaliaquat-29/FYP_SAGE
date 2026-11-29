"""Medication adherence on the dashboard (additive feature behind MEDICATION_ENABLED).

Covers: flag off = nothing changes (routes absent, shared templates render
byte-for-byte as committed); the additive migration (backup first, existing
data and schema version kept, safe to repeat); the pipeline API (key, CSRF
exemption, validation, de-duplication, never-change-Missed rule); the pages and
the caregiver review list.
"""
import json
import sqlite3
import subprocess
from pathlib import Path

import pytest
from jinja2 import Environment

from conftest import API_KEY, CSRF, DASHBOARD_DIR, load, make_app, payload, seed_events, sign_in
from sage_dashboard import medication, queries


def dose(n=1, final="UNCONFIRMED", rule=None, answer="CANNOT_TELL", patient="P001", **extra):
    rec = {
        "dose_key": f"med:{patient}:d{n}", "patient": patient, "dose_id": f"morning_{n}",
        "window_start": "2026-11-28T07:30:00Z", "window_end": "2026-11-28T09:00:00Z",
        "decided_at": "2026-11-28T10:02:00Z", "form": "tablet", "method": "tablet",
        "rule_outcome": rule or final, "final_outcome": final,
        "severity": {"TAKEN": "low", "LATE": "low", "MISSED": "high", "DOUBLE_DOSE": "high"}.get(final, "medium"),
        "confidence": 0.5, "reason": "no_drink", "vlm_answer": answer, "vlm_reason": "hand hidden by the cup",
        "vlm_status": "done", "policy_row": "unconfirmed_and_cannot_tell", "touch_seen": True,
        "description": "Could not confirm the dose; please check", "source": "test",
        "details": {"prompt_version": "med-v2", "n_frames": 8, "provisional_rules": True},
    }
    rec.update(extra)
    return rec


@pytest.fixture
def med_app(db_path, user_ids, monkeypatch):
    monkeypatch.delenv("SAGE_MEDICATION_ENABLED", raising=False)
    c = queries.connect(db_path)
    load(c, payload(seed_events()))
    c.close()
    medication.apply_schema(db_path)
    return make_app(db_path, MEDICATION_ENABLED=True)


@pytest.fixture
def med_client(med_app, user_ids):
    return sign_in(med_app.test_client(), user_ids["admin"])


def post_doses(client, body, key=API_KEY):
    return client.post("/api/medication", data=json.dumps(body), content_type="application/json",
                       headers={"Authorization": f"Bearer {key}"})


# --- flag off: nothing changes -------------------------------------------------------
# Medication is ON by default (team decision 2026-11-29); these check that switching it off
# (SAGE_MEDICATION_ENABLED=0 or --no-medication) still gives the dashboard exactly as it was.

@pytest.fixture
def off_app(db_path, user_ids):
    return make_app(db_path, MEDICATION_ENABLED=False)


@pytest.fixture
def off_seeded(off_app, db_path):
    c = queries.connect(db_path)
    assert load(c, payload(seed_events())).added == 6
    c.close()
    return off_app


def test_on_by_default_and_env_switches_it_off(db_path, user_ids, monkeypatch):
    monkeypatch.delenv("SAGE_MEDICATION_ENABLED", raising=False)
    assert make_app(db_path).config["MEDICATION_ENABLED"] is True
    for off in ("0", "false", "no", "off"):
        monkeypatch.setenv("SAGE_MEDICATION_ENABLED", off)
        assert make_app(db_path).config["MEDICATION_ENABLED"] is False



def test_flag_off_routes_do_not_exist(off_app, user_ids):
    client = sign_in(off_app.test_client(), user_ids["admin"])
    assert client.application.config["MEDICATION_ENABLED"] is False
    assert client.get("/medication/review").status_code == 404
    assert client.get("/patients/1/medication").status_code == 404
    r = client.post("/api/medication", data="{}", content_type="application/json",
                    headers={"Authorization": f"Bearer {API_KEY}"})
    assert r.status_code >= 400                 # unknown address: never accepted (the CSRF guard answers 400)


def test_flag_off_pages_have_no_medicine_links(off_seeded, user_ids):
    c = sign_in(off_seeded.test_client(), user_ids["admin"])
    for url in ("/", "/patients/1", "/patients/1/events", "/patients/1/activity", "/help"):
        r = c.get(url)
        assert r.status_code in (200, 302), url
        assert b"/medication" not in r.data, url           # no link to the new pages
        assert b"Medicines to check" not in r.data, url


@pytest.mark.parametrize("name", ["_patient_tabs.html", "base.html"])
def test_shared_templates_render_byte_identical_when_flag_off(name):
    """The two shared templates I touched render exactly like the committed versions."""
    committed = subprocess.run(["git", "show", f"HEAD:dashboard/sage_dashboard/templates/{name}"],
                               cwd=DASHBOARD_DIR, capture_output=True, text=True, encoding="utf-8")
    if committed.returncode != 0:
        pytest.skip("git history not available")
    current = (DASHBOARD_DIR / "sage_dashboard" / "templates" / name).read_text(encoding="utf-8")
    env = Environment()
    env.globals.update(url_for=lambda ep, **kw: f"/{ep}/{kw}", csrf_token=lambda: "tok",
                       get_flashed_messages=lambda **kw: [])

    class Req:
        endpoint = "views.patient_overview"
        full_path = "/patients/1?"

    ctx = {"patient": {"id": 1, "name": "Amina"}, "request": Req(), "current_user": {"role": "admin",
           "display_name": "Anna"}, "config": {"LIVE_POLL_MS": 10000}}
    if name == "base.html":
        current = current.replace("{% block content %}{% endblock %}", "")
    old = env.from_string(committed.stdout).render(**ctx)
    new = env.from_string(current).render(**ctx)
    assert new == old
    assert "Medicines" in env.from_string(current).render(**ctx, medication_enabled=True)


def test_real_pages_byte_identical_to_committed_templates_when_flag_off(off_seeded, user_ids):
    seeded = off_seeded
    """Render real pages with today's templates and with the committed versions of the
    three shared templates swapped in: the HTML must be identical."""
    from jinja2 import ChoiceLoader, DictLoader
    names = ["_patient_tabs.html", "base.html", "patient.html", "home.html", "help.html"]
    old = {}
    for name in names:
        r = subprocess.run(["git", "show", f"HEAD:dashboard/sage_dashboard/templates/{name}"], cwd=DASHBOARD_DIR,
                           capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            pytest.skip("git history not available")
        old[name] = r.stdout
    pages = ["/patients/1", "/patients/1/events", "/patients/1/activity", "/help", "/"]

    def render(app):
        c = sign_in(app.test_client(), user_ids["admin"])
        out = {}
        for url in pages:
            html = c.get(url).data.decode()
            out[url] = "\n".join(l for l in html.splitlines() if "live-updated" not in l)   # clock line
        return out

    current = render(seeded)
    if seeded.jinja_env.cache is not None:
        seeded.jinja_env.cache.clear()           # compiled templates must be reloaded from the new loader
    seeded.jinja_env.loader = ChoiceLoader([DictLoader(old), seeded.jinja_env.loader])
    committed = render(seeded)
    for url in pages:
        assert current[url] == committed[url], url


# --- migration ---------------------------------------------------------------------

def test_migration_is_additive_backed_up_and_repeatable(db_path, user_ids):
    c = queries.connect(db_path)
    load(c, payload(seed_events()))
    before_tables = queries.list_tables(c)
    before_events = c.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    version = queries.schema_version(c)
    c.close()
    backup = medication.backup_database(db_path)
    assert backup.is_file() and backup.parent.name == "backups"
    medication.apply_schema(db_path)
    medication.apply_schema(db_path)            # safe to repeat
    c = queries.connect(db_path)                # still opens: version unchanged
    assert queries.schema_version(c) == version
    assert set(queries.list_tables(c)) == set(before_tables) | {
        "medication_doses", "medication_plans", "medication_plan_times", "medication_spots", "medication_alerts",
        "medication_person_settings"}
    assert c.execute("SELECT COUNT(*) FROM events").fetchone()[0] == before_events
    c.close()
    b = sqlite3.connect(backup)
    assert "medication_doses" not in [r[0] for r in b.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    assert b.execute("SELECT COUNT(*) FROM events").fetchone()[0] == before_events
    b.close()


def test_init_medication_command(db_path, tmp_path, user_ids):
    import manage
    assert manage.main(["--db", str(db_path), "init-medication"]) == 0
    assert list((Path(db_path).parent / "backups").glob("*.before-medication.*"))
    assert manage.main(["--db", str(tmp_path / "missing.sqlite3"), "init-medication"]) == 2


def test_pages_say_setup_needed_when_table_missing(db_path, user_ids, monkeypatch):
    app = make_app(db_path, MEDICATION_ENABLED=True)
    c = sign_in(app.test_client(), user_ids["admin"])
    r = c.get("/medication/review")
    assert r.status_code == 503 and b"init-medication" in r.data
    assert post_doses(app.test_client(), dose()).status_code == 503


# --- API ---------------------------------------------------------------------------

def test_api_needs_key_and_is_csrf_exempt(med_app):
    anon = med_app.test_client()
    assert post_doses(anon, dose(), key="wrong").status_code == 401
    r = post_doses(anon, dose())                 # no session, no CSRF token: still accepted with the key
    assert r.status_code == 201, r.get_json()
    assert r.get_json()["added"] == 1


def test_api_dedupes_and_accepts_batches(med_app):
    anon = med_app.test_client()
    assert post_doses(anon, {"doses": [dose(1), dose(2, final="TAKEN", answer="YES")]}).get_json()["added"] == 2
    again = post_doses(anon, dose(1))
    assert again.status_code == 200 and again.get_json()["duplicates"] == 1


@pytest.mark.parametrize("bad, message", [
    ({"final_outcome": "TAKEN", "rule_outcome": "MISSED"}, "never be changed"),
    ({"vlm_answer": "MAYBE"}, "vlm_answer"),
    ({"confidence": 2}, "confidence"),
    ({"window_start": "yesterday"}, "window_start"),
    ({"patient": "NOBODY"}, "unknown patient"),
    ({"details": {"frames": ["..."]}}, "frames or images"),
    ({"form": "powder"}, "form"),
])
def test_api_rejects_bad_records(med_app, bad, message):
    r = post_doses(med_app.test_client(), dose(**bad))
    assert r.status_code == 422
    assert message in json.dumps(r.get_json())


def test_api_refuses_non_json(med_app):
    r = med_app.test_client().post("/api/medication", data="x", content_type="text/plain",
                                   headers={"Authorization": f"Bearer {API_KEY}"})
    assert r.status_code == 415


def test_database_itself_refuses_changing_a_missed_dose(db_path, user_ids):
    medication.apply_schema(db_path)
    c = sqlite3.connect(db_path)
    c.execute("INSERT INTO patients (external_id, name, created_at, updated_at) VALUES ('P9','X','t','t')")
    with pytest.raises(sqlite3.IntegrityError):
        c.execute("INSERT INTO medication_doses (patient_id, dose_key, dose_id, window_start, window_end,"
                  " decided_at, form, method, rule_outcome, final_outcome, severity, confidence, source,"
                  " created_at) VALUES (1,'k','d','a','b','c','tablet','tablet','MISSED','TAKEN','low',1,'s','t')")
    c.close()


# --- pages -------------------------------------------------------------------------

def test_patient_page_shows_outcome_vlm_answer_and_reason(med_app, med_client):
    post_doses(med_app.test_client(), {"doses": [
        dose(1), dose(2, final="TAKEN", answer="YES", vlm_reason="pill seen going in"),
        dose(3, final="UNCONFIRMED", rule="TAKEN", answer="NO", vlm_reason="only moved the bottle"),
        dose(4, final="MISSED", answer="NOT_ASKED", vlm_reason=""),
    ]})
    r = med_client.get("/patients/1/medication")
    html = r.data.decode()
    assert r.status_code == 200
    for text in ("Not confirmed", "Taken", "Missed", "pill seen going in", "only moved the bottle",
                 "The rules first said", "Not asked", "To check (2)", "Medicines"):
        assert text in html, text


def test_vlm_made_taken_never_claims_the_camera_saw_it(med_app, med_client):
    post_doses(med_app.test_client(), dose(5, final="TAKEN", rule="UNCONFIRMED", answer="YES"))
    html = med_client.get("/patients/1/medication").data.decode()
    assert "the vision check said it was taken" in html
    assert "The camera saw the medicine being taken" not in html


def test_review_list_and_mark_checked(med_app, med_client):
    post_doses(med_app.test_client(), {"doses": [dose(1), dose(2, final="TAKEN", answer="YES")]})
    page = med_client.get("/medication/review").data.decode()
    assert "morning_1" in page and "morning_2" not in page
    row_id = queries.connect(med_app.config["DATABASE"]).execute(
        "SELECT id FROM medication_doses WHERE dose_id = 'morning_1'").fetchone()[0]
    assert med_client.post(f"/medication/{row_id}/reviewed").status_code == 400      # no CSRF token
    r = med_client.post(f"/medication/{row_id}/reviewed", data={"csrf_token": CSRF})
    assert r.status_code == 302
    assert "morning_1" not in med_client.get("/medication/review").data.decode()
    med_client.post(f"/medication/{row_id}/unreviewed", data={"csrf_token": CSRF})
    assert "morning_1" in med_client.get("/medication/review").data.decode()


def test_caregiver_can_see_and_check(med_app, user_ids):
    carer = sign_in(med_app.test_client(), user_ids["caregiver"])
    post_doses(med_app.test_client(), dose(1))
    assert carer.get("/medication/review").status_code == 200
    assert carer.get("/patients/1/medication").status_code == 200


def test_pages_need_sign_in(med_app):
    anon = med_app.test_client()
    assert anon.get("/medication/review").status_code == 302
    assert anon.get("/api/patients/1/medication").status_code == 401


def test_json_list(med_app, med_client):
    post_doses(med_app.test_client(), dose(1, final="TAKEN", answer="YES"))
    data = med_client.get("/api/patients/1/medication").get_json()
    assert data["doses"][0]["outcome"] == "TAKEN" and data["doses"][0]["vlm_answer"] == "YES"


def test_new_dose_bumps_live_revision(med_app):
    c = queries.connect(med_app.config["DATABASE"])
    before = queries.get_revision(c)
    post_doses(med_app.test_client(), dose(7))
    assert queries.get_revision(c) > before
    c.close()
