"""Live medication hook on the demo loop (step 6; only with MEDICATION_ENABLED).

Covers: the loop calls the hook once per frame after fall detection and fall alerts are stored
exactly as before; the hook reads the caregiver's medicines and spot, stores a decided dose and
raises a missed-dose alert for MISSED only; it never raises into the loop; and with no hook the
loop is unchanged.
"""
import sys
from datetime import datetime
from pathlib import Path

import pytest

from conftest import load, payload
from sage_dashboard import medication, queries
from sage_dashboard.demo_service import VideoProcessingService
from sage_dashboard.medication_live import LiveMedicationHook
from test_dash_demo import FakePipeline, make_video, wait_until

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from test_adherence_frame import pose as adherence_pose  # noqa: E402  (hand-drawn seated person)


def landmarks_list(lm):
    return [(float(x), float(y)) for x, y in lm[:, :2]], [float(v) for v in lm[:, 3]]


@pytest.fixture
def med_db(db_path):
    c = queries.connect(db_path)
    load(c, payload([]))
    c.close()
    medication.apply_schema(db_path)
    return db_path


def add_plan(db_path, hhmm, after=5, grace=0, spot=(0.70, 0.55, 0.85, 0.70)):
    c = queries.connect(db_path)
    plan = {"name": "Tablets", "form": "tablet", "method": "tablet", "n_per_dose": 1, "window_before_min": 5,
            "window_after_min": after, "late_grace_min": grace, "reminder_enabled": 0}
    queries.save_medication_plan(c, 1, plan, [hhmm], None)
    if spot:
        queries.save_medication_spot(c, 1, spot, None)
    c.close()


class CountingHook:
    def __init__(self):
        self.calls = []

    def on_frame(self, stream_t, landmarks, visibility, frame_size):
        self.calls.append((stream_t, frame_size))


def test_loop_calls_the_hook_every_frame_and_falls_still_alert(tmp_path, med_db):
    clip = make_video(tmp_path / "clip.avi", frames=20, fps=20)
    hook = CountingHook()
    svc = VideoProcessingService(video_path=clip, db_path=med_db, pipeline=FakePipeline(), patient_external_id="P001",
                                 pace_to_video=False, loop_playlist=False, medication=hook)
    svc.start()
    assert wait_until(lambda: svc.status()["state"] == "finished")
    svc.stop()
    assert len(hook.calls) == svc.status()["frames_processed"] == 20
    c = queries.connect(med_db)
    assert queries.count_events(c, 1, types=["fall"]) >= 1          # the scripted fall still raised an alert
    c.close()


def test_no_hook_means_unchanged_loop(tmp_path, med_db):
    clip = make_video(tmp_path / "clip.avi", frames=20, fps=20)
    svc = VideoProcessingService(video_path=clip, db_path=med_db, pipeline=FakePipeline(), patient_external_id="P001",
                                 pace_to_video=False, loop_playlist=False)
    assert svc.medication is None
    svc.start()
    assert wait_until(lambda: svc.status()["state"] == "finished")
    svc.stop()
    c = queries.connect(med_db)
    assert queries.count_events(c, 1, types=["fall"]) >= 1
    assert c.execute("SELECT COUNT(*) FROM medication_doses").fetchone()[0] == 0
    c.close()


def _now_factory(fixed):
    return lambda: fixed


def test_hook_stores_a_missed_dose_and_raises_the_alert(med_db):
    now = datetime(2026, 11, 29, 9, 0, 0).astimezone()
    add_plan(med_db, "08:58")
    hook = LiveMedicationHook(med_db, "P001", now=_now_factory(now))
    lm, vis = landmarks_list(adherence_pose())
    for i in range(50):                                   # person in view, never touches the spot
        hook.on_frame(1000.0 + i * 0.1, lm, vis, (1920, 1080))
    assert hook.monitor is not None and hook.status.startswith("watching")
    hook.monitor.finalize(1000.0 + 10_000)                # end of window: decide now
    c = queries.connect(med_db)
    row = c.execute("SELECT * FROM medication_doses").fetchone()
    assert row["final_outcome"] == "MISSED" and row["source"] == "live"
    assert row["dose_id"] == medication.plan_dose_id(1, "08:58")
    assert c.execute("SELECT COUNT(*) FROM medication_alerts").fetchone()[0] == 1
    c.close()
    assert hook.errors == 0 and hook.stored == 1


def test_hook_unknown_when_nobody_in_view_never_alerts(med_db):
    now = datetime(2026, 11, 29, 9, 0, 0).astimezone()
    add_plan(med_db, "08:58")
    hook = LiveMedicationHook(med_db, "P001", now=_now_factory(now))
    for i in range(50):
        hook.on_frame(1000.0 + i * 0.1, [], [], (1920, 1080))
    hook.monitor.finalize(1000.0 + 10_000)
    c = queries.connect(med_db)
    assert c.execute("SELECT final_outcome FROM medication_doses").fetchone()[0] == "UNKNOWN"
    assert c.execute("SELECT COUNT(*) FROM medication_alerts").fetchone()[0] == 0
    c.close()


def test_hook_does_nothing_without_settings_and_never_raises(med_db, db_path):
    hook = LiveMedicationHook(med_db, "P001")
    hook.on_frame(1.0, [], [], (640, 480))
    assert hook.monitor is None and hook.status == "no medicines set up"
    broken = LiveMedicationHook(Path(db_path).parent / "missing" / "nope.sqlite3", "P001")
    broken.on_frame(1.0, [(0.5, 0.5)] * 33, [1.0] * 33, (640, 480))      # bad database path
    assert broken.errors == 1 and broken.monitor is None
    broken.on_frame(1.1, [(0.5, 0.5)] * 33, [1.0] * 33, (640, 480))      # tried once today: no retry per frame
    assert broken.errors == 1


def test_hook_needs_a_spot(med_db):
    add_plan(med_db, "08:58", spot=None)
    hook = LiveMedicationHook(med_db, "P001", now=_now_factory(datetime(2026, 11, 29, 9, 0).astimezone()))
    hook.on_frame(1.0, [], [], (640, 480))
    assert hook.monitor is None and hook.status == "no medicine spot marked"


def test_lying_down_setting_turns_the_posture_guard_off_for_that_person(med_db):
    now = datetime(2026, 11, 29, 9, 0, 0).astimezone()
    add_plan(med_db, "08:58")
    hook = LiveMedicationHook(med_db, "P001", now=_now_factory(now))
    hook.on_frame(1000.0, [], [], (1920, 1080))
    assert hook.monitor.cfg.contact.max_torso_tilt_deg == 60          # default: guard on
    c = queries.connect(med_db)
    queries.save_medication_person_settings(c, 1, True, None)
    c.close()
    hook.reload()
    hook.on_frame(1000.1, [], [], (1920, 1080))
    assert hook.monitor.cfg.contact.max_torso_tilt_deg is None        # lying down allowed: guard off
    assert hook.status.endswith("(lying down allowed)")
    assert hook.cfg.contact.max_torso_tilt_deg == 60                  # the shared config is untouched
