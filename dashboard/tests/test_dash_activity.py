"""Activities: the tracker, the activity log, the caregiver pages, and who may see the realtime view."""

from datetime import timedelta

import pytest

from conftest import load, make_app, payload, sign_in
from sage_dashboard import presenters as p, queries
from sage_dashboard.activity import ActivityTracker, pose_matches_box
from sage_dashboard.demo_service import VideoProcessingService
from test_dash_demo import FakePipeline, make_video, wait_until

FPS = 30.0


# --- synthetic poses -------------------------------------------------------------------

def pose(cx, top=0.2, height=0.6):
    """33 MediaPipe-style landmarks of an upright person centred at x=cx (normalised)."""
    lm = [(cx, top + 0.05)] * 11                                  # head
    shoulder_y, hip_y, ankle_y = top + 0.15, top + 0.35, top + height
    lm += [(cx - 0.04, shoulder_y), (cx + 0.04, shoulder_y)]      # 11, 12 shoulders
    lm += [(cx - 0.05, shoulder_y + 0.1), (cx + 0.05, shoulder_y + 0.1)] * 5   # 13-22 arms and hands
    lm += [(cx - 0.03, hip_y), (cx + 0.03, hip_y)]                # 23, 24 hips
    lm += [(cx - 0.03, hip_y + 0.12), (cx + 0.03, hip_y + 0.12)]  # 25, 26 knees
    lm += [(cx - 0.03, ankle_y), (cx + 0.03, ankle_y)]            # 27, 28 ankles
    lm += [(cx - 0.03, ankle_y), (cx + 0.03, ankle_y)] * 2        # 29-32 feet
    return lm, [0.99] * 33


def box_around(cx, top=0.2, height=0.6):
    return (cx - 0.08, top, cx + 0.08, top + height)


def run(tracker, frames):
    """frames: list of (posture, cx or None, boxes or None, alarm). Returns accepted changes."""
    changes = []
    for i, (posture, cx, boxes, alarm) in enumerate(frames):
        lm, vis = pose(cx) if cx is not None else ([], [])
        changes += tracker.update(i / FPS, posture, lm, vis, boxes, alarm, aspect=1.0)
    return [c["activity"] for c in changes]


def seconds(n):
    return int(n * FPS)


# --- the tracker ----------------------------------------------------------------------------

def test_standing_still_is_standing_and_moving_across_is_walking():
    still = [("Standing", 0.5, None, False)] * seconds(3)
    assert run(ActivityTracker(), still) == ["standing"]
    walk = [("Standing", 0.2 + 0.004 * i, None, False) for i in range(seconds(3))]   # 0.12 frame widths/s ≈ 0.6 torso/s
    assert run(ActivityTracker(), still + walk)[-1] == "walking"


def test_sitting_and_lying_follow_the_heuristic_posture():
    frames = ([("Standing", 0.5, None, False)] * seconds(2) + [("Sitting", 0.5, None, False)] * seconds(2)
              + [("Lying", 0.5, None, False)] * seconds(2))
    assert run(ActivityTracker(), frames) == ["standing", "sitting", "lying"]


def test_one_odd_frame_does_not_split_a_stretch():
    frames = [("Sitting", 0.5, None, False)] * seconds(2)
    frames[30] = ("Standing", 0.5, None, False)
    frames[31] = ("Lying", 0.5, None, False)
    assert run(ActivityTracker(), frames) == ["sitting"]


def test_lying_after_a_fall_alert_is_fallen_until_they_get_up():
    frames = ([("Standing", 0.5, None, False)] * seconds(2) + [("Lying", 0.5, None, True)] * seconds(2)
              + [("Lying", 0.5, None, False)] * seconds(2) + [("Standing", 0.5, None, False)] * seconds(2))
    assert run(ActivityTracker(), frames) == ["standing", "fallen", "standing"]


def test_nobody_in_view():
    frames = [("Standing", 0.5, None, False)] * seconds(2) + [("Unknown", None, None, False)] * seconds(3)
    assert run(ActivityTracker(), frames) == ["standing", "not_in_view"]


def test_a_pose_with_no_person_box_is_ignored():
    """A skeleton on the furniture after the person walked out (Moving_in_out_frame.MOV)."""
    real = [("Standing", 0.5, [box_around(0.5)], False)] * seconds(2)
    left = [("Unknown", None, [], False)] * seconds(0.3)
    ghost = [("Sitting", 0.8, [], False)] * seconds(3)          # appears elsewhere, no box
    t = ActivityTracker()
    assert run(t, real + left + ghost) == ["standing", "not_in_view"]
    assert not t.pose_trusted


def test_a_confirmed_person_who_lies_down_stays_trusted_without_a_box():
    """YOLO often misses someone lying down (TV_Lounge_1_Fall.mov): carry them on."""
    walk_in = [("Standing", 0.5, [box_around(0.5)], False)] * seconds(2)
    lie = [("Lying", 0.5 + 0.001 * i, [], False) for i in range(seconds(10))]   # no box at all
    t = ActivityTracker()
    assert run(t, walk_in + lie) == ["standing", "lying"]
    assert t.pose_trusted


def test_without_object_detection_every_pose_counts():
    t = ActivityTracker()
    assert run(t, [("Sitting", 0.8, None, False)] * seconds(2)) == ["sitting"]
    assert t.pose_trusted


def test_pose_matches_box_needs_the_pose_inside_and_not_tiny():
    lm, vis = pose(0.5)
    assert pose_matches_box(lm, vis, [box_around(0.5)])
    assert not pose_matches_box(lm, vis, [box_around(0.85)])          # box elsewhere
    small_lm, small_vis = pose(0.5, top=0.45, height=0.1)
    assert not pose_matches_box(small_lm, small_vis, [(0.1, 0.0, 0.9, 1.0)])   # tiny pose in a huge box


# --- presenters ------------------------------------------------------------------------------

@pytest.mark.parametrize("secs, text", [(3, "a few seconds"), (42, "42 seconds"), (60, "1 minute"),
                                        (185, "3 minutes"), (3600, "1 hour"), (3960, "1 hour 6 minutes")])
def test_duration_label(secs, text):
    assert p.duration_label(secs) == text


# --- the activity log ------------------------------------------------------------------------

def test_activity_rows_start_touch_end_and_close(conn):
    load(conn, payload([]))
    pid = queries.get_patient_id_by_external(conn, "P001")
    before = queries.get_revision(conn)
    a = queries.start_activity(conn, pid, "sitting", "camera 0")
    assert queries.get_revision(conn) == before + 1            # open pages refresh
    queries.touch_activity(conn, a, 12.5)
    assert queries.get_revision(conn) == before + 1            # the heartbeat does not
    assert queries.current_activity(conn, pid)["duration_seconds"] == 12.5
    queries.end_activity(conn, a, 20.0)
    assert queries.current_activity(conn, pid) is None
    b = queries.start_activity(conn, pid, "walking", "camera 0")
    assert queries.close_open_activities(conn) == 1
    row = conn.execute("SELECT * FROM activity_log WHERE id = ?", (b,)).fetchone()
    assert row["ended_at"] == row["last_seen_at"]
    start, end = "2000-01-01T00:00:00Z", "2100-01-01T00:00:00Z"
    totals = queries.activity_totals(conn, pid, start, end)
    assert totals["sitting"] == {"seconds": 20.0, "times": 1} and totals["walking"]["times"] == 1


def test_bad_activity_is_refused(conn):
    import sqlite3
    with pytest.raises(sqlite3.IntegrityError):
        queries.start_activity(conn, None, "dancing", "camera 0")


# --- the service writes activities, and the person check gates the fall alert ------------------

class PosePipeline(FakePipeline):
    """FakePipeline with landmarks: a standing person with a person box, then a lying 'ghost'
    elsewhere in the frame with no box, flagged as a fall by the heuristic."""

    def process(self, frame, stream_seconds, frame_no):
        res = super().process(frame, stream_seconds, frame_no)
        h, w = frame.shape[:2]
        if frame_no <= 20:
            lm, vis = pose(0.3)
            x1, y1, x2, y2 = box_around(0.3)
            res["objects"] = [{"class": "person", "confidence": 0.9, "bbox": [x1 * w, y1 * h, x2 * w, y2 * h]}]
            res.update(posture="Standing", fall_now=False, landmarks=lm, visibility=vis)
        else:
            lm, vis = pose(0.85)
            res["objects"] = []
            res.update(posture="Lying", fall_now=True, confidence=0.9, landmarks=lm, visibility=vis)
        return res


@pytest.fixture
def with_patient(db_path):
    c = queries.connect(db_path)
    load(c, payload([]))
    c.close()


def _run_service(tmp_path, db_path, person_check, frames=40):
    clip = make_video(tmp_path / "clip.avi", frames=frames, fps=20)
    svc = VideoProcessingService(video_path=clip, db_path=db_path, pipeline=PosePipeline(),
                                 patient_external_id="P001", pace_to_video=False, person_check=person_check)
    svc.start()
    assert wait_until(lambda: svc.status()["loop_number"] >= 2)
    svc.stop()
    conn = queries.connect(db_path)
    counts = queries.pipeline_event_counts(conn)
    acts = conn.execute("SELECT * FROM activity_log ORDER BY id").fetchall()
    falls = queries.count_events(conn, 1, types=["fall"])
    conn.close()
    return svc, counts, acts, falls


def test_service_logs_activities_and_closes_them_on_stop(tmp_path, db_path, with_patient):
    svc, counts, acts, _ = _run_service(tmp_path, db_path, person_check=True)
    assert acts, "activities were logged"
    assert {a["activity"] for a in acts} >= {"standing"}
    assert all(a["ended_at"] is not None for a in acts), "nothing left open after stop"
    assert all(a["patient_id"] == 1 for a in acts)
    assert svc.status()["person_check"] is True


def test_person_check_blocks_a_fall_alert_from_a_ghost_pose(tmp_path, db_path, with_patient):
    _, counts, acts, falls = _run_service(tmp_path, db_path, person_check=True)
    assert counts.get("fall_alert", 0) == 0 and falls == 0
    assert "lying" not in {a["activity"] for a in acts} and "fallen" not in {a["activity"] for a in acts}


def test_without_person_check_the_alert_is_the_realtime_scripts(tmp_path, db_path, with_patient):
    _, counts, _, falls = _run_service(tmp_path, db_path, person_check=False)
    assert counts.get("fall_alert", 0) >= 1 and falls >= 1


def test_service_plays_a_playlist(tmp_path, db_path, with_patient):
    a = make_video(tmp_path / "a.avi", frames=10, fps=20)
    b = make_video(tmp_path / "b.avi", frames=10, fps=20)
    # Paced to the clip's own 20 fps, each clip shows for 0.5 s, so wait_until's
    # 50 ms polling always sees both. Unpaced, a clip lasted ~3 ms and whether
    # "b.avi" was ever observed depended on machine load (flaky test, not a bug).
    svc = VideoProcessingService(video_path=[a, b], db_path=db_path, pipeline=FakePipeline(),
                                 pace_to_video=True)
    seen = set()
    svc.start()
    assert wait_until(lambda: (seen.add(svc.status()["video"]) or svc.status()["loop_number"] >= 3))
    svc.stop()
    assert seen >= {"a.avi", "b.avi"}
    assert svc.status()["playlist"] == ["a.avi", "b.avi"]


# --- pages ---------------------------------------------------------------------------------

@pytest.fixture
def act_app(db_path, user_ids, with_patient):
    conn = queries.connect(db_path)
    queries.start_activity(conn, 1, "walking", "camera 0")
    a = queries.start_activity(conn, 1, "sitting", "camera 0")
    queries.touch_activity(conn, a, 130)
    conn.close()
    return make_app(db_path)


def test_overview_says_what_they_are_doing_now(act_app, user_ids):
    carer = sign_in(act_app.test_client(), user_ids["caregiver"])
    body = carer.get("/patients/1").get_data(as_text=True)
    assert 'id="live-activity"' in body and "is sitting down." in body and "2 minutes so far" in body
    assert "Daily activity" in body


def test_daily_activity_page(act_app, user_ids):
    carer = sign_in(act_app.test_client(), user_ids["caregiver"])
    resp = carer.get("/patients/1/activity")
    body = resp.get_data(as_text=True)
    assert resp.status_code == 200
    assert "How the day was spent" in body and "Through the day" in body
    assert "Sitting" in body and "still going on" in body
    yesterday = (p.now_utc() - timedelta(days=1)).date().isoformat()
    assert carer.get(f"/patients/1/activity?day={yesterday}").status_code == 200
    assert carer.get("/patients/1/activity?day=2999-01-01").status_code == 400
    assert carer.get("/patients/1/activity?day=nonsense").status_code == 400
    assert carer.get("/patients/99/activity").status_code == 404


def test_caregivers_cannot_open_the_realtime_view(act_app, user_ids):
    carer = sign_in(act_app.test_client(), user_ids["caregiver"])
    assert carer.get("/demo").status_code == 403
    for url in ("/live/demo/status", "/live/demo/events", "/live/demo/activities", "/live/demo/video.mjpg"):
        assert carer.get(url).status_code == 403, url
    assert "Realtime view" not in carer.get("/patients/1").get_data(as_text=True)


def test_managers_can_open_the_realtime_view(act_app, user_ids):
    admin = sign_in(act_app.test_client(), user_ids["admin"])
    body = admin.get("/demo").get_data(as_text=True)
    assert "Realtime view" in body and ">Activities" in body and "Only managers can open this page" in body
    data = admin.get("/live/demo/activities").get_json()["activities"]
    assert [a["activity"] for a in data] == ["sitting", "walking"]
    assert data[0]["ended"] is False and data[0]["seconds"] == 130
    assert "Realtime view" in admin.get("/patients/1").get_data(as_text=True)


def test_demo_command_options(db_path, capsys):
    import manage
    assert manage.main(["--db", str(db_path), "demo", "--camera", "0", "--video", "x.mp4"]) == 2
    assert "either --camera or --video" in capsys.readouterr().err
    args = manage.build_parser().parse_args(["demo", "--video", "a.mp4", "b.mp4", "--lstm"])
    assert args.video == ["a.mp4", "b.mp4"] and args.lstm and not args.no_person_check


class LongFallPipeline(FakePipeline):
    """Stands (with a person box), then lies down for a long time with a box, and the fall
    signal comes in two bursts far enough apart for the realtime debounce to fire twice."""

    def process(self, frame, stream_seconds, frame_no):
        res = super().process(frame, stream_seconds, frame_no)
        h, w = frame.shape[:2]
        lm, vis = pose(0.5)
        x1, y1, x2, y2 = box_around(0.5)
        res["objects"] = [{"class": "person", "confidence": 0.9, "bbox": [x1 * w, y1 * h, x2 * w, y2 * h]}]
        lying = frame_no > 20
        fall = 21 <= frame_no <= 40 or 150 <= frame_no <= 170
        res.update(posture="Lying" if lying else "Standing", fall_now=fall, confidence=0.9,
                   landmarks=lm, visibility=vis)
        return res


def test_one_fall_is_one_caregiver_alert_even_if_the_debounce_fires_twice(tmp_path, db_path, with_patient):
    clip = make_video(tmp_path / "long.avi", frames=200, fps=20)
    svc = VideoProcessingService(video_path=clip, db_path=db_path, pipeline=LongFallPipeline(),
                                 patient_external_id="P001", pace_to_video=False, person_check=True)
    svc.start()
    assert wait_until(lambda: svc.status()["loop_number"] >= 2, timeout=60)
    svc.stop()
    conn = queries.connect(db_path)
    rows = conn.execute("SELECT details_json FROM pipeline_log WHERE type = 'fall_alert' AND loop_number = 1").fetchall()
    conn.close()
    assert len(rows) == 2, "the technical log keeps both"
    assert ['"repeat_of_same_fall": true' in r["details_json"] for r in rows] == [False, True]
    conn = queries.connect(db_path)
    first_loop = conn.execute("SELECT COUNT(*) FROM events WHERE source LIKE 'live:%' AND details_json LIKE '%\"loop\": 1%'").fetchone()[0]
    conn.close()
    assert first_loop == 1
