"""Tests for vlm_eval/vlm_bakeoff.py.

Synthetic videos and the scripted fake server only -- nothing here measures the
real model. Run from the repo root:  python -m pytest vlm_eval -q
"""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import vlm_bakeoff as vb  # noqa: E402
from src.vlm import prompts  # noqa: E402
from src.vlm.fake_server import FakeVLMServer, chat_body, task_of  # noqa: E402


def write_video(path, n_frames=30, fps=10, size=(64, 48), seed=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    rng = np.random.default_rng(seed)
    for i in range(n_frames):
        frame = np.full((size[1], size[0], 3), (i * 7 + seed * 31) % 255, np.uint8)
        frame[: 8, : 8] = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
        w.write(frame)
    w.release()
    assert path.exists() and path.stat().st_size > 0, "VideoWriter produced nothing"
    return path


SECONDS_FALL = "start_time,end_time,state,label\n0.00,1.00,Standing,Standing\n" \
               "1.00,1.80,Transition State,Falling (Backward)\n1.80,2.90,Fall,Fallen / Lying\n"
SECONDS_BED = "start_time,end_time,state,label\n0.00,1.00,Standing,Standing\n" \
              "1.00,1.80,Transition State,Lying Down (Bed)\n1.80,2.90,Lying,Lying / Resting (Bed)\n"


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="vlm_bakeoff_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def gt(self, name, text, encoding="utf-8"):
        p = self.tmp / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode(encoding) if isinstance(text, str) else text)
        return p


# ---------------------------------------------------------------------------
# Ground-truth parsing (the dialects in Testing/)
# ---------------------------------------------------------------------------

class ParseGTTests(TempDirTest):
    def test_quoted_row_dialect(self):
        d, segs = vb.parse_gt(self.gt("a_gt.csv", '"0:00, 0:01, Standing, FALSE"\n"0:01, 0:03, Transition, TRUE"\n'))
        self.assertEqual(d, "mmss")
        self.assertEqual([(s.start, s.end, s.state, s.flag) for s in segs],
                         [(0, 1, "Standing", False), (1, 3, "Transition", True)])

    def test_per_field_quoted_dialect(self):
        d, segs = vb.parse_gt(self.gt("b_gt.csv", '"00:00,","00:06,","Standing,",FALSE\n'))
        self.assertEqual((d, segs[0].end, segs[0].state, segs[0].flag), ("mmss", 6, "Standing", False))

    def test_explicit_fall_window_columns(self):
        _, segs = vb.parse_gt(self.gt("c_gt.csv", "00:00, 00:02, Standing, FALSE\n00:03, 00:06, Lying, FALSE, 00:01, 00:03\n"))
        self.assertEqual(segs[1].explicit_fall, (1.0, 3.0))

    def test_seconds_dialect_with_comma_in_label(self):
        text = "start_time,end_time,state,label\n0.00,3.50,Standing,Standing\n" \
               "5.50,6.64,Lying,Partially Occluded Lying (Floor, beside Bed)\n"
        d, segs = vb.parse_gt(self.gt("d.csv", text))
        self.assertEqual(d, "seconds")
        self.assertEqual(segs[1].label, "Partially Occluded Lying (Floor, beside Bed)")
        self.assertIsNone(segs[1].explicit_fall)

    def test_excel_file_renamed_csv_is_rejected(self):
        with self.assertRaises(vb.GTError):
            vb.parse_gt(self.gt("x_GT.csv", b"PK\x03\x04 rest of a zip"))

    def test_windows_1252_fallback(self):
        _, segs = vb.parse_gt(self.gt("e.csv", "start_time,end_time,state,label\n0,1,Standing,Caf\xe9\n",
                                      encoding="windows-1252"))
        self.assertEqual(segs[0].label, "Caf\xe9")


# ---------------------------------------------------------------------------
# Fall / no_fall / ambiguous labelling
# ---------------------------------------------------------------------------

def _segs(rows, dialect):
    out = []
    for r in rows:
        s = vb.Segment(start=r[0], end=r[1], state=r[2])
        if dialect == "mmss":
            s.flag = r[3]
            if len(r) > 4:
                s.explicit_fall = r[4]
        else:
            s.label = r[3]
        out.append(s)
    return out


class ClassifyTests(unittest.TestCase):
    def test_mmss_fall(self):  # Normal_Fall_1 shape
        segs = _segs([(0, 1, "Standing", False), (1, 3, "Transition", True), (3, 5, "Lying", False)], "mmss")
        self.assertEqual(vb.classify_clip("mmss", segs)[0::2], ("fall", (1, 3)))

    def test_mmss_sit_is_not_fall(self):  # Sit_1 shape
        segs = _segs([(0, 2, "Standing", False), (2, 3, "Transition", True), (4, 5, "Sitting", False)], "mmss")
        self.assertEqual(vb.classify_clip("mmss", segs)[0], "no_fall")

    def test_mmss_lying_only_is_not_fall(self):  # Lying_straight shape
        self.assertEqual(vb.classify_clip("mmss", _segs([(0, 5, "Lying", False)], "mmss"))[0], "no_fall")

    def test_mmss_unmarked_lying_after_standing_is_ambiguous(self):  # newTest shape
        segs = _segs([(0, 28, "Standing", False), (29, 37, "Lying", False)], "mmss")
        self.assertEqual(vb.classify_clip("mmss", segs)[0], "ambiguous")

    def test_explicit_window_wins(self):
        segs = _segs([(0, 2, "Standing", False), (3, 6, "Lying", False, (1.0, 3.0))], "mmss")
        self.assertEqual(vb.classify_clip("mmss", segs)[0::2], ("fall", (1.0, 3.0)))

    def test_seconds_fall_words(self):
        for label in ("Falling (Backward)", "Slow Collapse", "Falling from chair while sitting"):
            segs = _segs([(0, 1, "Standing", "Standing"), (1, 2, "Transition State", label),
                          (2, 3, "Lying", "Lying")], "seconds")
            self.assertEqual(vb.classify_clip("seconds", segs)[0::2], ("fall", (1, 2)), label)

    def test_seconds_deliberate_lying_is_not_fall(self):
        segs = _segs([(0, 1, "Standing", "Standing"), (1, 2.5, "Transition State", "Lying Down (Bed)"),
                      (2.5, 3.5, "Lying", "Lying / Resting (Bed)")], "seconds")
        self.assertEqual(vb.classify_clip("seconds", segs)[0], "no_fall")

    def test_word_boundary(self):  # "Waterfall" must not count as a fall
        segs = _segs([(0, 1, "Standing", "Looking at waterfall poster")], "seconds")
        self.assertEqual(vb.classify_clip("seconds", segs)[0], "no_fall")

    def test_segment_activity(self):
        fall_window = (1.0, 2.0)
        lying = vb.Segment(2.0, 3.0, "Lying")
        self.assertEqual(vb.segment_activity(lying, "fall", fall_window), "fallen")
        self.assertEqual(vb.segment_activity(lying, "no_fall", None), "lying")
        self.assertEqual(vb.segment_activity(vb.Segment(0, 1, "Crouching"), "no_fall", None), "sitting")
        self.assertEqual(vb.segment_activity(vb.Segment(0, 1, "Not in frame"), "no_fall", None), "not_in_view")
        self.assertIsNone(vb.segment_activity(vb.Segment(0, 1, "Transition State"), "no_fall", None))
        self.assertIsNone(vb.segment_activity(vb.Segment(0, 1, "Standing", flag=True), "no_fall", None))
        for act in ("standing", "walking", "sitting", "lying", "fallen", "not_in_view"):
            self.assertIn(act, prompts.ACTIVITY_LABELS)


# ---------------------------------------------------------------------------
# Discovery: pairing, fuzzy names, nested CSVs, duplicates
# ---------------------------------------------------------------------------

class DiscoveryTests(TempDirTest):
    def test_pairing_rules(self):
        s = self.tmp / "Session A"
        write_video(s / "Backward_fall.mp4", seed=1)
        self.gt("Session A/Backward_fall_gt.csv", SECONDS_FALL)
        write_video(s / "Foward_fall.mp4", seed=2)                       # typo in the video name
        self.gt("Session A/Forward_fall_gt.csv", SECONDS_FALL)
        write_video(s / "Legs occluded.mov", seed=3)                     # space vs underscore
        self.gt("Session A/Legs_occluded_gt.csv", '"0:00, 0:02, Standing, FALSE"\n')
        write_video(s / "Kneel.MOV", seed=4)                             # stray space before .csv
        self.gt("Session A/Kneel_GT .csv", SECONDS_BED)
        write_video(s / "orphan.mp4", seed=5)                            # no GT at all
        write_video(self.tmp / "Session B" / "Bed" / "lie.mov", seed=6)   # nested, same-stem CSV
        self.gt("Session B/Bed/lie.csv", SECONDS_BED)
        clips, skipped = vb.discover_clips([self.tmp], log=lambda *_: None)
        ids = {c.clip_id: c for c in clips}
        self.assertEqual(sorted(ids), ["Session_A__Backward_fall", "Session_A__Foward_fall", "Session_A__Kneel",
                                       "Session_A__Legs_occluded", "Session_B__Bed__lie"])
        self.assertTrue(any("fuzzy" in w for w in ids["Session_A__Foward_fall"].warnings))
        self.assertEqual(ids["Session_A__Foward_fall"].label, "fall")
        self.assertEqual(ids["Session_B__Bed__lie"].label, "no_fall")
        self.assertEqual([Path(s["video"]).name for s in skipped], ["orphan.mp4"])

    def test_fixed_gt_preferred_and_excel_skipped(self):
        s = self.tmp / "S"
        write_video(s / "normal.mp4", seed=1)
        self.gt("S/normal_GT.csv", b"PK\x03\x04 zip")
        self.gt("S/normal_GT_fixed.csv", "00:00, 00:02, Standing, FALSE\n00:03, 00:06, Lying, FALSE, 00:01, 00:02\n")
        clips, _ = vb.discover_clips([self.tmp], log=lambda *_: None)
        self.assertEqual(Path(clips[0].gt).name, "normal_GT_fixed.csv")
        self.assertEqual(clips[0].fall_window, (1.0, 2.0))

    def test_duplicates_removed_and_gt_disagreement_reported(self):
        write_video(self.tmp / "A" / "clip.mp4", seed=9)
        shutil.copy(self.tmp / "A" / "clip.mp4", (self.tmp / "B").mkdir() or self.tmp / "B" / "clip.mp4")
        self.gt("A/clip_gt.csv", "00:00, 00:02, Standing, FALSE\n00:03, 00:06, Lying, FALSE, 00:01, 00:02\n")
        self.gt("B/clip_gt.csv", "00:00, 00:02, Standing, FALSE\n00:03, 00:06, Lying, FALSE, 00:01, 00:03\n")
        clips, skipped = vb.discover_clips([self.tmp], log=lambda *_: None)
        self.assertEqual(len(clips), 1)
        self.assertIn("duplicate", skipped[0]["reason"])
        self.assertTrue(any("DIFFERENT GT" in w for w in clips[0].warnings))

    def test_name_says_fall_but_gt_does_not(self):
        write_video(self.tmp / "S" / "Fall_try.mp4", seed=1)
        self.gt("S/Fall_try_gt.csv", '"0:00, 0:02, Standing, FALSE"\n')
        clips, _ = vb.discover_clips([self.tmp], log=lambda *_: None)
        self.assertTrue(any("file name suggests a fall" in w for w in clips[0].warnings))

    def test_select_clips_round_robin(self):
        mk = lambda i, lab: vb.Clip(f"c{i}", "", "", "seconds", lab, "")
        clips = [mk(0, "no_fall"), mk(1, "no_fall"), mk(2, "no_fall"), mk(3, "fall"), mk(4, "fall")]
        self.assertEqual(sorted(c.label for c in vb.select_clips(clips, 3)), ["fall", "fall", "no_fall"])
        self.assertEqual(len(vb.select_clips(clips, 0)), 5)


# ---------------------------------------------------------------------------
# Planning and frame reading
# ---------------------------------------------------------------------------

class PlanAndFramesTests(TempDirTest):
    def _clip(self, text, name="c.avi", n_frames=30):
        v = write_video(self.tmp / name, n_frames=n_frames)
        d, segs = vb.parse_gt(self.gt(name + ".csv", text))
        label, reason, window = vb.classify_clip(d, segs)
        return vb.Clip("c", str(v), "", d, label, reason, window, segs)

    def test_regression_last_sample_is_a_real_frame(self):
        """Bug from the first dry run: windows were clamped to frame_count/fps, one frame past the end."""
        clip = self._clip(SECONDS_FALL)
        info = vb.probe_video(clip.video)
        self.assertAlmostEqual(info["duration"], 2.9, places=3)       # 30 frames at 10 fps -> last at 2.9 s
        reqs = vb.plan_requests(clip, info["duration"], prompts.TASKS, 8, 4)
        ts = sorted({t for r in reqs for t in r.timestamps})
        self.assertLessEqual(max(ts), info["duration"] + 1e-9)
        frames, warnings = vb.read_frames(clip.video, ts)
        self.assertEqual(warnings, [])
        self.assertEqual(set(frames), set(ts))

    def test_read_past_end_falls_back_with_warning(self):
        clip = self._clip(SECONDS_FALL)
        frames, warnings = vb.read_frames(clip.video, [0.0, 99.0])
        self.assertEqual(len(warnings), 1)
        self.assertIsNotNone(frames[99.0])

    def test_verify_window_fall_and_no_fall(self):
        fall = self._clip(SECONDS_FALL, "f.avi")
        t0, t1, note = vb.verify_window(fall, 2.9)
        self.assertEqual((t0, round(t1, 3), note), (0.0, 2.9, "fall motion"))
        bed = self._clip(SECONDS_BED, "b.avi")
        self.assertIn("going-down", vb.verify_window(bed, 2.9)[2])
        still = self._clip('"0:00, 0:10, Standing, FALSE"\n', "s.avi", n_frames=101)
        t0, t1, note = vb.verify_window(still, 10.0)
        self.assertEqual((t0, t1, note), (3.0, 7.0, "no transition: middle of clip"))

    def test_describe_requests_skip_transitions_and_short_stretches(self):
        clip = self._clip(SECONDS_FALL)
        reqs = vb.plan_requests(clip, 2.9, [prompts.TASK_DESCRIBE], 8, 4)
        self.assertEqual([r.gt for r in reqs], ["standing", "fallen"])
        self.assertTrue(all(len(r.timestamps) == 4 for r in reqs))

    def test_rotation_override(self):
        v = write_video(self.tmp / "r.avi", size=(64, 48))
        frames, _ = vb.read_frames(v, [0.0], rotation=vb.ROTATIONS["cw"])
        self.assertEqual(frames[0.0].shape[:2], (64, 48))
        self.assertEqual(vb.parse_rotations(["r.avi=ccw"]), {"r.avi": vb.ROTATIONS["ccw"]})
        with self.assertRaises(SystemExit):
            vb.parse_rotations(["r.avi=sideways"])


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _rec(task, gt, verdict=None, error=None, latency=1.0):
    if verdict is None and error is None:
        result = None
    elif error:
        result = {"ok": False, "error": error, "parsed": None, "latency_s": latency}
    else:
        key = "verdict" if task == "verify" else "activity"
        result = {"ok": True, "error": None, "parsed": {key: verdict, "confidence": 0.5, "description": ""},
                  "latency_s": latency}
    return {"task": task, "gt": gt, "clip_id": "c", "t_start": 0.0, "t_end": 1.0, "result": result}


class ScoringTests(unittest.TestCase):
    def test_verify_metrics_by_hand(self):
        recs = [_rec("verify", "fall", "fall"), _rec("verify", "fall", "no_fall"),
                _rec("verify", "fall", error="parse: nope"), _rec("verify", "fall", "uncertain"),
                _rec("verify", "no_fall", "no_fall"), _rec("verify", "no_fall", "fall"),
                _rec("verify", "ambiguous", "fall")]
        m = vb.compute_summary(recs)["verify"]["metrics"]
        self.assertEqual((m["n_fall"], m["n_no_fall"], m["n_ambiguous"]), (4, 2, 1))
        self.assertEqual(m["recall_fall_confirmed"], 0.25)
        self.assertEqual(m["fall_dismissed_as_no_fall"], 0.25)
        self.assertEqual(m["specificity_no_fall_rejected"], 0.5)
        self.assertEqual(m["false_confirm_rate"], 0.5)
        self.assertEqual(m["accuracy"], round(2 / 6, 4))

    def test_describe_metrics_and_merge(self):
        recs = [_rec("describe", "fallen", "lying"), _rec("describe", "standing", "standing"),
                _rec("describe", "sitting", error="timeout")]
        d = vb.compute_summary(recs)["describe"]
        self.assertEqual(d["metrics"]["accuracy"], round(1 / 3, 4))
        self.assertEqual(d["metrics"]["accuracy_lying_fallen_merged"], round(2 / 3, 4))
        self.assertEqual(d["errors"], {"timeout": 1})
        self.assertEqual(d["confusion"]["sitting"], {"error": 1})

    def test_dry_run_records_have_no_metrics_inputs(self):
        s = vb.compute_summary([_rec("verify", "fall")])
        self.assertEqual(s["verify"]["sent"], 0)
        self.assertEqual(s["verify"]["confusion"], {"fall": {"not_sent": 1}})

    def test_latency_stats(self):
        st = vb._latency_stats([1.0, 2.0, 3.0, 4.0, 10.0])
        self.assertEqual((st["median_s"], st["p90_s"], st["max_s"]), (3.0, 10.0, 10.0))
        self.assertIsNone(vb._latency_stats([]))


# ---------------------------------------------------------------------------
# End-to-end runs (dry, and against the fake server)
# ---------------------------------------------------------------------------

class RunTests(TempDirTest):
    def setUp(self):
        super().setUp()
        self.videos = self.tmp / "videos"
        write_video(self.videos / "S" / "Backward_fall.avi", seed=1)
        (self.videos / "S" / "Backward_fall_gt.csv").write_text(SECONDS_FALL, encoding="utf-8")
        write_video(self.videos / "S" / "bed_lie.avi", seed=2)
        (self.videos / "S" / "bed_lie_gt.csv").write_text(SECONDS_BED, encoding="utf-8")
        self.out = self.tmp / "runs"

    def args(self, *extra):
        return ["--video_root", str(self.videos), "--out_dir", str(self.out), *extra]

    def test_dry_run(self):
        res = vb.run(self.args("--dry_run", "--tag", "d"), log=lambda *_: None)
        out = res["out_dir"]
        for name in ("manifest.csv", "requests.jsonl", "summary.json", "summary.md"):
            self.assertTrue((out / name).exists(), name)
        self.assertEqual(len(list((out / "previews").glob("*.jpg"))), 2)
        recs = [json.loads(line) for line in (out / "requests.jsonl").read_text().splitlines()]
        self.assertEqual(len(recs), 2 + 4)       # 2 verify + 2 describe stretches per clip
        self.assertTrue(all(r["result"] is None for r in recs))
        self.assertEqual({r["n_images"] for r in recs if r["task"] == "verify"}, {8})
        self.assertNotIn("base64", (out / "requests.jsonl").read_text())   # no images in the log
        self.assertIn("DRY RUN", (out / "summary.md").read_text())

    def test_refuses_to_overwrite(self):
        vb.run(self.args("--dry_run", "--tag", "d"), log=lambda *_: None)
        with self.assertRaises(SystemExit):
            vb.run(self.args("--dry_run", "--tag", "d"), log=lambda *_: None)
        vb.run(self.args("--dry_run", "--tag", "d", "--overwrite"), log=lambda *_: None)

    def test_live_run_against_fake_server(self):
        answers = {"verify": '{"verdict": "fall", "confidence": 0.9, "person_visible": true, "description": "d"}',
                   "describe": "I think the person is standing."}      # describe answer is unparseable
        with FakeVLMServer(responder=lambda p: (200, chat_body(answers[task_of(p)]), 0)) as srv:
            res = vb.run(self.args("--tag", "live", "--base_url", srv.url, "--sampling", "greedy",
                                   "--json_mode", "off"), log=lambda *_: None)
            sent = list(srv.requests)
        s = res["summary"]
        self.assertEqual(s["verify"]["metrics"]["recall_fall_confirmed"], 1.0)
        self.assertEqual(s["verify"]["metrics"]["false_confirm_rate"], 1.0)
        self.assertEqual(s["describe"]["parsed_ok"], 0)
        self.assertEqual(s["describe"]["errors"], {"parse": 4})
        self.assertTrue(all(p["temperature"] == 0.0 and "response_format" not in p for p in sent))
        self.assertEqual(res["meta"]["server_model"], "fake-model.gguf")
        md = (res["out_dir"] / "summary.md").read_text()
        self.assertIn("fall clips confirmed (recall) | 1.000", md)

    def test_sampling_flag_reaches_the_server(self):
        with FakeVLMServer() as srv:
            vb.run(self.args("--tag", "card", "--base_url", srv.url, "--tasks", "verify"), log=lambda *_: None)
            p = srv.requests[0]
        self.assertEqual((p["temperature"], p["top_p"], p["top_k"], p["presence_penalty"], p["seed"]),
                         (0.7, 0.8, 20, 1.5, 42))
        self.assertEqual(p["response_format"]["type"], "json_schema")

    def test_unhealthy_server_stops_before_sending(self):
        with FakeVLMServer(healthy=False) as srv:
            with self.assertRaises(SystemExit):
                vb.run(self.args("--tag", "x", "--base_url", srv.url), log=lambda *_: None)
            self.assertEqual(srv.requests, [])

    def test_aborts_after_consecutive_errors(self):
        with FakeVLMServer(responder=lambda p: (500, {"error": "oom"}, 0)) as srv:
            res = vb.run(self.args("--tag", "e", "--base_url", srv.url, "--max_consecutive_errors", "2"),
                         log=lambda *_: None)
            self.assertEqual(len(srv.requests), 2)
        self.assertIn("consecutive", res["meta"]["aborted"])
        self.assertEqual(vb.main(self.args("--tag", "e2", "--base_url", "http://127.0.0.1:9",
                                           "--dry_run")), 0)


if __name__ == "__main__":
    unittest.main()
