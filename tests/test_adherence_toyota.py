"""Toyota Smarthome evaluation, tested on a tiny SYNTHETIC fixture (the real data has not arrived).

The fixture mimics the expected Trimmed layout (``Activity_pXX_rXX_vXX_cXX.mp4``) with plain
grey videos; a scripted pose runner stands in for MediaPipe, so these tests check the plumbing,
the label mapping, the split handling and the scoring, not how MediaPipe sees real people.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_adherence_frame import Script  # noqa: E402  (hand-drawn MediaPipe-style poses)

from src.adherence.data.toyota_smarthome import DEFAULT_CONFIG, load_settings  # noqa: E402
from src.adherence.eval import toyota_eval as te  # noqa: E402
from src.adherence.events import SAYS_TAKEN, TAKEN  # noqa: E402


def take_pills():
    return Script().hold(1.0).pill().hold(1.0).drink().hold(2.0)


def eat_snack():
    s = Script().hold(1.0)
    for _ in range(5):
        s.pill().hold(0.6)
    return s.hold(1.0)


def drink_cup():
    return Script().hold(1.0).drink().hold(2.0)


def watch_tv():
    return Script().hold(6.0)


FIXTURE = {   # file name -> script
    "Takepills_p03_r00_v01_c01.mp4": take_pills,
    "Eat.Snack_p03_r00_v01_c01.mp4": eat_snack,
    "Drink.Fromcup_p04_r00_v01_c02.mp4": drink_cup,
    "WatchTV_p04_r00_v01_c02.mp4": watch_tv,
    "Takepills_p02_r00_v01_c01.mp4": take_pills,
    "Mysteryaction_p02_r00_v01_c01.mp4": watch_tv,
}


class ScriptedRunner:
    """Returns the scripted landmarks frame by frame (the video pixels are ignored)."""

    def __init__(self, path):
        self.frames = FIXTURE[Path(path).name]().frames
        self.i = 0

    def __call__(self, frame, ts_ms):
        lm = self.frames[min(self.i, len(self.frames) - 1)][1]
        self.i += 1
        return lm, None

    def close(self):
        pass


def write_video(path, n_frames, fps=10.0):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for _ in range(n_frames):
        vw.write(np.full((48, 64, 3), 128, np.uint8))
    vw.release()


class ToyotaFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.root = base / "toyota_smarthome"
        (cls.root / "mp4").mkdir(parents=True)
        for name, script in FIXTURE.items():
            write_video(cls.root / "mp4" / name, len(script().frames))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def settings(self):
        s = load_settings(DEFAULT_CONFIG)
        s["root"] = self.root
        return s

    def ev(self, **changes):
        ev = te.load_eval()
        base = Path(self.tmp.name)
        ev["results_dir"], ev["cache_dir"] = base / "results", base / "cache"
        ev["cross_subject"] = {"train": ["p03", "p04"], "test": ["p02"]}
        ev["label_map_verified"] = True
        ev.update(changes)
        return ev


class DryRunTest(ToyotaFixture):
    def test_lists_unmapped_actions_and_unverified_map(self):
        res = te.dry_run(self.settings(), self.ev(label_map_verified=False), probe_videos=2, check_pose=False)
        self.assertFalse(res["ok"])
        s = res["summary"]
        self.assertEqual(s["actions_not_covered"], ["Mysteryaction"])
        self.assertIn("Takepills", s["actions_found"])
        self.assertTrue(any("label_map_verified" in p for p in res["problems"]))
        self.assertTrue(any("Mysteryaction" in p for p in res["problems"]))
        self.assertIn("WatchTV", self.ev()["label_map"])          # mapped label present in the fixture
        self.assertIn("Usetelephone", s["mapped_but_not_found"])  # mapped label absent from the fixture
        self.assertEqual(s["split_source"], "dataset cross-subject")
        self.assertTrue(all(p["opened"] for p in s["video_probes"]))

    def test_split_mismatch_falls_back_to_by_person(self):
        ev = self.ev(cross_subject={"train": ["p99"], "test": ["p98"]})
        train, test, source, problems = te.resolve_split(["p02", "p03", "p04"], ev, self.settings())
        self.assertEqual(source, "by person (seeded)")
        self.assertFalse(set(train) & set(test))
        self.assertEqual(sorted(train + test), ["p02", "p03", "p04"])
        self.assertTrue(problems)

    def test_missing_root_says_waiting(self):
        s = self.settings()
        s["root"] = Path(self.tmp.name) / "not_here"
        res = te.dry_run(s, self.ev(), check_pose=False)
        self.assertFalse(res["ok"])
        self.assertTrue(res["summary"].get("waiting_for_data"))


class RunTest(ToyotaFixture):
    def test_train_split_scores_each_group(self):
        ev = self.ev(label_map={**te.load_eval()["label_map"]})
        res = te.run("train", self.settings(), ev, runner_factory=ScriptedRunner, use_cache=False, log=lambda *_: None)
        self.assertEqual(sorted(res["subjects"]), ["p03", "p04"])
        by = {r["activity"]: r["outcome"] for r in res["rows"]}
        self.assertEqual(by["Takepills"], TAKEN)
        for act in ("Eat.Snack", "Drink.Fromcup", "WatchTV"):
            self.assertNotIn(by[act], SAYS_TAKEN, act)
        s = res["summary"]["tablet/oral"]
        self.assertEqual((s["false_taken_not_pill"]["k"], s["false_taken_not_pill"]["n"]), (0, 3))
        self.assertEqual((s["pill_recall"]["k"], s["pill_recall"]["n"]), (1, 1))
        self.assertEqual(s["confusion"]["pill"]["Taken"]["k"], 1)
        self.assertEqual(s["confusion"]["eating"]["Taken"]["k"], 0)
        path = te.write_report(res, ev, "fixture")
        self.assertTrue(path.is_file())
        self.assertTrue(str(path).startswith(str(ev["results_dir"])))

    def test_test_split_uses_only_test_subjects_and_skips_unmapped(self):
        res = te.run("test", self.settings(), self.ev(), runner_factory=ScriptedRunner, use_cache=False,
                     log=lambda *_: None)
        self.assertEqual(res["subjects"], ["p02"])
        self.assertEqual({r["activity"] for r in res["rows"]}, {"Takepills"})
        self.assertEqual(res["skipped"].get("action not in label_map"), 1)

    def test_without_assumed_touch_nothing_is_taken(self):
        # zone mode with no zone for the camera: clips are skipped, never guessed
        ev = self.ev()
        ev["window"] = {**ev["window"], "touch_mode": "zone", "zones_per_camera": {}}
        res = te.run("train", self.settings(), ev, runner_factory=ScriptedRunner, use_cache=False, log=lambda *_: None)
        self.assertEqual(res["rows"], [])
        self.assertEqual(res["skipped"].get("no frames or no zone for camera"), 4)

    def test_pose_cache_holds_numbers_only(self):
        ev = self.ev()
        te.run("train", self.settings(), ev, runner_factory=ScriptedRunner, use_cache=True, log=lambda *_: None)
        files = list(Path(ev["cache_dir"]).glob("*.npz"))
        self.assertEqual(len(files), 4)
        with np.load(files[0]) as z:
            self.assertEqual(set(z.files), {"t", "lm", "world", "size", "pose_s"})
            self.assertEqual(z["lm"].shape[1:], (33, 4))


class GuardTest(ToyotaFixture):
    def test_test_split_refuses_setting_changes_and_unverified_labels(self):
        with self.assertRaises(SystemExit):
            te.main(["--split", "test", "--set", "sequence.drink_within_s=45"])

    def test_gates_mirror_the_frozen_criteria(self):
        doc = (REPO_ROOT / "docs" / "MEDICATION_EVAL_CRITERIA.md").read_text(encoding="utf-8")
        self.assertIn("v2-toyota", doc)
        ok = {"rate": 0.0, "low": 0.0, "high": 0.01, "n": 300, "k": 0}
        s = {m: dict(ok) for m, *_ in te.GATES}
        s["pill_recall"] = {"rate": 0.9, "low": 0.8, "high": 0.95, "n": 100, "k": 90}
        self.assertTrue(all(g["pass"] for g in te.check_gates(s)))
        s["eating_taken"] = {"rate": 0.05, "low": 0.02, "high": 0.1, "n": 100, "k": 5}
        self.assertFalse(all(g["pass"] for g in te.check_gates(s)))


class SkeletonTest(ToyotaFixture):
    def test_assumed_lcr_format_maps_to_mediapipe_points(self):
        sk = {"dir": "skel", "suffix": "_pose.json", "frames_key": "frames", "joints_key": "pose2d", "fps": 20,
              "joint_names": te.load_eval()["skeleton"]["joint_names"]}
        d = self.root / "skel"
        d.mkdir(exist_ok=True)
        joints = [[10 * i, 5 * i] for i in range(13)]
        (d / "Takepills_p03_r00_v01_c01_pose.json").write_text(json.dumps({"frames": [{"pose2d": joints}, {}]}))
        t, lm, _, _, _ = te.skeleton_track(self.root / "mp4" / "Takepills_p03_r00_v01_c01.mp4",
                                                  self.root, sk, (640, 480))
        self.assertEqual(len(t), 2)
        self.assertAlmostEqual(lm[0, 0, 0], 120 / 640)    # head -> nose
        self.assertAlmostEqual(lm[0, 16, 0], 60 / 640)    # r_wrist (7th joint) -> MediaPipe 16
        self.assertTrue(np.isnan(lm[1, 0, 0]))            # empty frame -> no person


if __name__ == "__main__":
    unittest.main()
