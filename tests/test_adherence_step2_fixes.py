"""Tests for the 2026-11-29 adherence additions: posture guard, minimum bottle contact, pill-path
check (provisional, off by default), per-dose windows, dashboard settings with file fallback, and
the team-clip evaluation helpers. Poses are hand-drawn (tests/test_adherence_frame.py), so these
check geometry and logic, not how MediaPipe sees real people.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_adherence_frame import IN_ZONE, REST_R, ZONE, Script, lerp, pose  # noqa: E402

from src.adherence import pose_features as pf  # noqa: E402
from src.adherence.config import load_config  # noqa: E402
from src.adherence.contact_detector import ContactDetector  # noqa: E402
from src.adherence.decision import DoseEntry, window_bounds  # noqa: E402
from src.adherence.events import (KIND_SHORT, TAKEN, UNCONFIRMED, Approach, ContainerTouch,  # noqa: E402
                                  MouthContact)
from src.adherence.local_only import NotLocalError  # noqa: E402
from src.adherence.monitor import AdherenceMonitor  # noqa: E402
from src.adherence.sequence import direct_from_spot, find_episodes  # noqa: E402
from src.adherence.zones import MedicationZone  # noqa: E402
from src.adherence import dashboard_settings as ds  # noqa: E402
from src.adherence.eval import team_clips as tc  # noqa: E402

W, H = 1920, 1080


def lying(lm):
    """Same landmarks with the torso turned horizontal (hips beside the shoulders)."""
    out = lm.copy()
    for hip, sh in ((pf.LEFT_HIP, pf.LEFT_SHOULDER), (pf.RIGHT_HIP, pf.RIGHT_SHOULDER)):
        out[hip, 0] = out[sh, 0] + 0.25
        out[hip, 1] = out[sh, 1]
    return out


class PostureGuardTest(unittest.TestCase):
    def test_torso_tilt(self):
        cfg = load_config()
        up = pf.compute_features(0.0, pose(), W, H, cfg)
        flat = pf.compute_features(0.0, lying(pose()), W, H, cfg)
        self.assertLess(up.torso_tilt_deg, 5)
        self.assertGreater(flat.torso_tilt_deg, 80)

    def _contacts(self, frames, limit):
        cfg = load_config(overrides={"contact.max_torso_tilt_deg": limit})
        det = ContactDetector(cfg)
        out = []
        for t, lm in frames:
            out += det.update(pf.compute_features(t, lm, W, H, cfg))
        return out + det.flush(), det

    def test_hand_at_mouth_while_lying_is_dropped_only_with_the_guard(self):
        s = Script().hold(1.0).pill().hold(1.0)
        frames = [(t, lying(lm)) for t, lm in s.frames]
        kept, _ = self._contacts(frames, None)
        dropped, det = self._contacts(frames, 60)
        self.assertEqual(len(kept), 1)
        self.assertEqual(dropped, [])
        self.assertEqual(det.dropped_not_upright, 1)

    def test_upright_contact_kept_with_the_guard(self):
        s = Script().hold(1.0).pill().hold(1.0)
        kept, det = self._contacts(s.frames, 60)
        self.assertEqual(len(kept), 1)
        self.assertEqual(det.dropped_not_upright, 0)


class BottleMinimumTest(unittest.TestCase):
    def _status(self, contact_len, minimum):
        cfg = load_config(overrides={"sequence.direct_min_contact_s": minimum})
        obs = [ContainerTouch(10.0), MouthContact(15.0, 15.0 + contact_len, KIND_SHORT)]
        eps = find_episodes(obs, "liquid", "direct", 1, cfg)
        return eps[0].status

    def test_blip_is_not_a_sip_when_the_minimum_is_set(self):
        self.assertEqual(self._status(0.4, None), "complete")
        self.assertEqual(self._status(0.4, 1.0), "incomplete")
        self.assertEqual(self._status(1.5, 1.0), "complete")


class PillPathTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(overrides={"sequence.pill_path_check.enabled": True})

    def _run(self, script):
        mon = AdherenceMonitor(self.cfg, [DoseEntry("d", 30.0, "tablet", "oral")], zone=MedicationZone(ZONE))
        for t, lm in script.frames:
            mon.push(t, lm, frame_size=(W, H))
        return mon.finalize(script.t + 1.0)[0], mon

    def test_straight_from_the_spot_is_taken(self):
        s = Script().hold(2.0).touch_zone().pill().hold(1.0).drink().hold(2.0)
        out, _ = self._run(s)
        self.assertEqual(out.outcome, TAKEN, out.reason)
        first = [o for ep in out.episodes for o in ep.evidence if isinstance(o, MouthContact)][0]
        self.assertTrue(first.approach.from_zone)
        self.assertGreater(first.approach.straightness, 0.6)
        self.assertLess(first.approach.travel_s, 4.0)

    def test_wandering_hand_is_not_a_pill(self):
        far = (0.95, 0.95)
        s = (Script().hold(2.0).touch_zone().move_right(REST_R, far, 3.0).move_right(far, REST_R, 3.0)
             .pill().hold(1.0).drink().hold(2.0))
        out, _ = self._run(s)
        self.assertEqual(out.outcome, UNCONFIRMED)
        self.assertIn("pill_path_not_direct", out.reason)

    def test_on_in_the_config_and_off_measures_nothing(self):
        self.assertTrue(load_config().sequence.pill_path_check.enabled)     # team decision 2026-11-29
        cfg = load_config(overrides={"sequence.pill_path_check.enabled": False})
        mon = AdherenceMonitor(cfg, [DoseEntry("d", 30.0, "tablet", "oral")], zone=MedicationZone(ZONE))
        s = Script().hold(2.0).touch_zone().pill().hold(1.0).drink().hold(2.0)
        for t, lm in s.frames:
            mon.push(t, lm, frame_size=(W, H))
        self.assertTrue(all(o.approach is None for o in mon.observations if isinstance(o, MouthContact)))

    def test_rule_unit(self):
        pc = self.cfg.sequence.pill_path_check
        ok = MouthContact(0, 1, approach=Approach(True, 0.9, 1.0))
        self.assertTrue(direct_from_spot(ok, pc))
        self.assertFalse(direct_from_spot(MouthContact(0, 1, approach=Approach(False)), pc))
        self.assertFalse(direct_from_spot(MouthContact(0, 1, approach=Approach(True, 0.3, 1.0)), pc))
        self.assertFalse(direct_from_spot(MouthContact(0, 1, approach=Approach(True, 0.9, 9.0)), pc))
        self.assertFalse(direct_from_spot(MouthContact(0, 1), pc))         # unknown path: reject (strict)


class PerDoseWindowTest(unittest.TestCase):
    def test_dose_window_overrides_config(self):
        cfg = load_config()
        default = window_bounds(DoseEntry("a", 3600.0), cfg)
        own = window_bounds(DoseEntry("b", 3600.0, window_before_min=10, window_after_min=20, late_grace_min=5), cfg)
        self.assertEqual(default, (3600 - 30 * 60, 3600 + 60 * 60, 3600 + 120 * 60))
        self.assertEqual(own, (3000.0, 4800.0, 5100.0))


class DashboardSettingsTest(unittest.TestCase):
    SETUP = {"plans": [{"plan_id": 3, "form": "liquid", "method": "spoon", "n_per_dose": 2, "times": ["20:00", "08:00"],
                        "window_before_min": 15, "window_after_min": 45, "late_grace_min": 30}],
             "spot": {"rect": [0.1, 0.2, 0.3, 0.4]}}

    def test_doses_and_zone_from_dashboard(self):
        doses = ds.doses_from_setup(self.SETUP, day_start=0.0)
        self.assertEqual([d.dose_id for d in doses], ["plan3@08:00", "plan3@20:00"])
        self.assertEqual(doses[0].due_t, 8 * 3600)
        self.assertEqual((doses[0].method, doses[0].n_expected, doses[0].window_after_min), ("spoon", 2, 45))
        self.assertEqual(ds.zone_from_setup(self.SETUP).rect, (0.1, 0.2, 0.3, 0.4))

    def test_resolve_prefers_dashboard_and_falls_back_to_files(self):
        cfg = load_config(overrides={"zone.rect": [0.5, 0.5, 0.6, 0.6]})
        doses, zone, src = ds.resolve(cfg, 0.0, fetch=lambda *a, **k: self.SETUP)
        self.assertEqual(src, {"doses": "dashboard", "zone": "dashboard"})
        sched = REPO_ROOT / "configs" / "dose_schedule.example.yaml"
        doses, zone, src = ds.resolve(cfg, 0.0, schedule_path=sched, fetch=lambda *a, **k: None)
        self.assertEqual(src, {"doses": "file", "zone": "file"})
        self.assertEqual(zone.rect, (0.5, 0.5, 0.6, 0.6))
        self.assertEqual(doses[0].dose_id, "morning_tablets")

    def test_only_loopback(self):
        with self.assertRaises(NotLocalError):
            ds.fetch_dashboard_setup("http://192.168.1.5:5000", "P001", "key")


class TeamClipsHelpersTest(unittest.TestCase):
    def setUp(self):
        self.s = tc.load_settings()

    def test_categories_split_and_duplicates(self):
        cases = {
            "Testing/Sanawar Testing 7-25-26/Chair_fall.mp4": "fall",
            "Testing/Sanawar Testing 8-7-26/Sofa/long_lie.mov": "lying",
            "test_footage/GAIT_Analysis_Test_Footages/Sit_Stand_2.mov": "sitting",
            "test_footage/GAIT_Analysis_Test_Footages/Deep_Bend_1.mov": "bending",
            "yolo_testing/held_out/Hammad Clips/Behind_Bed_HM.mp4": "occluded",
            "test_footage/GAIT_Analysis_Test_Footages/Stride.mov": "walking_standing",
            "yolo_testing/Training/With people/people_ground_myRoom2.MOV": "sitting",   # override
        }
        for clip, cat in cases.items():
            self.assertEqual(tc.category_of(clip, self.s)[0], cat, clip)
        self.assertEqual(tc.split_of("Testing/Sanawar Testing 8-7-26/Bed/lie.mov", self.s), "held_out")
        self.assertEqual(tc.split_of("Testing/Sanawar Testing 7-25-26/Chair_fall.mp4", self.s), "dev")
        self.assertIn("test_footage/Sanawar Testing 7-22-26/Forward_fall.mp4", self.s["duplicates"])

    def test_rules_on_a_scripted_track_never_taken_without_medicine(self):
        s = Script().hold(3.0).move_right(REST_R, (0.95, 0.9), 1.0).hold(2.0)
        t = np.array([f[0] for f in s.frames])
        lm = np.array([f[1] for f in s.frames])
        track = (t, lm, np.full((len(t), 33, 3), np.nan), (W, H), 0.0)
        rows, _ = tc.run_rules(track, self.s["made_up"], load_config())
        self.assertEqual(len(rows), 12)
        self.assertFalse(any(r["outcome"] in ("TAKEN", "LATE", "DOUBLE_DOSE") for r in rows))

    def test_cluster_ci(self):
        rows = [{"clip": f"c{i // 4}", "outcome": "TAKEN" if i == 0 else "MISSED"} for i in range(40)]
        p, lo, hi = tc.cluster_ci(rows, lambda r: r["outcome"] == "TAKEN")
        self.assertAlmostEqual(p, 1 / 40)
        self.assertLessEqual(lo, p)
        self.assertGreaterEqual(hi, p)

    def test_settings_changes_refused_off_dev(self):
        with self.assertRaises(SystemExit):
            tc.main(["--split", "held_out", "--set", "contact.max_torso_tilt_deg=45", "--tag", "x"])


if __name__ == "__main__":
    unittest.main()
