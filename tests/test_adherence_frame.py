"""Frame-level adherence code driven by synthetic MediaPipe-style landmarks.

The poses are drawn by hand (a person seated facing the camera), so these tests
check geometry and state machines, not how well MediaPipe sees a real person.
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adherence import pose_features as pf
from src.adherence.config import load_config
from src.adherence.contact_detector import ContactDetector, classify_lift
from src.adherence.decision import DoseEntry
from src.adherence.events import KIND_DRINK, KIND_SHORT, KIND_UNKNOWN, MISSED, TAKEN, UNKNOWN, ContainerTouch, Pour
from src.adherence.monitor import AdherenceMonitor
from src.adherence.zones import MedicationZone, ZoneTracker

CFG = load_config()
W, H = 1920, 1080
REST_R = (0.60, 0.62)
REST_L = (0.40, 0.62)
MOUTH = (0.50, 0.32)
ZONE = [0.70, 0.55, 0.85, 0.70]
IN_ZONE = (0.77, 0.62)


def pose(right=REST_R, left=REST_L, nose_up=0.0, vis=0.9, shift_y=0.0, torso_scale=1.0):
    """(33, 4) landmarks of a seated person. ``nose_up`` tips the head back (normalised units)."""
    lm = np.zeros((33, 4))
    lm[:, 3] = vis

    def put(i, x, y):
        lm[i, 0], lm[i, 1] = x, y + shift_y

    put(pf.NOSE, 0.50, 0.30 - nose_up)
    put(pf.LEFT_EAR, 0.47, 0.30)
    put(pf.RIGHT_EAR, 0.53, 0.30)
    put(pf.MOUTH_LEFT, 0.49, MOUTH[1])
    put(pf.MOUTH_RIGHT, 0.51, MOUTH[1])
    put(pf.LEFT_SHOULDER, 0.45, 0.40)
    put(pf.RIGHT_SHOULDER, 0.55, 0.40)
    put(pf.LEFT_HIP, 0.46, 0.40 + 0.20 * torso_scale)
    put(pf.RIGHT_HIP, 0.54, 0.40 + 0.20 * torso_scale)
    for side, (x, y) in (("left", left), ("right", right)):
        for k, idx in enumerate(pf.HAND_POINTS[side]):
            put(idx, x + 0.005 * k, y + 0.01 * k)
    return lm


def lerp(a, b, f):
    return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)


class Script:
    """Builds a frame-by-frame pose timeline at a fixed rate."""

    def __init__(self, fps=10.0):
        self.fps = fps
        self.frames = []          # (t, landmarks or None)
        self.t = 0.0

    def hold(self, seconds, **kw):
        for _ in range(int(round(seconds * self.fps))):
            self.frames.append((self.t, pose(**kw)))
            self.t += 1.0 / self.fps
        return self

    def move_right(self, start, end, seconds, **kw):
        n = int(round(seconds * self.fps))
        for i in range(n):
            self.frames.append((self.t, pose(right=lerp(start, end, (i + 1) / n), **kw)))
            self.t += 1.0 / self.fps
        return self

    def gone(self, seconds):
        for _ in range(int(round(seconds * self.fps))):
            self.frames.append((self.t, None))
            self.t += 1.0 / self.fps
        return self

    def pill(self):
        return (self.move_right(REST_R, (0.50, 0.335), 0.5).hold(0.8, right=(0.50, 0.335))
                .move_right((0.50, 0.335), REST_R, 0.5))

    def drink(self):
        return (self.move_right(REST_R, (0.50, 0.34), 0.5).hold(3.0, right=(0.50, 0.34), nose_up=0.03)
                .move_right((0.50, 0.34), REST_R, 0.5))

    def touch_zone(self):
        return self.move_right(REST_R, IN_ZONE, 0.5).hold(1.0, right=IN_ZONE).move_right(IN_ZONE, REST_R, 0.5)


class PoseFeaturesTest(unittest.TestCase):
    def test_rest_is_far_and_hand_at_mouth_is_close(self):
        far = pf.compute_features(0, pose(), W, H, CFG)
        near = pf.compute_features(0, pose(right=(0.50, 0.335)), W, H, CFG)
        self.assertTrue(far.person_visible)
        self.assertGreater(far.dist["right"], CFG.contact.exit_distance)
        self.assertLess(near.dist["right"], CFG.contact.enter_distance)
        self.assertEqual(near.closest_hand, "right")
        self.assertEqual(near.mouth_source, "mouth")

    def test_no_landmarks_is_not_visible(self):
        f = pf.compute_features(1.0, None, W, H, CFG)
        self.assertFalse(f.person_visible)
        self.assertIsNone(f.min_dist)

    def test_scale_uses_torso_or_shoulders_never_box_height(self):
        # Sitting folds the legs (box height halves) but the torso does not change:
        # the hand-to-mouth distance must stay the same.
        a = pf.compute_features(0, pose(right=(0.55, 0.45)), W, H, CFG)
        b = pf.compute_features(0, pose(right=(0.55, 0.45), shift_y=0.1), W, H, CFG)
        self.assertAlmostEqual(a.dist["right"], b.dist["right"], places=6)

    def test_shoulders_take_over_when_torso_is_foreshortened(self):
        squashed = pf.compute_features(0, pose(right=(0.55, 0.45), torso_scale=0.3), W, H, CFG)
        shoulder_scale = math.hypot(0.10 * W, 0) / CFG.processing.shoulder_to_torso_ratio
        self.assertAlmostEqual(squashed.scale, shoulder_scale, places=3)

    def test_elevation_correction_stretches_vertical_distances(self):
        flat = load_config(overrides={"camera.elevation_deg": 0.0})
        tilted = load_config(overrides={"camera.elevation_deg": 45.0})
        # A long torso makes the torso (not the shoulders) the scale at both angles.
        a = pf.compute_features(0, pose(right=(0.50, 0.50), torso_scale=1.6), W, H, flat)
        b = pf.compute_features(0, pose(right=(0.50, 0.50), torso_scale=1.6), W, H, tilted)
        # Both the hand vector and the torso are vertical here, so the ratio is unchanged...
        self.assertAlmostEqual(a.dist["right"], b.dist["right"], places=6)
        # ...but the raw torso estimate grows by 1/cos(45).
        self.assertAlmostEqual(b.scale / a.scale, 1 / math.cos(math.radians(45)), places=6)

    def test_nose_fallback_when_mouth_hidden(self):
        lm = pose(right=(0.50, 0.31))
        lm[pf.MOUTH_LEFT, 3] = lm[pf.MOUTH_RIGHT, 3] = 0.1
        f = pf.compute_features(0, lm, W, H, CFG)
        self.assertEqual(f.mouth_source, "nose")
        self.assertLess(f.dist["right"], CFG.contact.enter_distance)

    def test_world_landmarks_preferred_when_given(self):
        lm = pose()
        world = np.zeros((33, 3))
        world[:, :2] = (lm[:, :2] - 0.5) * 2.0   # any consistent metric layout
        f = pf.compute_features(0, lm, W, H, CFG, world=world)
        self.assertEqual(f.space, "world")
        g = pf.compute_features(0, lm, W, H, load_config(overrides={"processing.prefer_world_landmarks": False}),
                                world=world)
        self.assertEqual(g.space, "image")

    def test_head_pitch_rises_when_head_tips_back(self):
        a = pf.compute_features(0, pose(), W, H, CFG).head_pitch_deg
        b = pf.compute_features(0, pose(nose_up=0.03), W, H, CFG).head_pitch_deg
        self.assertGreater(b - a, CFG.contact.head_tilt_drink_deg)

    def test_bad_shape_rejected(self):
        with self.assertRaises(ValueError):
            pf.compute_features(0, np.zeros((10, 4)), W, H, CFG)


class ClassifyLiftTest(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(classify_lift(1.0, 0.0, None, CFG), KIND_SHORT)
        self.assertEqual(classify_lift(3.0, 20.0, None, CFG), KIND_DRINK)
        self.assertEqual(classify_lift(0.8, None, "cup", CFG), KIND_DRINK)
        self.assertEqual(classify_lift(4.0, 0.0, None, CFG), KIND_UNKNOWN)


class ContactDetectorTest(unittest.TestCase):
    def run_script(self, script, cfg=CFG):
        det = ContactDetector(cfg)
        out = []
        for t, lm in script.frames:
            out += det.update(pf.compute_features(t, lm, W, H, cfg))
        return out + det.flush()

    def test_pill_then_drink(self):
        s = Script().hold(6).pill().hold(5).drink().hold(2)
        contacts = self.run_script(s)
        self.assertEqual([c.kind for c in contacts], [KIND_SHORT, KIND_DRINK])
        self.assertEqual(contacts[0].hand, "right")
        self.assertGreater(contacts[1].duration, contacts[0].duration)

    def test_single_frame_blip_is_not_a_contact(self):
        s = Script().hold(6)
        s.frames.append((s.t, pose(right=(0.50, 0.335))))
        s.t += 0.1
        s.hold(2)
        self.assertEqual(self.run_script(s), [])

    def test_short_dropout_inside_contact_is_bridged(self):
        s = Script().hold(6).move_right(REST_R, (0.50, 0.335), 0.5).hold(0.5, right=(0.50, 0.335))
        s.gone(0.1)
        s.hold(0.5, right=(0.50, 0.335)).move_right((0.50, 0.335), REST_R, 0.5).hold(1)
        self.assertEqual(len(self.run_script(s)), 1)


class ZoneTest(unittest.TestCase):
    def test_zone_validation(self):
        with self.assertRaises(ValueError):
            MedicationZone([0.5, 0.5, 0.4, 0.6])
        with self.assertRaises(ValueError):
            MedicationZone([0, 0, 2, 1])

    def test_touch_once_per_visit(self):
        tracker = ZoneTracker(MedicationZone(ZONE), CFG)
        s = Script().hold(2).touch_zone().hold(2).touch_zone().hold(1)
        events = []
        for t, lm in s.frames:
            events += tracker.update(pf.compute_features(t, lm, W, H, CFG))
        touches = [e for e in events if isinstance(e, ContainerTouch)]
        self.assertEqual(len(touches), 2)
        self.assertEqual(touches[0].hand, "right")

    def test_pour_needs_both_hands_together_in_zone(self):
        tracker = ZoneTracker(MedicationZone(ZONE), CFG)
        events = []
        for i in range(30):
            lm = pose(right=IN_ZONE, left=(IN_ZONE[0] - 0.02, IN_ZONE[1]))
            events += tracker.update(pf.compute_features(i / 10.0, lm, W, H, CFG))
        events += tracker.update(pf.compute_features(3.1, pose(), W, H, CFG))
        pours = [e for e in events if isinstance(e, Pour)]
        self.assertEqual(len(pours), 1)
        self.assertGreaterEqual(pours[0].t_end - pours[0].t_start, CFG.zone.pour_min_s)


def small_cfg(**extra):
    ov = {"decision.window_before_min": 1, "decision.window_after_min": 3, "decision.late_grace_min": 1,
          "sequence.episode_quiet_s": 20.0, "sequence.meal_window_s": 20.0}
    ov.update(extra)
    return load_config(overrides=ov)


class MonitorTest(unittest.TestCase):
    def drive(self, script, dose_due=90.0, **cfg_extra):
        cfg = small_cfg(**cfg_extra)
        seen = []
        mon = AdherenceMonitor(cfg, [DoseEntry("d", dose_due, "tablet", "oral", 1)],
                               zone=MedicationZone(ZONE), on_outcome=seen.append)
        outs = []
        for t, lm in script.frames:
            outs += mon.push(t, lm, frame_size=(W, H))
        outs += mon.finalize(script.t)
        return outs, seen, mon

    def test_end_to_end_taken(self):
        s = Script().hold(80).touch_zone().hold(3).pill().hold(6).drink().hold(300)
        outs, seen, _ = self.drive(s)
        self.assertEqual([o.outcome for o in outs], [TAKEN])
        self.assertEqual(seen, outs)

    def test_end_to_end_missed(self):
        outs, _, _ = self.drive(Script().hold(400))
        self.assertEqual(outs[0].outcome, MISSED)

    def test_end_to_end_unknown_when_person_away(self):
        outs, _, _ = self.drive(Script().hold(5).gone(400))
        self.assertEqual(outs[0].outcome, UNKNOWN)

    def test_decides_during_stream_once_window_closes(self):
        s = Script().hold(80).touch_zone().hold(3).pill().hold(6).drink().hold(600)
        cfg = small_cfg()
        mon = AdherenceMonitor(cfg, [DoseEntry("d", 90.0, "tablet", "oral", 1)], zone=MedicationZone(ZONE))
        decided_at = None
        for t, lm in s.frames:
            if mon.push(t, lm, frame_size=(W, H)):
                decided_at = t
        self.assertIsNotNone(decided_at)
        self.assertLess(decided_at, s.t)
        self.assertEqual(mon.pending, [])

    def test_rate_cap_skips_frames(self):
        s = Script(fps=30.0).hold(10)
        _, _, mon = self.drive(s, dose_due=10_000.0)
        self.assertLessEqual(mon.timing_summary()["n"], 10 * CFG.processing.max_rate_hz + 2)


if __name__ == "__main__":
    unittest.main()
