"""Core logic of src/adherence: config, sequence rule, dose decision, schedule.

Event streams here are hand-written (exact times, no noise) so each test pins
one rule. The noisy, many-run behaviour is covered by the evaluation suites
(src/adherence/eval/), not by these unit tests.
"""
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adherence.config import load_config
from src.adherence.decision import DoseEntry, decide, window_bounds
from src.adherence.events import (DOUBLE_DOSE, EPISODE_COMPLETE, EPISODE_EATING_LIKE, EPISODE_INCOMPLETE,
                                  KIND_DRINK, KIND_SHORT, KIND_UNKNOWN, LATE, MISSED, TAKEN, UNCONFIRMED,
                                  UNKNOWN, ContainerTouch, MouthContact, Pour)
from src.adherence.schedule import entries_from_dicts, load_schedule, parse_due
from src.adherence.sequence import find_episodes

# These tests hand-build mouth contacts with no hand path, so they check the other rules with the
# pill-path check off; tests/test_adherence_step2_fixes.py::PillPathTest covers the check itself.
CFG = load_config(overrides={"sequence.pill_path_check.enabled": False})
DUE = 3600.0


def touch(t, hand="right"):
    return ContainerTouch(t=t, hand=hand)


def mc(t, kind=KIND_SHORT, hand="right", dur=None):
    dur = dur if dur is not None else (1.0 if kind == KIND_SHORT else 3.0)
    return MouthContact(t_start=t, t_end=t + dur, kind=kind, hand=hand)


def visible_all():
    return [(float(t), True) for t in range(0, 4 * 3600, 5)]


def tablet(due=DUE, n=1):
    return DoseEntry("d1", due, "tablet", "oral", n)


class ConfigTest(unittest.TestCase):
    def test_defaults_load_and_switches_as_decided(self):
        self.assertTrue(load_config().enabled)          # module on (team decision 2026-11-29)
        self.assertFalse(CFG.dashboard.enabled)
        self.assertFalse(CFG.vlm_review.enabled)
        self.assertGreater(CFG.contact.exit_distance, CFG.contact.enter_distance)

    def test_overrides_nested_and_dotted(self):
        cfg = load_config(overrides={"sequence.drink_within_s": 5.0, "contact": {"min_frames": 7}})
        self.assertEqual(cfg.sequence.drink_within_s, 5.0)
        self.assertEqual(cfg.contact.min_frames, 7)
        self.assertEqual(CFG.sequence.drink_within_s, 60.0)  # original untouched

    def test_unknown_override_key_is_an_error(self):
        with self.assertRaises(KeyError):
            load_config(overrides={"sequence.drink_witin_s": 5.0})

    def test_config_is_read_only(self):
        with self.assertRaises(AttributeError):
            CFG.enabled = True


class TabletSequenceTest(unittest.TestCase):
    def eps(self, obs, n=1, cfg=CFG):
        return find_episodes(obs, "tablet", "oral", n, cfg)

    def test_touch_pill_drink_is_complete(self):
        (ep,) = self.eps([touch(100), mc(106), mc(120, KIND_DRINK)])
        self.assertEqual(ep.status, EPISODE_COMPLETE)
        self.assertTrue(ep.has_drink)
        self.assertEqual(ep.n_mouth_contacts, 1)

    def test_several_pills_one_contact_each_within_count(self):
        (ep,) = self.eps([touch(100), mc(105), mc(110), mc(115), mc(130, KIND_DRINK)], n=3)
        self.assertEqual(ep.status, EPISODE_COMPLETE)
        self.assertEqual(ep.n_mouth_contacts, 3)

    def test_no_drink_is_incomplete_when_drink_required(self):
        (ep,) = self.eps([touch(100), mc(106)])
        self.assertEqual((ep.status, ep.reason), (EPISODE_INCOMPLETE, "no_drink"))

    def test_no_drink_is_complete_when_rule_switched_off(self):
        cfg = load_config(overrides={"sequence.tablet_requires_drink": False, "sequence.pill_path_check.enabled": False})
        (ep,) = self.eps([touch(100), mc(106)], cfg=cfg)
        self.assertEqual(ep.status, EPISODE_COMPLETE)

    def test_drink_without_pill_contact_is_incomplete(self):
        (ep,) = self.eps([touch(100), mc(120, KIND_DRINK)])
        self.assertEqual((ep.status, ep.reason), (EPISODE_INCOMPLETE, "no_mouth_contact"))

    def test_drink_too_late_does_not_count(self):
        late = 106 + 1 + CFG.sequence.drink_within_s + 5
        (ep,) = self.eps([touch(100), mc(106), mc(late, KIND_DRINK)])
        self.assertEqual(ep.reason, "no_drink")

    def test_first_contact_too_long_after_touch_is_not_a_pill(self):
        (ep,) = self.eps([touch(100), mc(100 + CFG.sequence.touch_to_first_mouth_max_s + 5), mc(160, KIND_DRINK)])
        self.assertEqual(ep.reason, "no_mouth_contact")

    def test_other_hand_contact_is_not_the_pill(self):
        (ep,) = self.eps([touch(100, "right"), mc(106, hand="left"), mc(120, KIND_DRINK, hand="right")])
        self.assertEqual(ep.reason, "no_mouth_contact")

    def test_too_many_contacts_looks_like_eating(self):
        obs = [touch(100)] + [mc(105 + 8 * i) for i in range(5)] + [mc(160, KIND_DRINK)]
        (ep,) = self.eps(obs, n=1)
        self.assertEqual((ep.status, ep.reason), (EPISODE_EATING_LIKE, "too_many_contacts"))

    def test_meal_before_touch_triggers_meal_guard(self):
        obs = [mc(50), mc(62), mc(75), touch(100), mc(106), mc(120, KIND_DRINK)]
        (ep,) = self.eps(obs)
        self.assertEqual((ep.status, ep.reason), (EPISODE_EATING_LIKE, "meal_context"))
        self.assertTrue(ep.meal_context)

    def test_meal_guard_can_be_switched_off(self):
        cfg = load_config(overrides={"sequence.meal_guard_enabled": False, "sequence.pill_path_check.enabled": False})
        obs = [mc(50), mc(62), mc(75), touch(100), mc(106), mc(120, KIND_DRINK)]
        (ep,) = self.eps(obs, cfg=cfg)
        self.assertEqual(ep.status, EPISODE_COMPLETE)

    def test_retouch_during_episode_does_not_start_a_new_one(self):
        eps = self.eps([touch(100), mc(106), touch(110), mc(120, KIND_DRINK), touch(124)])
        self.assertEqual(len(eps), 1)

    def test_two_separate_episodes(self):
        eps = self.eps([touch(100), mc(106), mc(120, KIND_DRINK), touch(900), mc(906), mc(920, KIND_DRINK)])
        self.assertEqual([e.status for e in eps], [EPISODE_COMPLETE, EPISODE_COMPLETE])

    def test_bad_form_or_method_rejected(self):
        with self.assertRaises(ValueError):
            find_episodes([], "powder", "oral", 1, CFG)
        with self.assertRaises(ValueError):
            find_episodes([], "tablet", "spoon", 1, CFG)


class LiquidSequenceTest(unittest.TestCase):
    def test_direct_bottle_at_mouth_no_water_needed(self):
        (ep,) = find_episodes([touch(100), mc(105, KIND_DRINK)], "liquid", "direct", 1, CFG)
        self.assertEqual(ep.status, EPISODE_COMPLETE)
        self.assertEqual(ep.method, "direct")

    def test_direct_water_afterwards_is_not_an_extra_contact(self):
        obs = [touch(100), mc(105, KIND_DRINK), mc(115, KIND_DRINK), mc(125, KIND_DRINK)]
        (ep,) = find_episodes(obs, "liquid", "direct", 1, CFG)
        self.assertEqual(ep.status, EPISODE_COMPLETE)
        self.assertEqual(ep.n_mouth_contacts, 1)
        self.assertTrue(ep.has_drink)

    def test_direct_bottle_too_late_is_incomplete(self):
        (ep,) = find_episodes([touch(100), mc(100 + CFG.sequence.carry_to_mouth_max_s + 5, KIND_DRINK)],
                              "liquid", "direct", 1, CFG)
        self.assertEqual(ep.reason, "no_mouth_contact")

    def test_spoon_needs_pour_first(self):
        (ep,) = find_episodes([touch(100), mc(110)], "liquid", "spoon", 1, CFG)
        self.assertEqual((ep.status, ep.reason), (EPISODE_INCOMPLETE, "no_pour"))

    def test_spoon_after_pour_complete_two_spoonfuls(self):
        obs = [touch(100), Pour(103, 106), mc(110), Pour(115, 118), mc(122)]
        (ep,) = find_episodes(obs, "liquid", "spoon", 2, CFG)
        self.assertEqual(ep.status, EPISODE_COMPLETE)
        self.assertEqual(ep.n_mouth_contacts, 2)
        self.assertTrue(ep.has_pour)

    def test_spoon_by_other_hand_is_not_counted(self):
        obs = [touch(100, "right"), Pour(103, 106), mc(110, hand="left")]
        (ep,) = find_episodes(obs, "liquid", "spoon", 1, CFG)
        self.assertEqual(ep.reason, "no_mouth_contact")

    def test_pour_then_nothing_is_incomplete(self):
        (ep,) = find_episodes([touch(100), Pour(103, 106)], "liquid", "spoon", 1, CFG)
        self.assertEqual(ep.reason, "no_mouth_contact")

    def test_soup_after_touch_looks_like_eating(self):
        obs = [touch(100), Pour(103, 106)] + [mc(110 + 9 * i) for i in range(8)]
        (ep,) = find_episodes(obs, "liquid", "spoon", 1, CFG)
        self.assertEqual(ep.status, EPISODE_EATING_LIKE)

    def test_cup_method_accepts_drink_kind(self):
        obs = [touch(100), Pour(103, 106), mc(110, KIND_DRINK)]
        (ep,) = find_episodes(obs, "liquid", "cup", 1, CFG)
        self.assertEqual(ep.status, EPISODE_COMPLETE)


class DecisionTest(unittest.TestCase):
    def test_window_bounds(self):
        w0, w1, late = window_bounds(tablet(), CFG)
        self.assertEqual(w0, DUE - CFG.decision.window_before_min * 60)
        self.assertEqual(w1, DUE + CFG.decision.window_after_min * 60)
        self.assertEqual(late, w1 + CFG.decision.late_grace_min * 60)

    def test_taken(self):
        out = decide(tablet(), [touch(DUE), mc(DUE + 6), mc(DUE + 20, KIND_DRINK)], visible_all(), CFG)
        self.assertEqual(out.outcome, TAKEN)
        self.assertEqual(out.method, "tablet")

    def test_late(self):
        _, w1, _ = window_bounds(tablet(), CFG)
        t = w1 + 600
        out = decide(tablet(), [touch(t), mc(t + 6), mc(t + 20, KIND_DRINK)], visible_all(), CFG)
        self.assertEqual(out.outcome, LATE)

    def test_after_late_grace_is_missed_not_late(self):
        _, _, late_end = window_bounds(tablet(), CFG)
        t = late_end + 600
        out = decide(tablet(), [touch(t), mc(t + 6), mc(t + 20, KIND_DRINK)], visible_all(), CFG)
        self.assertEqual(out.outcome, MISSED)

    def test_missed_when_visible_and_untouched(self):
        self.assertEqual(decide(tablet(), [mc(DUE, KIND_DRINK)], visible_all(), CFG).outcome, MISSED)

    def test_unknown_when_not_visible(self):
        vis = [(float(t), False) for t in range(0, 4 * 3600, 5)]
        self.assertEqual(decide(tablet(), [], vis, CFG).outcome, UNKNOWN)

    def test_unknown_when_no_visibility_samples_at_all(self):
        self.assertEqual(decide(tablet(), [], [], CFG).outcome, UNKNOWN)

    def test_unconfirmed_when_touched_but_incomplete(self):
        out = decide(tablet(), [touch(DUE)], visible_all(), CFG)
        self.assertEqual(out.outcome, UNCONFIRMED)
        self.assertIn("no_mouth_contact", out.reason)

    def test_double_dose(self):
        obs = [touch(DUE), mc(DUE + 6), mc(DUE + 20, KIND_DRINK),
               touch(DUE + 900), mc(DUE + 906), mc(DUE + 920, KIND_DRINK)]
        self.assertEqual(decide(tablet(), obs, visible_all(), CFG).outcome, DOUBLE_DOSE)

    def test_two_episodes_close_together_are_one_dose(self):
        sep = CFG.decision.double_dose_min_separation_s
        obs = [touch(DUE), mc(DUE + 6), mc(DUE + 20, KIND_DRINK),
               touch(DUE + 30), mc(DUE + 36), mc(DUE + 45, KIND_DRINK)]
        self.assertLess(30, sep)
        self.assertEqual(decide(tablet(), obs, visible_all(), CFG).outcome, TAKEN)

    def test_syrup_outcome_logs_method_not_volume(self):
        dose = DoseEntry("s", DUE, "liquid", "direct", 1)
        out = decide(dose, [touch(DUE), mc(DUE + 5, KIND_UNKNOWN, dur=3)], visible_all(), CFG)
        self.assertEqual(out.outcome, TAKEN)
        self.assertEqual(out.method, "from_bottle")

    def test_dose_entry_validates_form_and_method(self):
        with self.assertRaises(ValueError):
            DoseEntry("x", 0, "liquid", "oral")


class ScheduleTest(unittest.TestCase):
    def test_parse_due(self):
        self.assertEqual(parse_due(120), 120.0)
        self.assertEqual(parse_due("08:30", day_start=1000.0), 1000.0 + 8.5 * 3600)
        with self.assertRaises(ValueError):
            parse_due("08:30")
        with self.assertRaises(ValueError):
            parse_due("25:00", day_start=0)

    def test_entries_default_method_and_duplicates(self):
        (e,) = entries_from_dicts([{"dose_id": "a", "due": 10, "form": "liquid"}])
        self.assertEqual(e.method, "direct")
        with self.assertRaises(ValueError):
            entries_from_dicts([{"dose_id": "a", "due": 1}, {"dose_id": "a", "due": 2}])

    def test_example_schedule_loads(self):
        doses = load_schedule(REPO_ROOT / "configs" / "dose_schedule.example.yaml", day_start=0.0)
        self.assertEqual([d.form for d in doses], ["tablet", "liquid", "tablet"])
        self.assertEqual(doses[1].method, "spoon")


if __name__ == "__main__":
    unittest.main()
