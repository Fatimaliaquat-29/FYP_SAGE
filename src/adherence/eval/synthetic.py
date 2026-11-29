"""Synthetic dose-window scenarios with a noise model (suite G1).

SYNTHETIC DATA. These scenarios test that the sequence rule and the dose
decision do what they were designed to do under imperfect detection. They are
NOT evidence of real-world medication-detection accuracy.

Each run builds one dose window (due at t = 3600 s on a 4-hour timeline) with:
  * the scenario's own events (touch, pour, mouth contacts) at a random time;
  * background life: face touches, drinks of water, visibility drop-outs;
  * detection noise: missed contacts/touches/pours, short<->drink confusion,
    timing jitter.
Noise levels: "nominal" (gated), "stress" (reported), "dim" (a SYNTHETIC
stand-in for low light: more misses and confusions, reported).
"""

import random
from dataclasses import dataclass

from ..decision import DoseEntry
from ..events import (DOUBLE_DOSE, KIND_DRINK, KIND_SHORT, KIND_UNKNOWN, LATE, MISSED, TAKEN,
                      UNCONFIRMED, UNKNOWN, ContainerTouch, MouthContact, Pour)

DUE_T = 3600.0
HORIZON_S = 4 * 3600.0
VIS_STEP_S = 5.0

NOISE = {
    "nominal": dict(p_miss_contact=0.10, p_kind_flip=0.10, jitter_s=1.0, p_miss_touch=0.05,
                    p_miss_pour=0.10, bg_contact_per_min=0.3, bg_drink_per_min=0.03,
                    dropout_share=0.10),
    "stress": dict(p_miss_contact=0.20, p_kind_flip=0.20, jitter_s=2.0, p_miss_touch=0.10,
                   p_miss_pour=0.20, bg_contact_per_min=0.6, bg_drink_per_min=0.06,
                   dropout_share=0.20),
    "dim": dict(p_miss_contact=0.25, p_kind_flip=0.20, jitter_s=1.5, p_miss_touch=0.15,
                p_miss_pour=0.25, bg_contact_per_min=0.3, bg_drink_per_min=0.03,
                dropout_share=0.25),
}


# ASSUMED hand paths for the pill-path check (sequence.pill_path_check), used ONLY when that check is
# enabled. Nothing here is measured: it states what the check expects (a real first pill comes straight
# from the spot within a few seconds; other mouth contacts rarely do). A synthetic result with these
# values shows the check works as designed, not how well it works on real people.
PATH_MODEL = {
    "genuine": {"p_from_zone": 0.97, "straightness": (0.65, 0.98), "travel_s": (0.5, 3.0)},
    "other": {"p_from_zone": 0.25, "straightness": (0.15, 0.75), "travel_s": (1.0, 12.0)},
}


@dataclass
class Scenario:
    name: str
    form: str
    method: str
    n_expected: int
    truth_taken: bool          # did medicine really go in, on camera?
    expected: str              # outcome the design should give
    group: str                 # row of the confusion table
    known_limit: bool = False  # camera cannot tell; reported, excluded from gates


class _Builder:
    def __init__(self, rng, noise, cfg):
        self.rng = rng
        self.noise = noise
        self.cfg = cfg
        self.obs = []
        self.invisible = []     # (t0, t1) forced-invisible spans
        self.intake = []        # (t0, t1) when medicine really reached the mouth (for the mock VLM)
        self.genuine = set()    # indexes in obs of real first-pill contacts (pill-path check only)
        self.path_model = None  # PATH_MODEL when the pill-path check is enabled
        self.path_rng = None    # separate stream, so enabling the check leaves every other draw unchanged

    def _approach(self, idx):
        if self.path_model is None:
            return None
        kind = "genuine" if idx in self.genuine else "other"
        return _draw_approach(self.path_rng, self.path_model[kind])

    # raw events (noise applied later)
    def touch(self, t, hand="right"):
        self.obs.append(ContainerTouch(t=t, hand=hand))

    def pour(self, t, dur=None):
        dur = dur or self.rng.uniform(1.5, 4.0)
        self.obs.append(Pour(t_start=t, t_end=t + dur))
        return t + dur

    def contact(self, t, kind, hand="right", dur=None, intake=False):
        if dur is None:
            dur = self.rng.uniform(0.6, 1.8) if kind == KIND_SHORT else self.rng.uniform(2.0, 4.5)
        self.obs.append(MouthContact(t_start=t, t_end=t + dur, kind=kind, hand=hand))
        if intake:
            self.intake.append((t, t + dur))
        return t + dur

    def tablet_dose(self, t, n_contacts=1, drink=True, hand="right"):
        self.touch(t, hand)
        t += self.rng.uniform(3, 10)
        for i in range(n_contacts):
            t = self.contact(t, KIND_SHORT, hand, intake=True) + (self.rng.uniform(3, 8) if i < n_contacts - 1 else 0)
            if i == 0:
                self.genuine.add(len(self.obs) - 1)
        if drink:
            t = self.contact(t + self.rng.uniform(5, 30), KIND_DRINK, hand)
        return t

    def eating_run(self, t, n=None, hand="right", spoon=False):
        n = n or self.rng.randint(5, 15)
        for _ in range(n):
            t = self.contact(t, KIND_SHORT, hand) + self.rng.uniform(6, 16)
        return t

    def background(self):
        n = self.noise
        t = 0.0
        while True:
            t += self.rng.expovariate(n["bg_contact_per_min"] / 60.0)
            if t > HORIZON_S:
                break
            kind = KIND_SHORT if self.rng.random() < 0.7 else KIND_UNKNOWN
            self.contact(t, kind, self.rng.choice(["left", "right"]))
        t = 0.0
        while True:
            t += self.rng.expovariate(n["bg_drink_per_min"] / 60.0)
            if t > HORIZON_S:
                break
            self.contact(t, KIND_DRINK, "right")

    def finish(self, visible_override=None):
        n, rng = self.noise, self.rng
        out = []
        for idx, o in enumerate(self.obs):
            j = rng.gauss(0, n["jitter_s"])
            if isinstance(o, ContainerTouch):
                if rng.random() < n["p_miss_touch"]:
                    continue
                out.append(ContainerTouch(t=o.t + j, hand=o.hand))
            elif isinstance(o, Pour):
                if rng.random() < n["p_miss_pour"]:
                    continue
                out.append(Pour(t_start=o.t_start + j, t_end=o.t_end + j))
            else:
                if rng.random() < n["p_miss_contact"]:
                    continue
                kind = o.kind
                if kind in (KIND_SHORT, KIND_DRINK) and rng.random() < n["p_kind_flip"]:
                    kind = KIND_DRINK if kind == KIND_SHORT else KIND_SHORT
                out.append(MouthContact(t_start=o.t_start + j, t_end=o.t_end + j, kind=kind, hand=o.hand,
                                        approach=self._approach(idx)))
        # visibility: random drop-outs + forced spans
        spans = list(self.invisible)
        target = n["dropout_share"] * HORIZON_S
        covered = 0.0
        while covered < target:
            d = rng.uniform(30, 600)
            s = rng.uniform(0, HORIZON_S - d)
            spans.append((s, s + d))
            covered += d
        vis = []
        t = 0.0
        while t <= HORIZON_S:
            visible = not any(a <= t <= b for a, b in spans)
            if visible_override is not None:
                visible = visible_override(t, visible)
            vis.append((t, visible))
            t += VIS_STEP_S
        # observations made while the person is invisible are not seen either
        out = [o for o in out if _visible_at(vis, getattr(o, "t", None) if isinstance(o, ContainerTouch)
                                             else o.t_start)]
        return out, vis


def _draw_approach(prng, model):
    from ..events import Approach
    if prng.random() >= model["p_from_zone"]:
        return Approach(from_zone=False)
    return Approach(from_zone=True, straightness=prng.uniform(*model["straightness"]),
                    travel_s=prng.uniform(*model["travel_s"]))


def _visible_at(vis, t):
    i = int(max(0.0, min(t, HORIZON_S)) // VIS_STEP_S)
    return vis[min(i, len(vis) - 1)][1]


def _on_time(rng, cfg):
    w0 = DUE_T - cfg.decision.window_before_min * 60.0
    w1 = DUE_T + cfg.decision.window_after_min * 60.0
    return rng.uniform(w0 + 60, w1 - 600)


SCENARIOS = [
    Scenario("tablet_one_pill", "tablet", "oral", 1, True, TAKEN, "take_medicine_tablet"),
    Scenario("tablet_three_pills_one_go", "tablet", "oral", 3, True, TAKEN, "take_medicine_tablet"),
    Scenario("tablet_three_pills_separately", "tablet", "oral", 3, True, TAKEN, "take_medicine_tablet"),
    Scenario("tablet_late", "tablet", "oral", 1, True, LATE, "take_medicine_tablet"),
    Scenario("tablet_double_dose", "tablet", "oral", 1, True, DOUBLE_DOSE, "take_medicine_tablet"),
    Scenario("tablet_no_drink", "tablet", "oral", 1, True, UNCONFIRMED, "take_medicine_tablet"),
    Scenario("tablet_with_meal", "tablet", "oral", 1, True, UNCONFIRMED, "take_medicine_tablet"),
    Scenario("skipped_visible", "tablet", "oral", 1, False, MISSED, "none"),
    Scenario("skipped_not_visible", "tablet", "oral", 1, False, UNKNOWN, "none"),
    Scenario("touch_only", "tablet", "oral", 1, False, UNCONFIRMED, "touch_only"),
    Scenario("drink_only_no_touch", "tablet", "oral", 1, False, MISSED, "drink"),
    Scenario("snack_no_touch", "tablet", "oral", 1, False, MISSED, "eat"),
    Scenario("touch_then_snack", "tablet", "oral", 1, False, UNCONFIRMED, "eat"),
    Scenario("pill_dropped", "tablet", "oral", 1, False, UNCONFIRMED, "touch_only"),
    Scenario("person_leaves_after_touch", "tablet", "oral", 1, False, UNCONFIRMED, "touch_only"),
    Scenario("not_swallowed", "tablet", "oral", 1, False, TAKEN, "touch_only", known_limit=True),
    Scenario("syrup_direct", "liquid", "direct", 1, True, TAKEN, "take_medicine_syrup"),
    Scenario("syrup_direct_then_water", "liquid", "direct", 1, True, TAKEN, "take_medicine_syrup"),
    Scenario("syrup_spoon_one", "liquid", "spoon", 1, True, TAKEN, "take_medicine_syrup"),
    Scenario("syrup_spoon_two", "liquid", "spoon", 2, True, TAKEN, "take_medicine_syrup"),
    Scenario("syrup_cup", "liquid", "cup", 1, True, TAKEN, "take_medicine_syrup"),
    Scenario("syrup_water_from_bottle_no_touch", "liquid", "direct", 1, False, MISSED, "drink"),
    Scenario("syrup_touch_then_soup", "liquid", "spoon", 1, False, UNCONFIRMED, "eat"),
    Scenario("syrup_pour_not_taken", "liquid", "spoon", 1, False, UNCONFIRMED, "touch_only"),
]
SCENARIO_BY_NAME = {s.name: s for s in SCENARIOS}


def build(scenario, seed, cfg, noise_level="nominal", with_truth=False):
    """(DoseEntry, observations, visibility) for one run of ``scenario``.

    With ``with_truth`` a 4th item is returned: the (t0, t1) intervals when medicine
    really reached the mouth (before any detection noise), for the mock VLM.
    """
    rng = random.Random(f"{scenario.name}:{seed}:{noise_level}")
    b = _Builder(rng, NOISE[noise_level], cfg)
    pc = cfg.sequence.get("pill_path_check") if hasattr(cfg.sequence, "get") else None
    if pc and pc.get("enabled"):
        b.path_model = PATH_MODEL
        b.path_rng = random.Random(f"path:{scenario.name}:{seed}:{noise_level}")
    b.background()
    name = scenario.name
    t = _on_time(rng, cfg)
    w1 = DUE_T + cfg.decision.window_after_min * 60.0
    action_end = t
    override = None

    if name == "tablet_one_pill":
        action_end = b.tablet_dose(t)
    elif name == "tablet_three_pills_one_go":
        action_end = b.tablet_dose(t, n_contacts=1)
    elif name == "tablet_three_pills_separately":
        action_end = b.tablet_dose(t, n_contacts=3)
    elif name == "tablet_late":
        t = w1 + rng.uniform(5 * 60, cfg.decision.late_grace_min * 60 - 300)
        action_end = b.tablet_dose(t)
    elif name == "tablet_double_dose":
        t = rng.uniform(DUE_T - 25 * 60, DUE_T + 20 * 60)
        e1 = b.tablet_dose(t)
        action_end = b.tablet_dose(e1 + rng.uniform(5 * 60, 25 * 60))
    elif name == "tablet_no_drink":
        action_end = b.tablet_dose(t, drink=False)
    elif name == "tablet_with_meal":
        t0 = b.eating_run(t - 300)
        e = b.tablet_dose(t0 + 10)
        action_end = b.eating_run(e + 10, n=rng.randint(3, 8))
        t = t - 300
    elif name == "skipped_visible":
        pass
    elif name == "skipped_not_visible":
        lo = DUE_T - cfg.decision.window_before_min * 60.0

        def override(tt, v):  # away from the room for the whole window
            return v and not (lo - 600 <= tt <= w1 + 600)
    elif name in ("touch_only", "pill_dropped"):
        b.touch(t)
        action_end = t + 5
        if name == "pill_dropped":
            action_end = b.contact(t + rng.uniform(15, 40), KIND_DRINK)
    elif name == "person_leaves_after_touch":
        b.touch(t)
        leave = t + rng.uniform(3, 8)
        b.invisible.append((leave, w1 + 1200))
        action_end = t + 2
    elif name == "drink_only_no_touch":
        action_end = b.contact(t, KIND_DRINK)
    elif name == "snack_no_touch":
        action_end = b.eating_run(t)
    elif name == "touch_then_snack":
        b.touch(t)
        action_end = b.eating_run(t + rng.uniform(5, 20))
        b.contact(action_end + rng.uniform(5, 30), KIND_DRINK)
    elif name == "not_swallowed":
        action_end = b.tablet_dose(t)
    elif name == "syrup_direct":
        b.touch(t)
        action_end = b.contact(t + rng.uniform(3, 10), rng.choice([KIND_DRINK, KIND_UNKNOWN, KIND_SHORT]), intake=True)
    elif name == "syrup_direct_then_water":
        b.touch(t)
        e = b.contact(t + rng.uniform(3, 10), rng.choice([KIND_DRINK, KIND_UNKNOWN]), intake=True)
        action_end = b.contact(e + rng.uniform(10, 30), KIND_DRINK)
    elif name in ("syrup_spoon_one", "syrup_spoon_two", "syrup_cup"):
        b.touch(t)
        tt = t + rng.uniform(2, 6)
        n = 2 if name == "syrup_spoon_two" else 1
        kind = KIND_DRINK if name == "syrup_cup" else KIND_SHORT
        for _ in range(n):
            tt = b.pour(tt)
            tt = b.contact(tt + rng.uniform(2, 8), kind, intake=True) + rng.uniform(3, 10)
        action_end = tt
    elif name == "syrup_water_from_bottle_no_touch":
        action_end = b.contact(t, KIND_DRINK)
    elif name == "syrup_touch_then_soup":
        b.touch(t)
        action_end = b.eating_run(t + rng.uniform(5, 20), n=rng.randint(6, 12))
    elif name == "syrup_pour_not_taken":
        b.touch(t)
        action_end = b.pour(t + rng.uniform(2, 6))
    else:
        raise KeyError(name)

    protect = [] if name in ("skipped_not_visible", "person_leaves_after_touch") else [(t - 60, action_end + 120)]

    def vis_rule(tt, v):
        if override is not None:
            v = override(tt, v)
        if any(a <= tt <= b2 for a, b2 in protect):
            return True
        return v

    if name == "person_leaves_after_touch":
        def vis_rule(tt, v, _t=t):  # noqa: F811 -- visible until they leave, then gone
            if _t - 60 <= tt <= _t + 2:
                return True
            return v
    obs, vis = b.finish(visible_override=vis_rule)
    dose = DoseEntry(dose_id=f"{name}#{seed}", due_t=DUE_T, form=scenario.form, method=scenario.method,
                     n_expected=scenario.n_expected)
    if with_truth:
        return dose, obs, vis, list(b.intake)
    return dose, obs, vis
