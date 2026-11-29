"""Dose-window decision: episodes + visibility -> one outcome per scheduled dose.

  TAKEN        a complete episode started inside the window
  LATE         a complete episode started after the window, within the late grace
  DOUBLE_DOSE  two or more complete episodes at least `double_dose_min_separation_s` apart
  UNCONFIRMED  the container was touched but the sequence was not completed, or it
               looked like eating -> VLM / caregiver
  MISSED       nothing touched and the person was visible for enough of the window
  UNKNOWN      nothing touched and the person was NOT visible enough to say

A "not visible" window is never called MISSED: someone who took their pills in
the kitchen must not trigger a missed-dose alert.
"""

from dataclasses import dataclass

from .events import (DOUBLE_DOSE, EPISODE_COMPLETE, LATE, MISSED, TAKEN, UNCONFIRMED, UNKNOWN,
                     DoseOutcome)
from .sequence import FORMS, METHODS, find_episodes


@dataclass(frozen=True)
class DoseEntry:
    dose_id: str
    due_t: float                 # seconds on the monitor's clock
    form: str = "tablet"         # from the schedule, never from the camera
    method: str = "oral"
    n_expected: int = 1          # pills or spoonfuls in this dose
    # Per-dose window, in minutes (caregiver settings from the dashboard). None = the value in
    # configs/adherence.yaml (decision.window_before_min / window_after_min / late_grace_min).
    window_before_min: float = None
    window_after_min: float = None
    late_grace_min: float = None

    def __post_init__(self):
        if self.form not in FORMS:
            raise ValueError(f"dose {self.dose_id}: unknown form {self.form!r}")
        if self.method not in METHODS[self.form]:
            raise ValueError(f"dose {self.dose_id}: method {self.method!r} not valid for {self.form}")


def _minutes(dose, name, cfg):
    value = getattr(dose, name, None)
    return float(getattr(cfg.decision, name) if value is None else value)


def window_bounds(dose, cfg):
    start = dose.due_t - _minutes(dose, "window_before_min", cfg) * 60.0
    end = dose.due_t + _minutes(dose, "window_after_min", cfg) * 60.0
    return start, end, end + _minutes(dose, "late_grace_min", cfg) * 60.0


def decision_time(dose, cfg):
    """When the outcome for ``dose`` can be decided (all evidence is in)."""
    _, _, late_end = window_bounds(dose, cfg)
    return late_end + cfg.sequence.episode_quiet_s + cfg.sequence.meal_window_s


def visible_share(samples, t0, t1):
    """Share of (t, visible) samples in [t0, t1] that are visible; None if no samples."""
    inside = [v for t, v in samples if t0 <= t <= t1]
    if not inside:
        return None
    return sum(1 for v in inside if v) / len(inside)


def _count_doses(complete, min_sep):
    count, last = 0, None
    for ep in sorted(complete, key=lambda e: e.t_touch):
        if last is None or ep.t_touch - last >= min_sep:
            count += 1
            last = ep.t_end
        else:
            last = max(last, ep.t_end)
    return count


def method_label(dose):
    """What the caregiver log says about HOW the dose was taken (volume is never measured)."""
    if dose.form == "liquid":
        return {"direct": "from_bottle", "spoon": "spoon", "cup": "cup"}[dose.method]
    return "tablet"


def decide(dose, observations, visibility, cfg):
    """DoseOutcome for one scheduled dose."""
    d = cfg.decision
    s = cfg.sequence
    w0, w1, late_end = window_bounds(dose, cfg)
    lo = w0 - s.meal_window_s
    hi = late_end + s.episode_quiet_s + s.meal_window_s
    obs = [o for o in observations if lo <= getattr(o, "t", getattr(o, "t_start", 0.0)) <= hi]
    episodes = [e for e in find_episodes(obs, dose.form, dose.method, dose.n_expected, cfg)
                if w0 <= e.t_touch <= late_end]
    share = visible_share(visibility, w0, w1)
    base = dict(dose_id=dose.dose_id, window_start=w0, window_end=w1, form=dose.form,
                method=method_label(dose), visible_share=share, episodes=episodes)

    complete = [e for e in episodes if e.status == EPISODE_COMPLETE]
    if complete:
        n = _count_doses(complete, d.double_dose_min_separation_s)
        if n >= 2:
            return DoseOutcome(outcome=DOUBLE_DOSE, confidence=0.8,
                               reason=f"{n} complete intakes in one window", **base)
        first = min(complete, key=lambda e: e.t_touch)
        conf = 0.9 if (first.has_drink or dose.form == "liquid") else 0.75
        if first.t_touch <= w1:
            return DoseOutcome(outcome=TAKEN, confidence=conf, reason="sequence complete", **base)
        return DoseOutcome(outcome=LATE, confidence=conf, reason="sequence complete after window", **base)
    if episodes:
        reasons = sorted({e.reason for e in episodes if e.reason})
        return DoseOutcome(outcome=UNCONFIRMED, confidence=0.5,
                           reason="; ".join(reasons) or "incomplete", **base)
    if share is not None and share >= d.min_visible_share:
        return DoseOutcome(outcome=MISSED, confidence=round(share, 3),
                           reason="container not touched while person visible", **base)
    return DoseOutcome(outcome=UNKNOWN, confidence=round(1.0 - (share or 0.0), 3),
                       reason="person not visible enough to tell", **base)
