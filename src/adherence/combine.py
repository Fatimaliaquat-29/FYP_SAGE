"""Combination policy: rule outcome + VLM answer -> final outcome, with an audit record.

Exactly the policy agreed for this step (rows configurable in
configs/adherence.yaml ``combination:``):

  rules TAKEN (or LATE)  + VLM YES          -> TAKEN (LATE)
  rules TAKEN (or LATE)  + VLM NO           -> UNCONFIRMED (caregiver review)
  rules TAKEN (or LATE)  + CANNOT_TELL/error-> TAKEN (LATE): the rules stand, the VLM adds nothing
  rules UNCONFIRMED      + VLM YES + touch  -> TAKEN (LATE if the touch came after the window)
  rules UNCONFIRMED      + VLM YES, no touch-> UNCONFIRMED
  rules UNCONFIRMED      + NO / CANNOT_TELL / error / timeout -> UNCONFIRMED
  rules MISSED or UNKNOWN                   -> unchanged, never sent to the VLM (hard-coded,
                                               not configurable: the VLM can never create a Taken)
  rules DOUBLE_DOSE                         -> unchanged (an alert either way)

Every decision returns an audit dict holding the rule outcome, the VLM answer,
its reason and the final outcome together.
"""

from .events import DOUBLE_DOSE, LATE, MISSED, TAKEN, UNCONFIRMED, UNKNOWN
from .vlm_review import ANSWERS, CANNOT_TELL, NO, YES

NEVER_REVIEWED = frozenset({MISSED, UNKNOWN})
ALLOWED_FINAL = {"taken": {TAKEN, UNCONFIRMED}, "unconfirmed": {TAKEN, UNCONFIRMED}}


def validate_policy(cfg):
    c = cfg.combination
    rows = {"taken_and_yes": "taken", "taken_and_no": "taken", "taken_and_cannot_tell": "taken",
            "unconfirmed_and_yes_with_touch": "unconfirmed", "unconfirmed_and_yes_without_touch": "unconfirmed",
            "unconfirmed_and_no": "unconfirmed", "unconfirmed_and_cannot_tell": "unconfirmed"}
    for row, group in rows.items():
        value = c.get(row)
        if value not in ALLOWED_FINAL[group]:
            raise ValueError(f"combination.{row} must be one of {sorted(ALLOWED_FINAL[group])}, got {value!r}")
    reviewed = set(cfg.vlm_review.review_outcomes)
    bad = reviewed & (NEVER_REVIEWED | {DOUBLE_DOSE})
    if bad or not reviewed <= {TAKEN, LATE, UNCONFIRMED}:
        raise ValueError(f"vlm_review.review_outcomes may only contain TAKEN, LATE, UNCONFIRMED; got {sorted(reviewed)}")


def wants_review(rule_outcome, cfg):
    return rule_outcome not in NEVER_REVIEWED and rule_outcome in set(cfg.vlm_review.review_outcomes)


def combine(rule_outcome, answer, touch, cfg, touch_after_window=False):
    """(final_outcome, policy_row). ``answer`` is YES / NO / CANNOT_TELL (errors already mapped)."""
    if answer not in ANSWERS:
        answer = CANNOT_TELL
    c = cfg.combination
    if rule_outcome in NEVER_REVIEWED:
        return rule_outcome, "never_reviewed"
    if rule_outcome in (TAKEN, LATE):
        row = {YES: "taken_and_yes", NO: "taken_and_no", CANNOT_TELL: "taken_and_cannot_tell"}[answer]
        final = c.get(row)
        return (LATE if final == TAKEN and rule_outcome == LATE else final), row
    if rule_outcome == UNCONFIRMED:
        if answer == YES:
            row = "unconfirmed_and_yes_with_touch" if touch else "unconfirmed_and_yes_without_touch"
        else:
            row = "unconfirmed_and_no" if answer == NO else "unconfirmed_and_cannot_tell"
        final = c.get(row)
        return (LATE if final == TAKEN and touch_after_window else final), row
    return rule_outcome, "not_reviewable"


def audit_record(outcome, answer=None, reason="", error=None, info=None, final=None, row="not_asked"):
    """Everything needed to audit one dose decision, in one flat dict."""
    info = info or {}
    asked = answer is not None
    return {
        "dose_id": outcome.dose_id,
        "rule_outcome": outcome.rule_outcome or outcome.outcome,
        "rule_reason": outcome.reason,
        "vlm_asked": asked,
        "vlm_answer": answer if asked else "NOT_ASKED",
        "vlm_reason": reason if asked else "",
        "vlm_error": error,
        "vlm_status": info.get("status", "not_asked"),
        "final_outcome": final or outcome.outcome,
        "policy_row": row,
        "touch_seen": info.get("touch_seen"),
        "prompt_version": info.get("prompt_version"),
        "n_frames": info.get("n_frames"),
        "frame_gap_s": info.get("frame_gap_s"),
        "cues_seen": info.get("cues_seen"),
        "cues_missed": info.get("cues_missed"),
        "queue_wait_s": info.get("queue_wait_s"),
        "latency_s": info.get("latency_s"),
    }
