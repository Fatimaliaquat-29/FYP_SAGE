"""Event and outcome records passed between the adherence stages.

Frame-level code (pose features, zone, container detector) produces
OBSERVATIONS. The sequence rule turns observations into intake EPISODES. The
dose-window decider turns episodes plus visibility into dose OUTCOMES.

All times are seconds on one clock (clip time or a monotonic live clock).
"""

from dataclasses import asdict, dataclass, field
from typing import Optional

# --- observations -----------------------------------------------------------

# Kinds of mouth contact. "short" = a quick hand-to-mouth (a pill OR a bite:
# the camera cannot tell them apart, the sequence rule decides from context).
KIND_SHORT = "short"
KIND_DRINK = "drink"            # cup/glass/bottle at the mouth, longer, head tipped back
KIND_UNKNOWN = "unknown"
CONTACT_KINDS = (KIND_SHORT, KIND_DRINK, KIND_UNKNOWN)


@dataclass(frozen=True)
class ContainerTouch:
    t: float
    hand: str = "any"           # "left", "right", "any"
    source: str = "zone"        # "zone" (medication zone) or "detector" (container box)
    container: Optional[str] = None   # detector class, when known


@dataclass(frozen=True)
class Pour:
    t_start: float
    t_end: float


@dataclass(frozen=True)
class Approach:
    """How the hand reached the mouth (pill-path check, PROVISIONAL). Measured by the monitor only when
    sequence.pill_path_check.enabled; None otherwise."""
    from_zone: bool                       # the hand was in the medicine spot within lookback_s before
    straightness: Optional[float] = None  # straight-line distance / path length, spot exit -> mouth (1 = straight)
    travel_s: Optional[float] = None      # seconds from leaving the spot to reaching the mouth


@dataclass(frozen=True)
class MouthContact:
    t_start: float
    t_end: float
    kind: str = KIND_SHORT
    hand: str = "any"
    confidence: float = 1.0
    vessel: Optional[str] = None      # detector class seen at the hand, if any
    source: str = "pose"              # "pose" or "face_object" (fallback path)
    approach: Optional[Approach] = None   # pill-path check only (see Approach)

    @property
    def duration(self):
        return self.t_end - self.t_start


# --- episodes ---------------------------------------------------------------

EPISODE_COMPLETE = "complete"           # the full sequence for this form was seen
EPISODE_INCOMPLETE = "incomplete"       # started (container touched) but not finished
EPISODE_EATING_LIKE = "eating_like"     # too many contacts / during a meal


@dataclass
class Episode:
    form: str                   # "tablet" or "liquid"
    method: str                 # "oral", "direct", "spoon", "cup"
    t_touch: float
    t_end: float
    status: str
    reason: str = ""
    n_mouth_contacts: int = 0
    has_drink: bool = False
    has_pour: bool = False
    meal_context: bool = False
    evidence: list = field(default_factory=list)

    def as_dict(self):
        return asdict(self)


# --- outcomes ---------------------------------------------------------------

TAKEN = "TAKEN"
LATE = "LATE"
MISSED = "MISSED"
UNCONFIRMED = "UNCONFIRMED"
DOUBLE_DOSE = "DOUBLE_DOSE"
UNKNOWN = "UNKNOWN"
OUTCOMES = (TAKEN, LATE, MISSED, UNCONFIRMED, DOUBLE_DOSE, UNKNOWN)
# Outcomes that tell the caregiver a dose WAS taken. Any of these on a
# not-taken window is the dangerous "false Taken" error.
SAYS_TAKEN = frozenset({TAKEN, LATE, DOUBLE_DOSE})


@dataclass
class DoseOutcome:
    dose_id: str
    outcome: str
    window_start: float
    window_end: float
    form: str
    method: str
    confidence: float
    reason: str = ""
    visible_share: Optional[float] = None
    episodes: list = field(default_factory=list)
    vlm: Optional[dict] = None   # kept for older callers; the audit dict is the full record
    rule_outcome: Optional[str] = None   # what the rules said before any VLM step
    audit: Optional[dict] = None         # rule outcome + VLM answer/reason + final outcome (combine.py)

    def __post_init__(self):
        if self.rule_outcome is None:
            self.rule_outcome = self.outcome

    def as_dict(self):
        d = asdict(self)
        d["episodes"] = [e.as_dict() if hasattr(e, "as_dict") else e for e in self.episodes]
        return d
