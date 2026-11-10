"""What the person is doing, worked out from the pipeline's per-frame output.

The S.A.G.E. pipeline already says, for every frame, the posture (Standing,
Sitting, Lying or Unknown from the heuristic), whether the fall alert is
active, the pose landmarks, and where YOLO sees people. This module turns
that into a short list of plain activities and into stretches of time
("sitting from 14:02 for 3 minutes") that can be logged:

    walking      standing posture while the body moves across the floor
    standing     standing posture, staying in one place
    sitting      sitting posture
    lying        lying posture, no fall alert
    fallen       lying posture during or straight after a fall alert
    not_in_view  no pose and no YOLO person box
    unknown      someone is in view but the pose cannot be read

Nothing here changes posture or fall detection. The only new measurement
is "moving across the floor", which the heuristic does not report:

- sideways: how far the middle of the hips moved along the image, and
- towards or away from the camera: how far the ankles moved up or down
  the image (only when both ankles are visible),

both over about the last second, divided by the torso length so the
answer does not depend on how far the person is from the camera. Bending,
reaching and sitting down move the hips mostly up and down and leave the
ankles where they are, so they do not count as walking.

A change of activity is only accepted after it has lasted a short time
(HOLD_SECONDS), so one odd frame cannot split a stretch in two.

MediaPipe sometimes reports a pose on furniture after the person has left
(found on Moving_in_out_frame.MOV: a confident skeleton on a background
object for three seconds, which the heuristic read as Sitting). So, when
object detection is running, a pose only counts if

- it sits in a YOLO person box (see pose_matches_box), or
- it carries on smoothly from the last pose that counted: the middle of
  the torso has not jumped (TRUST_MAX_JUMP) and it was seen less than
  TRUST_GAP_SECONDS ago.

The second rule matters because YOLO is weakest on people lying down
(on TV_Lounge_1_Fall.mov it never boxes the person lying on the sofa), and
that is exactly when losing them would matter most. A ghost appears by a
jump (from the edge of the frame onto the furniture), so it is not carried.

The fall alert itself uses the same check (see demo_service): a fall-flagged
frame only counts when the pose counts. That removed every false alert on
the test clips caused by a skeleton with no person in it.

Limits (PROVISIONAL, tuned on the team's own test clips only): walking
straight towards the camera with the ankles out of view is reported as
standing; one person is followed (the one MediaPipe poses); the posture
itself is the heuristic's, so its mistakes show up here unchanged.
"""

import math
from collections import deque

ACTIVITIES = ("walking", "standing", "sitting", "lying", "fallen", "not_in_view", "unknown")

# MediaPipe pose landmark numbers.
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_ANKLE, R_ANKLE = 11, 12, 23, 24, 27, 28

# --- moving across the floor -------------------------------------------------------
MOTION_WINDOW_SECONDS = 0.8     # compare now with about this long ago
MOTION_MIN_SECONDS = 0.35       # ...and never with less than this (too noisy)
SCALE_WINDOW_SECONDS = 3.0      # torso length is taken over this long
HISTORY_SECONDS = 4.0
WALK_START_SPEED = 0.45         # torso lengths per second to start "walking"
WALK_STOP_SPEED = 0.25          # ...and below this it stops (hysteresis)
MIN_VISIBILITY = 0.5

# --- how long a new activity must last before it is accepted (seconds) --------------
HOLD_SECONDS = {"walking": 0.5, "standing": 0.8, "sitting": 1.0, "lying": 1.0,
                "fallen": 0.0, "not_in_view": 1.0, "unknown": 1.0}
# Nobody readable in view: moving between these two does not restart the hold.
ABSENT = ("not_in_view", "unknown")

# --- is the pose a real person? (only checked when YOLO is running) ------------------
TRUST_GAP_SECONDS = 1.0         # a trusted pose may disappear this long and still be carried on
TRUST_MAX_JUMP = 0.15           # most the torso middle may move between trusted frames (share of frame height)
SUPPORT_BOX_MARGIN = 0.10       # the box is widened by this share of its size before the check
POSE_INSIDE_BOX = 0.5           # at least this share of the pose must lie inside the person box
POSE_SHARE_OF_BOX = 0.12        # ...and the pose must cover at least this share of the box
MIN_POSE_POINTS = 4             # trusted landmarks needed to say where the pose is
ABSENT_SWITCH_SECONDS = 0.5     # hold between "nobody in view" and "someone, unreadable"
PRESENT_SWITCH_SECONDS = 0.4    # hold from "nobody / unreadable" to any real activity (flicker between
                                # real activities during this time does not restart it)


def _mid(landmarks, visibility, a, b, min_visibility):
    """Midpoint of two landmarks, or None unless both are trusted."""
    if len(landmarks) <= max(a, b):
        return None
    if visibility and (len(visibility) <= max(a, b) or visibility[a] < min_visibility
                       or visibility[b] < min_visibility):
        return None
    (ax, ay), (bx, by) = landmarks[a], landmarks[b]
    if any(v is None or v != v for v in (ax, ay, bx, by)):
        return None
    return (ax + bx) / 2.0, (ay + by) / 2.0


def torso_centre(landmarks, visibility, min_visibility=MIN_VISIBILITY):
    """Middle of the trusted shoulders and hips (normalised x, y); if neither pair is
    trusted, the middle of whatever landmarks are; None if fewer than MIN_POSE_POINTS are."""
    points = [p for p in (_mid(landmarks, visibility, L_SHOULDER, R_SHOULDER, min_visibility),
                          _mid(landmarks, visibility, L_HIP, R_HIP, min_visibility)) if p is not None]
    if points:
        return sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)
    box = pose_box(landmarks, visibility, min_visibility)
    return None if box is None else ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def pose_box(landmarks, visibility, min_visibility=MIN_VISIBILITY):
    """Box around the trusted landmarks, cut to the frame (normalised x1, y1, x2, y2), or None."""
    points = [(x, y) for i, (x, y) in enumerate(landmarks)
              if x == x and y == y and (not visibility or (i < len(visibility) and visibility[i] >= min_visibility))]
    if len(points) < MIN_POSE_POINTS:
        return None
    x1, x2 = max(0.0, min(p[0] for p in points)), min(1.0, max(p[0] for p in points))
    y1, y2 = max(0.0, min(p[1] for p in points)), min(1.0, max(p[1] for p in points))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def pose_matches_box(landmarks, visibility, boxes, min_visibility=MIN_VISIBILITY,
                     margin=SUPPORT_BOX_MARGIN):
    """The YOLO person box (normalised x1, y1, x2, y2) the pose sits in, or None.

    Three things must hold for the same box: the middle of the torso is
    inside it, most of the pose is inside it, and the pose is not tiny
    compared with it (a skeleton on a cushion behind someone standing
    close to the camera would pass the first two).
    """
    centre = torso_centre(landmarks, visibility, min_visibility)
    pose = pose_box(landmarks, visibility, min_visibility)
    if centre is None or pose is None:
        return None
    pose_area = (pose[2] - pose[0]) * (pose[3] - pose[1])
    for x1, y1, x2, y2 in boxes:
        mx, my = (x2 - x1) * margin, (y2 - y1) * margin
        bx1, by1, bx2, by2 = x1 - mx, y1 - my, x2 + mx, y2 + my
        if not (bx1 <= centre[0] <= bx2 and by1 <= centre[1] <= by2):
            continue
        overlap = (max(0.0, min(pose[2], bx2) - max(pose[0], bx1))
                   * max(0.0, min(pose[3], by2) - max(pose[1], by1)))
        box_area = (bx2 - bx1) * (by2 - by1)
        if pose_area <= 0 or box_area <= 0:
            continue
        if overlap / pose_area >= POSE_INSIDE_BOX and overlap / box_area >= POSE_SHARE_OF_BOX:
            return (x1, y1, x2, y2)
    return None


class MotionEstimator:
    """How fast the body is moving across the floor, in torso lengths per second."""

    def __init__(self, min_visibility=MIN_VISIBILITY):
        self.min_visibility = min_visibility
        self.reset()

    def reset(self):
        self.samples = deque()   # (t, hip_x, ankle_y or None, torso)
        self.speed = None        # latest value, or None when it cannot be measured
        self.sideways = self.depth = None

    def update(self, t, landmarks, visibility, aspect=1.0):
        """Add one frame. `aspect` is frame width / height, so both axes share one unit."""
        hips = _mid(landmarks, visibility, L_HIP, R_HIP, self.min_visibility)
        shoulders = _mid(landmarks, visibility, L_SHOULDER, R_SHOULDER, self.min_visibility)
        if hips is None or shoulders is None:
            self.speed = self.sideways = self.depth = None
            self._trim(t)
            return None
        ankles = _mid(landmarks, visibility, L_ANKLE, R_ANKLE, self.min_visibility)
        torso = math.hypot((shoulders[0] - hips[0]) * aspect, shoulders[1] - hips[1])
        self.samples.append((t, hips[0] * aspect, None if ankles is None else ankles[1], torso))
        self._trim(t)

        then = None
        for sample in self.samples:          # oldest first: the one nearest the window edge
            if t - sample[0] <= MOTION_WINDOW_SECONDS:
                then = sample
                break
        if then is None or t - then[0] < MOTION_MIN_SECONDS:
            self.speed = self.sideways = self.depth = None
            return None
        torsos = sorted(s[3] for s in self.samples if t - s[0] <= SCALE_WINDOW_SECONDS)
        scale = torsos[min(len(torsos) - 1, int(len(torsos) * 0.8))]   # upper end: bending shortens it
        if scale <= 1e-6:
            self.speed = self.sideways = self.depth = None
            return None
        dt = t - then[0]
        now = self.samples[-1]
        self.sideways = abs(now[1] - then[1]) / scale / dt
        self.depth = None if now[2] is None or then[2] is None else abs(now[2] - then[2]) / scale / dt
        self.speed = max(self.sideways, self.depth or 0.0)
        return self.speed

    def _trim(self, t):
        while self.samples and t - self.samples[0][0] > HISTORY_SECONDS:
            self.samples.popleft()


class ActivityTracker:
    """Per-frame pipeline output in, stretches of one activity out.

    update() returns a list of changes, usually empty. Each change is
    {"activity": new activity, "started": stream time it began,
     "previous": the activity that ended (or None), "previous_seconds": how long it lasted}.
    """

    def __init__(self, hold_seconds=None, min_visibility=MIN_VISIBILITY):
        self.hold = {**HOLD_SECONDS, **(hold_seconds or {})}
        self.motion = MotionEstimator(min_visibility)
        self.reset()

    def reset(self):
        self.motion.reset()
        self.activity = None        # the accepted activity
        self.since = None           # stream time it began
        self._candidate = None      # a different activity seen recently...
        self._candidate_since = None  # ...and since when
        self._walking = False
        self._fall_latched = False
        self._trust_t = None        # last time the pose counted...
        self._trust_centre = None   # ...and where the middle of its torso was
        self._trusted_lying = False  # last frame: a trusted person, lying
        self._t = 0.0
        self.raw = None             # this frame's activity before the hold
        self.pose_trusted = True    # False while the pose looks like a ghost

    @property
    def seconds(self):
        """How long the accepted activity has lasted, as of the last update."""
        return 0.0 if self.since is None else max(0.0, self._t - self.since)

    def _trusted(self, t, posture, landmarks, visibility, person_boxes, aspect):
        """Does this pose belong to a real person? Always True when YOLO is off."""
        if person_boxes is None:
            return True
        centre = torso_centre(landmarks, visibility, self.motion.min_visibility)
        if centre is None:
            # No readable body this frame. While the heuristic carries a trusted person's
            # lying posture over (its lying_persistence), keep trusting them. But a switch
            # INTO lying with no body visible is the heuristic guessing (its
            # tracking_lost_after_fall at the edge of the frame on TV_Lounge_1_Sit.mov
            # raised a false alert), so it is not trusted.
            if posture == "Lying":
                return self._trusted_lying
            return self._trust_t is not None and t - self._trust_t <= TRUST_GAP_SECONDS
        if pose_matches_box(landmarks, visibility, person_boxes, self.motion.min_visibility):
            self._trust_t, self._trust_centre = t, centre
            return True
        if self._trust_t is None or t - self._trust_t > TRUST_GAP_SECONDS:
            return False
        jump = math.hypot((centre[0] - self._trust_centre[0]) * aspect, centre[1] - self._trust_centre[1])
        if jump > TRUST_MAX_JUMP:
            return False
        self._trust_t, self._trust_centre = t, centre   # carried on from the last trusted pose
        return True

    def _raw(self, posture, speed, people, has_landmarks, alarm_active):
        if alarm_active:                 # only reached for a trusted pose
            self._fall_latched = True
        if posture == "Lying":
            return "fallen" if self._fall_latched else "lying"
        if posture in ("Standing", "Sitting"):
            self._fall_latched = False   # they are up again
        if posture == "Sitting":
            self._walking = False
            return "sitting"
        if posture == "Standing":
            if speed is None:
                pass                     # keep the last answer through a gap
            elif self._walking:
                self._walking = speed >= WALK_STOP_SPEED
            else:
                self._walking = speed >= WALK_START_SPEED
            return "walking" if self._walking else "standing"
        self._walking = False
        return "unknown" if (people or has_landmarks) else "not_in_view"

    def update(self, t, posture, landmarks=(), visibility=(), person_boxes=None, alarm_active=False,
               aspect=1.0):
        """One frame. `person_boxes`: YOLO person boxes as normalised (x1, y1, x2, y2), or
        None when object detection is not running (then every pose is trusted)."""
        self._t = t
        people = len(person_boxes) if person_boxes is not None else 0
        self.pose_trusted = self._trusted(t, posture, landmarks, visibility, person_boxes, aspect)
        self._trusted_lying = self.pose_trusted and posture == "Lying"
        if self.pose_trusted:
            speed = self.motion.update(t, landmarks, visibility, aspect)
            raw = self._raw(posture, speed, people, bool(landmarks), alarm_active)
        else:
            # A pose nobody is standing in: the same as no pose at all.
            self.motion.reset()
            self._walking = False
            raw = "unknown" if people else "not_in_view"
        self.raw = raw
        if self.activity is None:               # first frame: start straight away
            self.activity, self.since = raw, t
            return [{"activity": raw, "started": t, "previous": None, "previous_seconds": 0.0}]
        if raw == self.activity:
            self._candidate = self._candidate_since = None
            return []
        if raw in ABSENT and self.activity in ABSENT:
            # Between "nobody" and "someone, unreadable": a short hold of its own.
            if raw != self._candidate:
                self._candidate, self._candidate_since = raw, t
            if t - self._candidate_since < ABSENT_SWITCH_SECONDS:
                return []
            started = self._candidate_since
        elif self.activity in ABSENT:
            # Someone has come into view: accept whatever they are doing once anyone has
            # been present for PRESENT_SWITCH_SECONDS, even if the posture flickers meanwhile.
            if self._candidate is None or self._candidate in ABSENT:
                self._candidate_since = t
            self._candidate = raw
            if t - self._candidate_since < PRESENT_SWITCH_SECONDS:
                return []
            started = self._candidate_since
        else:
            same_family = raw == self._candidate or (raw in ABSENT and self._candidate in ABSENT)
            if self._candidate is None or not same_family:
                self._candidate_since = t
            self._candidate = raw
            if t - self._candidate_since < self.hold.get(raw, 1.0):
                return []
            started = self._candidate_since
        change = {"activity": raw, "started": started, "previous": self.activity,
                  "previous_seconds": max(0.0, started - self.since)}
        self.activity, self.since = raw, started
        self._candidate = self._candidate_since = None
        return [change]
