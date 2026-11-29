"""Turn a stream of FrameFeatures into MouthContact events.

A contact starts when the closest hand point stays within ``enter_distance``
torso lengths of the mouth for ``min_frames`` frames, and ends when it moves
beyond ``exit_distance`` (hysteresis) or the landmarks are lost for more than
``max_gap_frames`` frames. With the fallback switched on, a cup or container
box next to the face also counts as "at the mouth" (for when the wrist itself
is hidden from a high camera).

Each finished contact is given a kind by ``classify_lift``:
  drink -- a drink vessel was seen at the hand, or a long contact with the head
           tipped back;
  short -- a quick hand-to-mouth: a pill OR a bite (the camera cannot tell; the
           sequence rule decides from what happened before and after);
  unknown -- anything else (long, no tilt, no vessel).
"""

import statistics
from collections import deque

from .events import KIND_DRINK, KIND_SHORT, KIND_UNKNOWN, MouthContact


def classify_lift(duration_s, tilt_deg, vessel, cfg):
    c = cfg.contact
    if vessel:
        return KIND_DRINK
    if tilt_deg is not None and duration_s >= c.drink_min_duration_s and tilt_deg >= c.head_tilt_drink_deg:
        return KIND_DRINK
    if duration_s <= c.short_max_duration_s:
        return KIND_SHORT
    return KIND_UNKNOWN


class ContactDetector:
    """Feed FrameFeatures in time order via ``update``; it returns finished contacts."""

    BASELINE_S = 5.0

    def __init__(self, cfg):
        self.cfg = cfg
        self._reset()
        self._pitch_hist = deque()        # (t, pitch) outside contacts, last BASELINE_S
        self.dropped_not_upright = 0      # contacts discarded by the posture guard

    def _reset(self):
        self.in_contact = False
        self._cand_frames = 0
        self._cand_start = None
        self._start = None
        self._last_inside_t = None
        self._gap = 0
        self._hand_votes = {}
        self._pitches = []
        self._tilts = []
        self._vessels = set()
        self._source = "pose"
        self._min_d = None
        self._baseline = None

    def _baseline_pitch(self):
        vals = [p for _, p in self._pitch_hist]
        return statistics.median(vals) if vals else None

    def _effective_distance(self, feats, face_object_d):
        d = feats.min_dist
        source = "pose"
        if face_object_d is not None and (d is None or face_object_d < d):
            d, source = face_object_d, "face_object"
        return d, source

    def update(self, feats, vessels_at_hand=(), face_object_d=None):
        """Process one frame. Returns a list with 0 or 1 finished MouthContact."""
        c = self.cfg.contact
        t = feats.t
        d, source = self._effective_distance(feats, face_object_d)

        if not self.in_contact:
            if feats.head_pitch_deg is not None:
                self._pitch_hist.append((t, feats.head_pitch_deg))
                while self._pitch_hist and self._pitch_hist[0][0] < t - self.BASELINE_S:
                    self._pitch_hist.popleft()
            if d is not None and d < c.enter_distance:
                if self._cand_frames == 0:
                    self._cand_start = t
                self._cand_frames += 1
                if self._cand_frames >= c.min_frames:
                    self.in_contact = True
                    self._start = self._cand_start
                    self._last_inside_t = t
                    self._baseline = self._baseline_pitch()
                    self._source = source
                    self._note(feats, d, vessels_at_hand)
            else:
                self._cand_frames = 0
            return []

        # inside a contact
        if d is None:
            self._gap += 1
            if self._gap > c.max_gap_frames:
                return self._finish()
            return []
        if d > c.exit_distance:
            return self._finish()
        self._gap = 0
        self._last_inside_t = t
        if source == "face_object":
            self._source = source
        self._note(feats, d, vessels_at_hand)
        return []

    def _note(self, feats, d, vessels):
        hand = feats.closest_hand
        if hand:
            self._hand_votes[hand] = self._hand_votes.get(hand, 0) + 1
        if feats.head_pitch_deg is not None:
            self._pitches.append(feats.head_pitch_deg)
        if getattr(feats, "torso_tilt_deg", None) is not None:
            self._tilts.append(feats.torso_tilt_deg)
        self._vessels.update(vessels or ())
        self._min_d = d if self._min_d is None else min(self._min_d, d)

    def _finish(self):
        start, end = self._start, self._last_inside_t
        duration = max(0.0, end - start)
        tilt = None
        if self._pitches and self._baseline is not None:
            tilt = max(self._pitches) - self._baseline
        vessel = sorted(self._vessels)[0] if self._vessels else None
        kind = classify_lift(duration, tilt, vessel, self.cfg)
        hand = max(self._hand_votes, key=self._hand_votes.get) if self._hand_votes else "any"
        limit = getattr(self.cfg.contact, "max_torso_tilt_deg", None)
        if limit is not None and self._tilts and statistics.median(self._tilts) > float(limit):
            # Posture guard (PROVISIONAL, team-clip fix 2026-11-29): a hand near the mouth while the
            # torso is far from upright (falling, lying, bent double) is not taking medicine.
            self.dropped_not_upright += 1
            self._reset()
            return []
        contact = MouthContact(t_start=start, t_end=end, kind=kind, hand=hand,
                               confidence=1.0, vessel=vessel, source=self._source)
        self._reset()
        return [contact]

    def flush(self):
        """End an open contact (e.g. at the end of a clip)."""
        return self._finish() if self.in_contact else []
