"""Per-frame hand-to-mouth geometry from MediaPipe Pose landmarks.

Built for a camera mounted high in a corner, looking down at roughly 30-45
degrees from 3-5 m:

* Body scale is NEVER the person-box height (the box roughly halves when the
  person sits, which is exactly when pills are taken). It is
      max(torso length corrected for the viewing angle,
          shoulder width / shoulder_to_torso_ratio)
  Each of the two underestimates the true size when foreshortened (torso
  when seen from above, shoulders when the person turns side-on), so taking
  the max keeps whichever is less foreshortened.
* In 2D, vertical image distances are divided by cos(elevation) before
  measuring, which undoes most of the squash a downward view puts on
  vertical body segments and on the hand-to-mouth vector.
* When MediaPipe's 3D world landmarks are given (metres, centred on the hips),
  they are used instead: distances there do not depend on the camera angle.
* The hand point is whichever of wrist / index / pinky / thumb is visible and
  closest to the mouth (from above the wrist is often hidden behind the hand).
  The mouth point is the mid-point of the mouth corners, else the nose.

Input ``landmarks`` is a (33, >=4) array of [x, y, z, visibility] in
MediaPipe's normalised image coordinates; ``world`` is optional (33, >=3).
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

NOSE = 0
LEFT_EAR, RIGHT_EAR = 7, 8
MOUTH_LEFT, MOUTH_RIGHT = 9, 10
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_PINKY, RIGHT_PINKY = 17, 18
LEFT_INDEX, RIGHT_INDEX = 19, 20
LEFT_THUMB, RIGHT_THUMB = 21, 22
LEFT_HIP, RIGHT_HIP = 23, 24

HAND_POINTS = {
    "left": (LEFT_WRIST, LEFT_INDEX, LEFT_PINKY, LEFT_THUMB),
    "right": (RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY, RIGHT_THUMB),
}
KEY_LANDMARKS = (NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP, LEFT_WRIST, RIGHT_WRIST)
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
UPPER_BODY = (NOSE, LEFT_EAR, RIGHT_EAR, MOUTH_LEFT, MOUTH_RIGHT, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW,
              RIGHT_ELBOW) + HAND_POINTS["left"] + HAND_POINTS["right"]


@dataclass
class FrameFeatures:
    t: float
    person_visible: bool
    scale: Optional[float] = None            # torso lengths are measured in this unit
    space: str = "none"                      # "world", "image" or "none"
    mouth_px: Optional[tuple] = None         # mouth point in pixels (for crops / face-object fallback)
    mouth_source: Optional[str] = None       # "mouth" or "nose"
    hand_px: dict = field(default_factory=dict)       # side -> (x, y) pixels
    hand_norm: dict = field(default_factory=dict)     # side -> (x, y) normalised image coords
    dist: dict = field(default_factory=dict)          # side -> hand-to-mouth distance in torso lengths
    hands_apart: Optional[float] = None      # distance between the two hand points, torso lengths
    head_pitch_deg: Optional[float] = None   # nose elevation above the ear line (bigger = tipped back)
    scale_px: Optional[float] = None         # body scale in image pixels (for pixel-space checks)
    upper_body_px: list = field(default_factory=list)  # visible head/shoulder/elbow/hand points, pixels (VLM crop)
    torso_tilt_deg: Optional[float] = None   # hip-to-shoulder line vs image vertical: 0 upright, 90 lying

    @property
    def min_dist(self):
        values = [d for d in self.dist.values() if d is not None]
        return min(values) if values else None

    @property
    def closest_hand(self):
        best = None
        for side, d in self.dist.items():
            if d is not None and (best is None or d < self.dist[best]):
                best = side
        return best


def _visible(lm, idx, min_vis):
    return lm.shape[1] < 4 or lm[idx, 3] >= min_vis


def _mid(a, b):
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0) if len(a) == 2 else tuple((np.asarray(a) + np.asarray(b)) / 2.0)


class _Space:
    """Converts landmark indices to points and measures distances in one space."""

    def __init__(self, kind, points, vis_ok, v_corr=1.0):
        self.kind = kind
        self.points = points          # (33, 2) pixels or (33, 3) metres
        self.vis_ok = vis_ok          # (33,) bool
        self.v_corr = v_corr          # divide the vertical image component by this

    def ok(self, idx):
        return bool(self.vis_ok[idx])

    def p(self, idx):
        return self.points[idx]

    def dist(self, a, b):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        d = a - b
        if self.kind == "image":
            return math.hypot(d[0], d[1] / self.v_corr)
        return float(np.linalg.norm(d))


def _body_scale(space, shoulder_ratio):
    estimates = []
    if space.ok(LEFT_SHOULDER) and space.ok(RIGHT_SHOULDER):
        sh = space.dist(space.p(LEFT_SHOULDER), space.p(RIGHT_SHOULDER))
        if sh > 0:
            estimates.append(sh / shoulder_ratio)
        if space.ok(LEFT_HIP) and space.ok(RIGHT_HIP):
            s_mid = _mid(space.p(LEFT_SHOULDER), space.p(RIGHT_SHOULDER))
            h_mid = _mid(space.p(LEFT_HIP), space.p(RIGHT_HIP))
            torso = space.dist(s_mid, h_mid)
            if torso > 0:
                estimates.append(torso)
    return max(estimates) if estimates else None


def _mouth(space):
    if space.ok(MOUTH_LEFT) and space.ok(MOUTH_RIGHT):
        return _mid(space.p(MOUTH_LEFT), space.p(MOUTH_RIGHT)), "mouth"
    if space.ok(NOSE):
        return space.p(NOSE), "nose"
    return None, None


def _hand_point(space, side, mouth):
    best, best_d = None, None
    for idx in HAND_POINTS[side]:
        if not space.ok(idx):
            continue
        d = space.dist(space.p(idx), mouth) if mouth is not None else 0.0
        if best is None or d < best_d:
            best, best_d = space.p(idx), d
    return best


def _head_pitch(space):
    """How far the head is tipped back, in degrees (bigger = more tipped back).

    Only CHANGES matter: the contact detector compares against the person's own
    recent baseline. World space: elevation of the nose above the ear mid-point
    (depth gives the forward offset). Image space, both ears seen (face towards
    the camera): the nose sits between the ears, so the horizontal offset is ~0
    and an angle from it is meaningless; use the nose's rise relative to the
    ear-to-ear width instead. Image space, one ear (side view): angle from the
    nose-to-ear offset.
    """
    ears = [e for e in (LEFT_EAR, RIGHT_EAR) if space.ok(e)]
    if not ears or not space.ok(NOSE):
        return None
    ear = np.mean([np.asarray(space.p(e), dtype=float) for e in ears], axis=0)
    nose = np.asarray(space.p(NOSE), dtype=float)
    d = nose - ear
    if space.kind == "image":
        up = -d[1] / space.v_corr          # image y grows downward
        if len(ears) == 2:
            span = space.dist(space.p(LEFT_EAR), space.p(RIGHT_EAR))
            if span <= 0:
                return None
            return math.degrees(math.asin(max(-1.0, min(1.0, up / span))))
        horiz = abs(d[0])
    else:
        up = -d[1]                         # MediaPipe world y also grows downward
        horiz = math.hypot(d[0], d[2]) if d.shape[0] > 2 else abs(d[0])
    if up == 0 and horiz == 0:
        return None
    return math.degrees(math.atan2(up, horiz + 1e-9))


def _torso_tilt(px, vis_ok):
    """Angle of the hip-midpoint -> shoulder-midpoint line from image vertical, degrees (None if unseen).

    Image space on purpose: it answers "is this person upright in the picture", which separates
    sitting/standing (small angles) from lying, falling and deep bends (large angles)."""
    if not all(vis_ok[i] for i in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)):
        return None
    sh = (px[LEFT_SHOULDER] + px[RIGHT_SHOULDER]) / 2.0
    hp = (px[LEFT_HIP] + px[RIGHT_HIP]) / 2.0
    dx, dy = sh[0] - hp[0], sh[1] - hp[1]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return None
    return float(math.degrees(math.atan2(abs(dx), -dy)))


def compute_features(t, landmarks, frame_w, frame_h, cfg, world=None):
    """FrameFeatures for one frame. ``cfg`` is the loaded adherence config.

    ``landmarks`` may be None (no person found), which gives a not-visible frame.
    """
    proc = cfg.processing
    min_vis = proc.min_visibility
    if landmarks is None:
        return FrameFeatures(t=t, person_visible=False)
    lm = np.asarray(landmarks, dtype=float)
    if lm.ndim != 2 or lm.shape[0] < 33 or lm.shape[1] < 2:
        raise ValueError(f"expected (33, >=2) landmarks, got {lm.shape}")
    vis_ok = np.array([_visible(lm, i, min_vis) for i in range(33)])
    share = float(np.mean([vis_ok[i] for i in KEY_LANDMARKS]))
    feats = FrameFeatures(t=t, person_visible=share >= proc.person_visible_min_share)

    v_corr = max(math.cos(math.radians(cfg.camera.elevation_deg)), 0.2)
    px = np.stack([lm[:, 0] * frame_w, lm[:, 1] * frame_h], axis=1)
    image = _Space("image", px, vis_ok, v_corr=v_corr)

    space = image
    if world is not None and proc.prefer_world_landmarks:
        w = np.asarray(world, dtype=float)
        if w.ndim == 2 and w.shape[0] >= 33 and w.shape[1] >= 3:
            space = _Space("world", w[:, :3], vis_ok)

    scale = _body_scale(space, proc.shoulder_to_torso_ratio)
    image_scale = _body_scale(image, proc.shoulder_to_torso_ratio)
    feats.scale_px = image_scale
    mouth_px, mouth_src = _mouth(image)
    feats.mouth_px = tuple(float(v) for v in mouth_px) if mouth_px is not None else None
    feats.mouth_source = mouth_src
    for side in HAND_POINTS:
        hp = _hand_point(image, side, mouth_px)
        if hp is not None:
            feats.hand_px[side] = (float(hp[0]), float(hp[1]))
            feats.hand_norm[side] = (float(hp[0]) / frame_w, float(hp[1]) / frame_h)
    feats.upper_body_px = [(float(px[i, 0]), float(px[i, 1])) for i in UPPER_BODY if vis_ok[i]]
    feats.torso_tilt_deg = _torso_tilt(px, vis_ok)

    if scale is None:
        return feats
    feats.scale = scale
    feats.space = space.kind
    mouth, _ = _mouth(space)
    hands = {}
    for side in HAND_POINTS:
        hp = _hand_point(space, side, mouth)
        if hp is None:
            continue
        hands[side] = hp
        feats.dist[side] = space.dist(hp, mouth) / scale if mouth is not None else None
    if len(hands) == 2:
        feats.hands_apart = space.dist(hands["left"], hands["right"]) / scale
    feats.head_pitch_deg = _head_pitch(space)
    return feats
