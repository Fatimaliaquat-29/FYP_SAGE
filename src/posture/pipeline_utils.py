import os
import sys
import csv
import logging
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
POSE_KEYPOINTS_CSV = DATA_DIR / "processed_keypoints" / "pose_keypoints.csv"
POSTURE_OUTPUT_CSV = DATA_DIR / "processed_keypoints" / "posture_output.csv"
DETECTIONS_LOG = DATA_DIR / "detections.log"
LANDMARK_COUNT = 33

# ── Landmark trust threshold ──────────────────────────────────────────────────
# MediaPipe ALWAYS emits an (x, y) for all 33 landmarks, even for joints it
# cannot actually see -- it extrapolates a plausible-looking guess and reports
# its own doubt in `visibility` ([0,1], "likelihood the landmark is present and
# not occluded"). Coordinates alone are therefore NOT evidence a joint was seen.
#
# Measured on this project's own footage (27 labelled clips, 43k core-joint
# samples): visibility is strongly bimodal -- 66% of core-joint samples sit in
# [0.9,1.0] with a long low tail -- so a cut anywhere in the flat trough
# separates "seen" from "guessed". 0.5 is the value MediaPipe's own docs and the
# wider literature use.
#
# Why this matters here: in the indoor test clips the ankles are reported at
# median visibility as low as 0.04 (Standing_2, Sit_3) -- MediaPipe explicitly
# saying "I cannot see this joint" -- yet the pipeline previously fed those
# guessed coordinates straight into body_height / vertical_span / knee_angle.
# A guessed ankle that jumps between frames collapses vertical_span (-> a
# standing person classified "Lying") and spikes hip velocity (-> a fall alarm
# from nothing). Masking sub-threshold landmarks to NaN routes them through the
# pipeline's existing missing-landmark handling instead.
MIN_LANDMARK_VISIBILITY = 0.5

# Configure logger
logger = logging.getLogger("posture_pipeline")
logger.setLevel(logging.INFO)

# Avoid adding multiple handlers if the module is re-imported
if not logger.handlers:
    # Ensure data directory exists
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # File handler
    fh = logging.FileHandler(DETECTIONS_LOG, encoding="utf-8")
    fh.setLevel(logging.INFO)
    
    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)


def ensure_data_dir(path: Optional[Path] = None) -> Path:
    target = path or DATA_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def build_pose_row(timestamp: Optional[str] = None, frame: Optional[int] = None,
                   landmarks: Optional[Sequence[Tuple[float, float]]] = None,
                   keypoints: Optional[Sequence[float]] = None,
                   visibility: Optional[Sequence[float]] = None,
                   min_visibility: float = MIN_LANDMARK_VISIBILITY,
                   world_landmarks: Optional[Sequence[Tuple[float, float, float]]] = None):
    """Build one pose row.

    visibility : per-landmark MediaPipe visibility scores (length LANDMARK_COUNT).
        When supplied, any landmark scoring below `min_visibility` has its
        coordinates replaced with NaN, so the rest of the pipeline treats it as
        "not seen" rather than silently trusting MediaPipe's guess for an
        occluded joint. See MIN_LANDMARK_VISIBILITY. Pass min_visibility=0.0 to
        keep every landmark (e.g. to reproduce pre-fix behaviour).

    world_landmarks : OPTIONAL per-landmark (x, y, z) MediaPipe WORLD-landmark
        coordinates (length LANDMARK_COUNT), i.e. `pose_world_landmarks` --
        real-world-metric meters, roughly hip-relative -- as opposed to
        `landmarks`/`keypoints` above, which are `pose_landmarks` (2D,
        normalized to the image frame). MediaPipe's PoseLandmarker computes
        BOTH on every `detect`/`detect_for_video` call; this parameter is
        purely additive plumbing for a caller that already has the second
        one and wants it carried through. When supplied (non-empty), fills
        `row["world_keypoints"]` (flat [x1,y1,z1,...,x33,y33,z33], padded/
        truncated to LANDMARK_COUNT the same way `keypoints` is) and applies
        the SAME per-landmark visibility drop as `keypoints` -- a joint
        MediaPipe is guessing at is exactly as untrustworthy in 3D as in 2D,
        so there is no reason for the two representations to disagree about
        which joints are trusted this frame.

        Every existing caller (posture/fall classification, LSTM/TCN/RF
        training and inference, offline evaluation) does not pass this and
        is completely unaffected -- `row["world_keypoints"]` is simply absent
        from the returned dict, exactly as before this parameter existed.
        The one current consumer is `src/gait/gait_features.py`'s optional
        `"world_keypoints"` row field (see that module's
        WORLD_LANDMARKS_ROOT_CAUSE_FIX docstring), which already treats a
        missing/absent key the same as "no 3D data for this frame."
    """
    timestamp_value = timestamp or datetime.utcnow().isoformat()
    frame_value = frame if frame is not None else 0

    row = {
        "timestamp": timestamp_value,
        "frame": frame_value,
        "posture_label": "Unknown",
        "fall_detected": False,
        "confidence": 0.0,
        "other_labels": "",
        "keypoints": [],
    }

    if keypoints is not None:
        row["keypoints"] = [float(x) if x is not None else np.nan for x in keypoints]
    elif landmarks:
        row["keypoints"] = [float(coord) if coord is not None else np.nan for pair in landmarks for coord in pair]

    # Fill default NaNs if keypoints is empty or insufficient
    if len(row["keypoints"]) < LANDMARK_COUNT * 2:
        row["keypoints"] = row["keypoints"] + [np.nan] * (LANDMARK_COUNT * 2 - len(row["keypoints"]))

    if world_landmarks:
        row["world_keypoints"] = [
            float(c) if c is not None else np.nan for triple in world_landmarks for c in triple
        ]
        if len(row["world_keypoints"]) < LANDMARK_COUNT * 3:
            row["world_keypoints"] = row["world_keypoints"] + [np.nan] * (LANDMARK_COUNT * 3 - len(row["world_keypoints"]))

    # Drop landmarks MediaPipe itself reports as unseen. Done here (rather than
    # at each call site) so every consumer -- realtime, offline evaluation and
    # LSTM dataset building -- inherits the same trust rule.
    if visibility is not None and min_visibility > 0.0:
        n_dropped = 0
        for i in range(min(LANDMARK_COUNT, len(visibility))):
            v = visibility[i]
            if v is None or (isinstance(v, float) and np.isnan(v)) or float(v) < min_visibility:
                row["keypoints"][2 * i] = np.nan
                row["keypoints"][2 * i + 1] = np.nan
                if "world_keypoints" in row:
                    row["world_keypoints"][3 * i] = np.nan
                    row["world_keypoints"][3 * i + 1] = np.nan
                    row["world_keypoints"][3 * i + 2] = np.nan
                n_dropped += 1
        row["n_low_visibility"] = n_dropped

    return row


def _normalize_keypoints(value) -> List[Tuple[float, float]]:
    if isinstance(value, str):
        # Handle string serialization e.g. "x1,y1,x2,y2,..." or "[x1, y1, ...]"
        clean_str = value.replace("[", "").replace("]", "").replace(" ", "")
        tokens = [token for token in clean_str.split(",") if token != ""]
        try:
            flat = [float(token) for token in tokens]
        except ValueError:
            return []
    elif isinstance(value, (list, tuple, np.ndarray)):
        flat = []
        for item in value:
            try:
                flat.append(float(item))
            except (TypeError, ValueError):
                flat.append(np.nan)
    else:
        return []

    if len(flat) % 2 != 0:
        flat = flat[:-1]

    return [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]


def _extract_keypoint_pairs(row: dict) -> List[Tuple[float, float]]:
    keypoints = row.get("keypoints") or []
    if isinstance(keypoints, str):
        return _normalize_keypoints(keypoints)
    return _normalize_keypoints(keypoints)


def _joint_point(pairs, index):
    if pairs and 0 <= index < len(pairs):
        return pairs[index]
    return None


# Posture-tag confidence tiers -- see the definition site (raw_posture_label
# rules, near "row[\"raw_posture_label\"]") for the full rationale and the
# measured drop-rate. Declared here, at module scope, so both
# classify_posture_and_fall() and build_lstm_datasets.py import one definition.
LOW_CONFIDENCE_POSTURE_TAGS = frozenset({
    "torso_only_standing_hh",     # hip_height fallback -- explicitly unreliable
                                   # when the camera is mounted high
    "fallback_height_standing",   # body_height ratio, used only when joint
    "fallback_height_sitting",    # angles were ambiguous/unavailable
    "fallback_default",           # no rule could decide; defaults to Standing
})


def is_low_confidence_posture_tag(other_labels) -> bool:
    """True if other_labels records one of the heuristic's weakest, most-
    guessed posture calls (see LOW_CONFIDENCE_POSTURE_TAGS)."""
    if not other_labels:
        return False
    return any(tag in LOW_CONFIDENCE_POSTURE_TAGS for tag in str(other_labels).split(","))


def is_landmark_valid(pt, margin: float = 0.1) -> bool:
    if pt is None:
        return False
    if any(np.isnan(value) for value in pt):
        return False
    # Allow a small margin beyond [0, 1] because MediaPipe can extrapolate
    # slightly outside the frame for partially-occluded landmarks (e.g. ankles
    # near the bottom edge when sitting on a bed).
    if pt[0] < -margin or pt[0] > 1.0 + margin or pt[1] < -margin or pt[1] > 1.0 + margin:
        return False
    return True


def _compute_torso_angle(shoulder, hip):
    if shoulder is None or hip is None:
        return np.nan
    if any(np.isnan(value) for value in shoulder) or any(np.isnan(value) for value in hip):
        return np.nan
    dx = shoulder[0] - hip[0]
    dy = shoulder[1] - hip[1]
    dist = np.sqrt(dx**2 + dy**2)
    if dist < 1e-6:
        return np.nan
    cosine = -dy / dist
    cosine = np.clip(cosine, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def _compute_knee_angle(hip, knee, ankle):
    if hip is None or knee is None or ankle is None:
        return np.nan
    if any(np.isnan(value) for value in hip) or any(np.isnan(value) for value in knee) or any(np.isnan(value) for value in ankle):
        return np.nan
    v1 = np.array(hip, dtype=float) - np.array(knee, dtype=float)
    v2 = np.array(ankle, dtype=float) - np.array(knee, dtype=float)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 < 1e-6 or norm2 < 1e-6:
        return np.nan
    cos_theta = np.dot(v1, v2) / (norm1 * norm2)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def _compute_leg_angle(hip, ankle):
    """Inclination of the hip->ankle line from vertical, in degrees.

    ~0 deg when the legs are vertical (standing, or bending at the waist),
    ~90 deg when the legs are horizontal (lying down). This is the signal the
    trunk angle cannot provide: someone bending to pick something up pitches
    their TRUNK past horizontal while their LEGS stay vertical."""
    if hip is None or ankle is None:
        return np.nan
    if any(np.isnan(v) for v in hip) or any(np.isnan(v) for v in ankle):
        return np.nan
    dx = hip[0] - ankle[0]
    dy = hip[1] - ankle[1]
    dist = np.sqrt(dx**2 + dy**2)
    if dist < 1e-6:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(-dy / dist, -1.0, 1.0))))


def _compute_body_extent_ratio(shoulder, hip, knee, ankle):
    """Vertical extent of the body divided by its length along the joint chain.

    Orientation-independent size normalisation: the denominator (shoulder->hip->
    knee->ankle path length) barely changes with posture, while the numerator
    collapses as the body goes horizontal.
        standing / bending upright ~ 1.0   (measured: p5 = 0.96 while bending)
        lying down                 ~ 0.4   (measured: p50 = 0.38)
    """
    pts = [shoulder, hip, knee, ankle]
    if any(p is None or any(np.isnan(v) for v in p) for p in pts):
        return np.nan
    chain = 0.0
    for a, b in zip(pts, pts[1:]):
        chain += float(np.linalg.norm(np.array(a, dtype=float) - np.array(b, dtype=float)))
    if chain < 1e-6:
        return np.nan
    ys = [p[1] for p in pts]
    return float((max(ys) - min(ys)) / chain)


def _compute_hip_angle(shoulder, hip, knee):
    """Angle at the hip joint: shoulder -> hip -> knee.
    ~170-180 deg when standing upright (torso in line with legs).
    ~70-110 deg when sitting (torso folded over thighs)."""
    if shoulder is None or hip is None or knee is None:
        return np.nan
    if any(np.isnan(v) for v in shoulder) or any(np.isnan(v) for v in hip) or any(np.isnan(v) for v in knee):
        return np.nan
    v1 = np.array(shoulder, dtype=float) - np.array(hip, dtype=float)
    v2 = np.array(knee, dtype=float) - np.array(hip, dtype=float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return np.nan
    cos_theta = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def _compute_velocity(previous_row: dict, current_row: dict) -> float:
    """Hip-center speed, normalized by elapsed time and by body scale.

    Returns speed in units of (body_height fractions) per second, so the
    same real-world fall speed reads the same regardless of camera distance
    or frame rate."""
    prev_pairs = _extract_keypoint_pairs(previous_row)
    curr_pairs = _extract_keypoint_pairs(current_row)
    if not prev_pairs or not curr_pairs:
        return 0.0

    if len(prev_pairs) <= 24 or len(curr_pairs) <= 24:
        return 0.0

    prev_hip = ((prev_pairs[23][0] + prev_pairs[24][0]) / 2.0,
                (prev_pairs[23][1] + prev_pairs[24][1]) / 2.0)
    curr_hip = ((curr_pairs[23][0] + curr_pairs[24][0]) / 2.0,
                (curr_pairs[23][1] + curr_pairs[24][1]) / 2.0)
    if any(np.isnan(v) for v in prev_hip) or any(np.isnan(v) for v in curr_hip):
        return 0.0

    raw_disp = float(np.linalg.norm(np.array(curr_hip) - np.array(prev_hip)))

    try:
        dt = float(current_row.get("timestamp", 0)) - float(previous_row.get("timestamp", 0))
    except (TypeError, ValueError):
        dt = 0.0
    if dt <= 0:
        dt = 1.0 / 30.0  # fallback: assume ~30 FPS

    speed_per_sec = raw_disp / dt

    body_scale = current_row.get("body_height", np.nan)
    if body_scale is None or np.isnan(body_scale) or body_scale < 1e-3:
        body_scale = 1.0

    # Translational implausibility cap, the counterpart of ANGULAR_VELOCITY_CAP.
    # Measured peak hip speed of a genuine fall never exceeded 20.3 body-heights
    # /sec across the labelled falls; anything far above that is the hip landmark
    # jumping (tracking re-acquisition, a mirror, a second person entering
    # frame), not a body moving. Clipping keeps "this was fast" without letting
    # one glitched frame dominate the peak/average the fall gate reads.
    return min(speed_per_sec / body_scale, VELOCITY_CAP)


# Module-level state for post-fall tracking (shared across calls within a session)
_frames_since_fall: int = 10**6      # frames elapsed since last fall trigger
_consecutive_nan_frames: int = 0     # frames of total landmark loss
_recent_angular_velocities: deque = deque(maxlen=3)   # rolling window for angular velocity smoothing
_frames_angvel_above_floor: int = 0  # Fix D: consecutive frames with smoothed angvel > floor
_last_confirmed_label: str = "Unknown"   # Fix B: last non-Unknown posture label
_frames_since_confirmed: int = 0         # Fix B: frames since that label was set
_last_valid_velocity: float = 0.0        # Fix C: velocity of last frame with landmarks
_lying_run_length: int = 0               # Sustained Lying: frames continuously labeled as Lying
_has_been_upright_this_session: bool = False # Sustained Lying: whether the clip has seen non-Lying posture
_lstm_fall_run: int = 0                  # consecutive frames the LSTM has called Fall above the confidence floor

POST_FALL_WINDOW = 10          # frames after a fall trigger to loosen Lying detection
NAN_AFTER_FALL_THRESHOLD = 10  # consecutive all-NaN frames that infer Lying (after confirmed fall)
LYING_PERSIST_WINDOW = 20      # Fix B: frames over which a prior Lying label persists through NaN
# Frames over which a prior Standing/Sitting label persists through tracking
# loss. Shorter than LYING_PERSIST_WINDOW: holding "upright" is the safe
# default (it cannot itself raise an alarm), it just stops the posture readout
# flickering to "Unknown" every time a joint drops out for a frame or two.
POSTURE_PERSIST_WINDOW = 10
VELOCITY_UPTICK_FACTOR = 0.5  # Fix C: fraction of FALL_AVG_VELOCITY_FLOOR to arm NaN inference
ANGULAR_VELOCITY_CAP = 720.0  # deg/sec hard implausibility cap
VELOCITY_CAP = 25.0           # body-heights/sec translational implausibility cap
                              # (largest genuine labelled fall measured 20.3)

# ── LSTM Fall-signal gating ───────────────────────────────────────────────────
# lstm_classifier.predict() decides Fall by a bare argmax, so in a 5-class
# softmax it can declare a fall on ~0.34 probability with no notion of doubt.
# hybrid_evaluate.py has ALWAYS gated the LSTM (confidence floor + consecutive
# frames + upright-seen) before OR-ing it, but the realtime path called the
# classifier directly and inherited none of that -- which is why live behaviour
# never matched the offline hybrid numbers. These constants are the single
# definition both paths now use.
#
# A confidence floor ALONE does not work: measured on the labelled clips the
# LSTM is 0.998 confident on the Sit_3 false positive while real falls sit at
# 0.992-1.000 -- it is confidently wrong, so no threshold separates them.
# PERSISTENCE does separate them. Longest unbroken run of P(Fall) >= 0.50:
#     every ADL clip except Sit_3 ... 0 frames
#     Sit_3 (the false positive) .... 7 frames
#     real falls the LSTM sees ...... 17 to 71 frames
# With the 4-of-12 debounce downstream, an alarm needs a run of >= SUSTAIN+3,
# so Sit_3 is suppressed for SUSTAIN >= 5 and the weakest true fall
# (Normal_Fall_1, 17 frames) survives up to SUSTAIN <= 14. 9 is the midpoint of
# that 5..14 band -- 5 frames of margin on both sides. Costs ~8 frames (0.27s)
# of latency; the hybrid still fires far earlier than the heuristic alone.
#
# Note on the floor: since probabilities sum to 1, P(Fall) >= 0.50 implies Fall
# is the argmax, so `fall_detected and confidence >= 0.50` is exactly
# equivalent to `P(Fall) >= 0.50` and needs no change to predict()'s interface.
LSTM_FALL_MIN_CONFIDENCE = 0.50
LSTM_FALL_SUSTAIN_FRAMES = 9

# ── "The legs say we are still upright" veto ──────────────────────────────────
# ENABLED (see ENABLE_UPRIGHT_VETOES below). Two analyses are kept here because
# they reached opposite conclusions; the SECOND one is current.
#
# --- SUPERSEDED (30 Jul 2026, before the v4 retrain) ---------------------------
# These two vetoes are correct physics and they work: on the 7-30-26 held-out
# negatives they take the HEURISTIC from 10/18 to 17/18 clean, removing almost
# every bending false alarm. But measured end to end on the full hybrid:
#
#   veto config   mode        R2 ADL clean   R2 fall   R1 ADL   R1 falls
#   none          heuristic       10/18        NO       9/9      10/12
#   none          hybrid           9/18        yes      9/9      11/12   <- best then
#   leg only      heuristic       11/18        NO       9/9       9/12
#   leg only      hybrid           9/18        yes      9/9      10/12
#   leg+hip       heuristic       17/18        NO       9/9       8/12
#   leg+hip       hybrid           9/18        yes      9/9      10/12
#
# The hybrid was pinned at 9/18 in EVERY configuration because all nine of those
# false alarms were triggered by the LSTM, which no heuristic-side veto can
# suppress -- while the vetoes did cost one real fall. So enabling them was a
# pure loss AT THAT TIME. The conclusion drawn then was: the LSTM is
# out-of-distribution since the VIDEO-mode + visibility-gating change and needs
# retraining; re-run this comparison afterwards. That retrain is v4, and the
# re-run is the table below -- which is why this analysis no longer governs.
#
# --- CURRENT (2 Aug 2026, post-v4) --------------------------------------------
# Settled by the round-3 fall clips (Hussain Testing
# 8-2-26), the first fall footage from the deployment camera setup. Full sweep,
# realtime debounce 4-of-12:
#
#   model  sustained_lying  vetoes   R2 negatives   R3 falls   R2 fall
#   ckpt        ON           off         9/18         6/6         y
#   ckpt        ON           ON          9/18         6/6         y
#   ckpt        OFF          ON          9/18         4/6         y
#   v4          ON           off        10/18         6/6         y
#   v4          ON           ON         17/18         6/6         y   <-- shipped
#   v4          OFF          ON         17/18         6/6         y
#
# The vetoes only pay off with the v4 model (10/18 -> 17/18); with the old
# checkpoint they changed nothing, which is why they sat disabled until now.
# Caveat: 13 of those 18 negatives were in v4's training data. On the 5 strictly
# held-out ones v4 scores 4/5 vs the checkpoint's 2/5. Round-3 is fully held out.
ENABLE_UPRIGHT_VETOES = True
# Trunk angle alone cannot tell bending-to-pick-something-up from lying down --
# a documented failure mode in the vision fall-detection literature, and the
# single largest false-positive source on the 7-30-26 held-out clips (bending
# was being labelled Lying, which then fed sustained_lying).
#
# The legs settle it. Measured over 497 labelled bending/squatting frames vs
# genuinely-fallen and deliberate-lie-down frames:
#     bending/squatting  leg_angle p50 = 1.2 deg   extent_ratio p5  = 0.96
#     deliberate lie-down leg_angle p50 = 67 deg   extent_ratio p50 = 0.38
#     genuinely fallen    leg_angle p50 = 97 deg   extent_ratio p50 = 0.75
# So while bending, the legs stay essentially vertical and the body stays fully
# extended; both collapse once the person is actually horizontal.
#
# This is deliberately a ONE-WAY veto requiring POSITIVE evidence: it only
# suppresses Lying when the knees AND ankles are reliably visible and both
# conditions hold. If the lower body is occluded we stay silent and fall back to
# the previous behaviour -- absence of evidence must never become evidence of
# absence in a system where a missed fall is the costly error.
LEG_VERTICAL_MAX_DEG      = 15.0  # bending measured p95 = 4.4 deg -> wide margin
BODY_EXTENT_UPRIGHT_MIN   = 0.85  # bending measured p5  = 0.96   -> wide margin

# The leg veto above only works while the knees and ankles are visible -- and
# measured on the bend clips, in the frames that were WRONGLY labelled Lying the
# legs were computable only 27% of the time (bending forward, the torso occludes
# the legs from the camera precisely as the trunk crosses 45 deg). So a second,
# weaker veto is needed that requires only the HIPS, which stay visible.
#
# Physical statement: you cannot be lying on the floor with your hips still at
# standing height. Measured hip height as a fraction of that person's OWN median
# standing hip height, over frames labelled Lying (camera-invariant, so it
# transfers across rooms and mounts):
#     bending over (wrong)  p10 = 0.850  p50 = 0.981   <- hips do not descend
#     deliberate lie-down   p50 = 0.840
#     genuine falls         p50 = 0.626  p90 = 0.874
# At 0.85 the veto suppresses ~90% of the bad bending frames while touching only
# the top ~12% of genuine-fall frames -- acceptable because a real fall yields a
# long run of Lying frames and only needs part of it to survive.
HIP_UPRIGHT_FRACTION      = 0.85
HIP_BASELINE_MIN_SAMPLES  = 5     # standing frames needed before the baseline is trusted
ANGVEL_SUSTAIN_FRAMES = 3     # consecutive frames above the (150 deg/sec) angular-velocity floor to confirm rotation (was 5); lower = less detection latency, still filters single-frame landmark jitter
# Sustained Lying: frames of Lying needed to infer a fall without velocity
# triggers. Re-derived July 2026 by measuring the longest UNBROKEN Lying run in
# every labelled clip under the visibility-gated VIDEO-mode pipeline:
#   ADL clips   max run = 26 (Sit_1; every other ADL clip <= 7)
#   real falls  Chair_fall 38, Normal_Fall_1 42, all others >= 61
# 32 is the midpoint of that 26..38 gap -- maximum margin on both sides. The
# previous value of 40 sat ABOVE Chair_fall's 38-frame run, so a genuine fall
# off a chair was missed by two frames.
LYING_PERSISTENCE_FRAMES = 32

# ── Knee level: sitting vs standing when the ankles (or one knee) are hidden ──
# Added Nov 2026 (benchmarks/posture_review). See that folder's REPORT.md for the
# measurements; flags default to the values validated there.
#
# knee_drop = how far the visible knee(s) sit BELOW the hips, in torso lengths
# (image y, so no ankle and no second knee is needed). Standing, the thigh hangs
# down: the knees are ~0.7 torso lengths below the hips. Sitting, the thigh is
# roughly level whichever way the person faces: the knees are near hip height.
ENABLE_KNEE_LEVEL_RULE = False
KNEE_DROP_SITTING_MAX = 0.45
KNEE_DROP_STANDING_MIN = 0.55
# Someone lying with their feet towards the camera also has knees "below" the
# hips in the image. Standing needs the body to be nearly as tall as when this
# person was last seen standing (body_height vs effective_max_bh).
KNEE_STANDING_MIN_HEIGHT = 0.75


def reset_session_state() -> None:
    """Reset all inter-frame module-level state.

    Must be called at the start of each new clip/session so that state from one
    clip does not bleed into the next (particularly important in batch evaluation).
    """
    global _frames_since_fall, _consecutive_nan_frames, _recent_angular_velocities
    global _frames_angvel_above_floor
    global _last_confirmed_label, _frames_since_confirmed
    global _last_valid_velocity, _lying_run_length, _has_been_upright_this_session
    global _lstm_fall_run
    _lstm_fall_run = 0
    _frames_since_fall = 10**6
    _consecutive_nan_frames = 0
    _recent_angular_velocities = deque(maxlen=3)
    _frames_angvel_above_floor = 0
    _last_confirmed_label = "Unknown"
    _frames_since_confirmed = 0
    _last_valid_velocity = 0.0
    _lying_run_length = 0
    _has_been_upright_this_session = False


def classify_posture_and_fall(
    row: dict,
    previous_rows: Optional[Sequence[dict]] = None,
    lstm_classifier=None,
) -> dict:
    """
    Classify posture and detect falls for a single pose frame.

    Parameters
    ----------
    row : dict
        Current pose row (must contain 'keypoints' key).
    previous_rows : list of dict, optional
        Ordered history of previous processed rows.
    lstm_classifier : LSTMPostureClassifier, optional
        When provided and the rolling buffer is large enough, the LSTM's Fall
        signal is OR-ed with the heuristic's. Pass None (the default) for
        heuristic only.

    Hybrid semantics: fall_detected = heuristic OR LSTM.
    The heuristic ALWAYS runs. It owns the reported posture_label and all the
    inter-frame state (the sustained-lying counter, the upright-seen flag, the
    dynamic body-height calibration); the LSTM contributes only its Fall signal.

    This previously short-circuited -- when an LSTM was supplied the function
    returned the LSTM's verdict and the heuristic never executed at all, so
    realtime_fall_detection.py was running LSTM-ONLY while printing "running
    HYBRID (heuristic OR LSTM)", and it disagreed with hybrid_evaluate.py which
    has always OR-ed the two. Measured on the 21 labelled clips: LSTM-only got
    10/12 falls with 1/9 ADL false alarms, the true OR gets 11/12 falls with the
    same 1/9 -- strictly better. It also kept the heuristic's inter-frame state
    frozen (the sustained-lying counter never advanced), which is why a fall the
    heuristic alone caught (Chair_fall) was lost once the LSTM was enabled.
    """
    result = _classify_heuristic(row, previous_rows)

    if lstm_classifier is None or not getattr(lstm_classifier, "is_available", False):
        return result

    # raw_history_needed = window_size + 1: one extra leading raw frame so
    # the LSTM can compute a genuine (not zero-padded) velocity for every
    # frame in its window, including the oldest one. See lstm_features.py.
    required = lstm_classifier.raw_history_needed - 1
    if previous_rows is None or len(previous_rows) < required:
        return result

    window = list(previous_rows[-required:]) + [row]
    try:
        lstm_result = lstm_classifier.predict(window)
    except Exception as exc:
        logger.warning(f"LSTM prediction failed (frame {row.get('frame', '?')}): {exc}. "
                       "Using heuristic result for this frame.")
        return result

    global _lstm_fall_run

    # Confidence floor + persistence, matching hybrid_evaluate.py. A single
    # high-confidence frame is not enough: the LSTM is confidently wrong on
    # short bursts (see LSTM_FALL_SUSTAIN_FRAMES for the measured run lengths).
    if (bool(lstm_result.get("fall_detected", False))
            and float(lstm_result.get("confidence", 0.0) or 0.0) >= LSTM_FALL_MIN_CONFIDENCE):
        _lstm_fall_run += 1
    else:
        _lstm_fall_run = 0
    lstm_fall = _lstm_fall_run >= LSTM_FALL_SUSTAIN_FRAMES

    if lstm_fall and not _has_been_upright_this_session:
        # No genuine upright -> lying transition has been observed yet this
        # session, so a "Fall" claim is indistinguishable from "already lying
        # when tracking started" -- a single window has no way to tell those
        # apart. Mirrors the heuristic's own sustained-lying guard.
        # Diagnostic evidence: Lying_straight.mov and Lying_legs_straight.mov
        # (subject lying for the entire clip) went from 0 false Fall frames to
        # ~57% of frames flagged once the LSTM's raw-coordinate shortcut was
        # removed -- this gate closes that gap without needing the shortcut back.
        lstm_fall = False

    row["lstm_posture_label"] = lstm_result.get("posture_label", "Unknown")
    row["lstm_fall_detected"] = lstm_fall

    if lstm_fall and not result["fall_detected"]:
        result = dict(result,
                      fall_detected=True,
                      confidence=max(result.get("confidence", 0.0),
                                     float(lstm_result.get("confidence", 0.0) or 0.0)),
                      other_labels=",".join(
                          [s for s in (result.get("other_labels", ""), "lstm_fall") if s]))
        row["fall_detected"] = True
    return result


def _classify_heuristic(
    row: dict,
    previous_rows: Optional[Sequence[dict]] = None,
) -> dict:
    """Rule-based posture + fall classification for a single frame.

    Owns all inter-frame state; see classify_posture_and_fall for the hybrid
    wrapper that OR-s in the LSTM's Fall signal.
    """
    global _has_been_upright_this_session
    global _frames_since_fall, _consecutive_nan_frames, _recent_angular_velocities
    global _frames_angvel_above_floor, _last_confirmed_label, _frames_since_confirmed
    global _last_valid_velocity, _lying_run_length

    pairs = _extract_keypoint_pairs(row)

    # 1. Handle missing critical landmarks for upper body / torso
    has_critical_landmarks = False
    if pairs and len(pairs) >= 29:
        sh_l = pairs[11]
        sh_r = pairs[12]
        hp_l = pairs[23]
        hp_r = pairs[24]
        sh_ok = is_landmark_valid(sh_l) and is_landmark_valid(sh_r)
        hp_ok = is_landmark_valid(hp_l) and is_landmark_valid(hp_r)
        if sh_ok and hp_ok:
            has_critical_landmarks = True

    if not has_critical_landmarks:
        row["body_height"] = np.nan
        row["vertical_span"] = np.nan
        row["torso_angle"] = np.nan
        row["hip_height"] = np.nan
        row["knee_angle"] = np.nan
        row["velocity"] = 0.0
        row["raw_posture_label"] = "Unknown"
        row["tracking_lost_after_fall"] = False

        _consecutive_nan_frames += 1
        _frames_since_fall += 1
        _frames_since_confirmed += 1

        # Fix B: persist a recent confirmed Lying label over sparse NaN frames
        if (_last_confirmed_label == "Lying"
                and _frames_since_confirmed <= LYING_PERSIST_WINDOW):
            return {
                "posture_label": "Lying",
                "fall_detected": False,
                "confidence": 0.0,
                "other_labels": "lying_persistence",
            }

        # Same idea for a recent Standing/Sitting: a joint dropping out for a
        # few frames should not blank the posture readout to "Unknown". Note
        # this only affects the REPORTED label -- no fall can be raised from
        # this path -- so holding the last upright posture is the safe default.
        if (_last_confirmed_label in ("Standing", "Sitting")
                and _frames_since_confirmed <= POSTURE_PERSIST_WINDOW):
            return {
                "posture_label": _last_confirmed_label,
                "fall_detected": False,
                "confidence": 0.0,
                "other_labels": "posture_persistence",
            }

        # Fix C / Issue 4 Alternative: sustained NaN after confirmed fall OR if upright recently
        # Resolves tracking loss prior to velocity spikes
        velocity_uptick_armed = (
            _last_valid_velocity > VELOCITY_UPTICK_FACTOR * 1.5  # 1.5 = FALL_AVG_VELOCITY_FLOOR
        )
        nan_inference_armed = (
            _frames_since_fall <= POST_FALL_WINDOW + NAN_AFTER_FALL_THRESHOLD
            or velocity_uptick_armed
        )
        if _consecutive_nan_frames >= NAN_AFTER_FALL_THRESHOLD and nan_inference_armed:
            row["tracking_lost_after_fall"] = True
            return {
                "posture_label": "Lying",
                "fall_detected": True,
                "confidence": 0.0,
                "other_labels": "tracking_lost_after_fall",
            }
        return {
            "posture_label": "Unknown",
            "fall_detected": False,
            "confidence": 0.0,
            "other_labels": "missing_keypoints",
        }

    sh_l = pairs[11]
    sh_r = pairs[12]
    hp_l = pairs[23]
    hp_r = pairs[24]
    kn_l = pairs[25]
    kn_r = pairs[26]
    ak_l = pairs[27]
    ak_r = pairs[28]

    kn_ok = is_landmark_valid(kn_l) and is_landmark_valid(kn_r)
    ak_ok = is_landmark_valid(ak_l) and is_landmark_valid(ak_r)

    shoulder = ((sh_l[0] + sh_r[0]) / 2.0, (sh_l[1] + sh_r[1]) / 2.0)
    hip = ((hp_l[0] + hp_r[0]) / 2.0, (hp_l[1] + hp_r[1]) / 2.0)

    # Flag whether we are operating in lower-body-occluded (e.g. sitting on bed) mode
    lower_body_occluded = not ak_ok and not kn_ok

    # Calculate height and span proxies depending on lower-body visibility
    if ak_ok:
        ankle = ((ak_l[0] + ak_r[0]) / 2.0, (ak_l[1] + ak_r[1]) / 2.0)
        body_height = float(np.linalg.norm(np.array(shoulder, dtype=float) - np.array(ankle, dtype=float)))
        vertical_span = float(abs(shoulder[1] - ankle[1]))
    elif kn_ok:
        # Ankles are occluded but knees are present. Scale knee coordinates as proxy.
        knee = ((kn_l[0] + kn_r[0]) / 2.0, (kn_l[1] + kn_r[1]) / 2.0)
        body_height = float(np.linalg.norm(np.array(shoulder, dtype=float) - np.array(knee, dtype=float))) * 1.5
        vertical_span = float(abs(shoulder[1] - knee[1])) * 1.5
    else:
        # Lower body is fully occluded (e.g. sitting on a bed with legs hidden).
        # Use the torso segment (shoulder → hip) as a proxy; scale up by 2.0 to
        # approximate full-body height so that the relative thresholds still work.
        torso_len = float(np.linalg.norm(np.array(shoulder, dtype=float) - np.array(hip, dtype=float)))
        body_height = torso_len * 2.0
        vertical_span = float(abs(shoulder[1] - hip[1])) * 2.0

    torso_angle = _compute_torso_angle(shoulder, hip)
    hip_height = float(1.0 - hip[1])
    
    # Calculate knee angle if hips, knees, and ankles are all visible
    if hp_ok and kn_ok and ak_ok:
        kl_angle = _compute_knee_angle(hp_l, kn_l, ak_l)
        kr_angle = _compute_knee_angle(hp_r, kn_r, ak_r)
        valid_angles = [a for a in [kl_angle, kr_angle] if not np.isnan(a)]
        knee_angle = float(np.mean(valid_angles)) if valid_angles else np.nan
    else:
        knee_angle = np.nan

    # Calculate hip angle if hips and knees are visible (does not need ankles)
    if hp_ok and kn_ok:
        hl_angle = _compute_hip_angle(sh_l, hp_l, kn_l)
        hr_angle = _compute_hip_angle(sh_r, hp_r, kn_r)
        valid_hip_angles = [a for a in [hl_angle, hr_angle] if not np.isnan(a)]
        hip_angle = float(np.mean(valid_hip_angles)) if valid_hip_angles else np.nan
    else:
        hip_angle = np.nan

    # Knee level (see ENABLE_KNEE_LEVEL_RULE): needs the hips and at least ONE
    # visible knee, so it still works when the ankles or one leg are hidden.
    knee_drop = np.nan
    torso_len_2d = float(np.linalg.norm(np.array(shoulder, dtype=float) - np.array(hip, dtype=float)))
    seen_knees = [k for k in (kn_l, kn_r) if is_landmark_valid(k)]
    if seen_knees and torso_len_2d > 1e-6:
        knee_drop = float(np.mean([k[1] - hip[1] for k in seen_knees]) / torso_len_2d)
    row["knee_drop"] = knee_drop
    knee_says_sitting = (ENABLE_KNEE_LEVEL_RULE and not np.isnan(knee_drop)
                         and knee_drop <= KNEE_DROP_SITTING_MAX)
    knee_says_standing = (ENABLE_KNEE_LEVEL_RULE and not np.isnan(knee_drop)
                          and knee_drop >= KNEE_DROP_STANDING_MIN)

    # ── Lower-body geometry: the signal the trunk angle cannot provide ────────
    # Only meaningful when the knees and ankles were actually SEEN (post
    # visibility gating), which is exactly when we are entitled to use it.
    leg_angle = np.nan
    body_extent_ratio = np.nan
    if kn_ok and ak_ok:
        knee_mid = ((kn_l[0] + kn_r[0]) / 2.0, (kn_l[1] + kn_r[1]) / 2.0)
        ankle_mid = ((ak_l[0] + ak_r[0]) / 2.0, (ak_l[1] + ak_r[1]) / 2.0)
        leg_angle = _compute_leg_angle(hip, ankle_mid)
        body_extent_ratio = _compute_body_extent_ratio(shoulder, hip, knee_mid, ankle_mid)

    # Positive evidence that the lower body is still vertical => the person is
    # standing or bending, not lying, however far the trunk has pitched over.
    legs_say_upright = (
        ENABLE_UPRIGHT_VETOES
        and kn_ok and ak_ok
        and not np.isnan(leg_angle) and leg_angle < LEG_VERTICAL_MAX_DEG
        and not np.isnan(body_extent_ratio) and body_extent_ratio >= BODY_EXTENT_UPRIGHT_MIN
    )
    row["leg_angle"] = leg_angle
    row["body_extent_ratio"] = body_extent_ratio
    row["legs_say_upright"] = legs_say_upright

    # Hip-height veto: works when the legs are occluded (the common case while
    # bending) because it needs only the hips. See HIP_UPRIGHT_FRACTION.
    standing_hip_heights = [
        r.get("hip_height") for r in (previous_rows or [])
        if r.get("posture_label") == "Standing"
        and r.get("hip_height") is not None and not np.isnan(r.get("hip_height"))
    ][-300:]
    hips_still_high = False
    if ENABLE_UPRIGHT_VETOES and len(standing_hip_heights) >= HIP_BASELINE_MIN_SAMPLES:
        hip_baseline = float(np.median(standing_hip_heights))
        if hip_baseline > 1e-6:
            hips_still_high = hip_height >= HIP_UPRIGHT_FRACTION * hip_baseline
            row["hip_vs_standing"] = hip_height / hip_baseline
    row["hips_still_high"] = hips_still_high

    row["body_height"] = body_height
    row["vertical_span"] = vertical_span
    row["torso_angle"] = torso_angle
    row["hip_height"] = hip_height
    row["knee_angle"] = knee_angle
    row["hip_angle"] = hip_angle
    row["lower_body_occluded"] = lower_body_occluded
    row["tracking_lost_after_fall"] = False
    # Landmarks are present; reset the consecutive-NaN counter
    _consecutive_nan_frames = 0
    _last_valid_velocity = row.get("velocity", 0.0)  # updated below; placeholder resets on landmark loss

    # 2. Dynamic calibration from rolling history
    # Only calibrate using frames where the person was Standing, to prevent the calibration
    # from adapting downwards to Sitting or Lying postures over time.
    # Keep the last 300 standing frames to adapt to camera distance changes.
    recent_standing_history = [
        r for r in (previous_rows or [])
        if r.get("posture_label") == "Standing"
    ][-300:]

    history_body_heights = [r.get("body_height") for r in recent_standing_history if r.get("body_height") is not None and not np.isnan(r.get("body_height"))]
    all_body_heights = history_body_heights + [body_height]
    max_body_height = max(all_body_heights) if all_body_heights else 1.0

    history_spans = [r.get("vertical_span") for r in recent_standing_history if r.get("vertical_span") is not None and not np.isnan(r.get("vertical_span"))]
    all_spans = history_spans + [vertical_span]
    max_span = max(all_spans) if all_spans else 1.0

    effective_max_bh = max(max_body_height, 0.15)
    effective_max_span = max(max_span, 0.15)
    row["effective_max_bh"] = effective_max_bh

    # 3. Classify raw posture label using scale-invariant angles as primary signal
    ANGLE_STANDING_MIN = 143.0  # TODO-tune-further-if-needed
    ANGLE_SITTING_MAX = 125.0   # TODO-tune-further-if-needed

    raw_posture_label = "Unknown"
    other_labels = []
    angles_available = not np.isnan(knee_angle) and not np.isnan(hip_angle)
    angle_says_standing = (angles_available
                           and knee_angle >= ANGLE_STANDING_MIN
                           and hip_angle >= ANGLE_STANDING_MIN)

    # Issue 3: loosen vertical_span Lying threshold for frames shortly after a fall trigger
    post_fall_active = _frames_since_fall <= POST_FALL_WINDOW
    lying_span_threshold = 0.55 if post_fall_active else 0.40

    if np.isnan(torso_angle):
        raw_posture_label = "Unknown"
        other_labels.append("invalid_angle")
    # Rule 1: Lying – large torso inclination (applies even without lower-body visibility)
    # Guard: if joint angles clearly say Standing, skip the vertical_span Lying heuristic
    #        (prevents false Lying when camera distance changes mid-session).
    # Guard 2: a vertical torso (torso_angle < 30.0) cannot be lying, even with a small vertical span.
    # Guard 3 (legs_say_upright): the trunk may be pitched past horizontal while
    # the person is simply bent over with their legs vertical -- see
    # LEG_VERTICAL_MAX_DEG. Only applies when knees+ankles were actually seen.
    elif (not legs_say_upright) and (not hips_still_high) and (
            torso_angle >= 45.0 or (not lower_body_occluded
                                    and not angle_says_standing
                                    and vertical_span < lying_span_threshold * effective_max_span
                                    and torso_angle >= 30.0)):
        raw_posture_label = "Lying"
        other_labels.append("horizontal_torso" if torso_angle >= 45.0 else "horizontal_span")
    elif knee_says_sitting:
        # Knees at about hip height with an upright trunk: seated, whichever way
        # the person faces and whether or not the ankles are in view.
        raw_posture_label = "Sitting"
        other_labels.append("knee_level_sitting")
    elif lower_body_occluded:
        # ── Torso-only path (e.g. sitting on a bed with legs not visible) ──
        # Fix A: use torso_angle as the primary standing signal (hip_height is unreliable
        # when the camera is mounted high and hips appear near the bottom of frame).
        if knee_says_standing and body_height >= KNEE_STANDING_MIN_HEIGHT * effective_max_bh:
            # One knee is visible and hangs well below the hips.
            raw_posture_label = "Standing"
            other_labels.append("knee_level_standing")
        elif not np.isnan(torso_angle) and torso_angle < 30.0:
            raw_posture_label = "Standing"
            other_labels.append("torso_only_standing")
        elif np.isnan(torso_angle) and hip_height > 0.55:
            # torso_angle unavailable: fall back to the old hip_height heuristic
            raw_posture_label = "Standing"
            other_labels.append("torso_only_standing_hh")
        else:
            raw_posture_label = "Sitting"
            other_labels.append("torso_only_sitting")
    # Rule 2 (PRIMARY): Joint-angle classification — scale-invariant
    elif angles_available and knee_angle >= ANGLE_STANDING_MIN and hip_angle >= ANGLE_STANDING_MIN:
        raw_posture_label = "Standing"
        other_labels.append("angle_standing")
    elif angles_available and (knee_angle <= ANGLE_SITTING_MAX or hip_angle <= ANGLE_SITTING_MAX):
        raw_posture_label = "Sitting"
        other_labels.append("angle_sitting")
    elif knee_says_standing and body_height >= KNEE_STANDING_MIN_HEIGHT * effective_max_bh:
        # Angles ambiguous or unavailable (typically: ankles out of view), but
        # the knees hang well below the hips. Preferred over the body-height
        # fallback below, which compares against a height measured WITH ankles.
        raw_posture_label = "Standing"
        other_labels.append("knee_level_standing")
    # Rule 3 (FALLBACK): Ambiguous angles or angles unavailable — body_height ratio heuristic
    elif body_height >= 0.92 * effective_max_bh:
        raw_posture_label = "Standing"
        other_labels.append("fallback_height_standing")
    elif body_height < 0.88 * effective_max_bh:
        raw_posture_label = "Sitting"
        other_labels.append("fallback_height_sitting")
    else:
        raw_posture_label = "Standing"
        other_labels.append("fallback_default")

    row["raw_posture_label"] = raw_posture_label

    # ── Posture-tag confidence tiers ────────────────────────────────────────
    # Exactly one of the tags appended above lands in other_labels, in order of
    # how much we trust it: angle_standing/angle_sitting/horizontal_torso are
    # confident (a real signal fired); torso_only_standing/torso_only_sitting/
    # horizontal_span are a step down; the four below are explicit
    # last-resort guesses -- the rulebook itself is saying "I couldn't get a
    # real signal here." Used by build_lstm_datasets.py to decide which frames
    # are safe to teach a model from. Measured Aug 2026 on the LeFD/UR public
    # data: dropping just this LOW tier removes 12.2% of frames; also dropping
    # the MEDIUM tier removes 30% and nearly halves the already-smallest
    # Sitting class -- so only LOW is excluded from training.
    row["low_confidence_posture"] = is_low_confidence_posture_tag(",".join(other_labels))

    # 4. Temporal Smoothing (5-Frame Persistence Filter)
    #
    # Transitioning INTO "Lying" is allowed to bypass the full 5-frame majority
    # vote so a genuine fall isn't flagged several frames late. But a SINGLE
    # isolated raw-Lying frame must NOT latch: during a fast sit-down the
    # projected torso_angle can spike past the horizontal threshold for one
    # frame, and the "keep previous label" rule below would otherwise stick that
    # transient at Lying for several frames -- long enough for the (now
    # recall-biased) fall-motion gate to fire a false positive. Requiring TWO
    # consecutive raw-Lying frames to enter Lying rejects those 1-frame spikes
    # while costing a genuine fall only a single extra frame of latency (a real
    # collapse produces many consecutive horizontal frames).
    SMOOTHING_WINDOW = 5
    prev_raw = previous_rows[-1].get("raw_posture_label", "Unknown") if previous_rows else "Unknown"
    lying_confirmed = raw_posture_label == "Lying" and prev_raw == "Lying"
    if previous_rows and len(previous_rows) >= (SMOOTHING_WINDOW - 1):
        recent_raw = [r.get("raw_posture_label", "Unknown") for r in previous_rows[-(SMOOTHING_WINDOW - 1):]] + [raw_posture_label]
        if len(set(recent_raw)) == 1:
            posture_label = raw_posture_label
        elif lying_confirmed:
            # Two consecutive raw-Lying frames -> fast-track into Lying.
            posture_label = "Lying"
        else:
            posture_label = previous_rows[-1].get("posture_label", "Unknown")
    elif previous_rows:
        if lying_confirmed:
            posture_label = "Lying"
        else:
            posture_label = previous_rows[-1].get("posture_label", "Unknown")
    else:
        posture_label = raw_posture_label

    if posture_label in ("Standing", "Sitting"):
        _has_been_upright_this_session = True
        _lying_run_length = 0
    elif posture_label == "Lying":
        _lying_run_length += 1
    # else: posture is Unknown -> FREEZE the run rather than resetting it.
    # "I cannot see the person" is not evidence they stood back up; someone who
    # was on the floor a frame ago is overwhelmingly likely to still be there.
    # Resetting here meant that a person lying motionless -- exactly the case
    # this counter exists to catch -- had their evidence wiped every time a
    # limb dropped out of tracking, so the sustained-lying fall was never
    # confirmed. Only a positively-observed upright posture clears it.

    # 5. Fall detection logic
    # ── Constants (units: body-heights/sec and deg/sec) ────────────────────────
    # Re-derived July 2026 from the peak-motion distribution of 96 real
    # annotated LeFD falls vs 34 pure-ADL clips, cross-checked against the
    # fall-detection literature: a real fall's trunk angular velocity peaks
    # ~178 deg/sec (== 3.1 rad/sec, the classic wearable-gyro fall threshold),
    # and our data's 5th-percentile of real-fall peak angular velocity was
    # 177 deg/sec -- near-identical convergence.
    #
    # Design rationale (this is what broke the month-long tuning loop):
    #  - Hip velocity is a WEAK discriminator. Real-fall peak velocity has a
    #    MEDIAN of 5.1 body-heights/sec (25th pct 3.1) and pure-ADL peak has a
    #    median of 4.1 -- they overlap heavily. The old FALL_PEAK_VELOCITY_FLOOR
    #    of 15.0 (hand-fit to 2 clips) caught only ~17% of real falls, forcing
    #    the other 83% to wait for the slow sustained-lying fallback (the source
    #    of the 76-/81-/114-frame detection latencies). Velocity is now only a
    #    mild "real motion happened" floor, not a hard gate.
    #  - The STRONG discriminator is "did the rapid motion END IN LYING." Fast
    #    sit-downs and bends also spike velocity/angular-velocity but leave the
    #    person seated/upright, not lying on the floor. So the recall-biased
    #    thresholds below are safe because the rapid_fall trigger additionally
    #    requires posture_label == "Lying".
    #  - Biased toward RECALL: this is an elderly-safety system, where a missed
    #    fall (person left injured on the floor) is far worse than a false alarm.
    FALL_VELOCITY_THRESHOLD      = 1.5    # was 2.0  — "fast frame" counter floor
    FALL_SUSTAINED_COUNT         = 2      # minimum fast frames in the window
    FALL_AVG_VELOCITY_FLOOR      = 1.0    # was 1.5
    FALL_PEAK_VELOCITY_FLOOR     = 3.0    # was 15.0 (caught only ~17% of real falls!)
    FALL_ANGULAR_VELOCITY_FLOOR  = 150.0  # was 200.0 — catches ~97% of real falls (lit. ~178)
    FALL_LOOK_BACK_FRAMES        = 10     # how many recent frames to scan
    FALL_NON_LYING_WINDOW        = 15     # how far back to look for a non-Lying posture
    # A genuine fall drops the hips toward the floor. A person who merely
    # reclines (e.g. leans back in a chair/recliner) has their trunk pitch past
    # horizontal -- reading as "Lying" -- while their HIPS stay at roughly
    # constant seat height. Requiring a real downward hip displacement over the
    # fall window separates "collapsed to the floor" from "reclined in a seat".
    # Units: fraction of frame height (normalized image y).
    FALL_HIP_DESCENT_MIN         = 0.06
    # Pre-Lying trigger fires BEFORE a Lying posture is confirmed, so it has no
    # posture gate to suppress fast-ADL false positives -> it keeps a
    # deliberately HIGHER, unambiguous-fast-fall bar than the lying-confirmed
    # path above.
    FALL_PRELYING_ANGVEL_FLOOR   = 250.0  # deg/sec peak — well above typical fast sit/bend
    FALL_PRELYING_SUSTAIN        = 4      # consecutive frames of angular velocity > floor
    # ──────────────────────────────────────────────────────────────────────────────

    fall_detected = False
    confidence = 0.55
    velocity = 0.0

    # Compute torso angle delta and time-normalize to deg/sec by looking back to the last valid torso angle
    prev_torso_angle = np.nan
    dt_for_angle = 1.0 / 30.0
    if previous_rows:
        for r in reversed(previous_rows):
            if "torso_angle" in r and not np.isnan(r["torso_angle"]):
                prev_torso_angle = r["torso_angle"]
                try:
                    dt_for_angle = float(row.get("timestamp", 0)) - float(r.get("timestamp", 0))
                except (TypeError, ValueError):
                    pass
                break

    torso_angle_delta = 0.0
    if not np.isnan(torso_angle) and not np.isnan(prev_torso_angle):
        torso_angle_delta = abs(torso_angle - prev_torso_angle)
        if dt_for_angle <= 0:
            dt_for_angle = 1.0 / 30.0
    # Cap at ANGULAR_VELOCITY_CAP before storing or comparing
    torso_angular_velocity = min(torso_angle_delta / dt_for_angle, ANGULAR_VELOCITY_CAP)
    row["torso_angular_velocity"] = torso_angular_velocity

    # Maintain a short rolling window; use the median for fall threshold comparisons
    _recent_angular_velocities.append(torso_angular_velocity)
    smoothed_angular_velocity = float(np.median(list(_recent_angular_velocities)))

    if previous_rows:
        # Find the last row with valid hip landmarks to compute velocity
        prev_valid_row = None
        for r in reversed(previous_rows):
            p = _extract_keypoint_pairs(r)
            if p and len(p) > 24 and not np.isnan(p[23][0]) and not np.isnan(p[24][0]):
                prev_valid_row = r
                break

        if prev_valid_row:
            velocity = _compute_velocity(prev_valid_row, row)
        else:
            velocity = 0.0

        row["velocity"] = velocity
        _last_valid_velocity = velocity  # Fix C: track velocity of last frame with landmarks

        # Collect metrics over the recent look-back window.
        # Frames that hit the missing-landmark branch never had "velocity" set
        # at all (rather than being genuinely 0.0) -- treating a tracking-loss
        # frame as 0.0 velocity would dilute the average/peak/fast-frame-count
        # exactly during the motion blur a fast real fall tends to cause,
        # making genuine falls look slower than they were. Exclude them
        # instead of silently zero-filling.
        look_back = previous_rows[-FALL_LOOK_BACK_FRAMES:]
        recent_velocities = [r["velocity"] for r in look_back if "velocity" in r] + [velocity]
        max_recent_velocity = max(recent_velocities) if recent_velocities else 0.0

        fast_frame_count = sum(1 for v in recent_velocities if v > FALL_VELOCITY_THRESHOLD)

        avg_recent_velocity = (
            sum(recent_velocities) / len(recent_velocities)
        ) if recent_velocities else 0.0

        # Determine whether there was a non-Lying state recently.
        recent_non_lying = [
            r for r in previous_rows[-FALL_NON_LYING_WINDOW:]
            if r.get("posture_label") in ("Standing", "Sitting")
        ]
        had_upright_recently = len(recent_non_lying) > 0

        # Net downward hip displacement over the fall window: current hip_y minus
        # the HIGHEST hip position (smallest y) seen recently. Large positive =>
        # the hips dropped toward the floor, the signature of a real collapse.
        # (Reclining keeps the hips at a near-constant height -> ~0 descent.)
        hip_descended = False
        if not np.isnan(hip[1]):
            recent_hip_ys = []
            for r in look_back:
                p = _extract_keypoint_pairs(r)
                if p and len(p) > 24 and not np.isnan(p[23][1]) and not np.isnan(p[24][1]):
                    recent_hip_ys.append((p[23][1] + p[24][1]) / 2.0)
            if recent_hip_ys:
                hip_descent = hip[1] - min(recent_hip_ys)  # y grows downward
                hip_descended = hip_descent >= FALL_HIP_DESCENT_MIN
        row["hip_descent_ok"] = hip_descended

        # Fix D: track how many consecutive frames smoothed or raw angular velocity exceeds the floor
        if max(smoothed_angular_velocity, torso_angular_velocity) > FALL_ANGULAR_VELOCITY_FLOOR:
            _frames_angvel_above_floor += 1
        else:
            _frames_angvel_above_floor = 0
        angvel_sustained = _frames_angvel_above_floor >= ANGVEL_SUSTAIN_FRAMES

        # Max angular velocity in the lookback window (the torso rotation happens
        # during the fall but is zero once the person is on the ground).
        # Use the stored (already-capped) values from history; compare against the
        # smoothed reading for the current frame to suppress single-frame jitter.
        recent_angular_velocities = (
            [r["torso_angular_velocity"] for r in look_back if "torso_angular_velocity" in r]
            + [smoothed_angular_velocity]
        )
        max_recent_angular_velocity = max(recent_angular_velocities) if recent_angular_velocities else 0.0

        # Fall signal: rapid torso rotation (the strong signal) sustained over
        # a few frames, accompanied by real (but not necessarily large) hip
        # motion. This is only ever consumed inside the posture_label=="Lying"
        # branch below, so the "ends in Lying" gate -- not the motion magnitude
        # -- is what separates a real fall from a fast-but-benign ADL motion.
        # That is why these floors are recall-biased (see the constant block).
        is_fall_motion = (
            fast_frame_count >= FALL_SUSTAINED_COUNT
            and avg_recent_velocity > FALL_AVG_VELOCITY_FLOOR
            and max_recent_angular_velocity > FALL_ANGULAR_VELOCITY_FLOOR
            and angvel_sustained
            and max_recent_velocity > FALL_PEAK_VELOCITY_FLOOR
        )

        if posture_label == "Lying":
            if had_upright_recently and is_fall_motion and hip_descended:
                fall_detected = True
                confidence = 0.95
                other_labels.append("rapid_fall")
                _frames_since_fall = 0
            elif _has_been_upright_this_session and _lying_run_length >= LYING_PERSISTENCE_FRAMES:
                fall_detected = True
                confidence = 0.90
                other_labels.append("sustained_lying")
                _frames_since_fall = 0
                logger.warning(f"Frame {row.get('frame', 0)}: Sustained Lying FALL DETECTED!")
            else:
                confidence = 0.65
                other_labels.append("slow_lie")

        else:
            # ── Pre-Lying fall trigger ─────────────────────────────────────────
            # Fires while the person is still mid-fall (not yet classified
            # Lying), buying a few frames of earlier warning. Because there is
            # no Lying posture to confirm a genuine fall here, it uses a
            # HIGHER, unambiguous-fast-fall bar (peak angular velocity above
            # FALL_PRELYING_ANGVEL_FLOOR sustained for FALL_PRELYING_SUSTAIN
            # frames, plus real translational drop) so ordinary fast sit-downs
            # and bends -- which spike angular velocity briefly but don't have
            # a sustained high-speed body drop -- do not trip it.
            prelying_angvel = (
                max_recent_angular_velocity > FALL_PRELYING_ANGVEL_FLOOR
                and _frames_angvel_above_floor >= FALL_PRELYING_SUSTAIN
            )
            # The torso must actually be pitching toward horizontal right now.
            # A real fall in progress passes through a large trunk inclination;
            # a fast sit-down spikes angular velocity while the trunk stays
            # upright in the seat (torso_angle stays small). This single gate is
            # what separates the two without a Lying posture to lean on.
            torso_going_horizontal = (not np.isnan(torso_angle)) and torso_angle >= 45.0
            if (had_upright_recently
                    and torso_going_horizontal
                    and fast_frame_count >= (FALL_SUSTAINED_COUNT + 1)
                    and avg_recent_velocity > FALL_AVG_VELOCITY_FLOOR
                    and max_recent_velocity > FALL_PEAK_VELOCITY_FLOOR
                    and prelying_angvel):
                fall_detected = True
                confidence = 0.85
                other_labels.append("pre_lying_fall")
                _frames_since_fall = 0
                logger.warning(
                    f"Frame {row.get('frame', 0)}: Pre-Lying FALL DETECTED! "
                    f"avg_v={avg_recent_velocity:.3f} fast_frames={fast_frame_count}"
                )
            else:
                confidence = 0.62

        _frames_since_fall += 1

    else:
        row["velocity"] = 0.0
        row["torso_angle_delta"] = 0.0
        row["torso_angular_velocity"] = 0.0
        _frames_since_fall += 1
        _frames_angvel_above_floor = 0
        if posture_label == "Lying":
            confidence = 0.60
            other_labels.append("lying_static")

    # Log posture transition or fall detection
    prev_label = previous_rows[-1].get("posture_label", "Unknown") if previous_rows else None
    if prev_label and prev_label != posture_label:
        logger.info(f"Frame {row.get('frame', 0)}: Posture transition {prev_label} -> {posture_label}")

    if fall_detected:
        logger.warning(f"Frame {row.get('frame', 0)}: FALL DETECTED! Confidence: {confidence:.2f}")

    # Fix B: update last-confirmed-label tracker
    if posture_label != "Unknown":
        _last_confirmed_label = posture_label
        _frames_since_confirmed = 0

    return {
        "posture_label": posture_label,
        "fall_detected": fall_detected,
        "confidence": round(confidence, 2),
        "other_labels": ",".join(other_labels) if other_labels else "",
    }


def _flatten_pose_row(row: dict, landmark_count: int = LANDMARK_COUNT) -> List[float]:
    pairs = _extract_keypoint_pairs(row)
    flattened = []
    for index in range(landmark_count):
        if index < len(pairs):
            flattened.extend([pairs[index][0], pairs[index][1]])
        else:
            flattened.extend([np.nan, np.nan])
    return flattened


def write_pose_outputs(rows: Sequence[dict], pose_path: Optional[Path] = None, posture_path: Optional[Path] = None):
    pose_path = Path(pose_path or POSE_KEYPOINTS_CSV)
    posture_path = Path(posture_path or POSTURE_OUTPUT_CSV)
    ensure_data_dir(pose_path.parent)
    ensure_data_dir(posture_path.parent)

    keypoint_cols = []
    for i in range(1, LANDMARK_COUNT + 1):
        keypoint_cols.extend([f"x{i}", f"y{i}"])
    pose_columns = ["timestamp", "frame"] + keypoint_cols + ["posture_label", "other_labels"]

    posture_columns = [
        "timestamp", 
        "frame", 
        "posture_label", 
        "fall_detected", 
        "confidence", 
        "other_labels",
        "body_height",
        "torso_angle",
        "hip_height"
    ]

    try:
        pose_file_exists = pose_path.exists()
        with pose_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=pose_columns)
            if not pose_file_exists:
                writer.writeheader()
            for row in rows:
                pose_row = {
                    "timestamp": row.get("timestamp", ""),
                    "frame": row.get("frame", 0),
                    "posture_label": row.get("posture_label", "Unknown"),
                    "other_labels": row.get("other_labels", "")
                }
                keypoints = row.get("keypoints", [])
                for i in range(1, LANDMARK_COUNT + 1):
                    idx_x = (i - 1) * 2
                    idx_y = idx_x + 1
                    pose_row[f"x{i}"] = keypoints[idx_x] if idx_x < len(keypoints) else np.nan
                    pose_row[f"y{i}"] = keypoints[idx_y] if idx_y < len(keypoints) else np.nan
                writer.writerow(pose_row)

        posture_file_exists = posture_path.exists()
        with posture_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=posture_columns)
            if not posture_file_exists:
                writer.writeheader()
            for row in rows:
                posture_row = {
                    "timestamp": row.get("timestamp", ""),
                    "frame": row.get("frame", 0),
                    "posture_label": row.get("posture_label", "Unknown"),
                    "fall_detected": row.get("fall_detected", False),
                    "confidence": row.get("confidence", 0.0),
                    "other_labels": row.get("other_labels", ""),
                    "body_height": row.get("body_height", np.nan),
                    "torso_angle": row.get("torso_angle", np.nan),
                    "hip_height": row.get("hip_height", np.nan)
                }
                writer.writerow(posture_row)
    except (PermissionError, OSError) as e:
        logger.error(f"Permission denied or I/O error writing outputs to CSV: {e}. Please ensure the CSV files are not open in another application.")


def load_existing_rows(path: Optional[Path] = None) -> List[dict]:
    path = Path(path or POSE_KEYPOINTS_CSV)
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path)
    except Exception:
        return []
    rows = []
    for _, row in df.iterrows():
        keypoints = []
        for i in range(1, LANDMARK_COUNT + 1):
            x_val = row.get(f"x{i}")
            y_val = row.get(f"y{i}")
            keypoints.append(float(x_val) if pd.notna(x_val) else np.nan)
            keypoints.append(float(y_val) if pd.notna(y_val) else np.nan)
        
        rows.append({
            "timestamp": row.get("timestamp", ""),
            "frame": int(row.get("frame", 0)) if pd.notna(row.get("frame")) else 0,
            "keypoints": keypoints,
            "posture_label": row.get("posture_label", "Unknown"),
            "other_labels": row.get("other_labels", ""),
        })
    return rows


def append_detection_log(row: dict, result: dict):
    ensure_data_dir(DETECTIONS_LOG.parent)
    try:
        with DETECTIONS_LOG.open("a", encoding="utf-8") as handle:
            handle.write(f"{row.get('timestamp', '')} frame={row.get('frame', '')} posture={result.get('posture_label', 'Unknown')} fall={result.get('fall_detected', False)} confidence={result.get('confidence', 0.0)} labels={result.get('other_labels', '')}\n")
    except (PermissionError, OSError) as e:
        logger.error(f"Permission denied or I/O error writing to detections.log: {e}")
