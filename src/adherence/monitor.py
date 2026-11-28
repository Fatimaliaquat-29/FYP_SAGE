"""AdherenceMonitor: the one object a live loop or an offline clip runner calls.

    monitor = AdherenceMonitor(cfg, schedule, zone=MedicationZone(rect))
    for each frame:
        outcomes = monitor.push(t, landmarks, world=world, frame=frame)
    outcomes += monitor.finalize(t_end)

It runs ALONGSIDE fall detection and never inside it:
* it only reads the pose landmarks the fall pipeline already computed (no
  second MediaPipe pass, no change to the fall code);
* it processes at most ``processing.max_rate_hz`` frames per second and skips
  the rest at almost zero cost;
* the container model runs every ``container_detector.every_s`` seconds on crops;
* VLM review runs on a background thread, so a slow or dead llama-server can
  never stall the frame loop.

Evidence frames for VLM review are kept in memory only, around each container
touch, and are dropped once that dose is decided. Nothing is written to disk.
"""

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from .config import load_config
from .container_detector import box_center, point_near_box
from .contact_detector import ContactDetector
from .decision import decide, decision_time, window_bounds
from .events import UNCONFIRMED, ContainerTouch, MouthContact, Pour
from .pose_features import compute_features
from .zones import MedicationZone, ZoneTracker


def _obs_time(o):
    return o.t if isinstance(o, ContainerTouch) else o.t_start


class EvidenceClips:
    """Low-rate, downscaled frames around each container touch (memory only)."""

    def __init__(self, fps, before_s, after_s, max_side, max_clips=6):
        self.period = 1.0 / max(fps, 1e-6)
        self.before_s = before_s
        self.after_s = after_s
        self.max_side = max_side
        self.max_clips = max_clips
        self._recent = deque()          # (t, frame) rolling, last before_s
        self._clips = []                # dicts: touch_t, until, frames
        self._last_t = None

    def _small(self, frame):
        from src.vlm.messages import downscale
        return downscale(frame, self.max_side)

    def add_frame(self, t, frame):
        if frame is None or (self._last_t is not None and t - self._last_t < self.period):
            return
        self._last_t = t
        small = self._small(frame)
        self._recent.append((t, small))
        while self._recent and self._recent[0][0] < t - self.before_s:
            self._recent.popleft()
        for clip in self._clips:
            if t <= clip["until"]:
                clip["frames"].append((t, small))

    def on_touch(self, t):
        if any(c["touch_t"] - 1.0 <= t <= c["until"] for c in self._clips):
            return
        self._clips.append({"touch_t": t, "until": t + self.after_s, "frames": list(self._recent)})
        if len(self._clips) > self.max_clips:
            self._clips.pop(0)

    def frames_between(self, t0, t1):
        out = []
        for clip in self._clips:
            out.extend((t, f) for t, f in clip["frames"] if t0 <= t <= t1)
        return sorted(out, key=lambda x: x[0])

    def drop_before(self, t):
        self._clips = [c for c in self._clips if c["until"] >= t]


class AdherenceMonitor:
    def __init__(self, cfg=None, schedule=(), zone=None, container_detector=None, reviewer=None,
                 on_outcome=None, on_review=None):
        self.cfg = cfg or load_config()
        self.schedule = sorted(schedule, key=lambda d: d.due_t)
        self.pending = list(self.schedule)
        if zone is None and self.cfg.zone.rect is not None:
            zone = MedicationZone(self.cfg.zone.rect)
        self.zone = zone
        self.zone_tracker = ZoneTracker(zone, self.cfg) if zone else None
        self.contacts = ContactDetector(self.cfg)
        self.detector = container_detector
        self.reviewer = reviewer
        self.on_outcome = on_outcome
        self.on_review = on_review
        self.observations = []
        self.visibility = deque()
        self.outcomes = []
        self._last_proc_t = None
        self._last_det_t = None
        self._latest_dets = []
        self._det_touch_last = {}
        self.proc_times_ms = deque(maxlen=5000)
        vr = self.cfg.vlm_review
        self.clips = EvidenceClips(vr.clip_fps, before_s=30.0, after_s=vr.clip_buffer_s,
                                   max_side=vr.max_side) if reviewer is not None else None
        self._pool = ThreadPoolExecutor(max_workers=1) if reviewer is not None else None

    # -- per frame --------------------------------------------------------------
    def push(self, t, landmarks, world=None, frame=None, frame_size=None):
        """Process one frame (or skip it if within the rate cap). Returns new DoseOutcomes."""
        if self.clips is not None and frame is not None:
            self.clips.add_frame(t, frame)
        period = 1.0 / self.cfg.processing.max_rate_hz
        if self._last_proc_t is not None and t - self._last_proc_t < period - 1e-9:
            return []
        self._last_proc_t = t
        t_start = time.perf_counter()

        if frame_size is None:
            frame_size = ((frame.shape[1], frame.shape[0]) if frame is not None
                          else (self.cfg.camera.frame_width, self.cfg.camera.frame_height))
        fw, fh = frame_size
        feats = compute_features(t, landmarks, fw, fh, self.cfg, world=world)
        self.visibility.append((t, feats.person_visible))

        new_obs = []
        vessels, face_d = self._run_detector(t, frame, feats, new_obs)
        new_obs.extend(self.contacts.update(feats, vessels_at_hand=vessels, face_object_d=face_d))
        if self.zone_tracker is not None:
            new_obs.extend(self.zone_tracker.update(feats))
        self._add(new_obs)

        outcomes = self._decide_due(t)
        self.proc_times_ms.append((time.perf_counter() - t_start) * 1000.0)
        return outcomes

    def _add(self, new_obs):
        for o in new_obs:
            self.observations.append(o)
            if isinstance(o, ContainerTouch) and self.clips is not None:
                self.clips.on_touch(o.t)

    def _run_detector(self, t, frame, feats, new_obs):
        """Container model every few seconds on crops; returns (vessels at hand, face-object dist)."""
        if self.detector is None or frame is None or not self.cfg.container_detector.enabled:
            return (), None
        if self._last_det_t is None or t - self._last_det_t >= self.cfg.container_detector.every_s:
            self._last_det_t = t
            centers = list(feats.hand_px.values())
            if self.zone is not None:
                x0, y0, x1, y1 = self.zone.to_pixels(frame.shape[1], frame.shape[0])
                centers.append(((x0 + x1) / 2.0, (y0 + y1) / 2.0))
            if feats.mouth_px is not None:
                centers.append(feats.mouth_px)
            self._latest_dets = self.detector.detect(frame, centers or None)
        roles = self.detector.classes
        vessels = set()
        for d in self._latest_dets:
            for side, hp in feats.hand_px.items():
                if not point_near_box(hp, d["bbox"]):
                    continue
                if d["class"] in roles["drink_vessel"] or d["class"] in roles["medicine_container"]:
                    vessels.add(d["class"])
                if d["class"] in roles["medicine_container"]:
                    last = self._det_touch_last.get(d["class"])
                    if last is None or t - last > 10.0:
                        self._det_touch_last[d["class"]] = t
                        new_obs.append(ContainerTouch(t=t, hand=side, source="detector",
                                                      container=d["class"]))
        face_d = None
        if self.cfg.fallback.face_object_contact and feats.mouth_px and feats.scale_px:
            for d in self._latest_dets:
                if d["class"] in roles["drink_vessel"] or d["class"] in roles["medicine_container"]:
                    cx, cy = box_center(d["bbox"])
                    dist = ((cx - feats.mouth_px[0]) ** 2 + (cy - feats.mouth_px[1]) ** 2) ** 0.5
                    dist /= feats.scale_px
                    if dist <= self.cfg.fallback.face_object_distance:
                        face_d = 0.0 if face_d is None else face_d
        return vessels, face_d

    # -- decisions --------------------------------------------------------------
    def _decide_due(self, now, force=False):
        out = []
        for dose in list(self.pending):
            if force or now >= decision_time(dose, self.cfg):
                outcome = decide(dose, self.observations, list(self.visibility), self.cfg)
                self.pending.remove(dose)
                self.outcomes.append(outcome)
                out.append(outcome)
                if self.on_outcome:
                    self.on_outcome(outcome)
                if outcome.outcome == UNCONFIRMED and self.reviewer is not None:
                    self._submit_review(outcome)
        if out:
            self._prune()
        return out

    def _submit_review(self, outcome):
        frames = self.clips.frames_between(outcome.window_start, outcome.window_end + 3600) if self.clips else []
        if not frames:
            outcome.vlm = {"ok": False, "error": "no evidence frames in memory"}
            return

        def work():
            result = self.reviewer.review(outcome, [f for _, f in frames], [t for t, _ in frames])
            outcome.vlm = result
            if self.on_review:
                self.on_review(outcome)
            return result

        self._pool.submit(work)

    def _prune(self):
        """Drop observations, visibility and clips nothing pending can still need."""
        if self.pending:
            keep_from = min(window_bounds(d, self.cfg)[0] for d in self.pending) - self.cfg.sequence.meal_window_s
        else:
            keep_from = self._last_proc_t or 0.0
        self.observations = [o for o in self.observations if _obs_time(o) >= keep_from]
        while self.visibility and self.visibility[0][0] < keep_from:
            self.visibility.popleft()
        if self.clips is not None:
            self.clips.drop_before(keep_from)

    def finalize(self, t_end):
        """End of clip/session: close open contacts/pours and decide every remaining dose."""
        tail = self.contacts.flush()
        if self.zone_tracker is not None:
            tail += self.zone_tracker.flush()
        self._add(tail)
        return self._decide_due(t_end, force=True)

    def wait_for_reviews(self, timeout_s=None):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = ThreadPoolExecutor(max_workers=1)

    def timing_summary(self):
        vals = sorted(self.proc_times_ms)
        if not vals:
            return {}
        p95 = vals[min(len(vals) - 1, int(0.95 * (len(vals) - 1) + 0.5))]
        return {"n": len(vals), "mean_ms": sum(vals) / len(vals), "p95_ms": p95, "max_ms": vals[-1]}
