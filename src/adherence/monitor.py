"""AdherenceMonitor: the one object a live loop or an offline clip runner calls.

    monitor = AdherenceMonitor(cfg, schedule, zone=MedicationZone(rect), on_outcome=sink.send)
    for each frame:
        monitor.push(t, landmarks, world=world, frame=frame)
    monitor.finalize(t_end)

It runs ALONGSIDE fall detection and never inside it:
* it only reads the pose landmarks the fall pipeline already computed (no
  second MediaPipe pass, no change to the fall code);
* it processes at most ``processing.max_rate_hz`` frames per second;
* the container model runs every ``container_detector.every_s`` seconds on crops;
* VLM reviews are only QUEUED here (shared VLMWorker thread; fall verification
  has priority there). ``push`` never waits for the VLM.

Outcomes: when a dose window closes the rules decide. If the rule outcome is one
the VLM reviews (vlm_review.review_outcomes) and the VLM is enabled, the final
outcome is emitted later, from the worker thread, once the VLM answers, fails,
times out or the review is refused; combine.py applies the agreed policy and
the outcome carries an audit record. Otherwise the rule outcome is final at once.
``push``/``finalize`` return only the outcomes finalised synchronously; every
final outcome goes to ``on_outcome`` and ``final_outcomes``.

Evidence frames for the VLM are full-resolution crops around the upper body and
the medication zone, downscaled, kept in memory around each container touch,
and released once that dose is decided. Nothing is written to disk.
"""

import math
import threading
import time
from collections import deque
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor

from .combine import audit_record, combine, validate_policy, wants_review
from .config import load_config
from .container_detector import box_center, point_near_box
from .contact_detector import ContactDetector
from .decision import decide, decision_time, window_bounds
from .events import Approach, ContainerTouch
from .pose_features import compute_features
from .vlm_review import episode_span, select_frames, touch_seen
from .zones import MedicationZone, ZoneTracker


def _obs_time(o):
    return o.t if isinstance(o, ContainerTouch) else o.t_start


def crop_box(points, zone_px, frame_w, frame_h, pad_frac, min_px):
    """Square-ish box around the upper-body points and the medication zone, in pixels."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    if zone_px is not None:
        xs += [zone_px[0], zone_px[2]]
        ys += [zone_px[1], zone_px[3]]
    if not xs:
        return 0, 0, frame_w, frame_h
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = x1 - x0, y1 - y0
    side = max(w, h) * (1 + 2 * pad_frac)
    side = min(max(side, min_px), max(frame_w, frame_h))
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    bw, bh = min(side, frame_w), min(side, frame_h)
    bx0 = int(min(max(0, cx - bw / 2), frame_w - bw))
    by0 = int(min(max(0, cy - bh / 2), frame_h - bh))
    return bx0, by0, int(bx0 + bw), int(by0 + bh)


class EvidenceClips:
    """Low-rate, downscaled crops around each container touch (memory only)."""

    def __init__(self, fps, before_s, after_s, max_side, max_clips=6):
        self.period = 1.0 / max(fps, 1e-6)
        self.before_s = before_s
        self.after_s = after_s
        self.max_side = max_side
        self.max_clips = max_clips
        self._recent = deque()          # (t, crop) rolling, last before_s
        self._clips = []                # dicts: touch_t, until, frames
        self._last_t = None
        self.lock = threading.Lock()

    def add_frame(self, t, frame, box=None):
        if frame is None or (self._last_t is not None and t - self._last_t < self.period):
            return
        from src.vlm.messages import downscale
        self._last_t = t
        img = frame if box is None else frame[box[1]:box[3], box[0]:box[2]]
        small = downscale(img, self.max_side).copy()   # copy: never keep a view into the full frame
        with self.lock:
            self._recent.append((t, small))
            while self._recent and self._recent[0][0] < t - self.before_s:
                self._recent.popleft()
            for clip in self._clips:
                if t <= clip["until"]:
                    clip["frames"].append((t, small))

    def on_touch(self, t):
        with self.lock:
            if any(c["touch_t"] - 1.0 <= t <= c["until"] for c in self._clips):
                return
            self._clips.append({"touch_t": t, "until": t + self.after_s, "frames": list(self._recent)})
            if len(self._clips) > self.max_clips:
                self._clips.pop(0)

    def frames_between(self, t0, t1):
        with self.lock:
            seen, out = set(), []
            for clip in self._clips:
                for t, f in clip["frames"]:
                    if t0 <= t <= t1 and t not in seen:
                        seen.add(t)
                        out.append((t, f))
        return sorted(out, key=lambda x: x[0])

    def drop_clips_touched_between(self, t0, t1):
        with self.lock:
            self._clips = [c for c in self._clips if not (t0 <= c["touch_t"] <= t1)]

    def drop_before(self, t):
        with self.lock:
            self._clips = [c for c in self._clips if c["until"] >= t]

    def frame_count(self):
        with self.lock:
            return sum(len(c["frames"]) for c in self._clips) + len(self._recent)


class AdherenceMonitor:
    def __init__(self, cfg=None, schedule=(), zone=None, container_detector=None, reviewer=None,
                 on_outcome=None):
        self.cfg = cfg or load_config()
        validate_policy(self.cfg)
        self.schedule = sorted(schedule, key=lambda d: d.due_t)
        self.pending = list(self.schedule)
        if zone is None and self.cfg.zone.rect is not None:
            zone = MedicationZone(self.cfg.zone.rect)
        self.zone = zone
        self.zone_tracker = ZoneTracker(zone, self.cfg) if zone else None
        self.contacts = ContactDetector(self.cfg)
        self.detector = container_detector
        self.reviewer = reviewer if (reviewer is not None and self.cfg.vlm_review.enabled) else None
        self.on_outcome = on_outcome
        self.observations = []
        self.visibility = deque()
        self.outcomes = []              # rule decisions, in order
        self.final_outcomes = []        # what was emitted (after the VLM step, if any)
        self.sink_errors = 0
        self._lock = threading.Lock()
        self._reviews = []              # worker jobs not yet finished
        self._sink_futures = []
        self._sink_pool = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="adherence-sink")
                           if self.reviewer is not None else None)
        self._last_proc_t = None
        self._last_det_t = None
        self._latest_dets = []
        self._det_touch_last = {}
        self.proc_times_ms = deque(maxlen=5000)
        pc = self.cfg.sequence.get("pill_path_check") if hasattr(self.cfg.sequence, "get") else None
        self._path_check = bool(pc and pc.get("enabled"))
        self._hand_hist = deque()       # (t, side -> hand px, side -> in spot); pill-path check only
        vr = self.cfg.vlm_review
        self.clips = (EvidenceClips(vr.clip_fps, before_s=vr.clip_before_s, after_s=vr.clip_after_s,
                                    max_side=vr.max_side) if self.reviewer is not None else None)

    # -- per frame --------------------------------------------------------------
    def push(self, t, landmarks, world=None, frame=None, frame_size=None):
        """Process one frame (or skip it if within the rate cap). Returns outcomes finalised now."""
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
        if self.clips is not None and frame is not None:
            self.clips.add_frame(t, frame, self._crop_for(feats, fw, fh))

        new_obs = []
        vessels, face_d = self._run_detector(t, frame, feats, new_obs)
        if self._path_check:
            self._note_hands(feats)
        new_obs.extend(self._with_approach(
            self.contacts.update(feats, vessels_at_hand=vessels, face_object_d=face_d)))
        if self.zone_tracker is not None:
            new_obs.extend(self.zone_tracker.update(feats))
        self._add(new_obs)

        outcomes = self._decide_due(t)
        self.proc_times_ms.append((time.perf_counter() - t_start) * 1000.0)
        return outcomes

    def _crop_for(self, feats, fw, fh):
        vr = self.cfg.vlm_review
        if vr.crop == "full_frame":
            return None
        zone_px = self.zone.to_pixels(fw, fh) if self.zone is not None else None
        return crop_box(feats.upper_body_px, zone_px, fw, fh, vr.crop_pad_frac, vr.crop_min_px)

    # -- pill-path check (PROVISIONAL; only when sequence.pill_path_check.enabled) ----------------
    def _note_hands(self, feats):
        inside = {s: bool(self.zone is not None and self.zone.contains(feats.hand_norm.get(s))) for s in feats.hand_px}
        self._hand_hist.append((feats.t, dict(feats.hand_px), inside))
        keep = float(self.cfg.sequence.pill_path_check.lookback_s) + 30.0
        while self._hand_hist and self._hand_hist[0][0] < feats.t - keep:
            self._hand_hist.popleft()

    def _with_approach(self, contacts):
        if not self._path_check or not contacts:
            return contacts
        return [replace(c, approach=self._approach(c)) for c in contacts]

    def _approach(self, contact):
        """How directly the hand went from the medicine spot to the mouth before this contact."""
        lookback = float(self.cfg.sequence.pill_path_check.lookback_s)
        sides = [contact.hand] if contact.hand in ("left", "right") else ["left", "right"]
        best = None
        for side in sides:
            pts = [(t, h[side], z.get(side, False)) for t, h, z in self._hand_hist
                   if side in h and contact.t_start - lookback <= t <= contact.t_start + 1e-6]
            last_in = [i for i, (_, _, inside) in enumerate(pts) if inside]
            if not last_in:
                continue
            seg = pts[last_in[-1]:]
            path = sum(math.dist(seg[k][1], seg[k + 1][1]) for k in range(len(seg) - 1))
            straight = math.dist(seg[0][1], seg[-1][1])
            a = Approach(from_zone=True, straightness=(straight / path) if path > 1e-9 else 1.0,
                         travel_s=seg[-1][0] - seg[0][0])
            if best is None or a.travel_s < best.travel_s:
                best = a
        return best or Approach(from_zone=False)

    def add_observations(self, observations):
        """Insert events from outside the camera path (evaluation only, e.g. an assumed container
        touch when a dataset has no marked medicine spot). Never used by the live pipeline."""
        with self._lock:
            self._add(list(observations))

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
                    if dist / feats.scale_px <= self.cfg.fallback.face_object_distance:
                        face_d = 0.0
        return vessels, face_d

    # -- decisions --------------------------------------------------------------
    def _decide_due(self, now, force=False):
        out, decided = [], False
        for dose in list(self.pending):
            if force or now >= decision_time(dose, self.cfg):
                decided = True
                outcome = decide(dose, self.observations, list(self.visibility), self.cfg)
                self.pending.remove(dose)
                self.outcomes.append(outcome)
                if self._maybe_review(outcome, dose):
                    continue
                outcome.audit = audit_record(outcome)
                self._emit(outcome)
                out.append(outcome)
        if decided:
            self._prune()
        return out

    def _maybe_review(self, outcome, dose):
        """Queue a VLM review if the policy wants one. True = the final outcome comes later."""
        if self.reviewer is None or not wants_review(outcome.outcome, self.cfg):
            return False
        vr = self.cfg.vlm_review
        span = episode_span(outcome) or (outcome.window_start, outcome.window_end)
        pool = self.clips.frames_between(span[0] - vr.clip_before_s, span[1] + vr.clip_before_s)
        frames, times = select_frames([f for _, f in pool], [t for t, _ in pool], span[0], span[1], vr.n_frames)
        _, _, late_end = window_bounds(dose, self.cfg)
        self.clips.drop_clips_touched_between(outcome.window_start - vr.clip_before_s, late_end)  # released
        touch = touch_seen(outcome)
        touch_after = touch and min(e.t_touch for e in outcome.episodes) > outcome.window_end
        rule_outcome = outcome.outcome

        def on_done(answer, reason, error, info):
            final, row = combine(rule_outcome, answer, touch, self.cfg, touch_after_window=touch_after)
            outcome.audit = audit_record(outcome, answer, reason, error, {**info, "touch_seen": touch},
                                         final, row)
            outcome.vlm = {"answer": answer, "reason": reason, "error": error, "status": info.get("status")}
            outcome.outcome = final
            # Called on the shared VLM worker thread: hand the (possibly slow, networked)
            # sink call to our own thread so fall verification is never kept waiting.
            fut = self._sink_pool.submit(self._emit, outcome)
            with self._lock:
                self._sink_futures = [f for f in self._sink_futures if not f.done()] + [fut]

        job = self.reviewer.request(outcome, frames, times, on_done)
        if job is not None:
            with self._lock:
                self._reviews = [j for j in self._reviews if not j.finished] + [job]
        return True

    def _emit(self, outcome):
        with self._lock:
            self.final_outcomes.append(outcome)
        if self.on_outcome:
            try:
                self.on_outcome(outcome)
            except Exception:  # a broken sink must not stop adherence or fall detection
                self.sink_errors += 1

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
        tail = self._with_approach(self.contacts.flush())
        if self.zone_tracker is not None:
            tail += self.zone_tracker.flush()
        self._add(tail)
        return self._decide_due(t_end, force=True)

    def pending_reviews(self):
        with self._lock:
            return sum(1 for j in self._reviews if not j.finished)

    def wait_for_reviews(self, timeout_s=None):
        """Block until queued reviews finish (offline tools and tests; never called by push)."""
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._lock:
            jobs = list(self._reviews)
        for job in jobs:
            left = None if deadline is None else max(0.0, deadline - time.monotonic())
            job.wait(left)
        with self._lock:
            futures = list(self._sink_futures)
        for fut in futures:
            left = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                fut.result(left)
            except Exception:
                pass
        return self.pending_reviews() == 0 and all(f.done() for f in futures)

    def timing_summary(self):
        vals = sorted(self.proc_times_ms)
        if not vals:
            return {}
        p95 = vals[min(len(vals) - 1, int(0.95 * (len(vals) - 1) + 0.5))]
        return {"n": len(vals), "mean_ms": sum(vals) / len(vals), "p95_ms": p95, "max_ms": vals[-1]}
