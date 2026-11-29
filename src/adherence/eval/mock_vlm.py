"""A mock VLM with configurable accuracy, CANNOT_TELL rate, latency and failures.

MOCK. Its answers come from ASSUMED behaviour profiles, not from any model.
Results obtained with it show how the combination policy, the worker and the
frame/crop settings REACT to a VLM that behaves like the profile; they are NOT
evidence of how accurate Qwen3-VL (or any real VLM) is on medication footage.
Real accuracy needs labelled real footage (Toyota Smarthome, our own clips).

How an answer is drawn for one review:
1. Failure modes first: timeout (no answer), garbage text, or a confident
   wrong answer, each with its own probability.
2. Evidence clarity: did any sent frame land on the moment the medicine reached
   the mouth (``coverage``), and is the face/hand region big enough in the sent
   frame (``pixel_factor``, a logistic curve in pixels)? clarity = both.
3. With clear evidence: correct / CANNOT_TELL / wrong by the profile's
   ``clear`` split. Without: the profile's ``unclear`` split (YES / NO / CANNOT_TELL).

``visible_truth`` is what the camera could show: medicine reached the mouth on
camera (a pill brought to the mouth and not swallowed still LOOKS taken).
"""

import json
import math
import random
from dataclasses import dataclass, field

# ASSUMED profiles for the two prompt versions. v2 adds the cue line, names the
# look-alikes and asks for CANNOT_TELL unless the medicine is seen going in;
# the assumption is fewer guesses (and fewer confident wrong answers) at the
# cost of more CANNOT_TELL. These numbers are the whole basis of the comparison.
PROFILES = {
    "med-v1": {"clear": {"correct": 0.85, "cannot_tell": 0.05, "wrong": 0.10},
               "unclear": {"YES": 0.40, "NO": 0.25, "CANNOT_TELL": 0.35},
               "wrong_confident": 0.03},
    "med-v2": {"clear": {"correct": 0.85, "cannot_tell": 0.10, "wrong": 0.05},
               "unclear": {"YES": 0.10, "NO": 0.15, "CANNOT_TELL": 0.75},
               "wrong_confident": 0.01},
}


@dataclass
class MockConfig:
    profile: str = "med-v2"
    p_timeout: float = 0.03
    p_garbage: float = 0.03
    latency_median_s: float = 4.0       # lognormal service time
    latency_sigma: float = 0.5
    timeout_s: float = 45.0
    pixel_half_px: float = 8.0          # object size (px) at which pixel_factor = 0.5
    pixel_slope_px: float = 2.0
    cover_margin_s: float = 0.5         # a frame within this of the intake moment "shows" it
    overrides: dict = field(default_factory=dict)   # replace profile numbers (tests)


def pixel_factor(px, cfg):
    return 1.0 / (1.0 + math.exp(-(px - cfg.pixel_half_px) / cfg.pixel_slope_px))


def coverage(frame_times, intake, episode_span, margin_s):
    """1.0 if a frame shows the evidence the answer depends on, else 0.0.

    Taken on camera: a frame within ``margin_s`` of a moment medicine reached the
    mouth. Not taken: at least two frames inside the episode (enough to see that
    nothing went in).
    """
    if intake:
        return 1.0 if any(a - margin_s <= t <= b + margin_s for t in frame_times for a, b in intake) else 0.0
    if episode_span is None:
        return 0.0
    a, b = episode_span
    return 1.0 if sum(1 for t in frame_times if a - 1.0 <= t <= b + 1.0) >= 2 else 0.0


class MockVLM:
    def __init__(self, cfg=None, seed=0):
        self.cfg = cfg or MockConfig()
        prof = dict(PROFILES[self.cfg.profile])
        prof.update(self.cfg.overrides)
        self.profile = prof
        self.rng = random.Random(seed)

    def latency(self):
        return self.rng.lognormvariate(math.log(self.cfg.latency_median_s), self.cfg.latency_sigma)

    def draw(self, visible_truth, clarity):
        """(status, text, latency_s): status 'ok' | 'timeout'. ``text`` is what the model would return."""
        c, r = self.cfg, self.rng
        lat = self.latency()
        if r.random() < c.p_timeout or lat > c.timeout_s:
            return "timeout", None, c.timeout_s
        if r.random() < c.p_garbage:
            return "ok", r.choice(["Yes, they took it.", "{\"answer\": \"MAYBE\", \"reason\": \"x\"}",
                                   "```json\n{\"answer\":\"YES\"}\n```", ""]), lat
        right = "YES" if visible_truth else "NO"
        wrong = "NO" if visible_truth else "YES"
        if r.random() < self.profile["wrong_confident"]:
            return "ok", json.dumps({"answer": wrong, "reason": "mock: confident but wrong"}), lat
        if r.random() < clarity:
            split = self.profile["clear"]
            u = r.random()
            if u < split["correct"]:
                ans = right
            elif u < split["correct"] + split["cannot_tell"]:
                ans = "CANNOT_TELL"
            else:
                ans = wrong
        else:
            split = self.profile["unclear"]
            u, acc, ans = r.random(), 0.0, "CANNOT_TELL"
            for k in ("YES", "NO", "CANNOT_TELL"):
                acc += split[k]
                if u < acc:
                    ans = k
                    break
        return "ok", json.dumps({"answer": ans, "reason": f"mock ({self.cfg.profile})"}), lat

    def transport(self, sleep=False):
        """A VLMWorker transport. The job's meta must carry 'visible_truth' and 'clarity'
        (set only by the evaluation harness, never by production code)."""
        import time

        def call(job):
            if "visible_truth" not in job.meta:
                return {"ok": False, "error": "mock: no truth in job meta (mock is for evaluation only)"}
            status, text, lat = self.draw(job.meta["visible_truth"], job.meta.get("clarity", 1.0))
            if sleep:
                time.sleep(min(lat, 2.0))
            if status == "timeout":
                return {"ok": False, "error": "timeout", "latency_s": lat}
            try:
                parsed = job.parser(text) if job.parser else json.loads(text)
                return {"ok": True, "parsed": parsed, "raw_text": text, "latency_s": lat}
            except Exception as exc:
                return {"ok": False, "error": f"parse: {exc}", "raw_text": text, "latency_s": lat}
        return call
