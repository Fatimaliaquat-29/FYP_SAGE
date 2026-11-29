"""VLM second look at a dose: fixed question, fixed answers (YES / NO / CANNOT_TELL).

* The prompt text lives in a versioned YAML file (configs/vlm_prompts/), not in
  code; ``vlm_review.prompt_file`` picks the version. Each review records the
  prompt version it used.
* The request carries 4-8 time-ordered frames (full-resolution crops around the
  upper body and the medication zone, downscaled; in memory only), the dose
  form, the window time, the gap between frames and the cues the rules saw or
  missed ("container touch seen, drink not seen").
* Transport, sampling presets and frame encoding are reused from the merged VLM
  branch (src/vlm: VLMClient, messages, parsing). Requests go through the shared
  single-slot VLMWorker, where fall verification always has priority.
* Only loopback servers are accepted (local_only.require_loopback): frames never
  leave this machine.
* Parsing is strict. The answer must be exactly one JSON object with exactly the
  keys "answer" and "reason", and answer one of YES / NO / CANNOT_TELL. Anything
  else, and any error, timeout, rejection or dropped job, reads as CANNOT_TELL.
"""

import json
from pathlib import Path

from src.vlm.client import DEFAULT_BASE_URL, VLMClient, normalise_base_url
from src.vlm.messages import build_payload, downscale, encode_jpeg, to_data_uri
from src.vlm.parsing import ParseError
from src.vlm.worker import VLMWorker, client_transport

from .config import REPO_ROOT, load_yaml
from .events import ContainerTouch, MouthContact, Pour, KIND_DRINK
from .local_only import require_loopback

TASK = "medication_review"
YES, NO, CANNOT_TELL = "YES", "NO", "CANNOT_TELL"
ANSWERS = (YES, NO, CANNOT_TELL)
FORM_KEYS = ("tablet/oral", "liquid/direct", "liquid/spoon", "liquid/cup")
FORM_TEXT = {
    "tablet/oral": "{n} tablet(s), usually followed by a drink of water",
    "liquid/direct": "syrup taken straight from the bottle",
    "liquid/spoon": "syrup taken with a spoon ({n} spoonful(s))",
    "liquid/cup": "syrup taken with a small measuring cup ({n} cup(s))",
}
_METHOD_FROM_LABEL = {"from_bottle": "direct", "spoon": "spoon", "cup": "cup", "tablet": "oral"}


# --- prompt file ---------------------------------------------------------------

def load_prompt(path):
    p = Path(path)
    p = p if p.is_absolute() else REPO_ROOT / p
    data = load_yaml(p)
    for key in ("version", "system", "questions", "context", "answer_format"):
        if not data.get(key):
            raise ValueError(f"{p.name}: missing {key!r}")
    if tuple(data.get("answers", ())) != ANSWERS:
        raise ValueError(f"{p.name}: answers must be exactly {list(ANSWERS)}")
    missing = [k for k in FORM_KEYS if k not in data["questions"]]
    if missing:
        raise ValueError(f"{p.name}: no question for {missing}")
    data.setdefault("max_reason_chars", 200)
    return data


def schema(max_reason_chars=200):
    return {
        "type": "object",
        "properties": {"answer": {"type": "string", "enum": list(ANSWERS)},
                       "reason": {"type": "string", "maxLength": int(max_reason_chars)}},
        "required": ["answer", "reason"],
        "additionalProperties": False,
    }


# --- strict answer reading -------------------------------------------------------

def make_parser(max_reason_chars=200):
    """Parser for VLMClient.complete: returns {"answer", "reason"} or raises ParseError."""
    def parse(text):
        if text is None:
            raise ParseError("empty answer")
        body = str(text).strip()
        if not (body.startswith("{") and body.endswith("}")):
            raise ParseError("answer is not a single bare JSON object")
        try:
            obj = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ParseError(f"invalid JSON: {exc.msg}") from None
        if not isinstance(obj, dict) or set(obj) != {"answer", "reason"}:
            raise ParseError(f"keys must be exactly answer, reason; got {sorted(obj) if isinstance(obj, dict) else obj!r}")
        answer, reason = obj["answer"], obj["reason"]
        if answer not in ANSWERS:
            raise ParseError(f"answer {answer!r} not one of {ANSWERS}")
        if not isinstance(reason, str):
            raise ParseError("reason is not text")
        reason = " ".join(reason.split())          # one line
        if len(reason) > max_reason_chars:
            raise ParseError(f"reason longer than {max_reason_chars} characters")
        return {"answer": answer, "reason": reason}
    return parse


def interpret(result):
    """Worker result -> (answer, reason, error). Every failure becomes CANNOT_TELL."""
    if not result:
        return CANNOT_TELL, "", "no result"
    if result.get("ok") and isinstance(result.get("parsed"), dict):
        parsed = result["parsed"]
        if parsed.get("answer") in ANSWERS:
            return parsed["answer"], parsed.get("reason", ""), None
    return CANNOT_TELL, "", result.get("error") or f"status {result.get('status')}"


# --- what the rules saw ----------------------------------------------------------------

def _form_key(outcome):
    method = outcome.method if outcome.form == "liquid" else "tablet"
    return f"{outcome.form}/{_METHOD_FROM_LABEL.get(method, method)}"


def touch_seen(outcome):
    return any(isinstance(o, ContainerTouch) for ep in outcome.episodes for o in getattr(ep, "evidence", []))


def cue_summary(outcome):
    """(seen, missed) cue names for the prompt, from the episodes' evidence."""
    ev = [o for ep in outcome.episodes for o in getattr(ep, "evidence", [])]
    touch = any(isinstance(o, ContainerTouch) for o in ev)
    pour = any(isinstance(o, Pour) for o in ev)
    contacts = [o for o in ev if isinstance(o, MouthContact)]
    drink = any(o.kind == KIND_DRINK for o in contacts) or any(getattr(ep, "has_drink", False)
                                                               for ep in outcome.episodes)
    key = _form_key(outcome)
    cues = [("medicine container touched", touch)]
    if key == "tablet/oral":
        cues += [("hand to mouth with a pill", bool([c for c in contacts if c.kind != KIND_DRINK])),
                 ("drink of water", drink)]
    elif key == "liquid/direct":
        cues += [("bottle at the mouth", bool(contacts))]
    else:
        cues += [("pouring", pour), ("spoon or cup to the mouth", bool(contacts))]
    seen = [name for name, ok in cues if ok]
    missed = [name for name, ok in cues if not ok]
    return seen, missed


def episode_span(outcome):
    if not outcome.episodes:
        return None
    return min(e.t_touch for e in outcome.episodes), max(e.t_end for e in outcome.episodes)


def select_frames(frames, times, t0, t1, n, pad_s=5.0):
    """Up to ``n`` time-ordered frames spread over [t0 - pad, t1 + pad]."""
    # Sort by time only: comparing two image arrays (equal timestamps) would raise.
    pairs = sorted(((t, f) for t, f in zip(times, frames) if t0 - pad_s <= t <= t1 + pad_s), key=lambda x: x[0])
    if len(pairs) <= n:
        return [f for _, f in pairs], [t for t, _ in pairs]
    step = (len(pairs) - 1) / float(n - 1)
    idx = sorted({round(i * step) for i in range(n)})
    return [pairs[i][1] for i in idx], [pairs[i][0] for i in idx]


def clip_time(t):
    t = max(0.0, float(t))
    return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}"


class MedicationReviewer:
    """Builds medication review requests and sends them through the shared VLMWorker."""

    def __init__(self, cfg, worker=None, client=None, time_label=clip_time):
        v = cfg.vlm_review
        n = int(v.n_frames)
        if not 4 <= n <= 8:
            raise ValueError("vlm_review.n_frames must be 4-8")
        self.n_frames = n
        self.max_side = int(v.max_side)
        self.prompt = load_prompt(v.prompt_file)
        self.parser = make_parser(self.prompt["max_reason_chars"])
        self.time_label = time_label
        self.sampling = v.sampling
        base_url = normalise_base_url(v.base_url or DEFAULT_BASE_URL)
        require_loopback(base_url, "VLM review")
        self.client = client or VLMClient(base_url=base_url, model=v.model or "qwen3-vl-4b",
                                          timeout_s=float(v.timeout_s), sampling=v.sampling,
                                          json_mode="off", max_tokens=int(v.max_tokens))
        if worker is None:
            worker = VLMWorker(client_transport(self.client), adherence_per_hour=v.max_reviews_per_hour,
                               adherence_queue_max=v.queue_max, adherence_max_wait_s=v.max_wait_s,
                               fall_cooldown_s=v.fall_cooldown_s)
        self.worker = worker

    @property
    def version(self):
        return self.prompt["version"]

    def build_payload(self, outcome, frames, times):
        key = _form_key(outcome)
        n = max([e.n_mouth_contacts for e in outcome.episodes] + [1]) if outcome.episodes else 1
        seen, missed = cue_summary(outcome)
        gap = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else 0.0
        fill = dict(n=n, n_frames=len(frames), gap_s=f"{gap:.0f}",
                    window=f"the dose window {self.time_label(outcome.window_start)}-{self.time_label(outcome.window_end)}",
                    form_text=FORM_TEXT[key].format(n=n),
                    cues_seen=", ".join(seen) or "nothing", cues_missed=", ".join(missed) or "nothing")
        content = [{"type": "text", "text": self.prompt["context"].format(**fill)}]
        t0 = times[0] if times else 0.0
        for frame, t in zip(frames, times):
            content.append({"type": "text", "text": f"t={float(t - t0):.1f}s"})
            content.append({"type": "image_url",
                            "image_url": {"url": to_data_uri(encode_jpeg(downscale(frame, self.max_side)))}})
        content.append({"type": "text", "text": self.prompt["questions"][key].format(n=n)})
        content.append({"type": "text", "text": self.prompt["answer_format"]})
        messages = [{"role": "system", "content": self.prompt["system"]}, {"role": "user", "content": content}]
        payload = build_payload(TASK, messages, self.client.model, sampling=self.sampling, json_mode="off",
                                max_tokens=self.client.max_tokens)
        payload["response_format"] = {"type": "json_schema",
                                      "json_schema": {"name": "sage_medication_review",
                                                      "schema": schema(self.prompt["max_reason_chars"])}}
        return payload, {"n_frames": len(frames), "frame_gap_s": round(gap, 2), "cues_seen": seen,
                         "cues_missed": missed, "prompt_version": self.version}

    def request(self, outcome, frames, times, on_done, meta=None):
        """Queue a review. ``on_done(answer, reason, error, info)`` is always called exactly once."""
        info = {"prompt_version": self.version}
        try:
            if not frames:
                raise ValueError("no evidence frames in memory")
            payload, info = self.build_payload(outcome, frames, times)
        except Exception as exc:  # bad frames must never escape into the monitor
            on_done(CANNOT_TELL, "", f"build: {type(exc).__name__}: {exc}", {**info, "status": "not_sent"})
            return None

        def done(job):
            answer, reason, error = interpret(job.result)
            on_done(answer, reason, error, {**info, "status": job.result.get("status"),
                                            "queue_wait_s": job.result.get("queue_wait_s"),
                                            "latency_s": job.result.get("latency_s")})

        return self.worker.submit_adherence(TASK, payload, parser=self.parser, callback=done,
                                            meta=dict(meta or {}, dose_id=outcome.dose_id))
