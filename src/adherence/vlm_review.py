"""VLM second look for UNCONFIRMED doses only (local llama-server, Qwen3-VL).

Kept separate from ``src/vlm/prompts.py`` on purpose: that module's prompts and
PROMPT_VERSION belong to the fall-verification bake-off, and adding a task there
would change what the bake-off sends. This module reuses only the frame
encoding (``src.vlm.messages``) and the tolerant JSON reader (``src.vlm.parsing``).

Rules:
* Only loopback URLs are accepted (``require_loopback``), so frames can never be
  sent off this machine (Toyota Smarthome licence; real residents' privacy).
* ``review`` never raises: any failure comes back as {"ok": False, "error": ...}.
* The answer is advisory. It is attached to the outcome and shown to the
  caregiver; it never turns an UNCONFIRMED dose into TAKEN by itself.
"""

import time

import requests

from src.vlm.messages import downscale, encode_jpeg, to_data_uri
from src.vlm.parsing import ParseError, extract_json

from .local_only import require_loopback

MED_PROMPT_VERSION = "med-v1"
VERDICTS = ("taken", "not_taken", "uncertain")
FORMS_SEEN = ("tablet", "liquid", "none", "unclear")

SYSTEM_PROMPT = (
    "You are a careful assistant reviewing a home-care camera for an older adult. "
    "You see still frames from a short video, in time order, each labelled with its time "
    "in seconds. Judge only what is visible. Answer with a single JSON object and nothing else."
)


def instruction(form, method, n_expected, reason):
    how = {
        ("tablet", "oral"): f"swallowing {n_expected} tablet(s), usually followed by a drink of water",
        ("liquid", "direct"): "drinking liquid medicine (syrup) straight from its bottle",
        ("liquid", "spoon"): f"pouring syrup into a spoon and taking it ({n_expected} spoonful(s))",
        ("liquid", "cup"): f"pouring syrup into a small cup and drinking it ({n_expected} cup(s))",
    }.get((form, method), "taking their medicine")
    return (
        f"The schedule says the person should be {how}. The automatic check could not confirm it "
        f"(reason: {reason or 'unclear'}).\n"
        "Did the person take their medicine in these frames? Eating food, drinking water on its "
        "own, or only moving the medicine container does NOT count as taking it.\n"
        "Reply with JSON only, exactly these keys:\n"
        '{"verdict": "taken" | "not_taken" | "uncertain", '
        '"confidence": <number from 0 to 1>, '
        '"form_seen": "tablet" | "liquid" | "none" | "unclear", '
        '"description": "<one sentence, with times in seconds>"}'
    )


SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "form_seen": {"type": "string", "enum": list(FORMS_SEEN)},
        "description": {"type": "string", "maxLength": 400},
    },
    "required": ["verdict", "confidence", "form_seen", "description"],
}


def parse_review(text):
    obj = extract_json(text)
    verdict = str(obj.get("verdict", "")).strip().lower().replace(" ", "_").replace("-", "_")
    if verdict not in VERDICTS:
        raise ParseError(f"verdict not one of {VERDICTS}: {obj.get('verdict')!r}")
    try:
        conf = float(obj.get("confidence"))
    except (TypeError, ValueError):
        raise ParseError("confidence is not a number")
    if not 0 <= conf <= 1:
        raise ParseError("confidence out of range")
    form_seen = str(obj.get("form_seen", "unclear")).strip().lower()
    if form_seen not in FORMS_SEEN:
        form_seen = "unclear"
    return {"verdict": verdict, "confidence": conf, "form_seen": form_seen,
            "description": str(obj.get("description") or "")[:400]}


def _pick(frames, timestamps, max_frames):
    if len(frames) <= max_frames:
        return frames, timestamps
    step = (len(frames) - 1) / float(max_frames - 1)
    idx = sorted({round(i * step) for i in range(max_frames)})
    return [frames[i] for i in idx], [timestamps[i] for i in idx]


class MedicationReviewer:
    def __init__(self, cfg, session=None):
        v = cfg.vlm_review
        self.base_url = require_loopback(str(v.base_url).rstrip("/").removesuffix("/v1"), "VLM review")
        self.model = v.model
        self.timeout_s = float(v.timeout_s)
        self.max_frames = int(v.max_frames)
        self.max_side = int(v.max_side)
        self._session = session or requests.Session()

    def build_payload(self, outcome, frames, timestamps):
        frames, timestamps = _pick(frames, timestamps, self.max_frames)
        first = outcome.episodes[0] if outcome.episodes else None
        n_expected = getattr(first, "n_mouth_contacts", 1) or 1
        content = [{"type": "text", "text": f"{len(frames)} frames in time order."}]
        t0 = timestamps[0] if timestamps else 0.0
        for frame, t in zip(frames, timestamps):
            uri = to_data_uri(encode_jpeg(downscale(frame, self.max_side)))
            content.append({"type": "text", "text": f"t={float(t - t0):.1f}s"})
            content.append({"type": "image_url", "image_url": {"url": uri}})
        method = outcome.method if outcome.form == "liquid" else "oral"
        method = {"from_bottle": "direct"}.get(method, method)
        content.append({"type": "text", "text": instruction(outcome.form, method, n_expected, outcome.reason)})
        return {
            "model": self.model, "stream": False, "max_tokens": 300, "temperature": 0.0, "top_k": 1,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "sage_medication_review", "schema": SCHEMA}},
        }

    def review(self, outcome, frames, timestamps):
        """Advisory verdict for one UNCONFIRMED dose. Never raises."""
        result = {"ok": False, "prompt_version": MED_PROMPT_VERSION, "model": self.model}
        if not frames:
            result["error"] = "no frames"
            return result
        try:
            payload = self.build_payload(outcome, frames, timestamps)
        except Exception as exc:  # bad frames must not escape into the monitor
            result["error"] = f"build: {type(exc).__name__}: {exc}"
            return result
        t0 = time.perf_counter()
        try:
            r = self._session.post(self.base_url + "/v1/chat/completions", json=payload,
                                   timeout=(min(3.0, self.timeout_s), self.timeout_s))
        except requests.Timeout:
            result.update(error="timeout", latency_s=time.perf_counter() - t0)
            return result
        except requests.RequestException as exc:
            result.update(error=f"connection: {type(exc).__name__}", latency_s=time.perf_counter() - t0)
            return result
        result["latency_s"] = round(time.perf_counter() - t0, 3)
        if r.status_code != 200:
            result["error"] = f"http {r.status_code}"
            return result
        try:
            text = r.json()["choices"][0]["message"].get("content")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            result["error"] = f"bad response body: {type(exc).__name__}"
            return result
        result["raw_text"] = (text or "")[:2000]
        try:
            result.update(parse_review(text))
            result["ok"] = True
        except ParseError as exc:
            result["error"] = f"parse: {exc}"
        return result
