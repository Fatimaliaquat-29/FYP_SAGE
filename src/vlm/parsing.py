"""Read a model answer into a validated dict, or say exactly why it could not be read.

Models wrap JSON in code fences, add a sentence before it, emit a <think> block,
or get cut off mid-object. ``extract_json`` copes with the first three; a
truncated object is reported as unparseable, never guessed at.
"""

import json
import re

from .prompts import ACTIVITY_LABELS, TASK_DESCRIBE, TASK_VERIFY, VERDICTS


class ParseError(ValueError):
    """The answer could not be turned into a valid result."""


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _balanced_objects(text):
    """Yield every top-level {...} substring, respecting strings and escapes."""
    depth = 0
    start = None
    in_str = False
    escape = False
    for i, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                yield text[start:i + 1]


def extract_json(text):
    """Return the first JSON object found in ``text`` as a dict."""
    if text is None:
        raise ParseError("empty answer")
    cleaned = _THINK_RE.sub("", str(text)).strip()
    if not cleaned:
        raise ParseError("empty answer")
    candidates = [m.group(1) for m in _FENCE_RE.finditer(cleaned)] + [cleaned]
    for chunk in candidates:
        for obj_text in _balanced_objects(chunk):
            try:
                obj = json.loads(obj_text)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    raise ParseError("no complete JSON object in answer")


def _norm_word(value):
    return re.sub(r"[\s\-]+", "_", str(value).strip().lower())


def _confidence(value):
    try:
        c = float(value)
    except (TypeError, ValueError):
        raise ParseError(f"confidence is not a number: {value!r}")
    if c != c or c < 0 or c > 1:  # NaN or out of range
        raise ParseError(f"confidence out of range 0..1: {value!r}")
    return c


def _description(obj):
    desc = obj.get("description", "")
    if desc is None:
        desc = ""
    return str(desc).strip()[:400]


def parse_verify(text):
    obj = extract_json(text)
    verdict = _norm_word(obj.get("verdict", ""))
    if verdict in ("no", "not_fall", "nofall", "no_falls"):
        verdict = "no_fall"
    if verdict not in VERDICTS:
        raise ParseError(f"verdict not one of {VERDICTS}: {obj.get('verdict')!r}")
    if "confidence" not in obj:
        raise ParseError("missing confidence")
    visible = obj.get("person_visible")
    if not isinstance(visible, bool):
        visible = None
    return {
        "verdict": verdict,
        "confidence": _confidence(obj["confidence"]),
        "person_visible": visible,
        "description": _description(obj),
    }


def parse_describe(text):
    obj = extract_json(text)
    activity = _norm_word(obj.get("activity", ""))
    if activity == "not_visible":
        activity = "not_in_view"
    if activity not in ACTIVITY_LABELS:
        raise ParseError(f"activity not one of {ACTIVITY_LABELS}: {obj.get('activity')!r}")
    return {"activity": activity, "description": _description(obj)}


PARSERS = {TASK_VERIFY: parse_verify, TASK_DESCRIBE: parse_describe}


def parse_answer(task, text):
    """Parse ``text`` for ``task``. Raises ParseError."""
    return PARSERS[task](text)


def looks_repetitive(text, min_unit=8, repeats=4):
    """True when some chunk of >= ``min_unit`` chars repeats back-to-back ``repeats`` times.

    Used to flag the degenerate looping some small VLMs fall into.
    """
    if not text:
        return False
    pattern = re.compile(r"(.{%d,}?)\1{%d,}" % (min_unit, repeats - 1), re.DOTALL)
    return bool(pattern.search(text))
