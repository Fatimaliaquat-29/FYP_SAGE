"""Minimal client for an OpenAI-compatible chat endpoint (llama.cpp's llama-server).

``VLMClient.complete`` never raises for server or network trouble: it returns a
``VLMResult`` whose ``error`` field says what went wrong. That is what lets the
pipeline call it from a background thread without any risk to the frame loop,
and lets the bake-off record a failure and move on.
"""

import time
from dataclasses import dataclass, field

import requests

from .messages import build_messages, build_payload
from .parsing import ParseError, looks_repetitive, parse_answer

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_TIMEOUT_S = 60.0
CONNECT_TIMEOUT_S = 3.0


def normalise_base_url(base_url):
    """Accept http://host:port, .../ or .../v1 and return http://host:port."""
    url = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    return url


@dataclass
class VLMResult:
    task: str
    model: str
    ok: bool = False                 # True only when the answer parsed and validated
    parsed: dict = None
    raw_text: str = None
    error: str = None                # "timeout", "connection", "http 500", "parse: ...", ...
    latency_s: float = None
    finish_reason: str = None
    truncated: bool = False          # stopped by max_tokens
    repetitive: bool = False         # looks like a decoding loop
    usage: dict = field(default_factory=dict)

    def as_dict(self):
        return {
            "task": self.task, "model": self.model, "ok": self.ok, "parsed": self.parsed,
            "raw_text": self.raw_text, "error": self.error,
            "latency_s": None if self.latency_s is None else round(self.latency_s, 3),
            "finish_reason": self.finish_reason, "truncated": self.truncated,
            "repetitive": self.repetitive, "usage": self.usage,
        }


class VLMClient:
    def __init__(self, base_url=DEFAULT_BASE_URL, model="qwen3-vl-4b", timeout_s=DEFAULT_TIMEOUT_S,
                 sampling="qwen_card", json_mode="schema", max_tokens=300, seed=None,
                 max_side=None, session=None):
        self.base_url = normalise_base_url(base_url)
        self.model = model
        self.timeout_s = float(timeout_s)
        self.sampling = sampling
        self.json_mode = json_mode
        self.max_tokens = int(max_tokens)
        self.seed = seed
        self.max_side = max_side
        self._session = session or requests.Session()

    # -- server checks -------------------------------------------------------
    def health(self, timeout_s=5.0):
        """(ok, detail). llama-server answers 200 on /health once the model is loaded."""
        try:
            r = self._session.get(self.base_url + "/health", timeout=timeout_s)
        except requests.RequestException as exc:
            return False, f"{type(exc).__name__}: {exc}"
        return r.status_code == 200, f"http {r.status_code}: {r.text[:200]}"

    def props(self, timeout_s=5.0):
        """llama-server /props (model path, context size, modalities), or None."""
        try:
            r = self._session.get(self.base_url + "/props", timeout=timeout_s)
            if r.status_code == 200:
                return r.json()
        except (requests.RequestException, ValueError):
            pass
        return None

    # -- requests ------------------------------------------------------------
    def build(self, task, frames, timestamps, context=None):
        kwargs = {} if self.max_side is None else {"max_side": self.max_side}
        messages = build_messages(task, frames, timestamps, context=context, **kwargs)
        return build_payload(task, messages, self.model, sampling=self.sampling,
                             json_mode=self.json_mode, max_tokens=self.max_tokens, seed=self.seed)

    def complete(self, task, frames=None, timestamps=None, context=None, payload=None, parser=None):
        """Send one request and parse it. Never raises for network/server/parse failures.

        ``parser`` (optional) replaces the built-in parser for ``task``: a callable
        taking the answer text and returning a dict, raising ParseError when the
        answer cannot be read. Tasks defined outside this package (medication
        review) pass their own payload and parser and reuse everything else here.
        """
        result = VLMResult(task=task, model=self.model)
        try:
            if payload is None:
                payload = self.build(task, frames, timestamps, context=context)
        except Exception as exc:  # bad frames etc. -- still must not escape
            result.error = f"build: {type(exc).__name__}: {exc}"
            return result
        t0 = time.perf_counter()
        try:
            r = self._session.post(self.base_url + "/v1/chat/completions", json=payload,
                                   timeout=(min(CONNECT_TIMEOUT_S, self.timeout_s), self.timeout_s))
        except requests.ConnectTimeout:
            # Must come before Timeout: ConnectTimeout subclasses both. On Windows a
            # closed localhost port surfaces as ConnectTimeout, i.e. "server down",
            # which is not the same as "server too slow".
            result.latency_s = time.perf_counter() - t0
            result.error = "connection: ConnectTimeout"
            return result
        except requests.Timeout:
            result.latency_s = time.perf_counter() - t0
            result.error = "timeout"
            return result
        except requests.RequestException as exc:
            result.latency_s = time.perf_counter() - t0
            result.error = f"connection: {type(exc).__name__}"
            return result
        result.latency_s = time.perf_counter() - t0
        if r.status_code != 200:
            result.error = f"http {r.status_code}: {r.text[:300]}"
            return result
        try:
            body = r.json()
            choice = body["choices"][0]
            text = choice["message"].get("content")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            result.error = f"bad response body: {type(exc).__name__}"
            result.raw_text = r.text[:2000]
            return result
        result.raw_text = text
        result.finish_reason = choice.get("finish_reason")
        result.truncated = result.finish_reason == "length"
        result.repetitive = looks_repetitive(text or "")
        result.usage = body.get("usage") or {}
        try:
            result.parsed = parser(text) if parser is not None else parse_answer(task, text)
            result.ok = True
        except ParseError as exc:
            result.error = f"parse: {exc}"
        except Exception as exc:  # a caller-supplied parser must not break "never raises"
            result.error = f"parse: {type(exc).__name__}: {exc}"
        return result
