"""A scripted stand-in for llama-server, for TESTS ONLY.

Speaks just enough of the API (/health, /props, /v1/chat/completions) to exercise
the client, the bake-off and the pipeline verifier without a GPU. Results obtained
against this server say nothing about the real model.

    with FakeVLMServer() as srv:                       # default: valid answers
        client = VLMClient(base_url=srv.url)
    with FakeVLMServer(responder=lambda payload: (500, "boom", 0.0)) as srv: ...

A responder takes the request JSON and returns (status, body, delay_seconds);
body is a dict (sent as JSON), a str (sent as-is) or None (connection dropped).
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .prompts import DESCRIBE_INSTRUCTION, VERIFY_INSTRUCTION


def task_of(payload):
    """'verify' / 'describe' / None, read from the instruction text in the request."""
    for msg in payload.get("messages", []):
        content = msg.get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
        for part in parts:
            text = part.get("text") or ""
            if text == VERIFY_INSTRUCTION:
                return "verify"
            if text == DESCRIBE_INSTRUCTION:
                return "describe"
    return None


def chat_body(text, finish_reason="stop"):
    return {
        "choices": [{"index": 0, "finish_reason": finish_reason,
                     "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }


def default_responder(payload):
    task = task_of(payload)
    if task == "verify":
        text = json.dumps({"verdict": "no_fall", "confidence": 0.9, "person_visible": True,
                           "description": "fake: person standing"})
    else:
        text = json.dumps({"activity": "standing", "description": "fake: person standing"})
    return 200, chat_body(text), 0.0


class FakeVLMServer:
    def __init__(self, responder=None, healthy=True, props=None):
        self.responder = responder or default_responder
        self.healthy = healthy
        self.props = props if props is not None else {"model_path": "fake-model.gguf"}
        self.requests = []
        self._lock = threading.Lock()
        self._httpd = None
        self._thread = None

    @property
    def url(self):
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output clean
                pass

            def _send(self, status, body):
                data = body if isinstance(body, (bytes, bytearray)) else (
                    body.encode("utf-8") if isinstance(body, str) else json.dumps(body).encode("utf-8"))
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

            def do_GET(self):
                if self.path == "/health":
                    if outer.healthy:
                        self._send(200, {"status": "ok"})
                    else:
                        self._send(503, {"error": {"message": "Loading model"}})
                elif self.path == "/props":
                    self._send(200, outer.props)
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw)
                except ValueError:
                    self._send(400, {"error": "bad json"})
                    return
                with outer._lock:
                    outer.requests.append(payload)
                status, body, delay = outer.responder(payload)
                if delay:
                    time.sleep(delay)
                if body is None:  # simulate a dropped connection
                    self.close_connection = True
                    return
                self._send(status, body)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
