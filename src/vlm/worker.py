"""One background worker in front of the (single-slot) local llama-server.

llama-server is started with ``--parallel 1`` (see vlm_eval/llama_server.py), so
only one request runs at a time. Every VLM user goes through this one worker:

* FALL verification jobs always go first. They jump the queue, are never rate
  limited or dropped, and after one finishes medication reviews wait
  ``fall_cooldown_s`` so a burst of fall checks is served back to back. A
  request that is already running cannot be interrupted (the server has one
  slot), so the worst extra wait for a fall check is one medication review,
  bounded by that review's HTTP timeout.
* ADHERENCE (medication) jobs are capped: at most ``adherence_queue_max``
  waiting, at most ``adherence_per_hour`` accepted per rolling hour, and a job
  that waited longer than ``adherence_max_wait_s`` is dropped unanswered.
  A rejected or dropped job still gets its callback, with ``ok=False`` and the
  reason, so the caller can keep the dose UNCONFIRMED.

Nothing here blocks the caller: ``submit_*`` only enqueues. Callbacks run on the
worker thread; an exception in a callback is caught and counted, never raised.
The transport is injectable (tests, mock VLM); the default one is
``client_transport(VLMClient(...))`` from the merged VLM branch.
"""

import heapq
import itertools
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

FALL = "fall"
ADHERENCE = "adherence"
_PRIORITY = {FALL: 0, ADHERENCE: 1}

QUEUED, RUNNING, DONE, REJECTED, EXPIRED = "queued", "running", "done", "rejected", "expired"


@dataclass
class Job:
    kind: str
    task: str
    payload: dict
    parser: Optional[Callable] = None
    callback: Optional[Callable] = None
    meta: dict = field(default_factory=dict)
    submitted_at: float = 0.0
    status: str = QUEUED
    result: Optional[dict] = None
    _done: threading.Event = field(default_factory=threading.Event, repr=False)

    def wait(self, timeout=None):
        """Block until finished (for tests and offline tools; the monitor never calls it)."""
        self._done.wait(timeout)
        return self.result

    @property
    def finished(self):
        return self._done.is_set()


def client_transport(client):
    """Transport over src.vlm.client.VLMClient (never raises; returns VLMResult.as_dict())."""
    def call(job):
        return client.complete(job.task, payload=job.payload, parser=job.parser).as_dict()
    return call


class VLMWorker:
    def __init__(self, transport, adherence_per_hour=30, adherence_queue_max=10, adherence_max_wait_s=600.0,
                 fall_cooldown_s=30.0, clock=time.monotonic, start=True):
        self.transport = transport
        self.adherence_per_hour = int(adherence_per_hour)
        self.adherence_queue_max = int(adherence_queue_max)
        self.adherence_max_wait_s = float(adherence_max_wait_s)
        self.fall_cooldown_s = float(fall_cooldown_s)
        self.clock = clock
        self._heap = []
        self._seq = itertools.count()
        self._cv = threading.Condition()
        self._accepted = deque()            # times adherence jobs were accepted (rolling hour)
        self._last_fall_t = None
        self._running = None
        self._stop = False
        self.stats = {"fall_done": 0, "adherence_done": 0, "rejected_queue_full": 0, "rejected_rate_limit": 0,
                      "expired": 0, "callback_errors": 0, "transport_errors": 0}
        self._thread = threading.Thread(target=self._loop, name="vlm-worker", daemon=True)
        if start:
            self._thread.start()

    # -- submitting ---------------------------------------------------------------
    def submit_fall_verification(self, task, payload, parser=None, callback=None, meta=None):
        return self._submit(Job(FALL, task, payload, parser, callback, dict(meta or {})))

    def submit_adherence(self, task, payload, parser=None, callback=None, meta=None):
        return self._submit(Job(ADHERENCE, task, payload, parser, callback, dict(meta or {})))

    def _submit(self, job):
        now = self.clock()
        job.submitted_at = now
        reject = None
        with self._cv:
            if self._stop:
                reject = "worker stopped"
            elif job.kind == ADHERENCE:
                while self._accepted and now - self._accepted[0] >= 3600.0:
                    self._accepted.popleft()
                waiting = sum(1 for _, _, j in self._heap if j.kind == ADHERENCE)
                if waiting >= self.adherence_queue_max:
                    reject = "queue_full"
                    self.stats["rejected_queue_full"] += 1
                elif len(self._accepted) >= self.adherence_per_hour:
                    reject = "rate_limited"
                    self.stats["rejected_rate_limit"] += 1
                else:
                    self._accepted.append(now)
            elif job.kind != FALL:
                raise ValueError(f"unknown job kind {job.kind!r}")
            else:
                self._last_fall_t = now
            if reject is None:
                heapq.heappush(self._heap, (_PRIORITY[job.kind], next(self._seq), job))
                self._cv.notify_all()
        if reject is not None:
            self._finish(job, REJECTED, {"ok": False, "error": reject})
        return job

    # -- the loop ------------------------------------------------------------------
    def _next_job(self):
        """Pop the next runnable job, or return (None, seconds to wait)."""
        now = self.clock()
        while self._heap:
            _, _, job = self._heap[0]
            if job.kind == ADHERENCE and now - job.submitted_at > self.adherence_max_wait_s:
                heapq.heappop(self._heap)
                self.stats["expired"] += 1
                return job, EXPIRED
            if job.kind == ADHERENCE and self._last_fall_t is not None:
                ready_at = self._last_fall_t + self.fall_cooldown_s
                if now < ready_at:
                    return None, ready_at - now
            heapq.heappop(self._heap)
            return job, RUNNING
        return None, None

    def _loop(self):
        while True:
            with self._cv:
                while True:
                    if self._stop and not self._heap:
                        return
                    job, state = self._next_job()
                    if job is not None:
                        break
                    self._cv.wait(timeout=state if state else 0.5)
                if state == RUNNING:
                    job.status = RUNNING
                    self._running = job
            if state == EXPIRED:
                self._finish(job, EXPIRED, {"ok": False, "error": "queue_timeout"})
                continue
            try:
                result = self.transport(job)
                if not isinstance(result, dict):
                    result = {"ok": False, "error": f"transport returned {type(result).__name__}"}
            except Exception as exc:  # transports should not raise; a broken one must not kill the worker
                self.stats["transport_errors"] += 1
                result = {"ok": False, "error": f"transport: {type(exc).__name__}: {exc}"}
            with self._cv:
                self._running = None
                if job.kind == FALL:
                    self._last_fall_t = self.clock()
                    self.stats["fall_done"] += 1
                else:
                    self.stats["adherence_done"] += 1
            self._finish(job, DONE, result)

    def _finish(self, job, status, result):
        job.status = status
        job.result = {**result, "status": status, "kind": job.kind,
                      "queue_wait_s": round(self.clock() - job.submitted_at, 3)}
        job.payload = None          # frames are inside the payload: release them now
        if job.callback is not None:
            try:
                job.callback(job)
            except Exception:
                self.stats["callback_errors"] += 1
        job._done.set()             # after the callback, so job.wait() means "fully handled"

    # -- control ------------------------------------------------------------------
    def pending(self):
        with self._cv:
            return {"queued": [j.kind for _, _, j in sorted(self._heap)],
                    "running": self._running.kind if self._running else None}

    def stop(self, timeout=5.0, drain=False):
        """Stop the worker. Without ``drain`` queued adherence jobs are finished as expired."""
        with self._cv:
            self._stop = True
            if not drain:
                left = [j for _, _, j in self._heap if j.kind == ADHERENCE]
                self._heap = [e for e in self._heap if e[2].kind != ADHERENCE]
                heapq.heapify(self._heap)
            else:
                left = []
            self._cv.notify_all()
        for job in left:
            self._finish(job, EXPIRED, {"ok": False, "error": "worker stopped"})
        if self._thread.is_alive():
            self._thread.join(timeout)
