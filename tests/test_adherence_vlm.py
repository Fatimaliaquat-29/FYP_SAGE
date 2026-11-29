"""VLM integration for medication adherence: policy, strict parsing, worker, monitor.

Uses scripted transports and src/vlm/fake_server.py (127.0.0.1 only). Nothing
here says anything about a real VLM's accuracy.
"""
import json
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adherence.combine import audit_record, combine, validate_policy, wants_review
from src.adherence.config import load_config
from src.adherence.decision import DoseEntry
from src.adherence.events import (DOUBLE_DOSE, KIND_DRINK, LATE, MISSED, TAKEN, UNCONFIRMED, UNKNOWN,
                                  ContainerTouch, DoseOutcome, Episode, MouthContact, Pour)
from src.adherence.eval.mock_vlm import MockConfig, MockVLM, coverage, pixel_factor
from src.adherence.local_only import NotLocalError
from src.adherence.monitor import AdherenceMonitor, crop_box
from src.adherence.vlm_review import (CANNOT_TELL, NO, YES, MedicationReviewer, cue_summary, interpret,
                                      load_prompt, make_parser, select_frames)
from src.adherence.zones import MedicationZone
from src.vlm.fake_server import FakeVLMServer, chat_body
from src.vlm.parsing import ParseError
from src.vlm.worker import ADHERENCE, DONE, EXPIRED, FALL, REJECTED, VLMWorker

CFG = load_config(overrides={"vlm_review.enabled": True})


def ep(touch=True, contacts=1, drink=True, form="tablet", method="oral", t=100.0, pour=False):
    ev = ([ContainerTouch(t)] if touch else []) + ([Pour(t + 2, t + 4)] if pour else [])
    ev += [MouthContact(t + 5 + 3 * i, t + 6 + 3 * i) for i in range(contacts)]
    if drink:
        ev.append(MouthContact(t + 20, t + 23, kind=KIND_DRINK))
    return Episode(form=form, method=method, t_touch=t, t_end=t + 25, status="complete",
                   n_mouth_contacts=contacts, has_drink=drink, has_pour=pour, evidence=ev)


def dose_outcome(kind=TAKEN, episodes=None, form="tablet", method="tablet"):
    return DoseOutcome(dose_id="d1", outcome=kind, window_start=0.0, window_end=3600.0, form=form, method=method,
                       confidence=0.8, reason="r", visible_share=0.9,
                       episodes=[ep()] if episodes is None else episodes)


def answer_text(answer, reason="ok"):
    return json.dumps({"answer": answer, "reason": reason})


class PolicyTest(unittest.TestCase):
    """Every row of the agreed combination policy."""

    def test_rows(self):
        cases = [
            (TAKEN, YES, True, TAKEN, "taken_and_yes"),
            (TAKEN, NO, True, UNCONFIRMED, "taken_and_no"),
            (TAKEN, CANNOT_TELL, True, TAKEN, "taken_and_cannot_tell"),
            (UNCONFIRMED, YES, True, TAKEN, "unconfirmed_and_yes_with_touch"),
            (UNCONFIRMED, YES, False, UNCONFIRMED, "unconfirmed_and_yes_without_touch"),
            (UNCONFIRMED, NO, True, UNCONFIRMED, "unconfirmed_and_no"),
            (UNCONFIRMED, CANNOT_TELL, True, UNCONFIRMED, "unconfirmed_and_cannot_tell"),
            (LATE, YES, True, LATE, "taken_and_yes"),
            (LATE, NO, True, UNCONFIRMED, "taken_and_no"),
        ]
        for rule, ans, touch, final, row in cases:
            self.assertEqual(combine(rule, ans, touch, CFG), (final, row), (rule, ans, touch))

    def test_unconfirmed_yes_after_window_becomes_late(self):
        self.assertEqual(combine(UNCONFIRMED, YES, True, CFG, touch_after_window=True)[0], LATE)

    def test_errors_and_garbage_answers_count_as_cannot_tell(self):
        self.assertEqual(combine(UNCONFIRMED, "MAYBE", True, CFG)[0], UNCONFIRMED)
        self.assertEqual(combine(UNCONFIRMED, None, True, CFG)[0], UNCONFIRMED)

    def test_missed_and_unknown_never_change_even_with_yes(self):
        for rule in (MISSED, UNKNOWN):
            self.assertEqual(combine(rule, YES, True, CFG), (rule, "never_reviewed"))
            self.assertFalse(wants_review(rule, CFG))

    def test_double_dose_not_reviewed(self):
        self.assertFalse(wants_review(DOUBLE_DOSE, CFG))

    def test_policy_validation(self):
        validate_policy(CFG)
        with self.assertRaises(ValueError):
            validate_policy(load_config(overrides={"combination.unconfirmed_and_no": "MISSED"}))
        with self.assertRaises(ValueError):
            validate_policy(load_config(overrides={"vlm_review.review_outcomes": ["TAKEN", "MISSED"]}))

    def test_audit_record_keeps_everything_together(self):
        o = dose_outcome(TAKEN)
        a = audit_record(o, NO, "moved the bottle only", None, {"status": "done", "touch_seen": True,
                                                                "prompt_version": "med-v2"}, UNCONFIRMED,
                         "taken_and_no")
        self.assertEqual((a["rule_outcome"], a["vlm_answer"], a["vlm_reason"], a["final_outcome"]),
                         (TAKEN, NO, "moved the bottle only", UNCONFIRMED))
        self.assertEqual(audit_record(dose_outcome(MISSED))["vlm_answer"], "NOT_ASKED")


class StrictParserTest(unittest.TestCase):
    parse = staticmethod(make_parser(200))

    def test_valid(self):
        self.assertEqual(self.parse(' {"answer": "YES", "reason": "pill into mouth"} '),
                         {"answer": "YES", "reason": "pill into mouth"})
        self.assertEqual(self.parse('{"answer": "NO", "reason": "line one\\nline two"}')["reason"],
                         "line one line two")

    def test_malformed_answers_rejected(self):
        bad = [None, "", "YES", "Yes, they took it.", '```json\n{"answer":"YES","reason":"x"}\n```',
               '{"answer": "yes", "reason": "x"}', '{"answer": "MAYBE", "reason": "x"}',
               '{"answer": "YES"}', '{"answer": "YES", "reason": "x", "confidence": 0.9}',
               '{"answer": "YES", "reason": 5}', '{"answer": "YES", "reason": "' + "x" * 201 + '"}',
               '{"answer": "YES", "reason": "x"} trailing', '[{"answer": "YES", "reason": "x"}]',
               '{"answer": "YES", "reason": "x"']
        for text in bad:
            with self.assertRaises(ParseError, msg=repr(text)):
                self.parse(text)

    def test_interpret_maps_every_failure_to_cannot_tell(self):
        self.assertEqual(interpret({"ok": True, "parsed": {"answer": YES, "reason": "r"}}), (YES, "r", None))
        for res in (None, {"ok": False, "error": "timeout"}, {"ok": False, "error": "parse: bad"},
                    {"ok": True, "parsed": {"answer": "PERHAPS"}}, {"ok": False, "status": "rejected"}):
            self.assertEqual(interpret(res)[0], CANNOT_TELL, res)


class PromptAndRequestTest(unittest.TestCase):
    def test_prompt_files_load_and_differ(self):
        v1 = load_prompt("configs/vlm_prompts/medication_v1.yaml")
        v2 = load_prompt("configs/vlm_prompts/medication_v2.yaml")
        self.assertEqual((v1["version"], v2["version"]), ("med-v1", "med-v2"))
        self.assertNotEqual(v1["questions"]["tablet/oral"], v2["questions"]["liquid/spoon"])

    def test_bad_prompt_file_rejected(self):
        import tempfile, os
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
            fh.write("version: x\nanswers: [YES, NO, CANNOT_TELL]\nsystem: s\ncontext: c\nanswer_format: a\n"
                     "questions: {tablet/oral: q}\n")
        try:
            with self.assertRaises(ValueError):          # unquoted YES/NO are booleans in YAML
                load_prompt(fh.name)
        finally:
            os.unlink(fh.name)

    def test_cues_seen_and_missed(self):
        seen, missed = cue_summary(dose_outcome(UNCONFIRMED, [ep(drink=False)]))
        self.assertIn("medicine container touched", seen)
        self.assertIn("drink of water", missed)
        seen, missed = cue_summary(dose_outcome(TAKEN, [ep(pour=True, drink=False, form="liquid", method="spoon")],
                                                form="liquid", method="spoon"))
        self.assertIn("pouring", seen)

    def test_select_frames_time_ordered_and_capped(self):
        times = [float(t) for t in range(0, 200)]
        frames = [f"f{t}" for t in range(0, 200)]
        f, t = select_frames(frames, times, 100, 130, 8)
        self.assertEqual(len(f), 8)
        self.assertEqual(t, sorted(t))
        self.assertTrue(95 <= t[0] and t[-1] <= 135)

    def test_n_frames_must_be_4_to_8(self):
        with self.assertRaises(ValueError):
            MedicationReviewer(load_config(overrides={"vlm_review.enabled": True, "vlm_review.n_frames": 3}),
                               worker=VLMWorker(lambda j: {}, start=False))

    def test_refuses_non_loopback_server(self):
        cfg = load_config(overrides={"vlm_review.base_url": "http://203.0.113.9:8080"})
        with self.assertRaises(NotLocalError):
            MedicationReviewer(cfg, worker=VLMWorker(lambda j: {}, start=False))

    def test_http_round_trip_and_payload_content(self):
        seen = {}

        def responder(payload):
            content = payload["messages"][1]["content"]
            seen["images"] = sum(1 for p in content if p["type"] == "image_url")
            seen["text"] = " ".join(p.get("text", "") for p in content if p["type"] == "text")
            seen["schema"] = payload["response_format"]["json_schema"]["name"]
            return 200, chat_body(answer_text(NO, "only moved the bottle")), 0.0

        frames = [np.full((300, 300, 3), 120, dtype=np.uint8) for _ in range(12)]
        times = [100.0 + 3 * i for i in range(12)]
        with FakeVLMServer(responder=responder) as srv:
            cfg = load_config(overrides={"vlm_review.enabled": True, "vlm_review.base_url": srv.url,
                                         "vlm_review.n_frames": 6, "vlm_review.fall_cooldown_s": 0})
            rev = MedicationReviewer(cfg)
            box = {}
            out = dose_outcome(UNCONFIRMED, [ep(drink=False)])
            f, t = select_frames(frames, times, 100, 125, 6)
            job = rev.request(out, f, t, lambda a, r, e, info: box.update(a=a, r=r, e=e, info=info))
            job.wait(10)
            rev.worker.stop()
        self.assertEqual((box["a"], box["r"], box["e"]), (NO, "only moved the bottle", None))
        self.assertEqual(seen["images"], 6)
        self.assertEqual(seen["schema"], "sage_medication_review")
        self.assertIn("did not see: drink of water", seen["text"])
        self.assertIn("tablet", seen["text"])
        self.assertEqual(box["info"]["prompt_version"], "med-v2")
        self.assertIsNone(job.payload)          # frames released once the review finished

    def test_syrup_wording_differs_from_tablet(self):
        rev = MedicationReviewer(CFG, worker=VLMWorker(lambda j: {}, start=False))
        frames = [np.zeros((64, 64, 3), dtype=np.uint8)] * 4
        times = [0.0, 1.0, 2.0, 3.0]
        tab, _ = rev.build_payload(dose_outcome(TAKEN), frames, times)
        syr, _ = rev.build_payload(dose_outcome(TAKEN, [ep(form="liquid", method="direct")], "liquid",
                                                "from_bottle"), frames, times)
        q = lambda p: p["messages"][1]["content"][-2]["text"]
        self.assertIn("tablet", q(tab))
        self.assertIn("syrup bottle", q(syr))


class WorkerTest(unittest.TestCase):
    def test_fall_verification_runs_before_queued_adherence(self):
        order, gate = [], threading.Event()

        def transport(job):
            if job.meta.get("block"):
                gate.wait(5)
            order.append(job.kind)
            return {"ok": True}

        w = VLMWorker(transport, fall_cooldown_s=0)
        first = w.submit_adherence("t", {}, meta={"block": True})
        time.sleep(0.1)                      # the first adherence job is now running (one slot)
        a2 = w.submit_adherence("t", {})
        a3 = w.submit_adherence("t", {})
        f = w.submit_fall_verification("verify", {})
        gate.set()
        for j in (first, a2, a3, f):
            j.wait(5)
        w.stop()
        self.assertEqual(order, [ADHERENCE, FALL, ADHERENCE, ADHERENCE])

    def test_adherence_waits_out_the_fall_cooldown(self):
        order = []
        w = VLMWorker(lambda j: order.append((j.kind, time.monotonic())) or {"ok": True}, fall_cooldown_s=0.3)
        f = w.submit_fall_verification("verify", {})
        a = w.submit_adherence("t", {})
        f.wait(5)
        a.wait(5)
        w.stop()
        self.assertEqual([k for k, _ in order], [FALL, ADHERENCE])
        self.assertGreaterEqual(order[1][1] - order[0][1], 0.25)

    def test_queue_overflow_rejects_with_callback(self):
        got = []
        w = VLMWorker(lambda j: {"ok": True}, adherence_queue_max=2, start=False)
        jobs = [w.submit_adherence("t", {}, callback=lambda j: got.append(j.status)) for _ in range(3)]
        self.assertEqual([j.status for j in jobs], ["queued", "queued", REJECTED])
        self.assertEqual(jobs[2].result["error"], "queue_full")
        self.assertEqual(got, [REJECTED])
        self.assertEqual(w.submit_fall_verification("verify", {}).status, "queued")   # falls never refused
        w.stop()

    def test_rate_limit_per_rolling_hour(self):
        now = [0.0]
        w = VLMWorker(lambda j: {"ok": True}, adherence_per_hour=2, adherence_queue_max=100,
                      clock=lambda: now[0], start=False)
        statuses = [w.submit_adherence("t", {}).status for _ in range(3)]
        self.assertEqual(statuses, ["queued", "queued", REJECTED])
        now[0] = 3601.0
        self.assertEqual(w.submit_adherence("t", {}).status, "queued")
        w.stop()

    def test_job_waiting_too_long_expires(self):
        now = [0.0]
        w = VLMWorker(lambda j: {"ok": True}, adherence_max_wait_s=10, clock=lambda: now[0], start=False)
        job = w.submit_adherence("t", {})
        now[0] = 11.0
        w._thread.start()
        job.wait(5)
        w.stop()
        self.assertEqual((job.status, job.result["error"]), (EXPIRED, "queue_timeout"))

    def test_timeout_and_broken_transport_become_errors_not_crashes(self):
        def transport(job):
            if job.meta.get("boom"):
                raise RuntimeError("socket exploded")
            return {"ok": False, "error": "timeout"}

        w = VLMWorker(transport, fall_cooldown_s=0)
        a = w.submit_adherence("t", {})
        b = w.submit_adherence("t", {}, meta={"boom": True}, callback=lambda j: 1 / 0)
        c = w.submit_adherence("t", {})
        for j in (a, b, c):
            j.wait(5)
        w.stop()
        self.assertEqual(interpret(a.result)[0], CANNOT_TELL)
        self.assertIn("socket exploded", b.result["error"])
        self.assertEqual(c.status, DONE)                 # the worker survived both
        self.assertEqual(w.stats["callback_errors"], 1)

    def test_stop_finishes_queued_adherence_jobs(self):
        w = VLMWorker(lambda j: {"ok": True}, start=False)
        job = w.submit_adherence("t", {})
        w.stop()
        self.assertEqual(job.status, EXPIRED)
        self.assertEqual(w.submit_adherence("t", {}).status, REJECTED)


class _Reviewer:
    """Stands in for MedicationReviewer: answers via a scripted worker transport."""

    def __init__(self, answer, delay=0.0, worker=None):
        self.answer, self.delay = answer, delay
        self.calls = []
        self.worker = worker or VLMWorker(self._transport, fall_cooldown_s=0)
        self.parser = make_parser()

    def _transport(self, job):
        time.sleep(self.delay)
        if self.answer == "timeout":
            return {"ok": False, "error": "timeout"}
        return {"ok": True, "parsed": self.parser(answer_text(self.answer))}

    def request(self, outcome, frames, times, on_done, meta=None):
        self.calls.append((outcome.dose_id, len(frames), list(times)))

        def done(job):
            a, r, e = interpret(job.result)
            on_done(a, r, e, {"status": job.result.get("status"), "n_frames": len(frames),
                              "prompt_version": "test"})
        return self.worker.submit_adherence("medication_review", {"frames": frames}, callback=done)


class MonitorIntegrationTest(unittest.TestCase):
    """Driven with the frame-level helpers from test_adherence_frame (synthetic poses)."""

    def setUp(self):
        from tests import test_adherence_frame as tf
        self.tf = tf

    def run_monitor(self, answer, script=None, delay=0.0, extra=None):
        tf = self.tf
        ov = {"vlm_review.enabled": True, "decision.window_before_min": 1, "decision.window_after_min": 3,
              "decision.late_grace_min": 1, "sequence.episode_quiet_s": 20.0, "sequence.meal_window_s": 20.0,
              "vlm_review.clip_before_s": 10, "vlm_review.clip_after_s": 60}
        ov.update(extra or {})
        cfg = load_config(overrides=ov)
        reviewer = _Reviewer(answer, delay)
        finals = []
        mon = AdherenceMonitor(cfg, [DoseEntry("d", 90.0, "tablet", "oral", 1)], zone=MedicationZone(tf.ZONE),
                               reviewer=reviewer, on_outcome=finals.append)
        script = script or tf.Script().hold(80).touch_zone().hold(3).pill().hold(6).drink().hold(300)
        frame = np.zeros((tf.H, tf.W, 3), dtype=np.uint8)
        push_ms = []
        for t, lm in script.frames:
            t0 = time.perf_counter()
            mon.push(t, lm, frame=frame)
            push_ms.append((time.perf_counter() - t0) * 1000)
        mon.finalize(script.t)
        mon.wait_for_reviews(10)
        reviewer.worker.stop()
        return mon, finals, reviewer, push_ms

    def test_taken_and_no_becomes_unconfirmed_with_audit(self):
        _, finals, rev, _ = self.run_monitor(NO)
        self.assertEqual(len(finals), 1)
        o = finals[0]
        self.assertEqual((o.rule_outcome, o.outcome), (TAKEN, UNCONFIRMED))
        self.assertEqual((o.audit["vlm_answer"], o.audit["policy_row"]), (NO, "taken_and_no"))
        self.assertTrue(o.audit["touch_seen"])
        self.assertTrue(4 <= rev.calls[0][1] <= 8)
        self.assertEqual(rev.calls[0][2], sorted(rev.calls[0][2]))

    def test_taken_and_yes_stays_taken(self):
        _, finals, _, _ = self.run_monitor(YES)
        self.assertEqual(finals[0].outcome, TAKEN)

    def test_vlm_timeout_leaves_the_rules_in_charge(self):
        _, finals, _, _ = self.run_monitor("timeout")
        self.assertEqual((finals[0].outcome, finals[0].audit["vlm_answer"]), (TAKEN, CANNOT_TELL))

    def test_missed_is_never_sent_to_the_vlm(self):
        _, finals, rev, _ = self.run_monitor(YES, script=self.tf.Script().hold(400))
        self.assertEqual(finals[0].outcome, MISSED)
        self.assertEqual(rev.calls, [])
        self.assertEqual(finals[0].audit["vlm_answer"], "NOT_ASKED")

    def test_push_never_waits_for_a_slow_vlm(self):
        _, finals, _, push_ms = self.run_monitor(YES, delay=1.5)
        self.assertLess(max(push_ms), 500)              # the 1.5 s review never blocked a frame
        self.assertEqual(len(finals), 1)

    def test_slow_dashboard_sink_never_holds_the_vlm_worker(self):
        tf = self.tf
        cfg = load_config(overrides={"vlm_review.enabled": True, "decision.window_before_min": 1,
                                     "decision.window_after_min": 3, "decision.late_grace_min": 1,
                                     "sequence.episode_quiet_s": 20.0, "sequence.meal_window_s": 20.0})
        reviewer = _Reviewer(YES)
        sink_started, sink_release = threading.Event(), threading.Event()

        def slow_sink(outcome):          # e.g. a dashboard that takes seconds to answer
            sink_started.set()
            sink_release.wait(5)

        mon = AdherenceMonitor(cfg, [DoseEntry("d", 90.0, "tablet", "oral", 1)], zone=MedicationZone(tf.ZONE),
                               reviewer=reviewer, on_outcome=slow_sink)
        frame = np.zeros((tf.H, tf.W, 3), dtype=np.uint8)
        script = tf.Script().hold(80).touch_zone().hold(3).pill().hold(6).drink().hold(300)
        for t, lm in script.frames:
            mon.push(t, lm, frame=frame)
        mon.finalize(script.t)
        self.assertTrue(sink_started.wait(5))
        t0 = time.monotonic()
        fall = reviewer.worker.submit_fall_verification("verify", {})
        fall.wait(3)
        took = time.monotonic() - t0
        sink_release.set()
        mon.wait_for_reviews(5)
        reviewer.worker.stop()
        self.assertEqual(fall.status, DONE)
        self.assertLess(took, 1.0)       # served while the sink was still blocked

    def test_evidence_frames_released_after_decision(self):
        mon, _, _, _ = self.run_monitor(YES)
        self.assertEqual(sum(len(c["frames"]) for c in mon.clips._clips), 0)

    def test_vlm_disabled_means_no_review(self):
        _, finals, rev, _ = self.run_monitor(NO, extra={"vlm_review.enabled": False})
        self.assertEqual((finals[0].outcome, rev.calls), (TAKEN, []))

    def test_crop_box_covers_upper_body_and_zone(self):
        box = crop_box([(900, 300), (1000, 500)], (1300, 600, 1500, 700), 1920, 1080, 0.25, 320)
        self.assertTrue(box[0] <= 900 and box[2] >= 1500 and box[1] <= 300 and box[3] >= 700)
        self.assertTrue(0 <= box[0] and box[2] <= 1920 and 0 <= box[1] and box[3] <= 1080)


class MockVLMTest(unittest.TestCase):
    def test_deterministic_and_failure_modes(self):
        a = [MockVLM(MockConfig(), seed=3).draw(True, 1.0) for _ in range(3)]
        b = [MockVLM(MockConfig(), seed=3).draw(True, 1.0) for _ in range(3)]
        self.assertEqual(a, b)
        timeouts = MockVLM(MockConfig(p_timeout=1.0)).draw(True, 1.0)
        self.assertEqual(timeouts[0], "timeout")
        garbage = MockVLM(MockConfig(p_timeout=0, p_garbage=1.0), seed=1).draw(True, 1.0)[1]
        with self.assertRaises(ParseError):
            make_parser()(garbage)
        wrong = MockVLM(MockConfig(p_timeout=0, p_garbage=0, overrides={"wrong_confident": 1.0})).draw(True, 1.0)
        self.assertEqual(json.loads(wrong[1])["answer"], NO)

    def test_coverage_and_pixels(self):
        self.assertEqual(coverage([10, 20, 30], [(19.6, 20.4)], (5, 40), 0.5), 1.0)
        self.assertEqual(coverage([10, 30], [(19.6, 20.4)], (5, 40), 0.5), 0.0)
        cfg = MockConfig()
        self.assertLess(pixel_factor(5.6, cfg), 0.25)
        self.assertGreater(pixel_factor(20.5, cfg), 0.99)

    def test_mock_transport_refuses_jobs_without_truth(self):
        call = MockVLM().transport()

        class J:
            meta, parser = {}, None
        self.assertFalse(call(J())["ok"])


if __name__ == "__main__":
    unittest.main()
