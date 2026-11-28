"""Tests for the shared VLM core (src/vlm): parsing, message building, client failure handling.

All server interaction here is against src.vlm.fake_server -- these tests say
nothing about the real model's quality.
"""

import json
import socket
import sys
import time
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vlm import prompts  # noqa: E402
from src.vlm.client import VLMClient, normalise_base_url  # noqa: E402
from src.vlm.fake_server import FakeVLMServer, chat_body, task_of  # noqa: E402
from src.vlm.messages import build_messages, build_payload, count_images, downscale  # noqa: E402
from src.vlm.parsing import (ParseError, extract_json, looks_repetitive, parse_describe,  # noqa: E402
                             parse_verify)


def _frames(n, h=480, w=640):
    return [np.full((h, w, 3), i * 10, np.uint8) for i in range(n)]


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class ExtractJsonTests(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})

    def test_code_fence(self):
        self.assertEqual(extract_json('Sure:\n```json\n{"a": 2}\n```'), {"a": 2})

    def test_prose_before_and_after(self):
        self.assertEqual(extract_json('Here it is {"a": 3} hope that helps'), {"a": 3})

    def test_think_block_ignored(self):
        self.assertEqual(extract_json('<think>maybe {"a": 0}</think>{"a": 4}'), {"a": 4})

    def test_braces_inside_strings(self):
        self.assertEqual(extract_json('{"d": "a } tricky { one", "b": 1}'), {"d": "a } tricky { one", "b": 1})

    def test_truncated_object_is_an_error_not_a_guess(self):
        with self.assertRaises(ParseError):
            extract_json('{"verdict": "fall", "confidence": 0.')

    def test_empty(self):
        for text in (None, "", "   "):
            with self.assertRaises(ParseError):
                extract_json(text)

    def test_non_object_json(self):
        with self.assertRaises(ParseError):
            extract_json("[1, 2, 3]")


class ParseVerifyTests(unittest.TestCase):
    def _ok(self, **over):
        obj = {"verdict": "fall", "confidence": 0.8, "person_visible": True, "description": "x"}
        obj.update(over)
        return json.dumps(obj)

    def test_valid(self):
        r = parse_verify(self._ok())
        self.assertEqual(r["verdict"], "fall")
        self.assertAlmostEqual(r["confidence"], 0.8)
        self.assertTrue(r["person_visible"])

    def test_verdict_spelling_variants(self):
        self.assertEqual(parse_verify(self._ok(verdict="No Fall"))["verdict"], "no_fall")
        self.assertEqual(parse_verify(self._ok(verdict="no-fall"))["verdict"], "no_fall")

    def test_bad_verdict(self):
        with self.assertRaises(ParseError):
            parse_verify(self._ok(verdict="maybe"))

    def test_confidence_string_number_accepted(self):
        self.assertAlmostEqual(parse_verify(self._ok(confidence="0.25"))["confidence"], 0.25)

    def test_confidence_out_of_range(self):
        for bad in (1.5, -0.1, "high", None):
            with self.assertRaises(ParseError):
                parse_verify(self._ok(confidence=bad))

    def test_missing_confidence(self):
        with self.assertRaises(ParseError):
            parse_verify('{"verdict": "fall"}')

    def test_non_bool_visibility_becomes_none(self):
        self.assertIsNone(parse_verify(self._ok(person_visible="yes"))["person_visible"])

    def test_description_capped(self):
        self.assertEqual(len(parse_verify(self._ok(description="a" * 1000))["description"]), 400)


class ParseDescribeTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_describe('{"activity": "Sitting", "description": "d"}')["activity"], "sitting")

    def test_not_visible_alias(self):
        self.assertEqual(parse_describe('{"activity": "not visible", "description": ""}')["activity"],
                         "not_in_view")

    def test_unknown_word_rejected(self):
        with self.assertRaises(ParseError):
            parse_describe('{"activity": "dancing", "description": "d"}')

    def test_vocabulary_is_the_dashboard_one(self):
        self.assertEqual(prompts.ACTIVITY_LABELS,
                         ("walking", "standing", "sitting", "lying", "fallen", "not_in_view", "unknown"))


class RepetitionTests(unittest.TestCase):
    def test_loop_detected(self):
        self.assertTrue(looks_repetitive("The person is lying. " * 6))

    def test_normal_text_not_flagged(self):
        self.assertFalse(looks_repetitive('{"verdict": "fall", "confidence": 0.9, "description": "falls at 2 s"}'))


class MessageTests(unittest.TestCase):
    def test_images_and_timestamps(self):
        msgs = build_messages(prompts.TASK_VERIFY, _frames(3), [0.0, 0.5, 1.0])
        user = msgs[1]["content"]
        self.assertEqual(sum(1 for p in user if p["type"] == "image_url"), 3)
        texts = [p["text"] for p in user if p["type"] == "text"]
        self.assertIn("t=0.50s", texts)
        self.assertEqual(texts[-1], prompts.VERIFY_INSTRUCTION)
        self.assertTrue(user[2]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_downscale_keeps_aspect_and_never_enlarges(self):
        small = downscale(np.zeros((1920, 1080, 3), np.uint8), 512)
        self.assertEqual(small.shape[:2], (512, 288))
        tiny = np.zeros((100, 50, 3), np.uint8)
        self.assertIs(downscale(tiny, 512), tiny)

    def test_errors(self):
        with self.assertRaises(ValueError):
            build_messages(prompts.TASK_VERIFY, [], [])
        with self.assertRaises(ValueError):
            build_messages(prompts.TASK_VERIFY, _frames(2), [0.0])
        with self.assertRaises(ValueError):
            build_messages("nonsense", _frames(1), [0.0])

    def test_payload_sampling_presets(self):
        msgs = build_messages(prompts.TASK_DESCRIBE, _frames(1), [0.0])
        card = build_payload(prompts.TASK_DESCRIBE, msgs, "m", sampling="qwen_card")
        self.assertEqual((card["temperature"], card["top_p"], card["top_k"], card["presence_penalty"]),
                         (0.7, 0.8, 20, 1.5))
        greedy = build_payload(prompts.TASK_DESCRIBE, msgs, "m", sampling="greedy")
        self.assertEqual(greedy["temperature"], 0.0)
        self.assertNotIn("presence_penalty", greedy)
        with self.assertRaises(ValueError):
            build_payload(prompts.TASK_DESCRIBE, msgs, "m", sampling="hot")

    def test_payload_json_modes(self):
        msgs = build_messages(prompts.TASK_VERIFY, _frames(1), [0.0])
        schema = build_payload(prompts.TASK_VERIFY, msgs, "m", json_mode="schema")
        self.assertEqual(schema["response_format"]["json_schema"]["schema"], prompts.VERIFY_SCHEMA)
        self.assertEqual(build_payload(prompts.TASK_VERIFY, msgs, "m", json_mode="object")["response_format"],
                         {"type": "json_object"})
        self.assertNotIn("response_format", build_payload(prompts.TASK_VERIFY, msgs, "m", json_mode="off"))
        self.assertEqual(count_images(schema), 1)

    def test_seed_passed(self):
        msgs = build_messages(prompts.TASK_VERIFY, _frames(1), [0.0])
        self.assertEqual(build_payload(prompts.TASK_VERIFY, msgs, "m", seed=7)["seed"], 7)


class ClientTests(unittest.TestCase):
    def test_base_url_normalised(self):
        self.assertEqual(normalise_base_url("http://h:1/v1/"), "http://h:1")
        self.assertEqual(normalise_base_url("http://h:1"), "http://h:1")

    def test_ok_round_trip(self):
        with FakeVLMServer() as srv:
            c = VLMClient(base_url=srv.url + "/v1", timeout_s=5)
            self.assertTrue(c.health()[0])
            self.assertEqual(c.props()["model_path"], "fake-model.gguf")
            r = c.complete(prompts.TASK_VERIFY, _frames(2), [0.0, 1.0])
        self.assertTrue(r.ok, r.error)
        self.assertEqual(r.parsed["verdict"], "no_fall")
        self.assertEqual(task_of(srv.requests[0]), "verify")
        self.assertEqual(count_images(srv.requests[0]), 2)

    def test_slow_server_times_out(self):
        with FakeVLMServer(responder=lambda p: (200, chat_body("{}"), 2.0)) as srv:
            c = VLMClient(base_url=srv.url, timeout_s=0.3)
            t0 = time.perf_counter()
            r = c.complete(prompts.TASK_VERIFY, _frames(1), [0.0])
            elapsed = time.perf_counter() - t0
        self.assertFalse(r.ok)
        self.assertEqual(r.error, "timeout")
        self.assertLess(elapsed, 1.5)

    def test_dead_server(self):
        c = VLMClient(base_url=f"http://127.0.0.1:{_free_port()}", timeout_s=2)
        self.assertFalse(c.health(timeout_s=1)[0])
        r = c.complete(prompts.TASK_VERIFY, _frames(1), [0.0])
        self.assertFalse(r.ok)
        self.assertTrue(r.error.startswith("connection"), r.error)

    def test_http_error(self):
        with FakeVLMServer(responder=lambda p: (500, {"error": "boom"}, 0)) as srv:
            r = VLMClient(base_url=srv.url).complete(prompts.TASK_VERIFY, _frames(1), [0.0])
        self.assertFalse(r.ok)
        self.assertTrue(r.error.startswith("http 500"))

    def test_malformed_body(self):
        with FakeVLMServer(responder=lambda p: (200, "not json at all", 0)) as srv:
            r = VLMClient(base_url=srv.url).complete(prompts.TASK_VERIFY, _frames(1), [0.0])
        self.assertFalse(r.ok)
        self.assertTrue(r.error.startswith("bad response body"))

    def test_malformed_answer_json(self):
        with FakeVLMServer(responder=lambda p: (200, chat_body('{"verdict": "fall", "conf'), 0)) as srv:
            r = VLMClient(base_url=srv.url).complete(prompts.TASK_VERIFY, _frames(1), [0.0])
        self.assertFalse(r.ok)
        self.assertTrue(r.error.startswith("parse"))
        self.assertEqual(r.raw_text, '{"verdict": "fall", "conf')

    def test_truncation_and_loop_flags(self):
        loop = "lying " * 50
        with FakeVLMServer(responder=lambda p: (200, chat_body(loop, finish_reason="length"), 0)) as srv:
            r = VLMClient(base_url=srv.url).complete(prompts.TASK_DESCRIBE, _frames(1), [0.0])
        self.assertTrue(r.truncated)
        self.assertTrue(r.repetitive)
        self.assertFalse(r.ok)

    def test_bad_frames_do_not_raise(self):
        r = VLMClient(base_url="http://127.0.0.1:9").complete(prompts.TASK_VERIFY, [], [])
        self.assertFalse(r.ok)
        self.assertTrue(r.error.startswith("build"))


if __name__ == "__main__":
    unittest.main()
