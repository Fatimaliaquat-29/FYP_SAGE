"""Local-only guards, container crop maths, VLM review, dashboard records.

The VLM tests use src/vlm/fake_server.py (a scripted stand-in on 127.0.0.1);
they say nothing about the real model. No test touches the network beyond
loopback.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adherence import container_detector as cd
from src.adherence.config import load_config
from src.adherence.dashboard_adapter import DashboardSink, outcome_to_record, validate_record
from src.adherence.events import DOUBLE_DOSE, MISSED, TAKEN, UNCONFIRMED, DoseOutcome
from src.adherence.local_only import (NotLocalError, check_local_dataset_path, cloud_sync_marker,
                                      is_loopback_url, require_loopback)
from src.adherence.vlm_review import MedicationReviewer, parse_review
from src.vlm.fake_server import FakeVLMServer, chat_body
from src.vlm.parsing import ParseError

CFG = load_config()


def outcome(kind=UNCONFIRMED, form="tablet", method="tablet"):
    return DoseOutcome(dose_id="morning", outcome=kind, window_start=0.0, window_end=3600.0, form=form,
                       method=method, confidence=0.5, reason="no_drink", visible_share=0.9)


class LocalOnlyTest(unittest.TestCase):
    def test_loopback_urls(self):
        for url in ("http://127.0.0.1:8080", "http://localhost:5000/api", "http://[::1]:80", "http://127.5.0.1"):
            self.assertTrue(is_loopback_url(url), url)
        for url in ("http://192.168.1.5:8080", "https://example.com", "http://10.0.0.2", "not a url"):
            self.assertFalse(is_loopback_url(url), url)
        with self.assertRaises(NotLocalError):
            require_loopback("http://api.openai.com/v1")

    def test_cloud_sync_folders_refused(self):
        self.assertEqual(cloud_sync_marker(r"C:\Users\x\OneDrive\data\toyota"), "onedrive")
        self.assertEqual(cloud_sync_marker(r"C:\Users\x\OneDrive - University\toyota"), "onedrive - university")
        self.assertIsNone(cloud_sync_marker(r"C:\data\toyota_smarthome"))
        with self.assertRaises(NotLocalError):
            check_local_dataset_path(r"C:\Users\x\Dropbox\toyota")
        with self.assertRaises(NotLocalError):
            check_local_dataset_path(r"\\server\share\toyota")
        self.assertEqual(check_local_dataset_path(r"C:\Users\x\Dropbox\t", allow_cloud_sync=True).name, "t")


class CropMathTest(unittest.TestCase):
    def test_crops_are_full_size_and_inside_frame(self):
        boxes = cd.crop_windows(1920, 1080, [(10, 10), (1915, 1075), (960, 540)], 640, 3)
        self.assertEqual(len(boxes), 3)
        for x0, y0, x1, y1 in boxes:
            self.assertEqual((x1 - x0, y1 - y0), (640, 640))
            self.assertTrue(0 <= x0 and x1 <= 1920 and 0 <= y0 and y1 <= 1080)

    def test_overlapping_centres_share_a_crop_and_max_respected(self):
        self.assertEqual(len(cd.crop_windows(1920, 1080, [(900, 500), (910, 505)], 640, 3)), 1)
        self.assertEqual(len(cd.crop_windows(1920, 1080, [(100, 100), (1800, 900), (960, 540)], 640, 2)), 2)

    def test_small_frame_crop_clamped(self):
        (box,) = cd.crop_windows(320, 240, [(160, 120)], 640, 1)
        self.assertEqual(box, (0, 0, 320, 240))

    def test_map_back_and_merge_duplicates(self):
        a = cd.map_to_frame([{"class": "bottle", "confidence": 0.9, "bbox": [10, 10, 30, 50]}], (100, 200))
        self.assertEqual(a[0]["bbox"], [110, 210, 130, 250])
        b = [{"class": "bottle", "confidence": 0.6, "bbox": [111, 211, 131, 251]},
             {"class": "cup", "confidence": 0.7, "bbox": [111, 211, 131, 251]}]
        merged = cd.merge_detections(a + b)
        self.assertEqual(sorted(d["class"] for d in merged), ["bottle", "cup"])
        self.assertEqual(next(d for d in merged if d["class"] == "bottle")["confidence"], 0.9)

    def test_detector_uses_crops_with_injected_model(self):
        calls = []

        class FakeBox:
            def __init__(self):
                self.cls = [0]
                self.conf = [0.8]
                self.xyxy = [[5.0, 6.0, 25.0, 46.0]]

        class FakeResult:
            names = {0: "bottle"}
            boxes = [FakeBox()]

        class FakeModel:
            def predict(self, image, **kw):
                calls.append(image.shape)
                return [FakeResult()]

        det = cd.ContainerDetector(CFG, model=FakeModel())
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        out = det.detect(frame, centers=[(1000, 600)])
        self.assertEqual(calls, [(640, 640, 3)])          # full-resolution crop, not the shrunk frame
        x0, y0 = 1000 - 320, 600 - 320
        self.assertEqual(out[0]["bbox"], [x0 + 5.0, y0 + 6.0, x0 + 25.0, y0 + 46.0])
        det.detect(frame)                                 # no centres -> whole frame
        self.assertEqual(calls[-1], (1080, 1920, 3))

    def test_class_config_roles(self):
        classes = cd.load_class_config(REPO_ROOT / "configs" / "container_classes.yaml")
        self.assertEqual(classes["real"][0], "pill_bottle")
        self.assertEqual(classes["real"][3], "syrup_bottle")
        self.assertNotIn("bottle", classes["medicine_container"])   # a water bottle never starts a dose
        self.assertIn("cup", classes["drink_vessel"])

    def test_yolo_import_forces_offline(self):
        import os
        cd._import_yolo()
        self.assertEqual(os.environ.get("YOLO_OFFLINE"), "1")


class VLMReviewTest(unittest.TestCase):
    frames = [np.full((120, 160, 3), 80, dtype=np.uint8) for _ in range(12)]
    times = [float(i) for i in range(12)]

    def reviewer(self, url):
        cfg = load_config(overrides={"vlm_review.base_url": url, "vlm_review.timeout_s": 5})
        return MedicationReviewer(cfg)

    def test_refuses_non_loopback_server(self):
        cfg = load_config(overrides={"vlm_review.base_url": "http://203.0.113.9:8080"})
        with self.assertRaises(NotLocalError):
            MedicationReviewer(cfg)

    def test_valid_answer_parsed_and_frames_limited(self):
        seen = {}

        def responder(payload):
            seen["images"] = sum(1 for p in payload["messages"][1]["content"] if p["type"] == "image_url")
            seen["schema"] = payload["response_format"]["json_schema"]["name"]
            return 200, chat_body(json.dumps({"verdict": "not_taken", "confidence": 0.7,
                                              "form_seen": "none", "description": "moves the bottle"})), 0.0

        with FakeVLMServer(responder=responder) as srv:
            res = self.reviewer(srv.url).review(outcome(), self.frames, self.times)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["verdict"], "not_taken")
        self.assertEqual(seen["images"], CFG.vlm_review.max_frames)
        self.assertEqual(seen["schema"], "sage_medication_review")

    def test_server_errors_never_raise(self):
        with FakeVLMServer(responder=lambda p: (500, "boom", 0.0)) as srv:
            res = self.reviewer(srv.url).review(outcome(), self.frames, self.times)
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "http 500")
        with FakeVLMServer(responder=lambda p: (200, chat_body("no json here"), 0.0)) as srv:
            res = self.reviewer(srv.url).review(outcome(), self.frames, self.times)
        self.assertTrue(res["error"].startswith("parse"))
        res = self.reviewer("http://127.0.0.1:9").review(outcome(), self.frames, self.times)
        self.assertTrue(res["error"].startswith("connection") or res["error"] == "timeout")
        self.assertFalse(self.reviewer("http://127.0.0.1:9").review(outcome(), [], [])["ok"])

    def test_parse_review(self):
        self.assertEqual(parse_review('```json\n{"verdict":"Taken","confidence":1,"form_seen":"x"}\n```')["form_seen"],
                         "unclear")
        with self.assertRaises(ParseError):
            parse_review('{"verdict":"maybe","confidence":0.5}')
        with self.assertRaises(ParseError):
            parse_review('{"verdict":"taken","confidence":2}')


class DashboardTest(unittest.TestCase):
    def test_record_shape_and_severity(self):
        rec = outcome_to_record(outcome(MISSED), "P001", "live", 86400 + 3661)
        self.assertEqual(rec["type"], "medication")
        self.assertEqual(rec["severity"], "high")
        self.assertEqual(rec["timestamp"], "1970-01-02T01:01:01Z")
        self.assertEqual(validate_record(rec), [])
        self.assertTrue(rec["details"]["provisional_rules"])
        self.assertEqual(outcome_to_record(outcome(DOUBLE_DOSE), "P1", "s", 0)["severity"], "high")
        self.assertEqual(outcome_to_record(outcome(TAKEN), "P1", "s", 0)["severity"], "low")

    def test_syrup_taken_says_amount_not_measured(self):
        rec = outcome_to_record(outcome(TAKEN, "liquid", "from_bottle"), "P1", "s", 0)
        self.assertIn("amount not measured", rec["description"])
        self.assertEqual(rec["details"]["method"], "from_bottle")

    def test_no_frames_in_record(self):
        o = outcome()
        o.vlm = {"ok": True, "verdict": "uncertain", "confidence": 0.4, "raw_text": "x" * 5000, "frames": [1, 2]}
        rec = outcome_to_record(o, "P1", "s", 0)
        self.assertNotIn("frames", rec["details"]["vlm"])
        self.assertNotIn("raw_text", rec["details"]["vlm"])

    def test_sink_off_by_default_and_dry_run_writes_locally(self):
        self.assertFalse(DashboardSink(CFG).send(outcome())["sent"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            cfg = load_config(overrides={"dashboard.enabled": True, "dashboard.dry_run_path": str(path)})
            res = DashboardSink(cfg).send(outcome(), occurred_at_epoch=0)
            self.assertTrue(res["dry_run"])
            self.assertEqual(json.loads(path.read_text().splitlines()[0])["type"], "medication")

    def test_post_mode_refuses_remote_dashboard(self):
        cfg = load_config(overrides={"dashboard.enabled": True, "dashboard.mode": "post",
                                     "dashboard.base_url": "https://dash.example.org"})
        with self.assertRaises(NotLocalError):
            DashboardSink(cfg)


class MediapipeCompatTest(unittest.TestCase):
    def test_imports_without_tensorflow(self):
        import subprocess
        code = ("import sys; sys.path.insert(0, r'%s'); from src.adherence.mp_compat import import_mediapipe; "
                "mp = import_mediapipe(); print('ok', 'tensorflow' in sys.modules and sys.modules['tensorflow'] is not None)"
                % REPO_ROOT)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        self.assertIn("ok False", out.stdout, out.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
