"""Local-only guards, container crop maths, dashboard records, MediaPipe import.

VLM review tests live in tests/test_adherence_vlm.py. No test touches the
network beyond loopback.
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


class DashboardTest(unittest.TestCase):
    """Medication records for the dashboard's additive /api/medication endpoint."""

    def rec(self, kind=TAKEN, form="tablet", method="tablet", rule=None, audit=None):
        o = outcome(kind, form, method)
        o.rule_outcome = rule or kind
        o.audit = audit
        return outcome_to_record(o, "P001", "live", to_epoch=lambda t: 86400 + t, decided_at_epoch=86400 + 3661)

    def test_record_shape_and_severity(self):
        rec = self.rec(MISSED)
        self.assertEqual(rec["final_outcome"], "MISSED")
        self.assertEqual(rec["severity"], "high")
        self.assertEqual(rec["window_start"], "1970-01-02T00:00:00Z")
        self.assertEqual(rec["decided_at"], "1970-01-02T01:01:01Z")
        self.assertEqual(rec["vlm_answer"], "NOT_ASKED")
        self.assertEqual(validate_record(rec), [])
        self.assertTrue(rec["details"]["provisional_rules"])
        self.assertEqual(self.rec(DOUBLE_DOSE)["severity"], "high")
        self.assertEqual(self.rec(TAKEN)["severity"], "low")

    def test_audit_fields_travel_together(self):
        audit = {"vlm_answer": "NO", "vlm_reason": "only moved the bottle", "vlm_status": "done",
                 "policy_row": "taken_and_no", "touch_seen": True, "prompt_version": "med-v2", "n_frames": 8}
        rec = self.rec(UNCONFIRMED, rule=TAKEN, audit=audit)
        self.assertEqual((rec["rule_outcome"], rec["final_outcome"], rec["vlm_answer"], rec["policy_row"]),
                         ("TAKEN", "UNCONFIRMED", "NO", "taken_and_no"))
        self.assertEqual(rec["vlm_reason"], "only moved the bottle")
        self.assertEqual(rec["details"]["prompt_version"], "med-v2")
        self.assertEqual(validate_record(rec), [])

    def test_missed_can_never_become_taken(self):
        rec = self.rec(TAKEN, rule=MISSED)
        self.assertIn("a MISSED or UNKNOWN rule outcome can never be changed", validate_record(rec))

    def test_syrup_taken_says_amount_not_measured(self):
        rec = self.rec(TAKEN, "liquid", "from_bottle")
        self.assertIn("amount not measured", rec["description"])
        self.assertEqual(rec["method"], "from_bottle")

    def test_no_frames_or_raw_text_in_record(self):
        rec = self.rec(UNCONFIRMED, audit={"vlm_answer": "CANNOT_TELL", "raw_text": "x" * 5000, "frames": [1]})
        flat = json.dumps(rec)
        self.assertNotIn('"raw_text"', flat)
        self.assertNotIn('"frames"', flat)          # n_frames (a count) is fine; frame data never
        self.assertNotIn("xxxxxxxxxx", flat)

    def test_sink_off_by_default_and_dry_run_writes_locally(self):
        self.assertFalse(DashboardSink(CFG).send(outcome())["sent"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            cfg = load_config(overrides={"dashboard.enabled": True, "dashboard.dry_run_path": str(path)})
            res = DashboardSink(cfg, clock=lambda: 0.0).send(outcome())
            self.assertTrue(res["dry_run"], res)
            self.assertEqual(json.loads(path.read_text().splitlines()[0])["final_outcome"], "UNCONFIRMED")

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
