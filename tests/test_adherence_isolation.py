"""G5: medication adherence must not touch or slow down fall detection.

docs/MEDICATION_EVAL_CRITERIA.md (G5):
* no diff against HEAD in the fall code paths and models;
* importing the adherence package pulls in no fall-detection module, no
  TensorFlow, no MediaPipe and no ultralytics;
* the monitor (pose features + sequence logic, no container model) costs
  mean <= 3 ms and p95 <= 6 ms per processed frame on this laptop;
* adherence is off by default.
"""
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FALL_PATHS = ["realtime_fall_detection.py", "src/posture", "src/gait", "src/detection", "models",
              "hybrid_evaluate.py", "evaluate_real_footage.py"]

# The one fall-code change the user approved (2026-11-29): undo commit b7d2dbc's changes to these
# files by restoring origin/main's versions (origin/main at d6075f6 = the pre-b7d2dbc code, plus
# main's knee rule in pipeline_utils.py). A path counts as approved only while its content is
# byte-identical to that version; any other edit still fails this guard.
RESTORE_SOURCE = "d6075f6"
APPROVED_RESTORE = {
    "evaluate_real_footage.py", "hybrid_evaluate.py", "realtime_fall_detection.py",
    "models/lstm_label_encoder.json", "models/lstm_posture.keras", "models/rf_posture.joblib",
    "src/posture/lstm/lstm_classifier.py", "src/posture/lstm/lstm_dataset.py",
    "src/posture/lstm/lstm_trainer.py", "src/posture/pipeline_utils.py", "src/posture/rf/rf_trainer.py",
}


def _git(*args):
    out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def _is_approved_restore(path):
    if path not in APPROVED_RESTORE:
        return False
    want = _git("rev-parse", f"{RESTORE_SOURCE}:{path}")
    have = _git("hash-object", "--", path)
    return want is not None and want == have


class FallCodeUntouchedTest(unittest.TestCase):
    @unittest.skipIf(shutil.which("git") is None, "git not available")
    def test_no_diff_in_fall_paths(self):
        tracked = subprocess.run(["git", "diff", "--name-only", "HEAD", "--", *FALL_PATHS], cwd=REPO_ROOT,
                                 capture_output=True, text=True)
        if tracked.returncode != 0:
            self.skipTest(f"git diff failed: {tracked.stderr[:200]}")
        changed = [p for p in tracked.stdout.split() if p and not _is_approved_restore(p)]
        self.assertEqual(changed, [], "fall-detection files changed:\n" + "\n".join(changed))
        untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "--", *FALL_PATHS],
                                   cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(untracked.stdout.strip(), "", "new files in fall-detection paths:\n" + untracked.stdout)


class ImportIsolationTest(unittest.TestCase):
    def test_adherence_imports_nothing_heavy_or_fall_related(self):
        code = (
            "import sys; sys.path.insert(0, r'%s');"
            "import src.adherence.monitor, src.adherence.decision, src.adherence.sequence,"
            " src.adherence.dashboard_adapter, src.adherence.eval.run_eval;"
            "bad = [m for m in sys.modules if m.split('.')[0] in ('tensorflow', 'mediapipe', 'ultralytics', 'torch',"
            " 'realtime_fall_detection', 'hybrid_evaluate') or m.startswith(('src.posture', 'src.gait', 'src.detection'))];"
            "print('BAD', bad)" % REPO_ROOT)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        self.assertIn("BAD []", out.stdout, out.stdout + out.stderr[-2000:])

    def test_switches_as_decided(self):
        # Team decision 2026-11-29: the module and the pill-path check are on. The parts with no real
        # model or data yet stay off.
        from src.adherence.config import load_config
        cfg = load_config()
        self.assertTrue(cfg.enabled)
        self.assertTrue(cfg.sequence.pill_path_check.enabled)
        self.assertFalse(cfg.container_detector.enabled)
        self.assertFalse(cfg.dashboard.enabled)
        self.assertFalse(cfg.vlm_review.enabled)


class MonitorCostTest(unittest.TestCase):
    def test_per_frame_cost_within_budget(self):
        from tests.test_adherence_frame import ZONE, Script, W, H
        from src.adherence.config import load_config
        from src.adherence.decision import DoseEntry
        from src.adherence.monitor import AdherenceMonitor
        from src.adherence.zones import MedicationZone

        s = Script(fps=10.0)
        for _ in range(20):                     # ~10 minutes of mixed activity
            s.hold(20).touch_zone().pill().hold(3).drink()
        cfg = load_config()
        mon = AdherenceMonitor(cfg, [DoseEntry("d", 1e9, "tablet", "oral", 1)], zone=MedicationZone(ZONE))
        for t, lm in s.frames:
            mon.push(t, lm, frame_size=(W, H))
        stats = mon.timing_summary()
        self.assertGreaterEqual(stats["n"], 4000)   # the monitor keeps the last 5000 timings
        print(f"\nmonitor cost per processed frame: mean {stats['mean_ms']:.3f} ms, p95 {stats['p95_ms']:.3f} ms, "
              f"max {stats['max_ms']:.3f} ms (n={stats['n']})")
        self.assertLessEqual(stats["mean_ms"], 3.0, stats)
        self.assertLessEqual(stats["p95_ms"], 6.0, stats)


class FallLatencyWithAdherenceTest(unittest.TestCase):
    """benchmarks/adherence_fall_latency.py in miniature: the real fall step
    (build_pose_row + classify_posture_and_fall) timed alone and with the
    adherence monitor + a busy VLM worker running, on synthetic poses."""

    def test_fall_step_not_slowed_by_adherence(self):
        sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
        import adherence_fall_latency as bench
        from tests.test_adherence_frame import Script, W, H
        s = Script(fps=30.0)
        for _ in range(6):
            s.hold(3).touch_zone().pill().hold(2).drink()
        frames = [(t, lm, W, H) for t, lm in s.frames]
        res = bench.benchmark(frames, rounds=2)
        a, b = res["fall_only"], res["fall_with_adherence"]
        print(f"\nfall step mean {a['mean_ms']:.3f} ms alone vs {b['mean_ms']:.3f} ms with adherence + busy VLM worker")
        self.assertLessEqual(b["mean_ms"], a["mean_ms"] * 1.25 + 0.1, res)


if __name__ == "__main__":
    unittest.main()
