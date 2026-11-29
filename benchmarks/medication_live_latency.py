"""Does the live medication hook slow the dashboard's fall loop? (step 6 check)

    python benchmarks/medication_live_latency.py                       # default team clip, 3 rounds
    python benchmarks/medication_live_latency.py --video path.mov --rounds 3

Runs the real VideoProcessingService (MediaPipe pose + heuristic fall + gait; object detection
off to keep it short) over one clip as fast as it can (no pacing), alternating runs WITHOUT and
WITH the medication hook (ABAB...), against a throwaway database in a temporary folder that has
a medicine due now and a medicine spot, so the hook does real work. Reports the loop's time per
frame and the hook's own time per call. The clip is only read; nothing is written next to it.
"""

import argparse
import json
import statistics
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "dashboard"))
sys.path.insert(0, str(REPO))

DEFAULT_VIDEO = REPO / "yolo_testing" / "Training" / "With people" / "people_top_loungeSit.MOV"
OUT = REPO / "results" / "medication_adherence"


class TimedHook:
    def __init__(self, hook):
        self.hook, self.ms = hook, []

    def on_frame(self, *a, **kw):
        t0 = time.perf_counter()
        self.hook.on_frame(*a, **kw)
        self.ms.append((time.perf_counter() - t0) * 1000.0)


def make_db(folder):
    from sage_dashboard import medication, queries
    from sage_dashboard.sources import JsonFileSource, ingest
    db = Path(folder) / "bench.sqlite3"
    queries.create_database(db)
    conn = queries.connect(db)
    ingest(conn, JsonFileSource(json.dumps({"format_version": 1, "patients": [
        {"id": "P001", "name": "Bench Person", "age": 80, "room": "Lounge"}], "events": []}).encode(), "bench.json"))
    conn.close()
    medication.apply_schema(db)
    conn = queries.connect(db)
    now = datetime.now().astimezone()
    plan = {"name": "Bench tablets", "form": "tablet", "method": "tablet", "n_per_dose": 1, "window_before_min": 30,
            "window_after_min": 60, "late_grace_min": 60, "reminder_enabled": 0}
    queries.save_medication_plan(conn, 1, plan, [now.strftime("%H:%M")], None)
    queries.save_medication_spot(conn, 1, (0.3, 0.4, 0.7, 0.8), None)
    conn.close()
    return db


def run_once(video, db, pipeline, with_hook):
    from sage_dashboard.demo_service import VideoProcessingService
    from sage_dashboard.medication_live import LiveMedicationHook
    hook = TimedHook(LiveMedicationHook(db, "P001")) if with_hook else None
    svc = VideoProcessingService(video_path=video, db_path=db, pipeline=pipeline, patient_external_id="P001",
                                 pace_to_video=False, loop_playlist=False, medication=hook)
    t0 = time.perf_counter()
    svc.start()
    while svc.status()["state"] not in ("finished", "error", "stopped") or svc._thread.is_alive():
        time.sleep(0.05)
        if time.perf_counter() - t0 > 600:
            break
    elapsed = time.perf_counter() - t0
    st = svc.status()
    svc.stop(close=False)
    if st.get("error"):
        raise RuntimeError(st["error"])
    frames = st["frames_processed"]
    return {"frames": frames, "ms_per_frame": elapsed * 1000.0 / max(1, frames),
            "hook_ms": hook.ms if hook else [], "hook_errors": hook.hook.errors if hook else 0,
            "hook_status": hook.hook.status if hook else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(DEFAULT_VIDEO))
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()
    from sage_dashboard.demo_service import SagePipeline
    pipeline = SagePipeline(use_lstm=False, use_objects=False, use_gait=True)
    pipeline.load()
    with tempfile.TemporaryDirectory() as tmp:
        db = make_db(tmp)
        run_once(Path(args.video), db, pipeline, False)          # warm-up, not counted
        a, b, hook_ms, status, errors = [], [], [], None, 0
        for _ in range(args.rounds):
            a.append(run_once(Path(args.video), db, pipeline, False)["ms_per_frame"])
            r = run_once(Path(args.video), db, pipeline, True)
            b.append(r["ms_per_frame"])
            hook_ms += r["hook_ms"]
            status, errors = r["hook_status"], errors + r["hook_errors"]
    pipeline.close()
    hook_ms.sort()
    res = {"video": str(Path(args.video).relative_to(REPO)) if Path(args.video).is_relative_to(REPO) else args.video,
           "rounds": args.rounds, "loop_ms_per_frame_without_hook": a, "loop_ms_per_frame_with_hook": b,
           "median_without": statistics.median(a), "median_with": statistics.median(b),
           "hook_ms_mean": statistics.mean(hook_ms) if hook_ms else None,
           "hook_ms_p95": hook_ms[int(0.95 * (len(hook_ms) - 1))] if hook_ms else None,
           "hook_ms_max": hook_ms[-1] if hook_ms else None, "hook_calls": len(hook_ms),
           "hook_status": status, "hook_errors": errors,
           "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "medication_live_latency.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    lines = ["# Live medication hook: fall-loop latency (step 6)", "",
             f"Clip `{res['video']}`, {args.rounds} rounds, ABAB order, no pacing, object detection off.", "",
             "| | Loop time per frame (median of rounds) | Rounds |", "|---|---|---|",
             f"| Without the medication hook | {res['median_without']:.1f} ms | "
             + ", ".join(f"{x:.1f}" for x in a) + " |",
             f"| With the medication hook | {res['median_with']:.1f} ms | " + ", ".join(f"{x:.1f}" for x in b) + " |",
             "", f"Hook's own time per frame: mean {res['hook_ms_mean']:.3f} ms, p95 {res['hook_ms_p95']:.3f} ms, "
             f"max {res['hook_ms_max']:.2f} ms over {res['hook_calls']} calls; status: {status}; errors: {errors}."]
    (OUT / "medication_live_latency.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
