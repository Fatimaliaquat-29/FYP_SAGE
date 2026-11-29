"""Does medication adherence (monitor + busy VLM worker) slow down fall detection?

    python benchmarks/adherence_fall_latency.py                    # default team clip
    python benchmarks/adherence_fall_latency.py --video path.mp4 --rounds 3

Measures the per-frame time of the fall-detection step exactly as
realtime_fall_detection.run() does it (build_pose_row + classify_posture_and_fall,
heuristic path), on real MediaPipe landmarks from a team clip, in two modes run
alternately:
  A  fall only;
  B  fall + AdherenceMonitor.push on the same landmarks, with the shared
     VLMWorker kept busy by medication reviews (a mock transport that waits like
     a network call).
The fall code is only imported and called, never changed. Writes
results/medication_adherence/fall_latency_benchmark.{md,json}.
"""

import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_VIDEO = REPO_ROOT / "Testing" / "Hussain Testing 7-23-26" / "normal.mp4"
OUT = REPO_ROOT / "results" / "medication_adherence"


def landmarks_from_video(video, max_frames=600):
    import cv2
    import numpy as np
    from src.adherence.mp_compat import import_mediapipe
    mp = import_mediapipe()
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(REPO_ROOT / "models" / "pose_landmarker_full.task")),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    lm = vision.PoseLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    try:
        while len(out) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            t = len(out) / fps
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                               data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int(t * 1000))
            if res.pose_landmarks:
                arr = np.array([[p.x, p.y, p.z, p.visibility] for p in res.pose_landmarks[0]])
            else:
                arr = None
            out.append((t, arr, frame.shape[1], frame.shape[0]))
    finally:
        cap.release()
        lm.close()
    return out


def fall_step(pu, frames_lm, previous, i, t, arr):
    landmarks = [(float(x), float(y)) for x, y in arr[:, :2]] if arr is not None else []
    vis = [float(v) for v in arr[:, 3]] if arr is not None else None
    row = pu.build_pose_row(timestamp=str(t), frame=i, landmarks=landmarks, visibility=vis)
    res = pu.classify_posture_and_fall(row, previous_rows=previous)
    row.update(res)
    previous.append(row)
    if len(previous) > 60:
        del previous[:-60]


def run_mode(frames_lm, with_adherence):
    import numpy as np
    from src.posture import pipeline_utils as pu
    from src.adherence.config import load_config
    from src.adherence.decision import DoseEntry
    from src.adherence.monitor import AdherenceMonitor
    from src.adherence.vlm_review import make_parser
    from src.vlm.worker import VLMWorker

    pu.reset_session_state()
    previous, fall_ms, total_ms = [], [], []
    mon = worker = feeder = None
    stop = threading.Event()
    if with_adherence:
        cfg = load_config(overrides={"vlm_review.enabled": True})
        parser = make_parser()

        def transport(job):                       # waits like a real network call to llama-server
            time.sleep(0.2)
            return {"ok": True, "parsed": parser(json.dumps({"answer": "YES", "reason": "bench"}))}

        worker = VLMWorker(transport, adherence_per_hour=10 ** 6, adherence_queue_max=4, fall_cooldown_s=0)

        def feed():                               # keep the worker busy for the whole run
            while not stop.is_set():
                worker.submit_adherence("medication_review", {"frames": None})
                time.sleep(0.05)

        feeder = threading.Thread(target=feed, daemon=True)
        feeder.start()
        mon = AdherenceMonitor(cfg, [DoseEntry("d", 1e9, "tablet", "oral", 1)])
    try:
        for i, (t, arr, w, h) in enumerate(frames_lm):
            t0 = time.perf_counter()
            fall_step(pu, frames_lm, previous, i, t, arr)
            t1 = time.perf_counter()
            if mon is not None:
                mon.push(t, arr, frame_size=(w, h))
            t2 = time.perf_counter()
            fall_ms.append((t1 - t0) * 1000)
            total_ms.append((t2 - t0) * 1000)
    finally:
        stop.set()
        if worker is not None:
            worker.stop()
    return fall_ms, total_ms, (mon.timing_summary() if mon else None)


def stats(v):
    s = sorted(v)
    return {"n": len(s), "mean_ms": statistics.fmean(s), "p95_ms": s[int(0.95 * (len(s) - 1))], "max_ms": s[-1]}


def benchmark(frames_lm, rounds=3):
    a_fall, b_fall, b_total, mon_stats = [], [], [], []
    for _ in range(rounds):                       # alternate A and B to spread machine noise evenly
        fa, _, _ = run_mode(frames_lm, False)
        fb, tb, ms = run_mode(frames_lm, True)
        a_fall += fa
        b_fall += fb
        b_total += tb
        mon_stats.append(ms)
    return {"fall_only": stats(a_fall), "fall_with_adherence": stats(b_fall),
            "fall_plus_monitor_total": stats(b_total), "monitor_runs": mon_stats}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--video", default=str(DEFAULT_VIDEO))
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()
    frames_lm = landmarks_from_video(args.video, args.frames)
    res = benchmark(frames_lm, args.rounds)
    res["video"] = str(Path(args.video).relative_to(REPO_ROOT)) if Path(args.video).is_absolute() else args.video
    a, b, t = res["fall_only"], res["fall_with_adherence"], res["fall_plus_monitor_total"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fall_latency_benchmark.json").write_text(json.dumps(res, indent=1, default=str))
    lines = ["# Fall-detection latency with medication adherence running (benchmark)", "",
             f"Clip: `{res['video']}`, {len(frames_lm)} frames x {args.rounds} rounds, alternating modes. Fall step = "
             "build_pose_row + classify_posture_and_fall (heuristic), as in realtime_fall_detection.run(). "
             "Mode B also runs AdherenceMonitor.push and keeps the VLM worker busy with medication reviews.", "",
             "| Mode | Fall step mean | Fall step p95 | Fall step max |", "|---|---|---|---|",
             f"| A: fall only | {a['mean_ms']:.3f} ms | {a['p95_ms']:.3f} ms | {a['max_ms']:.2f} ms |",
             f"| B: fall + adherence + busy VLM worker | {b['mean_ms']:.3f} ms | {b['p95_ms']:.3f} ms | "
             f"{b['max_ms']:.2f} ms |", "",
             f"- Change in the fall step's mean: {b['mean_ms'] - a['mean_ms']:+.3f} ms; p95: "
             f"{b['p95_ms'] - a['p95_ms']:+.3f} ms.",
             f"- Fall step + monitor together in mode B: mean {t['mean_ms']:.3f} ms, p95 {t['p95_ms']:.3f} ms "
             "(the monitor runs after the fall decision, so it never delays the alert itself).",
             "- MediaPipe (shared by both, ~tens of ms per frame on CPU) is outside both numbers."]
    (OUT / "fall_latency_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
