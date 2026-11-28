"""Run the adherence monitor on recorded clips, and score them against labels.

    # one clip, schedule given on the command line (seconds on the clip clock)
    python -m src.adherence.run_clip clip --video path/to/clip.mp4 --due 60 --form tablet --zone 0.7 0.55 0.85 0.7

    # all labelled custom footage (dose_windows.csv), real-data report
    python -m src.adherence.run_clip footage --split test

This is the path to the REAL numbers once our footage exists. It uses the
same MediaPipe model as the fall pipeline (a separate instance; the fall code
is not touched) and the same AdherenceMonitor the live system would use.
Reports follow docs/MEDICATION_EVAL_CRITERIA.md "Real-data criteria" order:
false Taken, missed-dose detection, confusion, dim light.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .config import REPO_ROOT, load_config, load_yaml
from .decision import DoseEntry
from .events import SAYS_TAKEN, UNCONFIRMED
from .monitor import AdherenceMonitor
from .zones import MedicationZone

POSE_MODEL = REPO_ROOT / "models" / "pose_landmarker_full.task"
EXPECTED_TAKEN = {"taken", "late", "double_dose"}


class PoseRunner:
    def __init__(self):
        from .mp_compat import import_mediapipe
        self.mp = import_mediapipe()
        from mediapipe.tasks.python import BaseOptions, vision
        opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
                                            running_mode=vision.RunningMode.VIDEO, num_poses=1)
        self.lm = vision.PoseLandmarker.create_from_options(opts)

    def __call__(self, frame_bgr, ts_ms):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts_ms)
        if not res.pose_landmarks:
            return None, None
        lm = np.array([[p.x, p.y, p.z, p.visibility] for p in res.pose_landmarks[0]])
        world = (np.array([[p.x, p.y, p.z] for p in res.pose_world_landmarks[0]])
                 if res.pose_world_landmarks else None)
        return lm, world

    def close(self):
        self.lm.close()


def run_video(video, doses, cfg, zone=None, detector=None, rotation=None):
    """Outcomes for one clip. Frames are processed at the monitor's rate cap."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        # Never turn an unreadable file into an UNKNOWN outcome.
        raise FileNotFoundError(f"cannot open video: {video}")
    pose = PoseRunner()
    mon = AdherenceMonitor(cfg, doses, zone=zone, container_detector=detector)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / cfg.processing.max_rate_hz)))
    idx, t, outs = 0, 0.0, []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                if rotation is not None:
                    frame = cv2.rotate(frame, rotation)
                t = idx / fps
                lm, world = pose(frame, int(t * 1000))
                outs += mon.push(t, lm, world=world, frame=frame)
            idx += 1
    finally:
        cap.release()
        pose.close()
    outs += mon.finalize(t + 1.0)
    return outs, mon


def _dose_from_row(r, cfg):
    """A dose-window row -> DoseEntry whose window matches the labelled one."""
    w0, w1 = float(r["window_start_s"]), float(r["window_end_s"])
    # due time so that window_bounds() reproduces [w0, w1] as closely as the config allows
    due = w0 + cfg.decision.window_before_min * 60.0
    return DoseEntry(r.get("dose_id") or "dose", due, r["form"], r["method"], int(r["n_expected"])), (w0, w1)


def score_footage(split="test", config=None):
    from .data.custom_footage import check_dataset, load_settings, read_csv
    from .eval.metrics import rate
    settings = load_settings()
    check = check_dataset(settings, open_videos=False)
    if not check["ok"]:
        raise SystemExit("dataset check failed:\n" + "\n".join(check["problems"]))
    root = settings["root"]
    _, sessions = read_csv(root / "sessions.csv")
    _, doses = read_csv(root / "labels" / "dose_windows.csv")
    split_of = {s["session_id"]: s for s in sessions}
    zones = load_yaml(root / "zones.yaml") if (root / "zones.yaml").is_file() else {}
    rows = []
    for r in doses:
        session_id = r["clip"].split("_")[0]
        sess = split_of.get(session_id)
        if sess is None or sess["split"] != split:
            continue
        w0, w1 = float(r["window_start_s"]), float(r["window_end_s"])
        # The labelled window is used as-is: before = 0, after = its length.
        cfg = load_config(config, overrides={"decision.window_before_min": 0.0,
                                             "decision.window_after_min": (w1 - w0) / 60.0,
                                             "camera.distance_m": float(sess["camera_distance_m"] or 4.0),
                                             "camera.elevation_deg": float(sess["camera_elevation_deg"] or 35.0)})
        dose = DoseEntry(r["dose_id"], w0, r["form"], r["method"], int(r["n_expected"]))
        rect = zones.get(sess["camera_id"])
        outs, _ = run_video(root / "clips" / session_id / r["clip"], [dose], cfg,
                            zone=MedicationZone(rect) if rect else None)
        rows.append({"clip": r["clip"], "expected": r["expected"], "outcome": outs[0].outcome,
                     "light": sess["light"], "form": r["form"], "method": r["method"]})
    not_taken = [x for x in rows if x["expected"] not in EXPECTED_TAKEN and x["expected"] != "not_visible"]
    report = {
        "split": split, "n": len(rows),
        "false_taken": rate(not_taken, lambda x: x["outcome"] in SAYS_TAKEN),
        "missed_detection": rate([x for x in rows if x["expected"] == "missed"],
                                 lambda x: x["outcome"] in ("MISSED", UNCONFIRMED)),
        "taken_recall": rate([x for x in rows if x["expected"] == "taken"], lambda x: x["outcome"] == "TAKEN"),
        "dim_false_taken": rate([x for x in not_taken if x["light"] == "dim"], lambda x: x["outcome"] in SAYS_TAKEN),
        "dim_taken_recall": rate([x for x in rows if x["expected"] == "taken" and x["light"] == "dim"],
                                 lambda x: x["outcome"] == "TAKEN"),
        "rows": rows,
    }
    out = REPO_ROOT / "results" / "medication_adherence" / f"footage_{split}.json"
    out.write_text(json.dumps(report, indent=1))
    return report


def main():
    ap = argparse.ArgumentParser(description="Run the adherence monitor on clips")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clip")
    c.add_argument("--video", required=True)
    c.add_argument("--due", type=float, required=True, help="due time, seconds into the clip")
    c.add_argument("--form", default="tablet", choices=("tablet", "liquid"))
    c.add_argument("--method", default=None)
    c.add_argument("--n", type=int, default=1)
    c.add_argument("--zone", type=float, nargs=4, default=None)
    c.add_argument("--window-min", type=float, default=None, help="window length after due, minutes")
    f = sub.add_parser("footage")
    f.add_argument("--split", default="test", choices=("train", "test"))
    args = ap.parse_args()
    if args.cmd == "clip":
        ov = {"decision.window_before_min": 0.0}
        if args.window_min is not None:
            ov["decision.window_after_min"] = args.window_min
        cfg = load_config(overrides=ov)
        method = args.method or ("oral" if args.form == "tablet" else "direct")
        outs, mon = run_video(args.video, [DoseEntry("clip", args.due, args.form, method, args.n)], cfg,
                              zone=MedicationZone(args.zone) if args.zone else None)
        print(json.dumps({"outcomes": [o.as_dict() for o in outs], "timing": mon.timing_summary()},
                         indent=1, default=str))
    else:
        rep = score_footage(args.split)
        print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
