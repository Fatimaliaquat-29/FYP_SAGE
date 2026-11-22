"""Posture review harness: the heuristic's posture labels vs the hand-written ground truth, on the cached
MediaPipe keypoints of the 64 team clips (benchmarks/pose_yolo26/cache, written by benchmark_pose.py).

No video is decoded and no model runs here: it replays cached keypoints through src/posture/pipeline_utils.py.
Scoring is evaluate_real_footage.py's own (score_posture / score_fall), so numbers are comparable with
benchmarks/pose_yolo26/results/summary.md.

Usage (cwd = repo root):  python benchmarks/posture_review/harness.py [name]   -> results_<name>.json + frames_<name>.pkl
"""
import json
import logging
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
CACHE = ROOT / "benchmarks" / "pose_yolo26" / "cache"
TESTING = ROOT / "Testing"
FOLDER_TAGS = {"Hussain Testing 7-23-26": "H0723", "Hussain Testing 7-30-26": "H0730",
               "Hussain Testing 8-2-26": "H0802", "Sanawar Testing 7-22-26": "S0722",
               "Sanawar Testing 7-25-26": "S0725", "Sanawar Testing 8-7-26": "S0807"}

import evaluate_real_footage as erf  # noqa: E402

logging.getLogger("posture_pipeline").setLevel(logging.CRITICAL + 1)
CLASSES = ["Standing", "Sitting", "Lying", "Unknown"]


def clips(variant=None):
    """variant None = the October cache of benchmark_pose.py; otherwise cache_x/<clip>__<variant>.pkl (extract.py)."""
    out = {}
    for folder, tag in FOLDER_TAGS.items():
        d = TESTING / folder
        if not d.exists():
            continue
        for video, gt, name in erf.discover_clips(str(d)):
            cid = f"{tag}_{name}"
            cache = CACHE / f"{cid.replace('/', '_').replace(' ', '_')}__mediapipe.pkl"
            if not cache.exists():
                continue
            if variant is not None:
                cache = OUT / "cache_x" / f"{cid}__{variant}.pkl"
                if not cache.exists():
                    continue
            try:
                erf.load_ground_truth(gt)
            except Exception:
                continue
            out[cid] = {"video": video, "gt": gt, "cache": cache}
    return out


def run(classify=None, keep_frames=False, variant=None, skip=()):
    """classify(rows, clip_id) -> classified rows; default = the repo's classify_frames."""
    classify = classify or (lambda rows, cid: erf.classify_frames(rows, clip_name=cid))
    conf = {g: Counter() for g in CLASSES}
    per_clip, frames = {}, []
    falls = {"tp": [], "fn": [], "adl_fp": [], "adl_ok": []}
    for cid, c in clips(variant).items():
        if cid in skip:
            continue
        blob = pickle.loads(c["cache"].read_bytes())
        rows, fps, total = blob["rows"], blob["fps"], blob["total_frames"]
        gt_df = erf.load_ground_truth(c["gt"])
        frame_gt = erf.build_frame_gt(gt_df, fps, total)
        window = erf.get_fall_window(gt_df, fps)
        classified = classify(rows, cid)
        acc, confusion, _ = erf.score_posture(classified, frame_gt)
        n = sum(sum(v.values()) for v in confusion.values())
        for g, preds in confusion.items():
            for p, k in preds.items():
                conf.setdefault(g, Counter())[p] += k
        fall = erf.score_fall(classified, window)
        if window is not None:
            falls["tp" if fall["result"] == "true_positive" else "fn"].append(cid)
        else:
            falls["adl_fp" if fall["result"] == "false_positive" else "adl_ok"].append(cid)
        per_clip[cid] = {"accuracy": acc, "frames": n, "fall": fall["result"],
                         "confusion": {g: dict(v) for g, v in confusion.items() if sum(v.values())}}
        if keep_frames:
            for r in classified:
                fn = int(r.get("frame_number", 0))
                if fn in frame_gt.index:
                    e = frame_gt.loc[fn]
                    r["_clip"], r["_gt"], r["_ignore"] = cid, str(e["gt_label"]).strip().capitalize(), bool(e["ignore"])
                    r["_size"] = blob.get("size")
                    frames.append(r)
    total = sum(sum(v.values()) for v in conf.values())
    correct = sum(conf[g][g] for g in conf)
    res = {"clips": len(per_clip), "frames": total, "accuracy": 100.0 * correct / total,
           "confusion": {g: dict(v) for g, v in conf.items() if sum(v.values())},
           "recall": {g: 100.0 * conf[g][g] / sum(conf[g].values()) for g in conf if sum(conf[g].values())},
           "falls": {k: len(v) for k, v in falls.items()}, "fall_lists": falls, "per_clip": per_clip}
    return res, frames


def show(res, title=""):
    print(f"== {title}: {res['clips']} clips, {res['frames']} frames, posture accuracy {res['accuracy']:.1f}%")
    print("   recall " + ", ".join(f"{g} {v:.1f}%" for g, v in res["recall"].items()))
    for g, v in res["confusion"].items():
        print(f"   GT {g:9s} -> " + ", ".join(f"{p} {v.get(p, 0)}" for p in CLASSES))
    f = res["falls"]
    print(f"   falls caught {f['tp']}/{f['tp'] + f['fn']}; no-fall clips with a false alarm {f['adl_fp']}/{f['adl_fp'] + f['adl_ok']}")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    variant = sys.argv[2] if len(sys.argv) > 2 else None
    res, frames = run(keep_frames=True, variant=variant)
    show(res, name)
    (OUT / f"results_{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(OUT / f"frames_{name}.pkl", "wb") as fh:
        pickle.dump(frames, fh)
