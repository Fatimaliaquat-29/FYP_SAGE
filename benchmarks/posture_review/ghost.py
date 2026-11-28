"""Ghost poses: how often does MediaPipe report a skeleton in rooms with nobody in them, and what does the
heuristic then say? Replays the cached extraction variants of the empty-room clips (cache_x/EMPTY_*__<variant>.pkl).

Usage (cwd = repo root): python benchmarks/posture_review/ghost.py [variant ...]
"""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import harness  # noqa: E402  (silences the pipeline logger, imports evaluate_real_footage)

erf = harness.erf
CORE = (11, 12, 23, 24)


def person_boxes(blob, cid, conf=0.4):
    boxes = blob.get("boxes")
    src = HERE / "cache_x" / f"{cid}__boxes.pkl"
    if boxes is None and src.exists():
        boxes = pickle.loads(src.read_bytes())["boxes"]
    if boxes is None:
        return None
    return [[b for b in fb if b[5] == 0 and b[4] >= conf] for fb in boxes]


def summarise(variant):
    out = {"variant": variant, "clips": {}, "frames": 0, "pose": 0, "core_seen": 0, "labels": Counter(),
           "fall_frames": 0, "clips_with_fall": 0, "yolo_person_frames": None}
    yolo_frames = 0
    have_boxes = True
    for path in sorted((HERE / "cache_x").glob(f"EMPTY_*__{variant}.pkl")):
        cid = path.name.split("__")[0]
        blob = pickle.loads(path.read_bytes())
        rows = blob["rows"]
        pose = sum(1 for r in rows if r["lm_0_x"] == r["lm_0_x"])
        core = sum(1 for r in rows if all((r.get(f"lm_{i}_visibility", np.nan) or 0) >= 0.5 for i in CORE))
        classified = erf.classify_frames(rows, clip_name=cid)
        labels = Counter(c["posture_label"] for c in classified)
        falls = sum(1 for c in classified if c.get("fall_detected"))
        pb = person_boxes(blob, cid)
        if pb is None:
            have_boxes = False
        else:
            yolo_frames += sum(1 for fb in pb if fb)
        out["clips"][cid] = {"frames": len(rows), "pose": pose, "core_seen": core, "labels": dict(labels),
                             "fall_frames": falls}
        out["frames"] += len(rows)
        out["pose"] += pose
        out["core_seen"] += core
        out["labels"].update(labels)
        out["fall_frames"] += falls
        out["clips_with_fall"] += falls > 0
    out["labels"] = dict(out["labels"])
    if have_boxes and out["clips"]:
        out["yolo_person_frames"] = yolo_frames
    return out


if __name__ == "__main__":
    variants = sys.argv[1:] or ["base", "conf70", "crop"]
    res = {}
    for v in variants:
        r = summarise(v)
        if not r["clips"]:
            continue
        res[v] = r
        n = r["frames"]
        print(f"== {v}: {len(r['clips'])} empty-room clips, {n} frames")
        print(f"   a skeleton is reported in {r['pose']} frames ({100 * r['pose'] / n:.1f}%); shoulders and hips "
              f"'seen' (visibility >= 0.5) in {r['core_seen']} ({100 * r['core_seen'] / n:.1f}%)")
        print(f"   heuristic labels: {r['labels']}; fall-flagged frames: {r['fall_frames']} in {r['clips_with_fall']} clips")
        if r["yolo_person_frames"] is not None:
            print(f"   frames where the detector (DCOS, conf 0.4) reports a person: {r['yolo_person_frames']}")
        for cid, c in r["clips"].items():
            print(f"     {cid:45s} frames {c['frames']:5d} skeleton {c['pose']:5d} core {c['core_seen']:5d} "
                  f"falls {c['fall_frames']:4d} {c['labels']}")
    (HERE / "ghost_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
