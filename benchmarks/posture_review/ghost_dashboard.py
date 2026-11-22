"""Empty rooms through the dashboard's own logic: default MediaPipe keypoints (cache_x/*__base.pkl), the DCOS
detector's person boxes (cache_x/*__boxes.pkl, conf >= 0.4), the dashboard's person check (activity.ActivityTracker)
and its fall-alert rule (demo_service.EventTracker, a fall frame only counts while the pose is trusted).

Usage (cwd = repo root): python benchmarks/posture_review/ghost_dashboard.py
"""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(HERE))
import harness  # noqa: E402
from sage_dashboard.activity import ActivityTracker  # noqa: E402
from sage_dashboard.demo_service import EventTracker  # noqa: E402

erf = harness.erf


def main():
    out = {}
    for path in sorted((HERE / "cache_x").glob("EMPTY_*__base.pkl")):
        cid = path.name.split("__")[0]
        blob = pickle.loads(path.read_bytes())
        boxes = pickle.loads((HERE / "cache_x" / f"{cid}__boxes.pkl").read_bytes())["boxes"]
        w, h = pickle.loads((HERE / "cache_x" / f"{cid}__boxes.pkl").read_bytes())["size"]
        rows = blob["rows"]
        classified = erf.classify_frames(rows, clip_name=cid)
        act, ev = ActivityTracker(), EventTracker()
        drawn = alerts_on = alerts_off = trusted_fall = 0
        ev_off = EventTracker()
        acts = Counter()
        for r, c, fb in zip(rows, classified, boxes):
            t = r["timestamp"]
            lms = [] if r["lm_0_x"] != r["lm_0_x"] else [(r[f"lm_{i}_x"], r[f"lm_{i}_y"]) for i in range(33)]
            vis = [] if not lms else [r[f"lm_{i}_visibility"] for i in range(33)]
            people = [(b[0] / w, b[1] / h, b[2] / w, b[3] / h) for b in fb if b[5] == 0 and b[4] >= 0.4]
            act.update(t, c["posture_label"], lms, vis, people, ev.alarm_active, aspect=w / h)
            acts[act.activity] += 1
            if lms and act.pose_trusted:
                drawn += 1                       # a skeleton the realtime view would still draw
            fall = bool(c.get("fall_detected"))
            trusted_fall += fall and act.pose_trusted
            alerts_on += sum(e["type"] == "fall_alert" for e in ev.update(t, fall and act.pose_trusted))
            alerts_off += sum(e["type"] == "fall_alert" for e in ev_off.update(t, fall))
        out[cid] = {"frames": len(rows), "skeleton_frames": sum(1 for r in rows if r["lm_0_x"] == r["lm_0_x"]),
                    "person_box_frames": sum(1 for fb in boxes if any(b[5] == 0 and b[4] >= 0.4 for b in fb)),
                    "skeleton_drawn_with_check": drawn,
                    "fall_frames": sum(1 for c in classified if c.get("fall_detected")),
                    "fall_frames_counted_with_check": trusted_fall,
                    "alerts_without_check": alerts_off, "alerts_with_check": alerts_on, "activities": dict(acts)}
        print(cid, out[cid], flush=True)
    tot = {k: sum(v[k] for v in out.values()) for k in next(iter(out.values())) if k != "activities"}
    print("TOTAL", tot)
    (HERE / "ghost_dashboard_results.json").write_text(json.dumps({"clips": out, "total": tot}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
