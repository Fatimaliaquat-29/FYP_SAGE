"""Phase 0 gate: can the pose model see the wrist and the mouth at our camera distance?

    python -m src.adherence.phase0_visibility                # all existing team clips
    python -m src.adherence.phase0_visibility --fps 2 --limit 5

Runs MediaPipe Pose (the same .task model the fall pipeline uses) on the
existing team clips at ~2 sampled frames per second and measures, per clip:
  * how often a person is found;
  * how often a hand point (wrist or index) and a mouth point (mouth corner or
    nose) are both visible (>= 0.5) -- a "usable" frame for hand-to-mouth;
  * the person's estimated distance from the camera (shoulder width in pixels,
    assumed lens) and how many pixels a 4 cm pill bottle would cover there;
  * the same usable share after shrinking the frame to SIMULATE the person
    standing at 3, 4 and 5 m (only when they were closer than that).

LIMITS, stated in the report:
  * These clips were NOT filmed from a high corner, and nobody takes pills in
    them. Shrinking simulates distance, not the downward angle. The gate is
    provisional and must be re-run on the Phase 1 pilot footage.
  * Distance comes from an assumed 69 degree lens and 0.38 m shoulders.
Read-only: the clips are only read (Reserved/ and held_out/ included, which is
allowed for evaluation; nothing here trains on them).

Gate (docs/MEDICATION_EVAL_CRITERIA.md G4): median usable share across clips
>= 80% at native resolution AND >= 70% at simulated 4 m; otherwise the fallback
(cup/container box next to the face + VLM) is switched on by default.
"""

import argparse
import json
import math
import statistics
from pathlib import Path

import cv2
import numpy as np

from .config import REPO_ROOT, load_config
from .mp_compat import import_mediapipe
from . import pose_features as pf

CLIP_ROOTS = ("Testing", "yolo_testing", "test_footage")
EXTS = (".mp4", ".mov", ".avi")
MODEL = REPO_ROOT / "models" / "pose_landmarker_full.task"
SIM_DISTANCES = (3.0, 4.0, 5.0)
SHOULDER_M = 0.38
BOTTLE_M = 0.04
VIS = 0.5
OUT_DIR = REPO_ROOT / "results" / "medication_adherence"


def find_clips(roots=CLIP_ROOTS):
    seen, clips = set(), []
    for root in roots:
        base = REPO_ROOT / root
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.suffix.lower() not in EXTS:
                continue
            if p.parent.name.lower() == "empty" or p.name.lower().startswith("empty"):
                continue
            key = (p.name.lower(), p.stat().st_size)
            if key in seen:            # the same clip copied into two folders
                continue
            seen.add(key)
            clips.append(p)
    return clips


def camera_height_tag(path):
    name = path.name.lower()
    for tag in ("top", "mid", "ground"):
        if f"_{tag}_" in name or name.startswith(f"{tag}_") or f"people_{tag}" in name:
            return tag
    return "unknown"


def focal_px(frame_w, hfov_deg):
    return (frame_w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def frame_metrics(lm, w, h):
    """Visibility flags and pixel sizes for one pose (None if no person)."""
    if lm is None:
        return None
    v = lm[:, 3]
    hand = any(v[i] >= VIS for i in (pf.LEFT_WRIST, pf.RIGHT_WRIST, pf.LEFT_INDEX, pf.RIGHT_INDEX))
    wrist = any(v[i] >= VIS for i in (pf.LEFT_WRIST, pf.RIGHT_WRIST))
    mouth_corners = v[pf.MOUTH_LEFT] >= VIS and v[pf.MOUTH_RIGHT] >= VIS
    mouth = mouth_corners or v[pf.NOSE] >= VIS
    shoulder_px = None
    if v[pf.LEFT_SHOULDER] >= VIS and v[pf.RIGHT_SHOULDER] >= VIS:
        d = (lm[pf.LEFT_SHOULDER, :2] - lm[pf.RIGHT_SHOULDER, :2]) * (w, h)
        shoulder_px = float(np.hypot(*d))
    mouth_px = None
    if mouth_corners:
        d = (lm[pf.MOUTH_LEFT, :2] - lm[pf.MOUTH_RIGHT, :2]) * (w, h)
        mouth_px = float(np.hypot(*d))
    return {"hand": hand, "wrist": wrist, "mouth": mouth, "usable": hand and mouth,
            "shoulder_px": shoulder_px, "mouth_px": mouth_px}


class _Landmarkers:
    """One VIDEO-mode landmarker per condition (timestamps must rise per instance)."""

    def __init__(self, mp, conditions):
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        opts = lambda: vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)),
            running_mode=vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
        self.lms = {c: vision.PoseLandmarker.create_from_options(opts()) for c in conditions}

    def detect(self, cond, rgb, ts_ms):
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self.lms[cond].detect_for_video(image, ts_ms)
        if not res.pose_landmarks:
            return None
        return np.array([[p.x, p.y, p.z, p.visibility] for p in res.pose_landmarks[0]])

    def close(self):
        for lm in self.lms.values():
            lm.close()


def _rotation(path):
    try:
        from src.detection.footage_rotation import get_rotation, needs_verification
    except Exception:
        return None, False
    rot = get_rotation(path)
    return rot, bool(needs_verification(path)) and rot is None


def analyse_clip(path, mp, cfg, fps=2.0, max_frames=None):
    rot, unverified = _rotation(path)
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / fps)))
    conds = ["native"] + [f"{d:g}m" for d in SIM_DISTANCES]
    lms = _Landmarkers(mp, conds)
    per = {c: [] for c in conds}
    est_dist = []
    idx = taken = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step:
                idx += 1
                continue
            if rot is not None:
                frame = cv2.rotate(frame, rot)
            ts = int(idx * 1000.0 / src_fps)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            m = frame_metrics(lms.detect("native", rgb, ts), w, h)
            per["native"].append(m)
            d_est = None
            if m and m["shoulder_px"]:
                d_est = focal_px(w, cfg.camera.horizontal_fov_deg) * SHOULDER_M / m["shoulder_px"]
                est_dist.append(d_est)
            for d in SIM_DISTANCES:
                c = f"{d:g}m"
                if d_est is None or d_est >= d:
                    per[c].append(m)          # already that far (or unknown): native frame stands in
                    continue
                f = d_est / d
                small = cv2.resize(rgb, (max(32, int(w * f)), max(32, int(h * f))), interpolation=cv2.INTER_AREA)
                per[c].append(frame_metrics(lms.detect(c, small, ts), small.shape[1], small.shape[0]))
            idx += 1
            taken += 1
            if max_frames and taken >= max_frames:
                break
    finally:
        cap.release()
        lms.close()

    def share(ms, key):
        found = [x for x in ms if x]
        return (sum(1 for x in found if x[key]) / len(found)) if found else None

    out = {"clip": str(path.relative_to(REPO_ROOT)).replace("\\", "/"), "camera_height": camera_height_tag(path),
           "rotation_unverified": unverified, "sampled": taken}
    for c in conds:
        ms = per[c]
        out[c] = {"person_found": (sum(1 for x in ms if x) / len(ms)) if ms else None,
                  "usable": share(ms, "usable"), "wrist": share(ms, "wrist"), "mouth": share(ms, "mouth")}
    nat = [x for x in per["native"] if x]
    mouth_px = [x["mouth_px"] for x in nat if x["mouth_px"]]
    out["median_mouth_px"] = statistics.median(mouth_px) if mouth_px else None
    out["est_distance_m"] = statistics.median(est_dist) if est_dist else None
    if out["est_distance_m"]:
        cap = cv2.VideoCapture(str(path))
        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap.release()
        if rot in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            w, h = h, w
        fpx = focal_px(w, cfg.camera.horizontal_fov_deg)
        out["bottle_px_here"] = fpx * BOTTLE_M / out["est_distance_m"]
    return out


def gate(results):
    usable = lambda c: [r[c]["usable"] for r in results if r[c]["usable"] is not None and not r["rotation_unverified"]]
    nat, at4 = usable("native"), usable("4m")
    med_nat = statistics.median(nat) if nat else None
    med_4 = statistics.median(at4) if at4 else None
    passed = med_nat is not None and med_4 is not None and med_nat >= 0.80 and med_4 >= 0.70
    return {"median_usable_native": med_nat, "median_usable_4m": med_4, "clips_counted": len(nat),
            "pass": passed, "fallback_on_by_default": not passed}


def bottle_px_table(cfg):
    rows = []
    for w in (1920, 1280):
        fpx = focal_px(w, cfg.camera.horizontal_fov_deg)
        for d in (3.0, 4.0, 5.0):
            native = fpx * BOTTLE_M / d
            rows.append((w, d, native, native * 640 / w))
    return rows


def write_report(results, g, cfg, path):
    pct = lambda v: "n/a" if v is None else f"{100 * v:.0f}%"
    L = ["# Phase 0: pose visibility on existing team clips (gate G4)", "",
         "**Provisional.** These clips were not filmed from a high corner and nobody takes pills in them. "
         "Shrinking the frame simulates a farther person, not the downward viewing angle. Re-run this on the "
         "Phase 1 pilot footage before trusting it.", "",
         "A frame is *usable* when a hand point (wrist or index finger) and a mouth point (mouth corner or nose) "
         "both have visibility >= 0.5. Shares are over frames where MediaPipe found a person.", "",
         "## Gate", "",
         f"- Median usable share, native resolution: **{pct(g['median_usable_native'])}** (needs >= 80%)",
         f"- Median usable share, simulated 4 m: **{pct(g['median_usable_4m'])}** (needs >= 70%)",
         f"- Clips counted: {g['clips_counted']} (clips with an unverified rotation are left out)",
         f"- Result: **{'PASS' if g['pass'] else 'FAIL'}** -> fallback (cup/container box next to the face + "
         f"VLM) {'stays off' if g['pass'] else 'is switched ON by default'}", "",
         "## Pixel budget for a 4 cm pill bottle (assumed 69 degree lens)", "",
         "| Frame width | Distance | Bottle width in the frame | If the whole frame is shrunk to 640 |",
         "|---|---|---|---|"]
    for w, d, native, shrunk in bottle_px_table(cfg):
        L.append(f"| {w} px | {d:g} m | {native:.0f} px | {shrunk:.0f} px |")
    L += ["", "## Per clip", "",
          "| Clip | Cam height | Est. distance | Person found | Usable native | Usable 3 m | Usable 4 m | "
          "Usable 5 m | Wrist native | Mouth native | Mouth width px | Bottle px here |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        flag = " (rotation unverified)" if r["rotation_unverified"] else ""
        dist = "n/a" if not r["est_distance_m"] else f"{r['est_distance_m']:.1f} m"
        L.append(f"| {r['clip']}{flag} | {r['camera_height']} | {dist} | "
                 f"{pct(r['native']['person_found'])} | {pct(r['native']['usable'])} | {pct(r['3m']['usable'])} | "
                 f"{pct(r['4m']['usable'])} | {pct(r['5m']['usable'])} | {pct(r['native']['wrist'])} | "
                 f"{pct(r['native']['mouth'])} | "
                 f"{'n/a' if not r['median_mouth_px'] else round(r['median_mouth_px'])} | "
                 f"{'n/a' if not r.get('bottle_px_here') else round(r['bottle_px_here'])} |")
    by_h = {}
    for r in results:
        if r["native"]["usable"] is not None:
            by_h.setdefault(r["camera_height"], []).append(r["native"]["usable"])
    L += ["", "## By camera height (from the clip name)", "", "| Height | Clips | Median usable native |", "|---|---|---|"]
    for k, v in sorted(by_h.items()):
        L.append(f"| {k} | {len(v)} | {pct(statistics.median(v))} |")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Phase 0 pose-visibility gate")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=None, help="only the first N clips (smoke test)")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    if not MODEL.is_file():
        raise SystemExit(f"pose model not found: {MODEL}")
    mp = import_mediapipe()
    clips = find_clips()[: args.limit or None]
    results = []
    for i, clip in enumerate(clips, 1):
        try:
            r = analyse_clip(clip, mp, cfg, fps=args.fps, max_frames=args.max_frames)
        except Exception as exc:  # one unreadable clip must not stop the survey
            print(f"[{i}/{len(clips)}] {clip.name}: FAILED {type(exc).__name__}: {exc}")
            continue
        results.append(r)
        print(f"[{i}/{len(clips)}] {clip.name}: usable native {r['native']['usable']}, 4m {r['4m']['usable']}")
    g = gate(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "phase0_visibility.json").write_text(json.dumps({"gate": g, "clips": results}, indent=1))
    write_report(results, g, cfg, OUT_DIR / "phase0_visibility.md")
    print(json.dumps(g, indent=1))


if __name__ == "__main__":
    main()
