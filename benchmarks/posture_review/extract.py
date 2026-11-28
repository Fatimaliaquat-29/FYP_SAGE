"""Re-extract MediaPipe keypoints for the 64 ground-truth clips and the empty-room clips, in three variants.

  base    full frame, MediaPipe defaults (what evaluate_real_footage.py and the dashboard do today), plus the 3D
          "world" landmarks
  boxes   no MediaPipe: only the DCOS detector's boxes for every frame (conf >= 0.25), reused by "crop"
  conf70  full frame, min_pose_detection_confidence = min_pose_presence_confidence = 0.7
  crop    top-down: MediaPipe looks only at the YOLO person box (plus a margin); full frame when there is no box

Rows have exactly evaluate_real_footage.extract_keypoints()'s format (frame_number, timestamp, lm_<i>_x/y/z/
visibility/presence, lm_<i>_world_x/y/z), in full-frame coordinates, so they replay through the unchanged scorer.
Nothing is written outside benchmarks/posture_review/cache_x/. No frame is saved.

Usage (cwd = repo root): python benchmarks/posture_review/extract.py base|conf70|boxes|crop [gt|empty|all]
"""
import pickle
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parent / "cache_x"
OUT.mkdir(exist_ok=True)
POSE_MODEL = str(ROOT / "models" / "pose_landmarker_full.task")
YOLO_MODEL = ROOT / "models" / "yolov8n_sage_v8_dcos.pt"
EMPTY_DIR = ROOT / "yolo_testing" / "Reserved" / "Empty"
PERSON_CONF = 0.4          # the dashboard's detector confidence
CROP_MARGIN = 0.25         # box grown by this fraction of its size on every side
CROP_KEEP_INSIDE = 0.08    # the crop is kept while the person box (grown by this) stays inside it
CROP_MAX_AREA_RATIO = 2.5  # ... and while the crop is not much bigger than a fresh one would be


def make_detector(variant):
    o = mp.tasks.vision.PoseLandmarkerOptions
    kw = dict(base_options=mp.tasks.BaseOptions(model_asset_path=POSE_MODEL),
              running_mode=mp.tasks.vision.RunningMode.VIDEO)
    if variant == "conf70":
        kw.update(min_pose_detection_confidence=0.7, min_pose_presence_confidence=0.7)
    elif variant == "det70":       # only the detector (a NEW person); tracking an existing one is unchanged
        kw.update(min_pose_detection_confidence=0.7)
    elif variant == "det85":
        kw.update(min_pose_detection_confidence=0.85)
    return mp.tasks.vision.PoseLandmarker.create_from_options(o(**kw))


def grow(box, frac, w, h):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * frac, (y2 - y1) * frac
    return [max(0.0, x1 - dx), max(0.0, y1 - dy), min(float(w), x2 + dx), min(float(h), y2 + dy)]


def choose_crop(current, person, w, h):
    """Keep the current crop while the person stays well inside it, so MediaPipe's frame-to-frame tracking survives."""
    if person is None:
        return None
    fresh = grow(person, CROP_MARGIN, w, h)
    if current is not None:
        need = grow(person, CROP_KEEP_INSIDE, w, h)
        inside = current[0] <= need[0] and current[1] <= need[1] and current[2] >= need[2] and current[3] >= need[3]
        area = lambda b: max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        if inside and area(current) <= CROP_MAX_AREA_RATIO * area(fresh):
            return current
    return fresh


def extract(video, variant, rotation=None, boxes_in=None, yolo=None):
    det = make_detector(variant) if variant != "boxes" else None
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows, boxes, crops, n, crop = [], [], [], 0, None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if rotation is not None:
                frame = cv2.rotate(frame, rotation)
            n += 1
            ts = n / fps
            h, w = frame.shape[:2]
            if boxes_in is not None:
                fb = boxes_in[n - 1] if n - 1 < len(boxes_in) else []
            elif yolo is not None:
                r = yolo.predict(frame, conf=0.25, imgsz=640, verbose=False)[0]
                fb = [[*map(float, b.xyxy[0].tolist()), float(b.conf[0]), int(b.cls[0])] for b in r.boxes]
            else:
                fb = []
            boxes.append(fb)
            if variant == "boxes":
                continue
            view, off = frame, (0.0, 0.0, float(w), float(h))
            if variant == "crop":
                people = [b for b in fb if b[5] == 0 and b[4] >= PERSON_CONF]
                best = max(people, key=lambda b: b[4])[:4] if people else None
                crop = choose_crop(crop, best, w, h)
                if crop is not None:
                    x1, y1, x2, y2 = (int(round(v)) for v in crop)
                    if x2 - x1 >= 16 and y2 - y1 >= 16:
                        view, off = frame[y1:y2, x1:x2], (float(x1), float(y1), float(x2 - x1), float(y2 - y1))
            crops.append(None if off == (0.0, 0.0, float(w), float(h)) else off)
            rgb = np.ascontiguousarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
            res = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(ts * 1000))
            row = {"timestamp": ts, "frame_number": n}
            if res.pose_landmarks:
                for i, lm in enumerate(res.pose_landmarks[0]):
                    row[f"lm_{i}_x"] = (off[0] + lm.x * off[2]) / w
                    row[f"lm_{i}_y"] = (off[1] + lm.y * off[3]) / h
                    row[f"lm_{i}_z"] = lm.z
                    row[f"lm_{i}_visibility"] = lm.visibility
                    row[f"lm_{i}_presence"] = lm.presence
            else:
                for i in range(33):
                    for k in ("x", "y", "z", "visibility", "presence"):
                        row[f"lm_{i}_{k}"] = np.nan
            if res.pose_world_landmarks:
                for i, lm in enumerate(res.pose_world_landmarks[0]):
                    row[f"lm_{i}_world_x"], row[f"lm_{i}_world_y"], row[f"lm_{i}_world_z"] = lm.x, lm.y, lm.z
            else:
                for i in range(33):
                    for k in ("x", "y", "z"):
                        row[f"lm_{i}_world_{k}"] = np.nan
            rows.append(row)
    finally:
        cap.release()
        if det is not None:
            det.close()
    return {"rows": rows, "fps": fps, "total_frames": total or n, "crops": crops, "size": (w, h) if n else None,
            "boxes": boxes if (boxes_in is not None or yolo is not None) else None}


def main():
    variant = sys.argv[1]
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    import harness
    from src.detection import footage_rotation
    jobs = []
    if which in ("gt", "all"):
        jobs += [(cid, c["video"], None) for cid, c in harness.clips().items()]
    if which in ("empty", "all"):
        for v in sorted(EMPTY_DIR.iterdir()):
            if v.suffix.lower() in (".mov", ".mp4"):
                try:
                    rot = footage_rotation.get_rotation(v)
                except Exception:
                    rot = None
                jobs.append((f"EMPTY_{v.stem.replace(' ', '_')}", str(v), rot))
    yolo = None
    t0 = time.time()
    for k, (cid, video, rot) in enumerate(jobs):
        dst = OUT / f"{cid}__{variant}.pkl"
        if dst.exists():
            continue
        boxes_in = None
        if variant == "crop":
            for src in (OUT / f"{cid}__boxes.pkl", OUT / f"{cid}__base.pkl"):
                if boxes_in is None and src.exists():
                    boxes_in = pickle.loads(src.read_bytes())["boxes"]
            if boxes_in is None:
                print(f"skip {cid}: no boxes yet (run the 'boxes' pass first)", flush=True)
                continue
        if variant == "boxes" and yolo is None:
            from ultralytics import YOLO
            yolo = YOLO(str(YOLO_MODEL))
        blob = extract(video, variant, rot, boxes_in, yolo)
        dst.write_bytes(pickle.dumps(blob))
        print(f"[{k + 1}/{len(jobs)}] {cid}: {len(blob['rows'])} frames, {time.time() - t0:.0f}s elapsed", flush=True)
    print("DONE", variant, which, flush=True)


if __name__ == "__main__":
    main()
