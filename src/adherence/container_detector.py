"""Container detector inference on full-resolution crops.

A 4 cm pill bottle at 3-5 m covers roughly 11-18 px across in a 1080p frame;
shrinking the whole frame to 640 leaves 4-6 px, which no detector finds. So the
detector is run on square crops cut from the FULL-resolution frame around the
hands and the medication zone, and the boxes are mapped back to frame pixels.
It runs every few seconds (``container_detector.every_s``), never every frame.

This is a SEPARATE model from the fall/person detector; its classes start at 0
(configs/container_classes.yaml). Until our own footage is labelled the only
model is a COCO bottle/cup PROXY: drink bottles and cups, not medicine.

Ultralytics is imported with YOLO_OFFLINE=1 so it never phones home (analytics,
update checks, downloads): licensed data must not leave this machine.
"""

import os
from pathlib import Path

from .config import REPO_ROOT, load_yaml


def _import_yolo():
    os.environ.setdefault("YOLO_OFFLINE", "1")
    os.environ["YOLO_OFFLINE"] = "1"
    from ultralytics import YOLO
    return YOLO


def load_class_config(path):
    data = load_yaml(path)
    roles = data.get("roles", {})
    return {
        "real": {int(k): v for k, v in data.get("real", {}).items()},
        "proxy": {int(k): v for k, v in data.get("proxy", {}).items()},
        "proxy_source_indices": data.get("proxy_source_indices", {}),
        "medicine_container": set(roles.get("medicine_container", [])),
        "drink_vessel": set(roles.get("drink_vessel", [])),
    }


def crop_windows(frame_w, frame_h, centers, crop_px, max_crops):
    """Square crop boxes (x0, y0, x1, y1) of side ``crop_px`` around ``centers``.

    Crops are clipped to the frame (shifted, not shrunk, when near an edge), and
    centres that would give a crop mostly overlapping an earlier one are skipped.
    """
    side_w = min(crop_px, frame_w)
    side_h = min(crop_px, frame_h)
    out = []
    for cx, cy in centers:
        if len(out) >= max_crops:
            break
        x0 = int(round(cx - side_w / 2))
        y0 = int(round(cy - side_h / 2))
        x0 = min(max(0, x0), frame_w - side_w)
        y0 = min(max(0, y0), frame_h - side_h)
        box = (x0, y0, x0 + side_w, y0 + side_h)
        if any(iou(box, other) > 0.5 for other in out):
            continue
        out.append(box)
    return out


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def map_to_frame(dets, offset):
    """Shift crop-space boxes by the crop's (x0, y0)."""
    ox, oy = offset
    out = []
    for d in dets:
        x0, y0, x1, y1 = d["bbox"]
        out.append({**d, "bbox": [x0 + ox, y0 + oy, x1 + ox, y1 + oy]})
    return out


def merge_detections(dets, iou_thr=0.5):
    """Class-wise greedy NMS across crops (the same object can appear in two crops)."""
    kept = []
    for d in sorted(dets, key=lambda d: -d["confidence"]):
        if any(k["class"] == d["class"] and iou(k["bbox"], d["bbox"]) > iou_thr for k in kept):
            continue
        kept.append(d)
    return kept


def box_center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def point_near_box(point, box, margin_frac=0.2):
    if point is None:
        return False
    x, y = point
    w, h = box[2] - box[0], box[3] - box[1]
    return (box[0] - margin_frac * w <= x <= box[2] + margin_frac * w
            and box[1] - margin_frac * h <= y <= box[3] + margin_frac * h)


class ContainerDetector:
    """Runs a YOLO container model on crops. ``model`` may be injected for tests."""

    def __init__(self, cfg, model=None):
        c = cfg.container_detector
        self.imgsz = c.imgsz
        self.conf = c.conf
        self.crop_px = c.crop_px
        self.max_crops = c.max_crops
        self.device = c.device
        self.classes = load_class_config(REPO_ROOT / c.classes_file)
        if model is None:
            path = Path(c.model_path)
            if not path.is_absolute():
                path = REPO_ROOT / path
            if not path.is_file():
                raise FileNotFoundError(f"container model not found: {path} (train it with "
                                        "python -m src.adherence.container_training all)")
            model = _import_yolo()(str(path))
        self.model = model

    def _predict(self, image):
        results = self.model.predict(image, conf=self.conf, imgsz=self.imgsz, device=self.device,
                                     verbose=False)
        dets = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls[0])
                dets.append({"class": r.names[cls_id], "confidence": float(box.conf[0]),
                             "bbox": [float(v) for v in box.xyxy[0]]})
        return dets

    def detect(self, frame, centers=None):
        """Boxes in full-frame pixels. ``centers`` = points to crop around; None = whole frame."""
        h, w = frame.shape[:2]
        if not centers:
            return self._predict(frame)
        dets = []
        for x0, y0, x1, y1 in crop_windows(w, h, centers, self.crop_px, self.max_crops):
            dets.extend(map_to_frame(self._predict(frame[y0:y1, x0:x1]), (x0, y0)))
        return merge_detections(dets)
