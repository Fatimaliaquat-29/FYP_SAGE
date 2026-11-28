"""Container detector: build dataset, train, evaluate (suite G3).

    python -m src.adherence.container_training build      # proxy dataset from local COCO subset
    python -m src.adherence.container_training train --epochs 10
    python -m src.adherence.container_training eval
    python -m src.adherence.container_training all --epochs 10

PROXY ONLY, for now. The classes are COCO "bottle" and "cup": drink containers,
not medicine. The pretrained yolov8n.pt was trained on COCO train2017, which is
where datasets/coco_subset comes from, so every score here is optimistic and
proves only that the pipeline works end to end. Real classes (pill_bottle,
blister_pack, pill_organizer, syrup_bottle) come from our own CVAT-labelled
footage later: point ``build-yolo`` at the CVAT YOLO export.

Everything runs offline (YOLO_OFFLINE=1, plots off, no AMP check download).
Images are hard-linked, not copied, when the disk allows it.

"Dim" evaluation darkens the test images in software (gamma + sensor noise).
It is a stand-in: ExDark is not on this machine and nothing may be downloaded.
"""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

from .config import REPO_ROOT, load_config
from .container_detector import _import_yolo, iou, load_class_config

COCO_SUBSET = REPO_ROOT / "datasets" / "coco_subset"
PROXY_DIR = REPO_ROOT / "datasets" / "container_proxy"
RUNS_DIR = REPO_ROOT / "runs" / "container_proxy"
OUT_DIR = REPO_ROOT / "results" / "medication_adherence"
BASE_WEIGHTS = REPO_ROOT / "models" / "yolov8n.pt"
SPLITS = (("train", 0.8), ("val", 0.1), ("test", 0.1))
SIZE_BUCKETS = (("tiny <16px", 0, 16), ("small 16-32px", 16, 32), ("medium 32-96px", 32, 96), ("large >96px", 96, 1e9))


def split_of(stem):
    """Deterministic split by file name hash (stable when files are added)."""
    h = int(hashlib.sha1(stem.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, frac in SPLITS:
        acc += frac
        if h <= acc:
            return name
    return SPLITS[-1][0]


def _link_or_copy(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def remap_label_lines(lines, source_to_target):
    """Keep only lines whose class is in the map; renumber them."""
    out = []
    for line in lines:
        parts = line.split()
        if len(parts) == 5 and int(parts[0]) in source_to_target:
            out.append(" ".join([str(source_to_target[int(parts[0])])] + parts[1:]))
    return out


def build_proxy(src=COCO_SUBSET, out=PROXY_DIR, classes_file=None):
    classes = load_class_config(classes_file or REPO_ROOT / "configs" / "container_classes.yaml")
    names = classes["proxy"]
    src_idx = classes["proxy_source_indices"]
    source_to_target = {int(src_idx[name]): idx for idx, name in names.items()}
    images = Path(src) / "images" / "train"
    labels = Path(src) / "labels" / "train"
    if not images.is_dir():
        raise FileNotFoundError(f"{images} not found")
    counts = {s: {"images": 0, "boxes": {n: 0 for n in names.values()}} for s, _ in SPLITS}
    for lab in sorted(labels.glob("*.txt")):
        kept = remap_label_lines(lab.read_text().splitlines(), source_to_target)
        if not kept:
            continue
        img = next((images / (lab.stem + ext) for ext in (".jpg", ".jpeg", ".png")
                    if (images / (lab.stem + ext)).is_file()), None)
        if img is None:
            continue
        split = split_of(lab.stem)
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        _link_or_copy(img, out / "images" / split / img.name)
        (out / "labels" / split / lab.name).write_text("\n".join(kept) + "\n")
        counts[split]["images"] += 1
        for line in kept:
            counts[split]["boxes"][names[int(line.split()[0])]] += 1
    write_data_yaml(out, names)
    (out / "build_summary.json").write_text(json.dumps({"source": str(src), "classes": names, "counts": counts,
                                                        "note": "COCO bottle/cup PROXY, not medicine"}, indent=2))
    return counts


def write_data_yaml(root, names, test_dir="images/test"):
    lines = [f"path: {Path(root).as_posix()}", "train: images/train", "val: images/val", f"test: {test_dir}",
             "names:"] + [f"  {i}: {n}" for i, n in sorted(names.items())]
    path = Path(root) / ("data.yaml" if test_dir == "images/test" else f"data_{Path(test_dir).name}.yaml")
    path.write_text("\n".join(lines) + "\n")
    return path


def darken(img, rng, gamma=2.6, gain=0.55, noise_sigma=6.0):
    """Synthetic low light: gamma curve, lower exposure, sensor noise."""
    x = (img.astype(np.float32) / 255.0) ** gamma * gain
    x = x * 255.0 + rng.normal(0, noise_sigma, img.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def build_dim_test(root=PROXY_DIR, seed=0):
    import cv2
    rng = np.random.default_rng(seed)
    src = Path(root) / "images" / "test"
    dst = Path(root) / "images" / "test_dim"
    ldst = Path(root) / "labels" / "test_dim"
    dst.mkdir(parents=True, exist_ok=True)
    ldst.mkdir(parents=True, exist_ok=True)
    for img_path in sorted(src.iterdir()):
        out = dst / img_path.name
        if not out.exists():
            cv2.imwrite(str(out), darken(cv2.imread(str(img_path)), rng))
        shutil.copy2(Path(root) / "labels" / "test" / (img_path.stem + ".txt"), ldst / (img_path.stem + ".txt"))
    names = {int(k): v for k, v in json.loads((Path(root) / "build_summary.json").read_text())["classes"].items()}
    return write_data_yaml(root, names, "images/test_dim")


def train(data_yaml, epochs, imgsz, batch, device="cpu", name="proxy", base=BASE_WEIGHTS, workers=4):
    YOLO = _import_yolo()
    model = YOLO(str(base))
    model.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, device=device, workers=workers,
                project=str(RUNS_DIR), name=name, exist_ok=True, plots=False, amp=False, verbose=False,
                seed=0, deterministic=True, val=True)
    best = RUNS_DIR / name / "weights" / "best.pt"
    return best


def _read_labels(path, w, h):
    boxes = []
    if path.is_file():
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) == 5:
                c, x, y, bw, bh = int(p[0]), *map(float, p[1:])
                boxes.append((c, [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]))
    return boxes


def recall_by_size(weights, image_dir, label_dir, names, imgsz, conf=0.25, device="cpu"):
    """Recall at IoU 0.5 per class and per object size (sqrt of box area in pixels)."""
    import cv2
    YOLO = _import_yolo()
    model = YOLO(str(weights))
    hits = {n: {b[0]: [0, 0] for b in SIZE_BUCKETS} for n in names.values()}
    for img_path in sorted(Path(image_dir).iterdir()):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = _read_labels(Path(label_dir) / (img_path.stem + ".txt"), w, h)
        if not gts:
            continue
        res = model.predict(img, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        preds = [(int(b.cls[0]), [float(v) for v in b.xyxy[0]]) for b in (res.boxes or [])]
        used = set()
        for c, gt in gts:
            side = ((gt[2] - gt[0]) * (gt[3] - gt[1])) ** 0.5
            bucket = next(b[0] for b in SIZE_BUCKETS if b[1] <= side < b[2])
            hits[names[c]][bucket][1] += 1
            best, best_i = 0.0, None
            for i, (pc, pb) in enumerate(preds):
                if pc == c and i not in used:
                    v = iou(gt, pb)
                    if v > best:
                        best, best_i = v, i
            if best >= 0.5:
                used.add(best_i)
                hits[names[c]][bucket][0] += 1
    return hits


def evaluate(weights, root=PROXY_DIR, imgsz=640, device="cpu"):
    YOLO = _import_yolo()
    names = {int(k): v for k, v in json.loads((Path(root) / "build_summary.json").read_text())["classes"].items()}
    dim_yaml = build_dim_test(root)
    out = {"weights": str(weights), "imgsz": imgsz, "classes": names,
           "caveat": "COCO bottle/cup PROXY; pretrained weights saw COCO train2017 -> optimistic; "
                     "'dim' is software-darkened, not real low light"}
    for tag, yaml_path in (("normal", Path(root) / "data.yaml"), ("dim_synthetic", dim_yaml)):
        model = YOLO(str(weights))
        m = model.val(data=str(yaml_path), split="test", imgsz=imgsz, device=device, plots=False, verbose=False)
        per_class = {names[int(c)]: float(v) for c, v in zip(m.box.ap_class_index, m.box.ap50)}
        out[tag] = {"map50": float(m.box.map50), "map50_95": float(m.box.map), "ap50_per_class": per_class}
        sub = "test" if tag == "normal" else "test_dim"
        out[tag]["recall_by_size"] = recall_by_size(weights, Path(root) / "images" / sub,
                                                    Path(root) / "labels" / sub, names, imgsz, device=device)
    return out


def write_report(res, path):
    L = ["# Container detector: COCO bottle/cup PROXY (suite G3)", "",
         "**Report only, no accuracy gate.** These are drink bottles and cups, not medicine containers. The "
         "pretrained yolov8n.pt was trained on COCO train2017, where these images come from, so the scores are "
         "optimistic. 'Dim' means the same test images darkened in software, not real low-light footage "
         "(ExDark is not on this machine).", "",
         f"Weights: `{Path(res['weights']).relative_to(REPO_ROOT) if Path(res['weights']).is_absolute() else res['weights']}`,"
         f" imgsz {res['imgsz']}.", "",
         "| Test set | mAP50 | mAP50-95 | " + " | ".join(f"AP50 {n}" for n in res["classes"].values()) + " |",
         "|---|---|---|" + "---|" * len(res["classes"])]
    for tag in ("normal", "dim_synthetic"):
        r = res[tag]
        L.append(f"| {tag} | {r['map50']:.3f} | {r['map50_95']:.3f} | "
                 + " | ".join(f"{r['ap50_per_class'].get(n, 0):.3f}" for n in res["classes"].values()) + " |")
    for tag in ("normal", "dim_synthetic"):
        L += ["", f"Recall at IoU 0.5 by object size ({tag}):", "",
              "| Class | " + " | ".join(b[0] for b in SIZE_BUCKETS) + " |", "|---|" + "---|" * len(SIZE_BUCKETS)]
        for cls, buckets in res[tag]["recall_by_size"].items():
            cells = [f"{100 * k / n:.0f}% ({k}/{n})" if n else "n/a" for k, n in (buckets[b[0]] for b in SIZE_BUCKETS)]
            L.append(f"| {cls} | " + " | ".join(cells) + " |")
    L += ["", "Why this matters for the corner camera: a pill bottle at 3-5 m is about 11-18 px wide in a 1080p "
          "frame. Look at the 'tiny' and 'small' columns: that is the size the detector must handle, which is why "
          "inference runs on full-resolution crops around the hands and the medication spot, not on the whole "
          "frame shrunk to 640."]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("build", "train", "eval", "all", "build-yolo"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--yolo-export", default=None, help="CVAT 'YOLO 1.1' export dir, for build-yolo")
    args = ap.parse_args()
    cfg = load_config()
    imgsz = args.imgsz or cfg.container_detector.imgsz
    if args.step == "build-yolo":
        raise SystemExit("build-yolo: waiting for our own CVAT export; see docs/MEDICATION_CVAT_CHECKLIST.md "
                         "and src/adherence/data/custom_footage.py (check_container_export).")
    if args.step in ("build", "all"):
        print("build:", json.dumps(build_proxy(), indent=1))
    weights = Path(args.weights) if args.weights else RUNS_DIR / "proxy" / "weights" / "best.pt"
    if args.step in ("train", "all"):
        weights = train(PROXY_DIR / "data.yaml", args.epochs, imgsz, args.batch, args.device)
        print("trained:", weights, "(configs/adherence.yaml container_detector.model_path points here)")
    if args.step in ("eval", "all"):
        res = evaluate(weights, imgsz=imgsz, device=args.device)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "container_proxy_eval.json").write_text(json.dumps(res, indent=1))
        write_report(res, OUT_DIR / "container_proxy_eval.md")
        print("wrote", OUT_DIR / "container_proxy_eval.md")


if __name__ == "__main__":
    main()
