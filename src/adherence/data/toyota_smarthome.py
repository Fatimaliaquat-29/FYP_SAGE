"""Toyota Smarthome: config-driven inventory, label discovery and dry-run check.

    python -m src.adherence.data.toyota_smarthome --check

LICENCE (License_v2, read 2026-11-28): personal, non-transferable,
non-commercial research only; the data must not be copied, shared or made
available to any third party; one archive copy allowed. So this loader:
  * refuses a root inside a cloud-synced folder or on a network share;
  * never uploads, never calls the network, never writes frames anywhere;
  * writes only text summaries (file names, label names, counts) to results/.
Cite: Das et al., "Toyota Smarthome: Real-World Activities of Daily Living",
ICCV 2019 (and Dai et al. 2020/2022 for the Untrimmed version).

Nothing about the file layout or the label names is hard-coded as fact. The
filename pattern and annotation format come from configs/toyota_smarthome.yaml
and are marked "verify on arrival". ``--check`` lists the labels actually
found and which of them look relevant (pills, drinking, eating), so the label
map can be confirmed by a person before any evaluation uses it.
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..config import REPO_ROOT, load_yaml
from ..local_only import check_local_dataset_path

DEFAULT_CONFIG = REPO_ROOT / "configs" / "toyota_smarthome.yaml"
OUT_DIR = REPO_ROOT / "results" / "medication_adherence"


def load_settings(path=DEFAULT_CONFIG):
    cfg = load_yaml(path)
    root = Path(cfg.get("root", "datasets/toyota_smarthome"))
    cfg["root"] = root if root.is_absolute() else REPO_ROOT / root
    return cfg


def parse_name(stem, pattern):
    m = re.match(pattern, stem)
    return m.groupdict() if m else None


def relevant_labels(labels, keywords):
    """Labels whose name contains any keyword (case-insensitive), grouped by keyword."""
    out = defaultdict(list)
    for label in sorted(labels):
        low = label.lower()
        for kw in keywords:
            if kw.lower() in low:
                out[kw].append(label)
    return dict(out)


def read_annotation_csv(path, columns):
    """Rows of a temporal annotation CSV, using the column names from the config."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in columns.values() if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name}: columns {missing} not found; found {reader.fieldnames}")
        return [{k: row[v] for k, v in columns.items()} for row in reader]


def subject_split(subjects, test_fraction, seed):
    import random
    people = sorted(set(subjects))
    rng = random.Random(seed)
    rng.shuffle(people)
    n_test = max(1, round(len(people) * test_fraction)) if people else 0
    return {"test": sorted(people[:n_test]), "train": sorted(people[n_test:])}


def inventory(settings, open_videos=3):
    """Dry run. Returns {"ok", "problems", "summary"}; changes nothing on disk."""
    root = settings["root"]
    try:
        check_local_dataset_path(root, settings.get("allow_cloud_sync", False))
    except Exception as exc:
        return {"ok": False, "problems": [str(exc)], "summary": {}}
    if not root.is_dir():
        return {"ok": False, "problems": [f"{root} does not exist yet; put the download there "
                                          "(see configs/toyota_smarthome.yaml)"], "summary": {"waiting_for_data": True}}
    problems = []
    vids = sorted(p for p in (root / settings.get("videos_dir", "")).rglob("*")
                  if p.suffix.lower() in tuple(settings.get("video_exts", [".mp4"])))
    if not vids:
        problems.append(f"no videos under {root / settings.get('videos_dir', '')}")
    pattern = settings.get("filename_pattern")
    parsed, unparsed = [], []
    for v in vids:
        info = parse_name(v.stem, pattern) if pattern else None
        (parsed if info else unparsed).append((v, info))
    if vids and unparsed:
        problems.append(f"{len(unparsed)}/{len(vids)} file names do not match filename_pattern "
                        f"(first: {unparsed[0][0].name}); update configs/toyota_smarthome.yaml")
    labels = Counter(info.get("activity") for _, info in parsed if info.get("activity"))
    subjects = sorted({info.get("subject") for _, info in parsed if info.get("subject")})
    ann_labels = Counter()
    ann = settings.get("annotations") or {}
    if ann.get("dir"):
        ann_dir = root / ann["dir"]
        if not ann_dir.is_dir():
            problems.append(f"annotations dir {ann_dir} not found")
        else:
            for f in sorted(ann_dir.rglob(ann.get("glob", "*.csv"))):
                try:
                    for row in read_annotation_csv(f, ann["columns"]):
                        ann_labels[row["label"]] += 1
                except (ValueError, KeyError) as exc:
                    problems.append(str(exc))
                    break
    probes = []
    if open_videos:
        import cv2
        for v, _ in parsed[:open_videos] or [(v, None) for v in vids[:open_videos]]:
            cap = cv2.VideoCapture(str(v))
            probes.append({"file": v.name, "opened": cap.isOpened(), "fps": cap.get(cv2.CAP_PROP_FPS),
                           "size": [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]})
            cap.release()
        problems += [f"could not open {p['file']}" for p in probes if not p["opened"]]
    all_labels = set(labels) | set(ann_labels)
    keywords = settings.get("relevant_keywords", ["pill", "medic", "drink", "eat"])
    label_map = settings.get("label_map", {}) or {}
    unmapped = sorted(l for l in label_map if l not in all_labels) if all_labels else []
    if unmapped:
        problems.append(f"label_map names labels that were not found: {unmapped}")
    summary = {
        "videos": len(vids), "parsed": len(parsed), "subjects": subjects,
        "labels_from_filenames": dict(labels.most_common()), "labels_from_annotations": dict(ann_labels.most_common()),
        "relevant_labels": relevant_labels(all_labels, keywords),
        "label_map_verified": bool(settings.get("label_map_verified", False)),
        "proposed_subject_split": subject_split(subjects, settings.get("test_fraction", 0.2), settings.get("seed", 0)),
        "video_probes": probes,
        "licence": "personal, non-transferable, local only; cite Das et al. ICCV 2019",
    }
    if all_labels and not summary["label_map_verified"]:
        problems.append("label_map_verified is false: a person must confirm the label map against "
                        "'relevant_labels' before any evaluation uses this dataset")
    return {"ok": not problems, "problems": problems, "summary": summary}


def main():
    ap = argparse.ArgumentParser(description="Toyota Smarthome dry-run inventory (local only)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--probe-videos", type=int, default=3)
    args = ap.parse_args()
    res = inventory(load_settings(args.config), open_videos=args.probe_videos)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "toyota_smarthome_inventory.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    raise SystemExit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
