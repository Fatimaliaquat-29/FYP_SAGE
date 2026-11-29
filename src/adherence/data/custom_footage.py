"""Our own medication footage: expected layout, schema check (dry run), loaders.

    python -m src.adherence.data.custom_footage --check                # dry run / schema check
    python -m src.adherence.data.custom_footage --write-templates docs/templates

Expected layout (configs/custom_footage.yaml can move the root):

    datasets/sage_medication/
      sessions.csv                 one row per recording session (who, where, camera, light, split)
      clips/<session_id>/<clip>    the videos (.mp4 / .mov)
      labels/events.csv            one row per event (docs/MEDICATION_LABELLING_SPEC.md)
      labels/dose_windows.csv      one row per expected dose
      labels/container_boxes/      CVAT "YOLO 1.1" export (obj.names + obj_train_data/*.txt)
      zones.yaml                   medication zone per camera (normalised rect)

The column lists below are the single source of truth: the templates in
docs/templates/ are generated from them, and the labelling spec quotes them.
Everything stays on local disk (local_only.check_local_dataset_path).
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from ..config import REPO_ROOT, load_yaml
from ..local_only import check_local_dataset_path

DEFAULT_CONFIG = REPO_ROOT / "configs" / "custom_footage.yaml"

SESSION_COLUMNS = ["session_id", "date", "room", "actor_id", "camera_id", "camera_distance_m",
                   "camera_height_m", "camera_elevation_deg", "light", "split", "notes"]
EVENT_COLUMNS = ["event_id", "clip", "actor_id", "session_id", "camera", "camera_distance_m", "light",
                 "start_s", "end_s", "label", "form", "method", "container", "vessel", "n_doses", "has_drink",
                 "completed", "occ", "unsure", "labeller", "notes"]
DOSE_WINDOW_COLUMNS = ["clip", "dose_id", "window_start_s", "window_end_s", "form", "method", "n_expected",
                       "expected", "notes"]

LABELS = ("take_medicine", "eat", "drink", "other_hand_to_mouth")
FORM_METHODS = {"tablet": ("oral",), "liquid": ("direct", "spoon", "cup")}
CONTAINERS = ("pill_bottle", "blister_pack", "pill_organizer", "syrup_bottle", "none")
VESSELS = ("cup", "glass", "bottle", "spoon", "none")
OCC = ("none", "partial", "heavy")
LIGHT = ("normal", "dim")
SPLITS = ("train", "test")
EXPECTED = ("taken", "missed", "not_completed", "late", "double_dose", "not_visible")
REAL_BOX_CLASSES = ("pill_bottle", "blister_pack", "pill_organizer", "syrup_bottle")
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv")


def load_settings(path=DEFAULT_CONFIG):
    cfg = load_yaml(path)
    root = Path(cfg.get("root", "datasets/sage_medication"))
    root = root if root.is_absolute() else REPO_ROOT / root
    return {**cfg, "root": root}


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), [dict(r) for r in reader]


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def clip_duration(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
        return (n / fps) if n > 0 and fps > 0 else None
    finally:
        cap.release()


def check_columns(found, expected, where):
    problems = []
    missing = [c for c in expected if c not in found]
    extra = [c for c in found if c not in expected]
    if missing:
        problems.append(f"{where}: missing columns {missing}")
    if extra:
        problems.append(f"{where}: unexpected columns {extra} (typo? see docs/templates/)")
    return problems


def check_event_row(r, i):
    """Problems with one events.csv row (no file access)."""
    p, where = [], f"events.csv row {i + 2}"
    if r.get("label") not in LABELS:
        p.append(f"{where}: label {r.get('label')!r} not in {LABELS}")
    s, e = _float(r.get("start_s")), _float(r.get("end_s"))
    if s is None or e is None or s < 0 or e <= s:
        p.append(f"{where}: need 0 <= start_s < end_s (got {r.get('start_s')!r}, {r.get('end_s')!r})")
    if r.get("unsure") not in ("0", "1"):
        p.append(f"{where}: unsure must be 0 or 1")
    if r.get("light") not in LIGHT:
        p.append(f"{where}: light must be one of {LIGHT}")
    if r.get("occ") not in OCC:
        p.append(f"{where}: occ must be one of {OCC}")
    if r.get("label") == "take_medicine":
        form, method = r.get("form"), r.get("method")
        if form not in FORM_METHODS or method not in FORM_METHODS[form]:
            p.append(f"{where}: take_medicine needs form/method from {FORM_METHODS}, got {form!r}/{method!r}")
        if r.get("container") not in CONTAINERS:
            p.append(f"{where}: container must be one of {CONTAINERS}")
        if r.get("completed") not in ("0", "1"):
            p.append(f"{where}: take_medicine needs completed 0 or 1")
        if r.get("has_drink") not in ("0", "1"):
            p.append(f"{where}: take_medicine needs has_drink 0 or 1")
        if r.get("n_doses") not in ("", None) and not str(r.get("n_doses")).isdigit():
            p.append(f"{where}: n_doses must be a whole number or blank")
    elif r.get("form") or r.get("method"):
        p.append(f"{where}: form/method only belong on take_medicine rows")
    if r.get("vessel") not in VESSELS + ("",):
        p.append(f"{where}: vessel must be one of {VESSELS}")
    return p


def check_dose_row(r, i):
    p, where = [], f"dose_windows.csv row {i + 2}"
    s, e = _float(r.get("window_start_s")), _float(r.get("window_end_s"))
    if s is None or e is None or s < 0 or e <= s:
        p.append(f"{where}: need 0 <= window_start_s < window_end_s")
    form, method = r.get("form"), r.get("method")
    if form not in FORM_METHODS or method not in FORM_METHODS[form]:
        p.append(f"{where}: form/method must come from {FORM_METHODS}")
    if r.get("expected") not in EXPECTED:
        p.append(f"{where}: expected must be one of {EXPECTED}")
    if not str(r.get("n_expected", "")).isdigit():
        p.append(f"{where}: n_expected must be a whole number")
    return p


def check_split_leakage(sessions):
    """An actor in a test session must not appear in any train session."""
    actors = {"train": set(), "test": set()}
    for s in sessions:
        if s.get("split") in actors:
            actors[s["split"]].add(s.get("actor_id"))
    both = sorted(actors["train"] & actors["test"])
    return [f"actor(s) {both} appear in both train and test sessions: held-out actors must stay held out"] if both else []


def check_container_export(export_dir):
    p = []
    names = Path(export_dir) / "obj.names"
    if not names.is_file():
        return [f"{export_dir}: no obj.names (expected a CVAT 'YOLO 1.1' export)"]
    found = [l.strip() for l in names.read_text(encoding="utf-8").splitlines() if l.strip()]
    if tuple(found) != REAL_BOX_CLASSES[: len(found)] or not set(found) <= set(REAL_BOX_CLASSES):
        p.append(f"obj.names {found} must list classes in this order: {list(REAL_BOX_CLASSES)}")
    return p


def check_dataset(settings, open_videos=True):
    """Dry run. Returns {"ok": bool, "problems": [...], "summary": {...}}. Never modifies anything."""
    root = settings["root"]
    problems = []
    try:
        check_local_dataset_path(root, settings.get("allow_cloud_sync", False))
    except Exception as exc:
        return {"ok": False, "problems": [str(exc)], "summary": {}}
    if not root.is_dir():
        return {"ok": False, "problems": [f"{root} does not exist yet (expected layout: see module docstring)"],
                "summary": {"waiting_for_data": True}}
    paths = {k: root / v for k, v in (("sessions", "sessions.csv"), ("events", "labels/events.csv"),
                                       ("doses", "labels/dose_windows.csv"))}
    for k, pth in paths.items():
        if not pth.is_file():
            problems.append(f"missing {pth.relative_to(root)}")
    if problems:
        return {"ok": False, "problems": problems, "summary": {}}
    s_cols, sessions = read_csv(paths["sessions"])
    e_cols, events = read_csv(paths["events"])
    d_cols, doses = read_csv(paths["doses"])
    problems += check_columns(s_cols, SESSION_COLUMNS, "sessions.csv")
    problems += check_columns(e_cols, EVENT_COLUMNS, "events.csv")
    problems += check_columns(d_cols, DOSE_WINDOW_COLUMNS, "dose_windows.csv")
    for s in sessions:
        if s.get("light") not in LIGHT or s.get("split") not in SPLITS:
            problems.append(f"sessions.csv {s.get('session_id')}: light/split must be from {LIGHT}/{SPLITS}")
    problems += check_split_leakage(sessions)
    session_ids = {s["session_id"] for s in sessions if s.get("session_id")}
    durations = {}
    for i, r in enumerate(events):
        problems += check_event_row(r, i)
        if r.get("session_id") not in session_ids:
            problems.append(f"events.csv row {i + 2}: session_id {r.get('session_id')!r} not in sessions.csv")
        clip = root / "clips" / r.get("session_id", "") / r.get("clip", "")
        if not clip.is_file():
            problems.append(f"events.csv row {i + 2}: clip not found: {clip.relative_to(root)}")
        elif open_videos:
            if clip not in durations:
                durations[clip] = clip_duration(clip)
            dur, end = durations[clip], _float(r.get("end_s"))
            if dur is not None and end is not None and end > dur + 0.5:
                problems.append(f"events.csv row {i + 2}: end_s {end} is past the clip end ({dur:.1f} s)")
    for i, r in enumerate(doses):
        problems += check_dose_row(r, i)
    export = root / "labels" / "container_boxes"
    if export.is_dir():
        problems += check_container_export(export)
    split_of = {s["session_id"]: s.get("split") for s in sessions}
    summary = {
        "sessions": len(sessions), "events": len(events), "dose_windows": len(doses),
        "events_by_label": dict(Counter(r.get("label") for r in events)),
        "events_by_split": dict(Counter(split_of.get(r.get("session_id")) for r in events)),
        "unsure_events": sum(1 for r in events if r.get("unsure") == "1"),
        "dim_events": sum(1 for r in events if r.get("light") == "dim"),
        "take_medicine_by_form_method": dict(Counter(f"{r.get('form')}/{r.get('method')}" for r in events
                                                     if r.get("label") == "take_medicine")),
        "test_actors": sorted({s.get("actor_id") for s in sessions if s.get("split") == "test"}),
    }
    return {"ok": not problems, "problems": problems, "summary": summary}


def write_templates(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    examples = {
        "medication_sessions_template.csv": (SESSION_COLUMNS, [
            ["S01", "2026-12-02", "bedroom_A", "A01", "corner1", "3.5", "2.4", "35", "normal", "train", ""],
            ["S07", "2026-12-04", "lounge_B", "A05", "corner2", "4.2", "2.5", "40", "dim", "test", "held-out actor"]]),
        "medication_events_template.csv": (EVENT_COLUMNS, [
            ["E0001", "S01_take_01.mp4", "A01", "S01", "corner1", "3.5", "normal", "12.4", "41.0", "take_medicine",
             "tablet", "oral", "pill_bottle", "glass", "2", "1", "1", "none", "0", "lab1", ""],
            ["E0002", "S01_take_01.mp4", "A01", "S01", "corner1", "3.5", "normal", "80.2", "84.9", "take_medicine",
             "liquid", "spoon", "syrup_bottle", "spoon", "1", "0", "1", "partial", "0", "lab1", "turned slightly away"],
            ["E0003", "S01_snack_01.mp4", "A01", "S01", "corner1", "3.5", "normal", "5.0", "96.3", "eat",
             "", "", "none", "none", "", "", "", "none", "0", "lab1", "biscuits"],
            ["E0004", "S01_snack_01.mp4", "A01", "S01", "corner1", "3.5", "normal", "50.1", "53.8", "drink",
             "", "", "none", "cup", "", "", "", "none", "0", "lab1", "drink inside the eat run"]]),
        "medication_dose_windows_template.csv": (DOSE_WINDOW_COLUMNS, [
            ["S01_take_01.mp4", "morning", "0", "120", "tablet", "oral", "2", "taken", ""],
            ["S01_skip_01.mp4", "morning", "0", "120", "tablet", "oral", "1", "missed", "actor ignores the bottle"]]),
    }
    written = []
    for name, (cols, rows) in examples.items():
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            w.writerows(rows)
        written.append(out / name)
    return written


def main():
    ap = argparse.ArgumentParser(description="Custom medication footage: dry-run schema check")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-video", action="store_true", help="skip opening clips to read their length")
    ap.add_argument("--write-templates", default=None)
    args = ap.parse_args()
    if args.write_templates:
        for p in write_templates(args.write_templates):
            print("wrote", p)
    if args.check or not args.write_templates:
        res = check_dataset(load_settings(args.config), open_videos=not args.no_video)
        print(json.dumps(res, indent=1))
        raise SystemExit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
