"""Toyota Smarthome evaluation of the adherence rules (ready before the data arrives).

    python -m src.adherence.eval.toyota_eval --dry-run              # on arrival: paths, labels, mapping, split
    python -m src.adherence.eval.toyota_eval --split train          # tuning view (train subjects only)
    python -m src.adherence.eval.toyota_eval --split train --set sequence.drink_within_s=45 --tag try1
    python -m src.adherence.eval.toyota_eval --split test --tag final   # ONCE, after the gates are frozen

What it measures (gates: docs/MEDICATION_EVAL_CRITERIA.md, "v2-toyota", 2026-11-29):
  * false Taken on every clip whose action is not pill-taking (eating, drinking, other);
  * recall for pill-taking (Takepills -> TAKEN or LATE) and how many pill clips end Unconfirmed;
  * a confusion table pill / eating / drinking / other x Taken / Unconfirmed / Missed / Unknown,
    each rate with a 95% Wilson interval.

Each trimmed clip becomes one dose window covering the clip. Toyota has no marked medicine
spot, so by default a container touch is ASSUMED at the clip start (configs/toyota_eval.yaml,
window.touch_mode): the rules then judge only the hand-to-mouth sequence, which is the worst
case for eating and drinking. Pose comes from MediaPipe on the RGB clip (the live system's
pose) unless pose_source says otherwise.

LICENCE (Toyota Smarthome, License_v2): personal, non-transferable, local use only, no
sharing with another person's machine, no cloud or third-party tools; cite Das et al.,
"Toyota Smarthome: Real-World Activities of Daily Living", ICCV 2019. This module never
opens a network connection and writes only to git-ignored folders (results_dir, cache_dir):
text reports and landmark numbers, never frames.
"""

import argparse
import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..config import REPO_ROOT, load_config, load_yaml
from ..data.toyota_smarthome import DEFAULT_CONFIG as LOADER_CONFIG
from ..data.toyota_smarthome import load_settings as load_loader_settings
from ..data.toyota_smarthome import parse_name, subject_split
from ..decision import DoseEntry
from ..events import LATE, SAYS_TAKEN, TAKEN, UNCONFIRMED, ContainerTouch
from ..local_only import check_local_dataset_path
from ..monitor import AdherenceMonitor
from ..zones import MedicationZone
from .metrics import pred_column, wilson
from .pose_cache import pose_track, push_track

EVAL_CONFIG = REPO_ROOT / "configs" / "toyota_eval.yaml"
GROUPS = ("pill", "eating", "drinking", "other")
COLUMNS = ("Taken", "Unconfirmed", "Missed", "Unknown")
POSE_MODEL = REPO_ROOT / "models" / "pose_landmarker_full.task"
# Gates frozen in docs/MEDICATION_EVAL_CRITERIA.md (v2-toyota, 2026-11-29). Edit only by adding a new
# dated version there first.
GATES = [
    ("false_taken_not_pill", "rate", "<=", 0.02),
    ("false_taken_not_pill", "high", "<=", 0.05),
    ("eating_taken", "rate", "<=", 0.02),
    ("drinking_taken", "rate", "<=", 0.02),
    ("pill_recall", "rate", ">=", 0.80),
    ("pill_unconfirmed", "rate", "<=", 0.20),
]


# --- settings, clips, split ------------------------------------------------------------

def load_eval(path=EVAL_CONFIG):
    ev = load_yaml(path)
    for k in ("results_dir", "cache_dir"):
        p = Path(ev[k])
        ev[k] = p if p.is_absolute() else REPO_ROOT / p
    return ev


def list_clips(settings, ev):
    root = settings["root"]
    vdir = root / settings.get("videos_dir", "")
    exts = tuple(e.lower() for e in settings.get("video_exts", [".mp4"]))
    rows = []
    for p in sorted(vdir.rglob("*")) if vdir.is_dir() else []:
        if p.suffix.lower() not in exts:
            continue
        info = parse_name(p.stem, settings["filename_pattern"]) or {}
        act = info.get("activity")
        rows.append({"path": p, "name": p.name, "activity": act, "subject": info.get("subject"),
                     "camera": info.get("camera"), "parsed": bool(info),
                     "group": (ev.get("label_map") or {}).get(act)})
    return rows


def resolve_split(subjects, ev, settings):
    """(train, test, source, problems). The dataset's cross-subject split when it fits the files."""
    subjects = sorted(set(s for s in subjects if s))
    cs = ev.get("cross_subject") or {}
    problems = []
    if ev.get("use_dataset_split", True) and cs.get("train") and cs.get("test"):
        listed = set(cs["train"]) | set(cs["test"])
        missing = sorted(set(subjects) - listed)
        absent = sorted(listed - set(subjects))
        if set(cs["train"]) & set(cs["test"]):
            problems.append("cross_subject lists a subject in both train and test")
        if missing:
            problems.append(f"subjects found but not in cross_subject: {missing}")
        if subjects and absent:
            problems.append(f"cross_subject subjects not found in the files: {absent}")
        if not problems:
            return sorted(cs["train"]), sorted(cs["test"]), "dataset cross-subject", []
        problems.append("falling back to a by-person split (configs/toyota_smarthome.yaml test_fraction/seed)")
    sp = subject_split(subjects, settings.get("test_fraction", 0.2), settings.get("seed", 0))
    return sp["train"], sp["test"], "by person (seeded)", problems


def _git_ignored(path):
    """True/False for a path inside the repository; None outside it (git cannot commit it anyway)."""
    try:
        Path(path).resolve().relative_to(REPO_ROOT)
    except ValueError:
        return None
    try:
        out = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=REPO_ROOT, capture_output=True)
        return out.returncode == 0
    except OSError:
        return None


# --- dry run ---------------------------------------------------------------------------

def dry_run(settings, ev, probe_videos=3, check_pose=True):
    """Everything that can go wrong on the day, checked without scoring anything."""
    problems, notes = [], []
    root = settings["root"]
    try:
        check_local_dataset_path(root, settings.get("allow_cloud_sync", False))
    except Exception as exc:
        return {"ok": False, "problems": [str(exc)], "summary": {}}
    if not root.is_dir():
        return {"ok": False, "problems": [f"{root} does not exist yet (data not arrived?)"],
                "summary": {"waiting_for_data": True}}
    clips = list_clips(settings, ev)
    if not clips:
        problems.append(f"no videos under {root / settings.get('videos_dir', '')}")
    unparsed = [c["name"] for c in clips if not c["parsed"]]
    if unparsed:
        problems.append(f"{len(unparsed)}/{len(clips)} file names do not match filename_pattern "
                        f"(first: {unparsed[0]})")
    found = Counter(c["activity"] for c in clips if c["activity"])
    label_map = ev.get("label_map") or {}
    not_covered = sorted(a for a in found if a not in label_map)
    not_found = sorted(a for a in label_map if a not in found) if found else []
    bad_groups = sorted({g for g in label_map.values() if g not in GROUPS})
    if not_covered:
        problems.append(f"actions found but NOT in label_map (add them): {not_covered}")
    if not_found:
        notes.append(f"label_map actions not found in the files: {not_found}")
    if bad_groups:
        problems.append(f"label_map uses unknown groups {bad_groups}; allowed: {list(GROUPS)}")
    if found and not ev.get("label_map_verified"):
        problems.append("label_map_verified is false: a person must check label_map against "
                        "'actions_found' and then set it to true")
    if found and not any(label_map.get(a) == "pill" for a in found):
        problems.append("no action found maps to 'pill': recall cannot be measured")
    train, test, source, split_problems = resolve_split([c["subject"] for c in clips], ev, settings)
    problems += [p for p in split_problems if not p.startswith("falling back")]
    notes += [p for p in split_problems if p.startswith("falling back")]
    w = ev.get("window") or {}
    if w.get("touch_mode") == "zone":
        cams = sorted({c["camera"] for c in clips if c["camera"]})
        missing_z = [c for c in cams if c not in (w.get("zones_per_camera") or {})]
        if missing_z:
            notes.append(f"zone mode: cameras without a zone (their clips are skipped): {missing_z}")
    elif w.get("touch_mode") != "assumed_touch":
        problems.append(f"window.touch_mode must be assumed_touch or zone, not {w.get('touch_mode')!r}")
    if ev.get("pose_source") == "dataset_skeleton":
        sk = ev.get("skeleton") or {}
        if not sk.get("dir"):
            problems.append("pose_source is dataset_skeleton but skeleton.dir is not set")
        else:
            missing_sk = [c["name"] for c in clips if not skeleton_path(c["path"], root, sk).is_file()]
            if missing_sk:
                problems.append(f"{len(missing_sk)} clips have no skeleton file (first: {missing_sk[0]})")
    elif check_pose:
        if not POSE_MODEL.is_file():
            problems.append(f"pose model missing: {POSE_MODEL}")
        try:
            from ..mp_compat import import_mediapipe
            import_mediapipe()
        except Exception as exc:
            problems.append(f"MediaPipe does not import: {type(exc).__name__}: {exc}")
    probes = []
    if probe_videos:
        import cv2
        for c in [c for c in clips if c["parsed"]][:probe_videos]:
            cap = cv2.VideoCapture(str(c["path"]))
            ok = cap.isOpened() and cap.read()[0]
            probes.append({"file": c["name"], "opened": bool(ok), "fps": cap.get(cv2.CAP_PROP_FPS),
                           "size": [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]})
            cap.release()
        problems += [f"could not read a frame from {p['file']}" for p in probes if not p["opened"]]
    for key in ("results_dir", "cache_dir"):
        ign = _git_ignored(ev[key] / "probe.txt")
        if ign is False:
            problems.append(f"{key} {ev[key]} is NOT git-ignored: Toyota output could be committed")
    groups = Counter(label_map.get(c["activity"], "UNMAPPED") for c in clips)
    summary = {"videos": len(clips), "parsed": len(clips) - len(unparsed), "actions_found": dict(found.most_common()),
               "actions_not_covered": not_covered, "mapped_but_not_found": not_found,
               "clips_per_group": dict(groups), "split_source": source, "train_subjects": train,
               "test_subjects": test, "touch_mode": w.get("touch_mode"), "pose_source": ev.get("pose_source"),
               "video_probes": probes, "notes": notes,
               "licence": "personal, non-transferable, local only; cite Das et al. ICCV 2019"}
    return {"ok": not problems, "problems": problems, "summary": summary}


# --- pose ------------------------------------------------------------------------------

def skeleton_path(video, root, sk):
    return root / sk["dir"] / f"{Path(video).stem}{sk.get('suffix', '.json')}"


# 13 LCR-Net-style joints -> MediaPipe indices (the head joint stands in for nose and mouth).
_SK_TO_MP = {"r_ankle": [28], "l_ankle": [27], "r_knee": [26], "l_knee": [25], "r_hip": [24], "l_hip": [23],
             "r_wrist": [16], "l_wrist": [15], "r_elbow": [14], "l_elbow": [13], "r_shoulder": [12],
             "l_shoulder": [11], "head": [0]}


def skeleton_track(video, root, sk, size):
    """Track from the dataset's own skeleton file (ASSUMED format, see configs/toyota_eval.yaml)."""
    data = json.loads(skeleton_path(video, root, sk).read_text(encoding="utf-8"))
    frames = data[sk.get("frames_key", "frames")] if isinstance(data, dict) else data
    names = sk["joint_names"]
    w, h = size
    fps = float(sk.get("fps", 20))
    ts, lms = [], []
    for i, fr in enumerate(frames):
        lm = np.full((33, 4), np.nan)
        joints = fr.get(sk.get("joints_key", "pose2d")) if isinstance(fr, dict) else fr
        if joints:
            pts = np.asarray(joints, float).reshape(-1, 2)
            if len(pts) != len(names):
                raise ValueError(f"{Path(video).name}: {len(pts)} joints, config expects {len(names)}")
            lm[:, 3] = 0.0
            for name, (x, y) in zip(names, pts):
                for idx in _SK_TO_MP.get(name, []):
                    lm[idx] = (x / w, y / h, 0.0, 1.0)
        ts.append(i / fps)
        lms.append(lm)
    t = np.array(ts, float)
    return t, np.array(lms, float).reshape(-1, 33, 4), np.full((len(t), 33, 3), np.nan), (w, h), 0.0


def get_track(clip, settings, ev, runner_factory=None, use_cache=True):
    if ev.get("pose_source") == "dataset_skeleton":
        import cv2
        cap = cv2.VideoCapture(str(clip["path"]))
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        return skeleton_track(clip["path"], settings["root"], ev["skeleton"], size)
    return pose_track(clip["path"], "none", float(ev.get("rate_hz", 10)), ev["cache_dir"],
                      key_name=f"toyota/{clip['name']}", runner_factory=runner_factory, use_cache=use_cache)


# --- one clip --------------------------------------------------------------------------

def usable_share(lm, vis=0.5):
    """Share of sampled frames with a hand point and a mouth point both visible."""
    if len(lm) == 0:
        return 0.0
    v = np.nan_to_num(lm[:, :, 3], nan=0.0)
    hand = (v[:, [15, 16, 19, 20]] >= vis).any(axis=1)
    mouth = ((v[:, 9] >= vis) & (v[:, 10] >= vis)) | (v[:, 0] >= vis)
    return float((hand & mouth).mean())


def evaluate_clip(clip, track, ev, cfg):
    t = track[0]
    w = ev["window"]
    rows = []
    if len(t) == 0:
        return rows
    zone = None
    if w["touch_mode"] == "zone":
        rect = (w.get("zones_per_camera") or {}).get(clip["camera"])
        if rect is None:
            return rows                      # no spot marked for this camera: skipped, reported
        zone = MedicationZone(rect)
    mid = float(t[0] + t[-1]) / 2.0
    for f in w["scheduled_forms"]:
        dose = DoseEntry(clip["name"], mid, f["form"], f["method"], int(w.get("n_expected", 1)))
        mon = AdherenceMonitor(cfg, [dose], zone=zone)
        if w["touch_mode"] == "assumed_touch":
            mon.add_observations([ContainerTouch(t=float(t[0]) + float(w.get("assumed_touch_at_s", 0.0)),
                                                 hand="any", source="assumed")])
        outs = push_track(mon, track)
        o = outs[0]
        rows.append({"clip": clip["name"], "activity": clip["activity"], "subject": clip["subject"],
                     "camera": clip["camera"], "group": clip["group"], "form": f["form"], "method": f["method"],
                     "outcome": o.outcome, "reason": o.reason, "visible_share": o.visible_share,
                     "usable_share": usable_share(track[1])})
    return rows


# --- summary ---------------------------------------------------------------------------

def _rate(rows, hit):
    k = sum(1 for r in rows if hit(r))
    p, lo, hi = wilson(k, len(rows))
    return {"k": k, "n": len(rows), "rate": p, "low": lo, "high": hi}


def summarize(rows, expected_taken=("pill",)):
    by_form = defaultdict(list)
    for r in rows:
        by_form[f"{r['form']}/{r['method']}"].append(r)
    out = {}
    for form, rs in by_form.items():
        says = lambda r: r["outcome"] in SAYS_TAKEN
        pill = [r for r in rs if r["group"] in expected_taken]
        not_pill = [r for r in rs if r["group"] not in expected_taken]
        conf = {}
        for g in GROUPS:
            g_rows = [r for r in rs if r["group"] == g]
            conf[g] = {col: _rate(g_rows, lambda r, col=col: pred_column(r["outcome"]) == col) for col in COLUMNS}
        out[form] = {
            "false_taken_not_pill": _rate(not_pill, says),
            "eating_taken": _rate([r for r in rs if r["group"] == "eating"], says),
            "drinking_taken": _rate([r for r in rs if r["group"] == "drinking"], says),
            "other_taken": _rate([r for r in rs if r["group"] == "other"], says),
            "pill_recall": _rate(pill, lambda r: r["outcome"] in (TAKEN, LATE)),
            "pill_unconfirmed": _rate(pill, lambda r: r["outcome"] == UNCONFIRMED),
            "pill_any_taken_label": _rate(pill, says),
            # pill clips the rules left unconfirmed only because no drink followed (v2-toyota note)
            "pill_no_drink": _rate(pill, lambda r: "no_drink" in (r["reason"] or "")),
            "confusion": conf,
            "usable_share_median": float(np.median([r["usable_share"] for r in rs])) if rs else None,
            "by_activity": {a: dict(Counter(r["outcome"] for r in rs if r["activity"] == a))
                            for a in sorted({r["activity"] for r in rs})},
        }
    return out


def check_gates(form_summary):
    res = []
    for metric, field, op, thr in GATES:
        m = form_summary[metric]
        v = m[field]
        ok = v is not None and (v <= thr if op == "<=" else v >= thr)
        res.append({"metric": metric, "field": field, "op": op, "threshold": thr, "value": v, "n": m["n"], "pass": ok})
    return res


def _p(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def write_report(res, ev, tag):
    out_dir = ev["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"toyota_eval_{tag}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    L = [f"# Toyota Smarthome: adherence rules ({tag}, {res['when']})", "",
         "Toyota Smarthome, Das et al., ICCV 2019. Licence: personal, local only. This file is in a git-ignored "
         "folder; copy only aggregate numbers out of it.", "",
         f"- Split: **{res['split']}** ({res['split_source']}); subjects {res['subjects']}; clips {res['n_clips']} "
         f"(skipped: {res['skipped']})",
         f"- Touch mode: **{res['touch_mode']}**; pill-path check: {res.get('pill_path_check', '?')}; "
         f"pose: {res['pose_source']}; label map verified: "
         f"{res['label_map_verified']}; settings changed: {res['overrides'] or 'none'}"]
    for form, s in res["summary"].items():
        L += ["", f"## Scheduled form: {form}", "",
              f"- **False Taken (not pill-taking): {s['false_taken_not_pill']['k']}/{s['false_taken_not_pill']['n']} "
              f"= {_p(s['false_taken_not_pill']['rate'])} (95% CI {_p(s['false_taken_not_pill']['low'])}-"
              f"{_p(s['false_taken_not_pill']['high'])})**",
              f"- Pill-taking recall (TAKEN or LATE): {s['pill_recall']['k']}/{s['pill_recall']['n']} = "
              f"{_p(s['pill_recall']['rate'])} (CI {_p(s['pill_recall']['low'])}-{_p(s['pill_recall']['high'])}); "
              f"Unconfirmed {_p(s['pill_unconfirmed']['rate'])}; pill clips with no drink seen after the pill: "
              f"{s['pill_no_drink']['k']}/{s['pill_no_drink']['n']}",
              f"- Median share of frames with hand and mouth visible: {_p(s['usable_share_median'])}", "",
              "| Truth \\ System | " + " | ".join(COLUMNS) + " | n |", "|---|" + "---|" * (len(COLUMNS) + 1)]
        for g in GROUPS:
            row = s["confusion"][g]
            n = row["Taken"]["n"]
            cells = [f"{_p(row[c]['rate'])} ({_p(row[c]['low'])}-{_p(row[c]['high'])})" if n else "-" for c in COLUMNS]
            L.append(f"| {g} | " + " | ".join(cells) + f" | {n} |")
        if form in res.get("gates", {}):
            L += ["", "| Gate (v2-toyota) | Value | Pass |", "|---|---|---|"]
            for gt in res["gates"][form]:
                L.append(f"| {gt['metric']} {gt['field']} {gt['op']} {_p(gt['threshold'])} | {_p(gt['value'])} "
                         f"(n={gt['n']}) | {'PASS' if gt['pass'] else 'FAIL'} |")
    path = out_dir / f"toyota_eval_{tag}.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


# --- run -------------------------------------------------------------------------------

def run(split, settings=None, ev=None, overrides=None, runner_factory=None, use_cache=True, log=print):
    settings = settings or load_loader_settings(LOADER_CONFIG)
    ev = ev or load_eval()
    check_local_dataset_path(settings["root"], settings.get("allow_cloud_sync", False))
    cfg = load_config(overrides=overrides or None)
    path_check = "on" if cfg.sequence.pill_path_check.get("enabled") else "off"
    if path_check == "on" and ev["window"]["touch_mode"] == "assumed_touch":
        # No medicine spot in assumed-touch mode, so the hand path from the spot cannot be measured and the
        # check would reject every pill. Judge it only in zone mode (spots marked per camera).
        cfg = load_config(overrides={**(overrides or {}), "sequence.pill_path_check.enabled": False})
        path_check = "off (assumed touch: no spot to measure the hand path from)"
    clips = [c for c in list_clips(settings, ev) if c["parsed"]]
    train, test, source, problems = resolve_split([c["subject"] for c in clips], ev, settings)
    subjects = test if split == "test" else train
    chosen = [c for c in clips if c["subject"] in subjects]
    rows, skipped = [], Counter()
    for i, c in enumerate(chosen):
        if c["group"] is None:
            skipped["action not in label_map"] += 1
            continue
        track = get_track(c, settings, ev, runner_factory=runner_factory, use_cache=use_cache)
        r = evaluate_clip(c, track, ev, cfg)
        if not r:
            skipped["no frames or no zone for camera"] += 1
        rows += r
        if (i + 1) % 50 == 0:
            log(f"[{i + 1}/{len(chosen)}] clips")
    summary = summarize(rows, tuple(ev.get("expected_taken_groups", ["pill"])))
    return {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "split": split, "split_source": source,
            "split_problems": problems, "subjects": subjects, "n_clips": len(chosen), "skipped": dict(skipped),
            "touch_mode": ev["window"]["touch_mode"], "pose_source": ev.get("pose_source"),
            "pill_path_check": path_check,
            "label_map_verified": bool(ev.get("label_map_verified")), "overrides": overrides or {},
            "summary": summary, "gates": {f: check_gates(s) for f, s in summary.items()}, "rows": rows}


def main(argv=None):
    from .team_clips import parse_sets
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--split", choices=("train", "test"), default="train")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--allow-unverified-labels", action="store_true",
                    help="score although label_map_verified is false (train split only)")
    ap.add_argument("--rerun-test", action="store_true",
                    help="allow a second test run (needs a new dated criteria version first)")
    args = ap.parse_args(argv)
    settings, ev = load_loader_settings(LOADER_CONFIG), load_eval()
    if args.dry_run:
        res = dry_run(settings, ev)
        ev["results_dir"].mkdir(parents=True, exist_ok=True)
        (ev["results_dir"] / "toyota_dry_run.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(json.dumps(res, indent=1, default=str))
        raise SystemExit(0 if res["ok"] else 1)
    overrides = parse_sets(args.set)
    if args.split == "test":
        if overrides:
            raise SystemExit("settings may only be changed on the train split (never tune on test)")
        if not ev.get("label_map_verified"):
            raise SystemExit("label_map_verified is false: verify the label map before the test run")
        done = list(ev["results_dir"].glob("toyota_eval_test*.json")) if ev["results_dir"].is_dir() else []
        if done and not args.rerun_test:
            raise SystemExit(f"the test split was already run ({done[0].name}); a second run needs a new dated "
                             "criteria version in docs/MEDICATION_EVAL_CRITERIA.md and --rerun-test")
    elif not ev.get("label_map_verified") and not args.allow_unverified_labels:
        raise SystemExit("label_map_verified is false: run --dry-run, check the labels, set it to true "
                         "(or pass --allow-unverified-labels for a first look at train)")
    res = run(args.split, settings, ev, overrides)
    path = write_report(res, ev, args.tag or args.split)
    print(f"report: {path}")


if __name__ == "__main__":
    main()
