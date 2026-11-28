"""VLM bake-off: ask a vision-language model about the team's own test clips and score it.

Two tasks, both built from src/vlm so the evaluated prompt IS the live prompt:

  verify    one request per clip. Frames from the window an alert would carry
            (the fall motion +/- PRE/POST seconds; for a clip with no fall, the
            most fall-like movement in it -- sitting or lying down -- or the
            middle of the clip). Scored against the clip's fall / no-fall label.
  describe  one request per ground-truth activity stretch (non-transition,
            >= MIN_DESCRIBE_SECONDS). Scored against the stretch's activity.

Ground truth comes from the *_gt.csv / *_GT.csv / <stem>.csv files next to each
video, in the three dialects evaluate_real_footage.py documents. How each clip
gets its fall / no_fall / ambiguous label is written into manifest.csv with the
reason, so it can be checked by a person. "ambiguous" clips are still sent but
are left out of the headline metrics.

Usage (from the repo root):

    python vlm_eval/vlm_bakeoff.py --dry_run
    python vlm_eval/vlm_bakeoff.py --limit_clips 3 --model qwen3-vl-4b --tag smoke4b
    python vlm_eval/vlm_bakeoff.py --model qwen3-vl-4b --tag q3vl4b

Outputs go to vlm_eval/runs/<tag>/: manifest.csv, requests.jsonl (one line per
request, raw model text included), summary.json, summary.md, previews/.
Frames are only written to disk as preview contact sheets; never in the JSONL.
"""

import argparse
import csv
import difflib
import hashlib
import io
import json
import math
import re
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vlm import prompts  # noqa: E402
from src.vlm.client import DEFAULT_BASE_URL, VLMClient  # noqa: E402
from src.vlm.messages import JSON_MODES, count_images  # noqa: E402

DEFAULT_VIDEO_ROOT = REPO_ROOT / "Testing"
DEFAULT_OUT_DIR = REPO_ROOT / "vlm_eval" / "runs"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

PRE_SECONDS = 2.0            # verify window starts this long before the fall motion
POST_SECONDS = 2.0           # ... and ends this long after it
MIN_VERIFY_SECONDS = 2.0
NO_EVENT_VERIFY_SECONDS = 4.0
MIN_DESCRIBE_SECONDS = 1.0

FALL_WORDS = re.compile(r"\b(fall|falls|falling|fallen|fell|collaps\w*)\b", re.IGNORECASE)
UPRIGHT_STATES = {"standing", "walking", "sitting"}
GOING_DOWN_STATES = {"sitting", "lying", "crouching", "kneeling", "fall"}

# GT "state" -> activity vocabulary (prompts.ACTIVITY_LABELS). Crouching maps to
# sitting, following evaluate_real_footage._STATE_TO_LABEL; noted in README.
STATE_TO_ACTIVITY = {
    "standing": "standing",
    "walking": "walking",
    "sitting": "sitting",
    "crouching": "sitting",
    "lying": "lying",
    "fall": "fallen",
    "not in frame": "not_in_view",
    "not_in_frame": "not_in_view",
    "not in view": "not_in_view",
}


# =============================================================================
# Ground truth
# =============================================================================

class GTError(ValueError):
    pass


@dataclass
class Segment:
    start: float
    end: float
    state: str                 # posture/state column as written
    label: str = ""            # free-text description (seconds dialect only)
    flag: bool = False         # 4th-column boolean (M:SS dialect only; TRUE = ignore/transition)
    explicit_fall: tuple = None  # (start, end) from columns 5-6 (M:SS dialect only)

    @property
    def state_key(self):
        return re.sub(r"\s+", " ", self.state.strip().lower())

    @property
    def is_transition(self):
        return "transition" in self.state_key


def parse_time(token):
    token = token.strip()
    if ":" in token:
        parts = [float(p) for p in token.split(":")]
        secs = 0.0
        for p in parts:
            secs = secs * 60 + p
        return secs
    return float(token)


def _parse_bool(token):
    return token.strip().strip('"').upper() in ("TRUE", "1", "YES", "Y")


def parse_gt(path):
    """Return (dialect, [Segment]) for a GT file. Raises GTError."""
    raw = Path(path).read_bytes()
    if raw[:2] == b"PK":
        raise GTError("file is an Excel workbook (zip), not CSV")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("windows-1252")
    segments = []
    dialect = None
    for fields in csv.reader(io.StringIO(text)):
        if len(fields) == 1:
            fields = fields[0].split(",")
        parts = [f.strip().rstrip(",").strip() for f in fields]
        parts = [p for p in parts if p]
        if len(parts) < 3 or parts[0].lower() in ("start_time", "start"):
            continue
        try:
            start, end = parse_time(parts[0]), parse_time(parts[1])
        except ValueError:
            continue
        row_dialect = "mmss" if (":" in parts[0] or ":" in parts[1]) else "seconds"
        dialect = dialect or row_dialect
        seg = Segment(start=start, end=end, state=parts[2])
        if row_dialect == "mmss":
            seg.flag = _parse_bool(parts[3]) if len(parts) > 3 else False
            if len(parts) >= 6:
                try:
                    seg.explicit_fall = (parse_time(parts[4]), parse_time(parts[5]))
                except ValueError:
                    pass
        else:
            seg.label = ", ".join(parts[3:]).strip()
        segments.append(seg)
    if not segments:
        raise GTError("no readable rows")
    segments.sort(key=lambda s: s.start)
    return dialect, segments


def classify_clip(dialect, segments):
    """(label, reason, fall_window) with label in fall / no_fall / ambiguous."""
    for s in segments:
        if s.explicit_fall:
            return "fall", "explicit fall-window columns in GT", s.explicit_fall

    if dialect == "seconds":
        hits = [i for i, s in enumerate(segments) if s.state_key == "fall" or FALL_WORDS.search(s.label)]
        if hits:
            trans = [i for i in hits if segments[i].is_transition]
            if trans:
                s = segments[trans[0]]
                return "fall", f"GT transition labelled '{s.label}'", (s.start, s.end)
            i = hits[0]
            s = segments[i]
            if i > 0 and segments[i - 1].is_transition:
                p = segments[i - 1]
                return "fall", f"GT row '{s.state}/{s.label}' after a transition", (p.start, p.end)
            return "fall", f"GT row '{s.state}/{s.label}'", (s.start, min(s.end, s.start + 1.0))
        return "no_fall", "GT labels describe no fall", None

    # M:SS dialect: posture + TRUE/FALSE flag, no free text.
    for i, s in enumerate(segments):
        if not (s.is_transition and s.flag) or i + 1 >= len(segments):
            continue
        nxt = segments[i + 1]
        upright_before = any(p.state_key in UPRIGHT_STATES for p in segments[:i])
        if nxt.state_key == "lying" and upright_before:
            return "fall", "upright, then TRUE transition, then Lying", (s.start, s.end)
    for i, s in enumerate(segments):
        if s.state_key == "lying" and any(p.state_key in UPRIGHT_STATES for p in segments[:i]):
            return ("ambiguous", "upright then Lying, but no marked transition or fall window "
                                 "(cannot tell a fall from lying down)", None)
    return "no_fall", "no Lying after an upright posture", None


def segment_activity(seg, clip_label, fall_window):
    """GT activity for a describe request, or None if this stretch is not scored."""
    if seg.is_transition or seg.flag:
        return None
    act = STATE_TO_ACTIVITY.get(seg.state_key)
    if act == "lying" and clip_label == "fall" and fall_window and seg.start >= fall_window[0] - 0.05:
        act = "fallen"
    return act


# =============================================================================
# Clip discovery
# =============================================================================

@dataclass
class Clip:
    clip_id: str
    video: str
    gt: str
    dialect: str
    label: str
    reason: str
    fall_window: tuple = None
    segments: list = field(default_factory=list)
    sha1: str = ""
    warnings: list = field(default_factory=list)
    duplicates: list = field(default_factory=list)


def _key(name):
    k = re.sub(r"[\s\-]+", "_", name.strip().lower())
    return re.sub(r"_+", "_", k).strip("_")


def _gt_candidates(video, csv_by_key):
    """CSV paths that could be this video's GT, best first."""
    vk = _key(video.stem)
    order = [vk + "_gt_fixed", vk + "_gt", vk, vk + "_gt_converted"]
    return [csv_by_key[k] for k in order if k in csv_by_key]


def _sha1(path, chunk=1 << 20):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _clip_id(video, root):
    try:
        rel = video.relative_to(root)
    except ValueError:
        rel = Path(video.name)
    parts = list(rel.parent.parts) + [video.stem]
    return "__".join(re.sub(r"[^A-Za-z0-9.\-]+", "_", p).strip("_") for p in parts)


def discover_clips(roots, log=print):
    """Pair every video under ``roots`` with its GT. Returns (clips, skipped)."""
    clips, skipped = [], []
    for root in [Path(r) for r in roots]:
        if not root.exists():
            raise SystemExit(f"video root does not exist: {root}")
        dirs = sorted({p.parent for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXTS})
        for d in dirs:
            videos = sorted(p for p in d.iterdir() if p.suffix.lower() in VIDEO_EXTS)
            csvs = sorted(p for p in d.iterdir() if p.suffix.lower() == ".csv")
            csv_by_key = {_key(c.stem): c for c in csvs}
            used = set()
            pending = []
            for v in videos:
                chosen, notes = None, []
                for cand in _gt_candidates(v, csv_by_key):
                    try:
                        parsed = parse_gt(cand)
                    except GTError as exc:
                        notes.append(f"{cand.name}: {exc}")
                        continue
                    chosen = (cand, parsed)
                    break
                if chosen is None:
                    pending.append((v, notes))
                    continue
                used.add(chosen[0])
                clips.append(_make_clip(v, root, chosen[0], chosen[1], notes))
            # Fuzzy pass for leftovers, e.g. Foward_fall.mp4 <-> Forward_fall_gt.csv
            free = {_key(c.stem)[:-3]: c for c in csvs if c not in used and _key(c.stem).endswith("_gt")}
            for v, notes in pending:
                match = difflib.get_close_matches(_key(v.stem), list(free), n=2, cutoff=0.85)
                if len(match) == 1:
                    cand = free.pop(match[0])
                    try:
                        parsed = parse_gt(cand)
                    except GTError as exc:
                        skipped.append({"video": str(v), "reason": f"fuzzy GT {cand.name}: {exc}"})
                        continue
                    notes.append(f"fuzzy name match: video '{v.name}' <-> GT '{cand.name}'")
                    clips.append(_make_clip(v, root, cand, parsed, notes))
                else:
                    why = "; ".join(notes) if notes else "no matching GT csv"
                    skipped.append({"video": str(v), "reason": why})
    clips.sort(key=lambda c: c.clip_id.lower())

    # De-duplicate byte-identical videos (the same recording copied into two sessions).
    by_hash = {}
    unique = []
    for c in clips:
        first = by_hash.get(c.sha1)
        if first is None:
            by_hash[c.sha1] = c
            unique.append(c)
            continue
        first.duplicates.append(c.video)
        if [asdict(s) for s in first.segments] != [asdict(s) for s in c.segments]:
            first.warnings.append(f"identical video {Path(c.video).name} in another session has DIFFERENT GT "
                                  f"({c.gt}); kept this one ({Path(first.gt).name})")
        skipped.append({"video": c.video, "reason": f"duplicate of {first.video} (same SHA-1)"})
    for s in skipped:
        log(f"  skip: {s['video']} -- {s['reason']}")
    return unique, skipped


def _make_clip(video, root, gt_path, parsed, notes):
    dialect, segments = parsed
    label, reason, window = classify_clip(dialect, segments)
    warnings = list(notes)
    name_says_fall = "fall" in video.stem.lower() or "collapse" in video.stem.lower()
    if name_says_fall and label != "fall":
        warnings.append(f"file name suggests a fall but GT-derived label is '{label}'")
    return Clip(clip_id=_clip_id(video, root), video=str(video), gt=str(gt_path), dialect=dialect,
                label=label, reason=reason, fall_window=window, segments=segments,
                sha1=_sha1(video), warnings=warnings)


def select_clips(clips, limit):
    """First ``limit`` clips, taken round-robin over labels so a small smoke run sees both classes."""
    if not limit or limit >= len(clips):
        return list(clips)
    buckets = {}
    for c in clips:
        buckets.setdefault(c.label, []).append(c)
    order = [k for k in ("fall", "no_fall", "ambiguous") if k in buckets]
    out = []
    while len(out) < limit:
        for k in order:
            if buckets[k] and len(out) < limit:
                out.append(buckets[k].pop(0))
    return sorted(out, key=lambda c: c.clip_id.lower())


# =============================================================================
# Request planning
# =============================================================================

@dataclass
class PlannedRequest:
    req_id: str
    clip_id: str
    task: str
    t_start: float
    t_end: float
    timestamps: list
    gt: str                      # verify: fall/no_fall/ambiguous; describe: activity
    note: str = ""


def _even(t0, t1, n):
    if n <= 1 or t1 <= t0:
        return [round((t0 + t1) / 2, 3)]
    return [round(t0 + (t1 - t0) * i / (n - 1), 3) for i in range(n)]


def _clamp_window(t0, t1, duration, min_len):
    if duration is not None and duration > 0:
        t0, t1 = max(0.0, t0), min(duration, t1)
    else:
        t0 = max(0.0, t0)
    if t1 - t0 < min_len:
        mid = (t0 + t1) / 2
        t0, t1 = max(0.0, mid - min_len / 2), mid + min_len / 2
        if duration:
            t1 = min(duration, t1)
    return t0, t1


def verify_window(clip, duration):
    if clip.label == "fall" and clip.fall_window:
        a, b = clip.fall_window
        note = "fall motion"
    else:
        segs = clip.segments
        anchor = None
        for i, s in enumerate(segs):
            if s.is_transition and i + 1 < len(segs) and segs[i + 1].state_key in GOING_DOWN_STATES:
                anchor = s
                note = f"going-down transition -> {segs[i + 1].state}"
                break
        if anchor is None:
            anchor = next((s for s in segs if s.is_transition), None)
            note = "first transition" if anchor else ""
        if anchor is not None:
            a, b = anchor.start, anchor.end
        else:
            # No event to pad around: a plain NO_EVENT_VERIFY_SECONDS window in the
            # middle (PRE/POST padding is NOT added on top -- that was a bug).
            end = duration if duration else max(s.end for s in segs)
            mid = end / 2
            t0, t1 = _clamp_window(mid - NO_EVENT_VERIFY_SECONDS / 2, mid + NO_EVENT_VERIFY_SECONDS / 2,
                                   duration, MIN_VERIFY_SECONDS)
            return t0, t1, "no transition: middle of clip"
    t0, t1 = _clamp_window(a - PRE_SECONDS, b + POST_SECONDS, duration, MIN_VERIFY_SECONDS)
    return t0, t1, note


def plan_requests(clip, duration, tasks, verify_frames, describe_frames):
    reqs = []
    if prompts.TASK_VERIFY in tasks:
        t0, t1, note = verify_window(clip, duration)
        reqs.append(PlannedRequest(f"{clip.clip_id}#verify", clip.clip_id, prompts.TASK_VERIFY,
                                   round(t0, 3), round(t1, 3), _even(t0, t1, verify_frames), clip.label, note))
    if prompts.TASK_DESCRIBE in tasks:
        n = 0
        for s in clip.segments:
            act = segment_activity(s, clip.label, clip.fall_window)
            if act is None:
                continue
            end = min(s.end, duration) if duration else s.end
            if end - s.start < MIN_DESCRIBE_SECONDS:
                continue
            pad = 0.15 * (end - s.start)
            reqs.append(PlannedRequest(f"{clip.clip_id}#describe{n}", clip.clip_id, prompts.TASK_DESCRIBE,
                                       round(s.start, 3), round(end, 3),
                                       _even(s.start + pad, end - pad, describe_frames), act,
                                       f"GT '{s.state}' {s.label}".strip()))
            n += 1
    return reqs


# =============================================================================
# Frames
# =============================================================================

ROTATIONS = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}


def probe_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 0.0,
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
        "orientation_meta": cap.get(cv2.CAP_PROP_ORIENTATION_META),
    }
    cap.release()
    fps = info["fps"] if info["fps"] > 0 else 30.0
    # Time of the LAST frame, not frame_count / fps: frame indices run 0..count-1, so
    # a window clamped to count / fps asks for one frame past the end (bug found on
    # the first dry run: 23 clips fell back to "last frame" for their final sample).
    info["duration"] = (info["frame_count"] - 1) / fps if info["frame_count"] > 1 else None
    return info


def read_frames(path, timestamps, rotation=None):
    """Frames nearest each timestamp, reading the file once from the start.

    Returns (frames_by_timestamp, warnings). A timestamp past the last decodable
    frame gets the last decodable frame, with a warning.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    wanted = {}
    for t in timestamps:
        wanted.setdefault(max(0, int(round(t * fps))), []).append(t)
    last_needed = max(wanted)
    got, warnings = {}, []
    last_frame, idx = None, 0
    while idx <= last_needed:
        if not cap.grab():
            break
        if idx in wanted or idx == last_needed:
            ok, frame = cap.retrieve()
            if ok:
                last_frame = frame
                for t in wanted.get(idx, []):
                    got[t] = frame
        idx += 1
    cap.release()
    missing = [t for t in timestamps if t not in got]
    if missing:
        if last_frame is None:
            # Nothing near the end decoded; fall back to any earlier frame we have.
            if not got:
                raise IOError(f"no frames decoded from {path}")
            last_frame = got[max(got)]
        for t in missing:
            got[t] = last_frame
        warnings.append(f"{len(missing)} timestamp(s) beyond the last decodable frame (#{idx - 1}); "
                        f"used the last frame")
    if rotation is not None:
        got = {t: cv2.rotate(f, rotation) for t, f in got.items()}
    return got, warnings


def contact_sheet(frames, timestamps, title, tile=240):
    tiles = []
    for t in timestamps:
        f = frames[t]
        h, w = f.shape[:2]
        s = tile / float(max(h, w))
        img = cv2.resize(f, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((tile, tile, 3), np.uint8)
        y, x = (tile - img.shape[0]) // 2, (tile - img.shape[1]) // 2
        canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
        cv2.putText(canvas, f"t={t:.2f}s", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(canvas)
    cols = min(4, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((tile, tile, 3), np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
    header = np.zeros((26, grid.shape[1], 3), np.uint8)
    cv2.putText(header, title[:110], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return np.vstack([header, grid])


def write_image(path, img):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if ok:
        Path(path).write_bytes(buf.tobytes())


# =============================================================================
# Scoring
# =============================================================================

def _pred_of(rec):
    r = rec["result"]
    if r is None:
        return "not_sent"
    if r["ok"]:
        return r["parsed"]["verdict" if rec["task"] == prompts.TASK_VERIFY else "activity"]
    err = r.get("error") or ""
    return "unparsed" if (err.startswith("parse") or err.startswith("bad response")) else "error"


def _ratio(num, den):
    return None if den == 0 else round(num / den, 4)


def _latency_stats(values):
    if not values:
        return None
    v = sorted(values)
    p90 = v[min(len(v) - 1, int(math.ceil(0.9 * len(v))) - 1)]
    return {"n": len(v), "median_s": round(statistics.median(v), 3), "mean_s": round(statistics.fmean(v), 3),
            "p90_s": round(p90, 3), "max_s": round(v[-1], 3)}


def compute_summary(records):
    out = {"n_requests": len(records)}
    for task in prompts.TASKS:
        recs = [r for r in records if r["task"] == task]
        if not recs:
            continue
        sent = [r for r in recs if r["result"] is not None]
        lat = [r["result"]["latency_s"] for r in sent if r["result"].get("latency_s") is not None]
        errors = {}
        for r in sent:
            if not r["result"]["ok"]:
                key = (r["result"]["error"] or "unknown").split(":")[0]
                errors[key] = errors.get(key, 0) + 1
        block = {
            "n": len(recs), "sent": len(sent),
            "parsed_ok": sum(1 for r in sent if r["result"]["ok"]),
            "truncated": sum(1 for r in sent if r["result"].get("truncated")),
            "repetitive": sum(1 for r in sent if r["result"].get("repetitive")),
            "errors": errors, "latency": _latency_stats(lat),
        }
        confusion = {}
        for r in recs:
            row = confusion.setdefault(r["gt"], {})
            p = _pred_of(r)
            row[p] = row.get(p, 0) + 1
        block["confusion"] = confusion
        if task == prompts.TASK_VERIFY:
            fall = confusion.get("fall", {})
            nofall = confusion.get("no_fall", {})
            n_f, n_n = sum(fall.values()), sum(nofall.values())
            block["metrics"] = {
                "n_fall": n_f, "n_no_fall": n_n, "n_ambiguous": sum(confusion.get("ambiguous", {}).values()),
                "recall_fall_confirmed": _ratio(fall.get("fall", 0), n_f),
                "fall_dismissed_as_no_fall": _ratio(fall.get("no_fall", 0), n_f),
                "specificity_no_fall_rejected": _ratio(nofall.get("no_fall", 0), n_n),
                "false_confirm_rate": _ratio(nofall.get("fall", 0), n_n),
                "accuracy": _ratio(fall.get("fall", 0) + nofall.get("no_fall", 0), n_f + n_n),
            }
        else:
            scored = [r for r in recs]
            merged = {"fallen": "lying"}
            correct = sum(1 for r in scored if _pred_of(r) == r["gt"])
            correct_m = sum(1 for r in scored if merged.get(_pred_of(r), _pred_of(r)) == merged.get(r["gt"], r["gt"]))
            per_class = {}
            for r in scored:
                pc = per_class.setdefault(r["gt"], [0, 0])
                pc[1] += 1
                pc[0] += int(_pred_of(r) == r["gt"])
            block["metrics"] = {
                "accuracy": _ratio(correct, len(scored)),
                "accuracy_lying_fallen_merged": _ratio(correct_m, len(scored)),
                "per_class_accuracy": {k: {"correct": v[0], "n": v[1], "acc": _ratio(v[0], v[1])}
                                       for k, v in sorted(per_class.items())},
            }
        out[task] = block
    return out


def _fmt(x):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.3f}"
    return str(x)


def render_markdown(meta, summary, records, clips):
    L = [f"# VLM bake-off: {meta['tag']}", ""]
    L.append(f"- generated: {meta['generated_utc']}")
    L.append(f"- mode: {'DRY RUN (no requests sent)' if meta['dry_run'] else 'live'}"
             + (" -- ABORTED: " + meta["aborted"] if meta.get("aborted") else ""))
    L.append(f"- model (requested): `{meta['model']}`; server model: `{meta.get('server_model') or 'unknown'}`")
    L.append(f"- base_url: `{meta['base_url']}`; prompt version: `{meta['prompt_version']}`")
    L.append(f"- sampling: `{meta['sampling']}` {meta['sampling_params']}; json_mode: `{meta['json_mode']}`; "
             f"max_tokens: {meta['max_tokens']}; seed: {meta['seed']}; timeout: {meta['timeout_s']} s")
    L.append(f"- frames: verify {meta['verify_frames']}, describe {meta['describe_frames']}; max_side {meta['max_side']} px")
    L.append(f"- git: `{meta['git']}`")
    L.append(f"- clips: {len(clips)} ({', '.join(f'{k}: {v}' for k, v in meta['label_counts'].items())}); "
             f"requests: {summary['n_requests']}; wall time: {meta.get('wall_time_s', 'n/a')} s")
    L.append("")
    v = summary.get(prompts.TASK_VERIFY)
    if v:
        L += ["## Verify (alert verification)", ""]
        if not meta["dry_run"]:
            m = v["metrics"]
            L += ["Ambiguous clips are excluded from these numbers. `uncertain`, unparsed answers and "
                  "request errors count as NOT confirming / NOT rejecting.", "",
                  "| metric | value |", "|---|---|",
                  f"| fall clips confirmed (recall) | {_fmt(m['recall_fall_confirmed'])} (n={m['n_fall']}) |",
                  f"| fall clips dismissed as no_fall | {_fmt(m['fall_dismissed_as_no_fall'])} |",
                  f"| no-fall clips rejected (specificity) | {_fmt(m['specificity_no_fall_rejected'])} (n={m['n_no_fall']}) |",
                  f"| no-fall clips wrongly confirmed | {_fmt(m['false_confirm_rate'])} |",
                  f"| accuracy | {_fmt(m['accuracy'])} |",
                  f"| parsed OK | {v['parsed_ok']}/{v['sent']} |",
                  f"| truncated / repetitive | {v['truncated']} / {v['repetitive']} |",
                  f"| errors | {v['errors'] or 'none'} |",
                  f"| latency | {v['latency']} |", ""]
        L += ["Confusion (rows = GT label, columns = model answer):", "", _confusion_md(v["confusion"]), ""]
    d = summary.get(prompts.TASK_DESCRIBE)
    if d:
        L += ["## Describe (activity narration)", ""]
        if not meta["dry_run"]:
            m = d["metrics"]
            L += ["| metric | value |", "|---|---|",
                  f"| accuracy | {_fmt(m['accuracy'])} (n={d['n']}) |",
                  f"| accuracy, lying/fallen merged | {_fmt(m['accuracy_lying_fallen_merged'])} |",
                  f"| parsed OK | {d['parsed_ok']}/{d['sent']} |",
                  f"| truncated / repetitive | {d['truncated']} / {d['repetitive']} |",
                  f"| errors | {d['errors'] or 'none'} |",
                  f"| latency | {d['latency']} |", "",
                  "Per GT class: " + ", ".join(f"{k} {x['correct']}/{x['n']}" for k, x in m["per_class_accuracy"].items()),
                  ""]
        L += ["Confusion (rows = GT activity, columns = model answer):", "", _confusion_md(d["confusion"]), ""]
    L += ["## Per-clip verify answers", "", "| clip | GT | window (s) | answer | conf | latency | description / error |",
          "|---|---|---|---|---|---|---|"]
    for r in records:
        if r["task"] != prompts.TASK_VERIFY:
            continue
        res = r["result"]
        if res is None:
            ans, conf, lat, desc = "not sent", "", "", ""
        elif res["ok"]:
            ans, conf = res["parsed"]["verdict"], _fmt(res["parsed"]["confidence"])
            lat, desc = _fmt(res["latency_s"]), res["parsed"]["description"]
        else:
            ans, conf, lat, desc = _pred_of(r), "", _fmt(res.get("latency_s")), res.get("error") or ""
        desc = desc.replace("|", "/").replace("\n", " ")[:140]
        L.append(f"| {r['clip_id']} | {r['gt']} | {r['t_start']:.1f}-{r['t_end']:.1f} | {ans} | {conf} | {lat} | {desc} |")
    L.append("")
    warn = [(c.clip_id, w) for c in clips for w in c.warnings]
    if warn or meta.get("skipped"):
        L += ["## Data warnings", ""]
        L += [f"- {cid}: {w}" for cid, w in warn]
        L += [f"- skipped {Path(s['video']).name}: {s['reason']}" for s in meta.get("skipped", [])]
        L.append("")
    return "\n".join(L)


def _confusion_md(conf):
    cols = sorted({p for row in conf.values() for p in row})
    lines = ["| GT \\ answer | " + " | ".join(cols) + " | total |", "|---" * (len(cols) + 2) + "|"]
    for gt in sorted(conf):
        row = conf[gt]
        lines.append(f"| {gt} | " + " | ".join(str(row.get(c, 0)) for c in cols) + f" | {sum(row.values())} |")
    return "\n".join(lines)


# =============================================================================
# Main
# =============================================================================

def _git_state():
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                             text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True,
                               text=True, timeout=10).stdout.strip()
        return f"{sha}{' (+uncommitted changes)' if dirty else ''}"
    except Exception:
        return "unknown"


def parse_rotations(items):
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--rotate expects NAME=cw|ccw|180, got {item!r}")
        name, rot = item.split("=", 1)
        if rot not in ROTATIONS:
            raise SystemExit(f"--rotate value must be one of {sorted(ROTATIONS)}, got {rot!r}")
        out[name.strip()] = ROTATIONS[rot]
    return out


def build_arg_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video_root", action="append", default=None,
                   help=f"folder searched recursively for clips + GT (repeatable; default {DEFAULT_VIDEO_ROOT})")
    p.add_argument("--dry_run", action="store_true", help="plan, read frames, write previews; send nothing")
    p.add_argument("--limit_clips", type=int, default=0, help="use only N clips (round-robin over labels)")
    p.add_argument("--model", default="qwen3-vl-4b", help="model name sent to the server and recorded")
    p.add_argument("--base_url", default=DEFAULT_BASE_URL)
    p.add_argument("--tag", default=None, help="run name; outputs go to <out_dir>/<tag>/")
    p.add_argument("--out_dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--overwrite", action="store_true", help="allow reusing an existing <tag> folder")
    p.add_argument("--tasks", default="verify,describe")
    p.add_argument("--verify_frames", type=int, default=8)
    p.add_argument("--describe_frames", type=int, default=4)
    p.add_argument("--max_side", type=int, default=512, help="longest image side sent to the model (px)")
    p.add_argument("--sampling", choices=sorted(prompts.SAMPLING_PRESETS), default="qwen_card")
    p.add_argument("--json_mode", choices=JSON_MODES, default="schema",
                   help="schema = grammar-constrained JSON (llama-server response_format json_schema)")
    p.add_argument("--max_tokens", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timeout", type=float, default=120.0, help="seconds per request")
    p.add_argument("--max_consecutive_errors", type=int, default=5,
                   help="abort after this many connection/timeout/http errors in a row")
    p.add_argument("--rotate", action="append", default=None, metavar="NAME=cw|ccw|180",
                   help="extra rotation for a clip (clip_id or video file name), applied after OpenCV's own")
    p.add_argument("--no_previews", action="store_true")
    return p


def run(argv=None, client=None, log=print):
    args = build_arg_parser().parse_args(argv)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    bad = [t for t in tasks if t not in prompts.TASKS]
    if bad:
        raise SystemExit(f"unknown task(s) {bad}; choose from {prompts.TASKS}")
    roots = args.video_root or [str(DEFAULT_VIDEO_ROOT)]
    tag = args.tag or ("dryrun" if args.dry_run else datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    out = Path(args.out_dir) / tag
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out} already exists; choose another --tag or pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    previews = out / "previews"
    if not args.no_previews:
        previews.mkdir(exist_ok=True)
    rotations = parse_rotations(args.rotate)

    log(f"Discovering clips under {roots} ...")
    all_clips, skipped = discover_clips(roots, log=log)
    clips = select_clips(all_clips, args.limit_clips)

    if client is None:
        client = VLMClient(base_url=args.base_url, model=args.model, timeout_s=args.timeout,
                           sampling=args.sampling, json_mode=args.json_mode, max_tokens=args.max_tokens,
                           seed=args.seed, max_side=args.max_side)
    server_model = None
    if not args.dry_run:
        ok, detail = client.health()
        if not ok:
            raise SystemExit(f"server not healthy at {client.base_url}/health: {detail}\n"
                             "Start llama-server first, or use --dry_run.")
        props = client.props() or {}
        server_model = props.get("model_path") or props.get("model_alias")

    label_counts = {}
    for c in clips:
        label_counts[c.label] = label_counts.get(c.label, 0) + 1
    meta = {
        "tag": tag, "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dry_run": args.dry_run, "model": args.model, "server_model": server_model,
        "base_url": client.base_url, "prompt_version": prompts.PROMPT_VERSION,
        "sampling": args.sampling, "sampling_params": prompts.SAMPLING_PRESETS[args.sampling],
        "json_mode": args.json_mode, "max_tokens": args.max_tokens, "seed": args.seed,
        "timeout_s": args.timeout, "verify_frames": args.verify_frames, "describe_frames": args.describe_frames,
        "max_side": args.max_side, "git": _git_state(), "label_counts": label_counts,
        "skipped": skipped, "tasks": tasks, "video_roots": roots,
    }

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "label", "reason", "fall_window", "dialect", "video", "gt", "duplicates", "warnings"])
        for c in all_clips:
            w.writerow([c.clip_id, c.label, c.reason, c.fall_window, c.dialect, c.video, c.gt,
                        "; ".join(c.duplicates), "; ".join(c.warnings)])

    records = []
    t_run = time.perf_counter()
    consecutive_errors = 0
    aborted = None
    jsonl = open(out / "requests.jsonl", "w", encoding="utf-8")
    try:
        for ci, clip in enumerate(clips, 1):
            if aborted:
                break
            try:
                info = probe_video(clip.video)
            except IOError as exc:
                clip.warnings.append(str(exc))
                log(f"[{ci}/{len(clips)}] {clip.clip_id}: {exc}")
                continue
            reqs = plan_requests(clip, info["duration"], tasks, args.verify_frames, args.describe_frames)
            rot = rotations.get(clip.clip_id, rotations.get(Path(clip.video).name))
            all_ts = sorted({t for r in reqs for t in r.timestamps})
            try:
                frames, fwarn = read_frames(clip.video, all_ts, rotation=rot) if all_ts else ({}, [])
            except IOError as exc:
                clip.warnings.append(str(exc))
                log(f"[{ci}/{len(clips)}] {clip.clip_id}: {exc}")
                continue
            clip.warnings.extend(fwarn)
            sample = next(iter(frames.values())) if frames else None
            shape = None if sample is None else f"{sample.shape[1]}x{sample.shape[0]}"
            log(f"[{ci}/{len(clips)}] {clip.clip_id}  label={clip.label}  requests={len(reqs)}  "
                f"frames={shape}  meta_rot={info['orientation_meta']}")
            if not args.no_previews:
                vr = next((r for r in reqs if r.task == prompts.TASK_VERIFY), reqs[0] if reqs else None)
                if vr is not None:
                    title = f"{clip.clip_id} | {clip.label} | {vr.task} {vr.t_start:.1f}-{vr.t_end:.1f}s | {vr.note}"
                    write_image(previews / f"{clip.clip_id}.jpg", contact_sheet(frames, vr.timestamps, title))
            for req in reqs:
                req_frames = [frames[t] for t in req.timestamps]
                payload = client.build(req.task, req_frames, req.timestamps)
                rec = {**asdict(req), "n_images": count_images(payload),
                       "payload_bytes": len(json.dumps(payload)), "frame_size": shape, "result": None}
                if not args.dry_run:
                    res = client.complete(req.task, payload=payload)
                    rec["result"] = res.as_dict()
                    hard = res.error and not res.error.startswith(("parse", "bad response"))
                    consecutive_errors = consecutive_errors + 1 if hard else 0
                    status = "ok" if res.ok else res.error
                    log(f"    {req.task:<8} gt={req.gt:<11} -> {_pred_of(rec):<11} "
                        f"{_fmt(res.latency_s)} s  {status if not res.ok else ''}")
                    if consecutive_errors >= args.max_consecutive_errors:
                        aborted = f"{consecutive_errors} consecutive request errors (last: {res.error})"
                        log("ABORTING: " + aborted)
                jsonl.write(json.dumps(rec) + "\n")
                jsonl.flush()
                records.append(rec)
                if aborted:
                    break
    finally:
        jsonl.close()

    meta["wall_time_s"] = round(time.perf_counter() - t_run, 1)
    meta["aborted"] = aborted
    summary = compute_summary(records)
    (out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2, default=str),
                                      encoding="utf-8")
    (out / "summary.md").write_text(render_markdown(meta, summary, records, clips), encoding="utf-8")
    n_v = sum(1 for r in records if r["task"] == prompts.TASK_VERIFY)
    log(f"\n{len(clips)} clips, {len(records)} requests ({n_v} verify, {len(records) - n_v} describe) "
        f"-> {out}")
    if aborted:
        log("Run ABORTED: " + aborted)
    return {"out_dir": out, "clips": clips, "records": records, "summary": summary, "meta": meta}


def main(argv=None):
    res = run(argv)
    return 1 if res["meta"].get("aborted") else 0


if __name__ == "__main__":
    sys.exit(main())
