"""False-Taken check on the team's own clips (real people, NO medication events).

    python -m src.adherence.eval.team_clips --categories          # write the category CSV only
    python -m src.adherence.eval.team_clips --split dev           # pose (cached) + rules, dev clips
    python -m src.adherence.eval.team_clips --split dev --set sequence.drink_within_s=45 --tag try1
    python -m src.adherence.eval.team_clips --split held_out --tag final   # ONCE, at the end

Every clip gets a MADE-UP dose window covering the whole clip, a made-up medicine
spot on a table (three alternatives) and each dose form, all from
configs/adherence_team_clips.yaml. None of these clips contains medicine, so every
TAKEN / LATE / DOUBLE_DOSE is a false Taken. This measures false Taken only, never
recall: there is nothing here to be recalled.

Privacy: clips are read locally. MediaPipe landmarks (numbers, no pixels) are cached
in results/medication_adherence/_cache/team_pose/ (git-ignored) so a rule change can
be re-scored without re-running pose. No frame is ever written.

Confidence intervals: the 12 windows of one clip share the same footage, so they are
not independent. Rates use a cluster bootstrap over clips (95%, percentile), and the
clip-level rate ("any false Taken in the clip") uses Wilson.
"""

import argparse
import csv
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..config import REPO_ROOT, load_config, load_yaml
from ..decision import DoseEntry
from ..events import (ContainerTouch, MISSED, MouthContact, Pour, SAYS_TAKEN, UNCONFIRMED, UNKNOWN)
from ..monitor import AdherenceMonitor
from ..zones import MedicationZone
from .metrics import wilson
from .pose_cache import pose_track as _pose_track, push_track

CONFIG = REPO_ROOT / "configs" / "adherence_team_clips.yaml"
OUT_DIR = REPO_ROOT / "results" / "medication_adherence"
CACHE_DIR = OUT_DIR / "_cache" / "team_pose"
CATEGORY_CSV = OUT_DIR / "team_clips_categories.csv"
SPLITS = ("dev", "held_out", "all")


# --- clip list, split, categories ------------------------------------------------------

def load_settings(path=CONFIG):
    s = load_yaml(path)
    s["rules"] = [(cat, re.compile(rx, re.I)) for cat, rx in s["category_rules"]]
    return s


def rel(p):
    return Path(p).resolve().relative_to(REPO_ROOT).as_posix()


def category_of(clip, s):
    if clip in (s.get("category_overrides") or {}):
        return s["category_overrides"][clip], "override"
    for cat, rx in s["rules"]:
        if rx.search(clip):
            return cat, f"rule:{cat}"
    return "other", "no rule matched"


def split_of(clip, s):
    return "held_out" if any(clip.startswith(x + "/") for x in s["split"]["held_out_sessions"]) else "dev"


def session_of(clip):
    return clip.rsplit("/", 1)[0]


def light_of(clip):
    return "dim" if re.search(r"dim|lowlight", clip, re.I) else "normal"


def list_clips(s, find=None):
    """All team clips (same discovery as Phase 0), minus known duplicates."""
    if find is None:
        from ..phase0_visibility import find_clips as find
    dups = s.get("duplicates") or {}
    rows = []
    for p in find():
        clip = rel(p)
        cat, why = category_of(clip, s)
        rows.append({"clip": clip, "session": session_of(clip), "split": split_of(clip, s), "category": cat,
                     "category_source": why, "light": light_of(clip), "rotation": (s.get("rotations") or {}).get(clip, "none"),
                     "duplicate_of": dups.get(clip, "")})
    return rows


def write_categories(rows, path=CATEGORY_CSV):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["clip", "category", "category_source", "split", "session", "light", "rotation", "duplicate_of"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


# --- pose (cached as numbers) ----------------------------------------------------------

def pose_track(clip, rotation, rate_hz, runner_factory=None, use_cache=True):
    """(times, landmarks N x 33 x 4 with NaN rows for no person, world N x 33 x 3, (w, h), seconds)."""
    return _pose_track(REPO_ROOT / clip, rotation, rate_hz, CACHE_DIR, key_name=clip,
                       runner_factory=runner_factory, use_cache=use_cache)


# --- rules on one clip -----------------------------------------------------------------

def _cues(outcome):
    out = []
    for ep in outcome.episodes:
        for o in getattr(ep, "evidence", []):
            if isinstance(o, ContainerTouch):
                out.append(f"touch@{o.t:.1f}s")
            elif isinstance(o, Pour):
                out.append(f"pour@{o.t_start:.1f}-{o.t_end:.1f}s")
            elif isinstance(o, MouthContact):
                out.append(f"mouth({o.kind})@{o.t_start:.1f}-{o.t_end:.1f}s")
    return out


def run_rules(track, made_up, cfg):
    """One window per (zone, dose form). Returns rows and the monitor time in ms."""
    t = track[0]
    rows, mon_ms = [], 0.0
    if len(t) == 0:
        return rows, mon_ms
    mid = float(t[0] + t[-1]) / 2.0
    for zname, rect in made_up["zones"].items():
        for f in made_up["dose_forms"]:
            dose = DoseEntry(f"{zname}/{f['method']}", mid, f["form"], f["method"], int(made_up["n_expected"]))
            mon = AdherenceMonitor(cfg, [dose], zone=MedicationZone(rect))
            t_start = time.perf_counter()
            outs = push_track(mon, track)
            mon_ms += (time.perf_counter() - t_start) * 1000.0
            o = outs[0]
            touches = sum(1 for x in mon.observations if isinstance(x, ContainerTouch))
            contacts = sum(1 for x in mon.observations if isinstance(x, MouthContact))
            rows.append({"zone": zname, "form": f["form"], "method": f["method"], "outcome": o.outcome,
                         "reason": o.reason, "visible_share": o.visible_share, "cues": _cues(o),
                         "n_touch_obs": touches, "n_mouth_obs": contacts})
    return rows, mon_ms


# --- summary ---------------------------------------------------------------------------

def cluster_ci(rows, hit, key="clip", n_boot=2000, seed=11):
    by = defaultdict(list)
    for r in rows:
        by[r[key]].append(r)
    clips = list(by)
    if not clips:
        return None, None, None
    k = sum(1 for r in rows if hit(r))
    p = k / len(rows)
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        pick = [rng.choice(clips) for _ in clips]
        n = sum(len(by[c]) for c in pick)
        stats.append(sum(1 for c in pick for r in by[c] if hit(r)) / n if n else 0.0)
    stats.sort()
    return p, stats[int(0.025 * n_boot)], stats[min(n_boot - 1, int(0.975 * n_boot))]


def summarize(windows, clips_meta):
    taken = lambda r: r["outcome"] in SAYS_TAKEN

    def block(rows):
        if not rows:
            return None
        p, lo, hi = cluster_ci(rows, taken)
        clip_ids = sorted({r["clip"] for r in rows})
        any_taken = sum(1 for c in clip_ids if any(taken(r) for r in rows if r["clip"] == c))
        cp, clo, chi = wilson(any_taken, len(clip_ids))
        cnt = Counter(r["outcome"] for r in rows)
        n = len(rows)
        k = sum(cnt[o] for o in SAYS_TAKEN)
        _, wlo, whi = wilson(k, n)
        return {"windows": n, "clips": len(clip_ids), "false_taken": k,
                "false_taken_rate": p, "ci_low": lo, "ci_high": hi,
                # Wilson per window ignores that a clip's 12 windows share footage, but unlike the
                # bootstrap it still gives an upper bound when no false Taken was seen at all.
                "wilson_low": wlo, "wilson_high": whi,
                "clips_with_false_taken": any_taken, "clip_rate": cp, "clip_ci_low": clo, "clip_ci_high": chi,
                "unconfirmed_rate": cnt[UNCONFIRMED] / n, "unknown_rate": cnt[UNKNOWN] / n,
                "missed_rate": cnt[MISSED] / n, "outcomes": dict(cnt)}

    by_cat = defaultdict(list)
    by_form = defaultdict(list)
    for r in windows:
        by_cat[r["category"]].append(r)
        by_form[r["method"]].append(r)
    falls = [r for r in windows if r["category"] == "fall"]
    return {"overall": block(windows),
            "by_category": {c: block(v) for c, v in sorted(by_cat.items())},
            "by_method": {m: block(v) for m, v in sorted(by_form.items())},
            "fall_clips_with_taken": sorted({r["clip"] for r in falls if taken(r)}),
            "every_taken": [r for r in windows if taken(r)],
            "runtime": {"clips": len(clips_meta),
                        "pose_s_per_clip_mean": float(np.mean([c["pose_s"] for c in clips_meta])) if clips_meta else None,
                        "pose_s_per_video_s": (sum(c["pose_s"] for c in clips_meta) /
                                               max(1e-9, sum(c["duration_s"] for c in clips_meta))) if clips_meta else None,
                        "rules_ms_per_clip_mean": float(np.mean([c["rules_ms"] for c in clips_meta])) if clips_meta else None}}


def _pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def write_report(res, tag):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"team_clips_{tag}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    s = res["summary"]
    o = s["overall"]
    L = [f"# Team clips: false-Taken check ({tag}, {res['when']})", "",
         "**Real people, NO medication events.** Every Taken here is a false Taken; this measures false Taken "
         "only, never recall. Dose windows, medicine spots and dose forms are made up "
         "(`configs/adherence_team_clips.yaml`).", "",
         f"- Split: **{res['split']}**; clips {o['clips']}, windows {o['windows']} (3 spots x 4 dose forms per clip)",
         f"- Settings changed from configs/adherence.yaml: {res['overrides'] or 'none'}",
         f"- **False Taken: {o['false_taken']} / {o['windows']} windows = {_pct(o['false_taken_rate'])} "
         f"(95% CI {_pct(o['ci_low'])}-{_pct(o['ci_high'])}, cluster bootstrap over clips; "
         f"Wilson per window {_pct(o['wilson_low'])}-{_pct(o['wilson_high'])})**",
         f"- Clips with any false Taken: {o['clips_with_false_taken']} / {o['clips']} = {_pct(o['clip_rate'])} "
         f"(Wilson {_pct(o['clip_ci_low'])}-{_pct(o['clip_ci_high'])})",
         f"- Fall clips that produced a Taken: **{len(s['fall_clips_with_taken'])}** {s['fall_clips_with_taken'] or ''}",
         f"- Runtime: pose {s['runtime']['pose_s_per_clip_mean']:.1f} s per clip on average "
         f"({s['runtime']['pose_s_per_video_s']:.2f} s per second of video, 10 Hz, CPU; cached after the first run); "
         f"rules {s['runtime']['rules_ms_per_clip_mean']:.0f} ms per clip for all 12 windows", "",
         "| Category | Clips | Windows | False Taken | Rate (95% CI) | Unconfirmed | Unknown | Missed |",
         "|---|---|---|---|---|---|---|---|"]
    for name, b in list(s["by_category"].items()) + [("**all**", o)]:
        L.append(f"| {name} | {b['clips']} | {b['windows']} | {b['false_taken']} | {_pct(b['false_taken_rate'])} "
                 f"({_pct(b['ci_low'])}-{_pct(b['ci_high'])}) | {_pct(b['unconfirmed_rate'])} | "
                 f"{_pct(b['unknown_rate'])} | {_pct(b['missed_rate'])} |")
    L += ["", "| Dose form | Windows | False Taken | Rate (95% CI) | Unconfirmed |", "|---|---|---|---|---|"]
    for name, b in s["by_method"].items():
        L.append(f"| {name} | {b['windows']} | {b['false_taken']} | {_pct(b['false_taken_rate'])} "
                 f"({_pct(b['ci_low'])}-{_pct(b['ci_high'])}) | {_pct(b['unconfirmed_rate'])} |")
    L += ["", "## Every Taken (all false)", ""]
    if not s["every_taken"]:
        L.append("None.")
    else:
        L += ["| Clip | Category | Spot | Form | Outcome | Cues that fired | Reason |", "|---|---|---|---|---|---|---|"]
        for r in s["every_taken"]:
            L.append(f"| {r['clip']} | {r['category']} | {r['zone']} | {r['method']} | {r['outcome']} | "
                     f"{', '.join(r['cues'])} | {r['reason']} |")
    L += ["", "## Unconfirmed windows: what started them", "",
          "Unconfirmed means a medicine-spot touch was seen but the sequence did not complete; these go to the "
          "VLM / caregiver. Count by category and spot:", ""]
    unc = Counter((r["category"], r["zone"]) for r in res["windows"] if r["outcome"] == UNCONFIRMED)
    L += [f"- {c} / {z}: {n}" for (c, z), n in sorted(unc.items())] or ["- none"]
    (OUT_DIR / f"team_clips_{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return OUT_DIR / f"team_clips_{tag}.md"


# --- main ------------------------------------------------------------------------------

def parse_sets(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def run(split="dev", overrides=None, limit=None, log=print, find=None, runner_factory=None, use_cache=True):
    s = load_settings()
    cfg = load_config(overrides=overrides or None)
    clips = [c for c in list_clips(s, find=find) if not c["duplicate_of"]]
    if split != "all":
        clips = [c for c in clips if c["split"] == split]
    if limit:
        clips = clips[:limit]
    windows, meta = [], []
    for i, c in enumerate(clips):
        track = pose_track(c["clip"], c["rotation"], cfg.processing.max_rate_hz, runner_factory=runner_factory,
                           use_cache=use_cache)
        rows, mon_ms = run_rules(track, s["made_up"], cfg)
        t = track[0]
        dur = float(t[-1] - t[0]) if len(t) > 1 else 0.0
        meta.append({**c, "pose_s": track[4], "duration_s": dur, "rules_ms": mon_ms, "frames": int(len(t))})
        for r in rows:
            windows.append({**{k: c[k] for k in ("clip", "category", "split", "session", "light")}, **r})
        n_taken = sum(1 for r in rows if r["outcome"] in SAYS_TAKEN)
        log(f"[{i + 1}/{len(clips)}] {c['clip']} ({c['category']}): {len(t)} frames, pose {track[4]:.1f} s, "
            f"false Taken {n_taken}/{len(rows)}")
    return {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "split": split, "overrides": overrides or {},
            "clips": meta, "windows": windows, "summary": summarize(windows, meta)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=SPLITS, default="dev")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a configs/adherence.yaml value (dev only), e.g. sequence.drink_within_s=45")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--categories", action="store_true", help="only write the category CSV")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--report-only", metavar="TAG", help="rebuild the report of an earlier run from its JSON "
                    "(no clip is processed and nothing is re-scored)")
    args = ap.parse_args(argv)
    if args.report_only:
        res = json.loads((OUT_DIR / f"team_clips_{args.report_only}.json").read_text(encoding="utf-8"))
        res["summary"] = summarize(res["windows"], res["clips"])
        print(f"rebuilt {write_report(res, args.report_only)}")
        return
    s = load_settings()
    rows = list_clips(s)
    path = write_categories(rows)
    print(f"categories: {path} ({Counter(r['category'] for r in rows if not r['duplicate_of'])})")
    if args.categories:
        return
    overrides = parse_sets(args.set)
    if overrides and args.split != "dev":
        raise SystemExit("settings may only be changed on the dev split (never tune on held-out data)")
    res = run(args.split, overrides, args.limit, use_cache=not args.no_cache)
    out = write_report(res, args.tag or args.split)
    o = res["summary"]["overall"]
    print(f"false Taken {o['false_taken']}/{o['windows']} = {_pct(o['false_taken_rate'])} "
          f"(CI {_pct(o['ci_low'])}-{_pct(o['ci_high'])}); report {out}")


if __name__ == "__main__":
    main()
