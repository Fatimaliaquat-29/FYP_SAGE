"""Real-model smoke test for the medication VLM review (run on the NVIDIA GPU laptop).

    python vlm_eval/llama_server.py start            # once: starts llama-server (downloads Qwen3-VL-4B on first run)
    python -m src.adherence.eval.vlm_smoke --video "Testing/Hussain Testing 7-23-26/normal.mp4"
    python vlm_eval/llama_server.py stop

What it checks, with the REAL server and the real pipeline pieces (MedicationReviewer,
shared VLMWorker, strict parser):
  1. the server is up, and which model / context / slots it reports;
  2. every request returns and is recorded (nothing crashes or hangs);
  3. how many answers pass the strict YES / NO / CANNOT_TELL format;
  4. time per review (p50 / p95) against the configured timeout;
  5. a fall-verification job submitted behind queued medication reviews is served first;
  6. with ``--truth not_taken`` (clips with no medicine, e.g. existing team clips): how many
     answers were a wrong YES. A handful of clips is a smoke signal, NOT an accuracy measurement.

Frames are read from the video into memory, cropped around the upper body when MediaPipe
finds a person (whole frame otherwise), and sent ONLY to the loopback server. Nothing
image-like is written to disk; the report holds text answers, timings and server info.

``--fake`` runs the same steps against the local fake server (no model) to check the script itself.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

from ..config import REPO_ROOT, load_config
from ..events import ContainerTouch, DoseOutcome, Episode, UNCONFIRMED
from ..monitor import crop_box
from ..pose_features import UPPER_BODY
from ..vlm_review import ANSWERS, YES, MedicationReviewer

OUT_DIR = REPO_ROOT / "results" / "medication_adherence"
FORMS = {   # name -> (DoseOutcome.form, DoseOutcome.method, Episode.method)
    "tablet": ("tablet", "tablet", "oral"),
    "direct": ("liquid", "from_bottle", "direct"),
    "spoon": ("liquid", "spoon", "spoon"),
    "cup": ("liquid", "cup", "cup"),
}
ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


# --- frames (memory only) -------------------------------------------------------------

def _pose_runner():
    try:
        from ..run_clip import PoseRunner
        return PoseRunner()
    except Exception as exc:  # no MediaPipe / model file: whole frames instead
        print(f"note: no pose ({type(exc).__name__}); sending whole frames, downscaled")
        return None


def read_frames(video, start_s, span_s, n, cfg, rotate=None, use_pose=True):
    """``n`` evenly spaced frames from [start_s, start_s + span_s], cropped like the monitor does."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    if dur:
        end = max(0.0, dur - 0.5)          # seeking to the very last frame often fails
        if start_s + span_s > end:
            start_s = max(0.0, end - span_s)
            span_s = end - start_s
    pose = _pose_runner() if use_pose else None
    vr = cfg.vlm_review
    frames, times, cropped = [], [], 0
    try:
        for i in range(n):
            t = start_s + span_s * i / max(1, n - 1)
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok:
                continue
            if rotate:
                frame = cv2.rotate(frame, ROTATIONS[rotate])
            h, w = frame.shape[:2]
            box = None
            if pose is not None:
                lm, _ = pose(frame, int(t * 1000))
                if lm is not None:
                    pts = [(lm[j, 0] * w, lm[j, 1] * h) for j in UPPER_BODY
                           if lm[j, 3] >= cfg.processing.min_visibility]
                    if pts:
                        box = crop_box(pts, None, w, h, vr.crop_pad_frac, vr.crop_min_px)
                        cropped += 1
            img = frame if box is None else frame[box[1]:box[3], box[0]:box[2]]
            frames.append(img.copy())
            times.append(t)
    finally:
        cap.release()
        if pose is not None:
            pose.close()
    return frames, times, cropped


def dose(name, i, t0, t1, cues):
    form, method, ep_method = FORMS[name]
    evidence = [ContainerTouch(t0)] if cues == "touch" else []
    ep = Episode(form=form, method=ep_method, t_touch=t0, t_end=t1, status="incomplete",
                 n_mouth_contacts=1, evidence=evidence)
    return DoseOutcome(dose_id=f"smoke-{name}-{i}", outcome=UNCONFIRMED, window_start=max(0.0, t0 - 60),
                       window_end=t1 + 60, form=form, method=method, confidence=0.5,
                       reason="smoke test", episodes=[ep] if cues == "touch" else [])


# --- run ------------------------------------------------------------------------------

def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))] if xs else None


def run(args, base_url):
    cfg = load_config(overrides={"vlm_review.base_url": base_url, "vlm_review.timeout_s": args.timeout,
                                 "vlm_review.n_frames": args.n_frames, "vlm_review.max_reviews_per_hour": 10000,
                                 "vlm_review.queue_max": 1000, "vlm_review.max_wait_s": 3600,
                                 "vlm_review.fall_cooldown_s": 0.0,
                                 **({"vlm_review.prompt_file": args.prompt} if args.prompt else {})})
    rev = MedicationReviewer(cfg)
    client = rev.client
    healthy, detail = client.health()          # (ok, detail): the tuple itself is always truthy
    server = {"healthy": bool(healthy), "health_detail": detail, "props": None}
    props = client.props() or {}
    server["props"] = {k: props.get(k) for k in ("model_path", "total_slots", "build_info", "modalities")
                       if k in props}
    gen = props.get("default_generation_settings") or {}
    if "n_ctx" in gen:
        server["props"]["n_ctx"] = gen["n_ctx"]
    if not server["healthy"]:
        rev.worker.stop()
        raise SystemExit(f"llama-server is not answering at {base_url} ({detail}). Start it first:\n"
                         "    python vlm_eval/llama_server.py start")
    print(f"server ok: {server['props']}")

    clips = []
    for v in args.video:
        try:
            frames, times, cropped = read_frames(v, args.start, args.span, rev.n_frames, cfg, args.rotate,
                                                 use_pose=not args.no_pose)
        except FileNotFoundError as exc:
            print(f"skip: {exc}")
            continue
        if len(frames) < 4:
            print(f"skip {v}: only {len(frames)} frames read")
            continue
        clips.append((str(v), frames, times, cropped))
        print(f"{v}: {len(frames)} frames, {cropped} cropped around the upper body")
    if not clips:
        rev.worker.stop()
        raise SystemExit("no usable video")

    # Warm-up (first request loads the vision encoder etc.); not counted.
    _, f0, t0, _ = clips[0]
    warm = rev.request(dose("tablet", -1, t0[0], t0[-1], args.cues), f0, t0, lambda *a: None)
    warm_res = warm.wait(args.timeout + 30) if warm else None
    print(f"warm-up: {round((warm_res or {}).get('latency_s') or -1, 1)} s, error={(warm_res or {}).get('error')}")

    records, order, jobs = [], [], []

    def on_done_for(rec):
        def on_done(answer, reason, error, info):
            rec.update(answer=answer, reason=reason, error=error, status=info.get("status"),
                       latency_s=info.get("latency_s"), queue_wait_s=info.get("queue_wait_s"),
                       prompt_version=info.get("prompt_version"))
            order.append(rec["id"])
        return on_done

    i = 0
    for _ in range(args.repeat):
        for v, frames, times, cropped in clips:
            for name in args.forms:
                rec = {"id": f"med-{i}", "video": v, "form": name, "cropped_frames": cropped}
                records.append(rec)
                job = rev.request(dose(name, i, times[0], times[-1], args.cues), frames, times, on_done_for(rec))
                if job is not None:
                    jobs.append((rec, job))
                i += 1

    fall = {"submitted": False}
    if not args.no_fall_check and len(jobs) >= 3:
        from src.vlm.prompts import TASK_VERIFY
        v, frames, times, _ = clips[0]
        payload = client.build(TASK_VERIFY, frames, times)

        def fall_done(job):
            fall.update(ok=job.result.get("ok"), error=job.result.get("error"),
                        verdict=(job.result.get("parsed") or {}).get("verdict"),
                        latency_s=job.result.get("latency_s"))
            order.append("fall")
        fjob = rev.worker.submit_fall_verification(TASK_VERIFY, payload, callback=fall_done)
        fall["submitted"] = True
        fall["queued_med_jobs_at_submit"] = sum(1 for _, j in jobs if not j.finished)

    deadline = time.time() + (len(jobs) + 2) * (args.timeout + 30)
    for _, job in jobs:
        job.wait(max(1.0, deadline - time.time()))
    if fall["submitted"]:
        fjob.wait(max(1.0, deadline - time.time()))
        pos = order.index("fall") if "fall" in order else None
        fall["finished_position"] = pos
        # "Not finished" at submit includes the one review already on the GPU, which may finish
        # first; every other unfinished review must come after the fall job.
        fall["served_first"] = pos is not None and pos <= len(jobs) - fall["queued_med_jobs_at_submit"] + 1
    rev.worker.stop()

    for rec, job in jobs:
        raw = (job.result or {}).get("raw_text")
        rec["raw_text"] = None if raw is None else raw[:400]
        rec["format_ok"] = bool((job.result or {}).get("ok"))
    return summarize(args, base_url, server, records, fall)


def summarize(args, base_url, server, records, fall):
    done = [r for r in records if "answer" in r]
    lat = [r["latency_s"] for r in done if r.get("latency_s") is not None]
    counts = {a: sum(1 for r in done if r["answer"] == a) for a in ANSWERS}
    fmt_ok = sum(1 for r in done if r.get("format_ok"))
    s = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"), "fake_server": bool(args.fake), "base_url": base_url,
        "server": server, "n_requests": len(records), "n_returned": len(done), "format_ok": fmt_ok,
        "answers": counts, "latency_p50_s": _pct(lat, 0.5), "latency_p95_s": _pct(lat, 0.95),
        "latency_max_s": max(lat) if lat else None, "timeout_s": args.timeout,
        "configured_timeout_s": float(load_config().vlm_review.timeout_s), "fall_check": fall,
        "truth": args.truth, "cues_given": args.cues, "records": records,
    }
    if args.truth == "not_taken":
        s["wrong_yes"] = counts[YES]
    checks = [("server answered", bool(server["healthy"])),
              ("every request came back", len(done) == len(records)),
              ("all answers in the strict format", fmt_ok == len(done) and len(done) > 0),
              (f"p95 time within the configured {s['configured_timeout_s']:.0f} s timeout",
               s["latency_p95_s"] is not None and s["latency_p95_s"] <= s["configured_timeout_s"])]
    if fall.get("submitted"):
        checks.append(("fall check served before queued medication reviews", bool(fall.get("served_first"))))
    if args.truth == "not_taken":
        checks.append(("no YES on clips without medicine", counts[YES] == 0))
    s["checks"] = [{"check": c, "pass": bool(p)} for c, p in checks]
    return s


def write_report(s):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = "vlm_smoke_fake" if s["fake_server"] else f"vlm_smoke_{time.strftime('%Y%m%d_%H%M%S')}"
    (OUT_DIR / f"{stem}.json").write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
    fmt = lambda x: "-" if x is None else f"{x:.1f} s"
    lines = [f"# Medication VLM smoke test ({s['when']})", "",
             ("**FAKE SERVER (no model): checks the script only.**" if s["fake_server"] else
              "**Real llama-server. A smoke test: a few clips show the pipeline works with the real model; "
              "they are NOT an accuracy measurement.**"), "",
             f"- Server: `{s['base_url']}`, {s['server']['props']}",
             f"- Requests: {s['n_requests']}, returned: {s['n_returned']}, strict format OK: {s['format_ok']}",
             f"- Answers: {s['answers']} (cues told to the model: {s['cues_given']}; truth: {s['truth']})",
             f"- Time per review: p50 {fmt(s['latency_p50_s'])}, p95 {fmt(s['latency_p95_s'])}, "
             f"max {fmt(s['latency_max_s'])} (configured timeout {s['configured_timeout_s']:.0f} s)",
             f"- Fall priority: {s['fall_check']}", "", "| Check | Result |", "|---|---|"]
    lines += [f"| {c['check']} | {'PASS' if c['pass'] else 'FAIL'} |" for c in s["checks"]]
    lines += ["", "| Clip | Form | Answer | Reason / error | Time |", "|---|---|---|---|---|"]
    for r in s["records"]:
        why = (r.get("reason") or r.get("error") or "").replace("|", "/")
        lines.append(f"| {Path(r['video']).name} | {r['form']} | {r.get('answer', '-')} | {why} | "
                     f"{fmt(r.get('latency_s'))} |")
    path = OUT_DIR / f"{stem}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _fake_server():
    from src.vlm.fake_server import FakeVLMServer, chat_body, default_responder

    def responder(payload):
        if (payload.get("response_format") or {}).get("json_schema", {}).get("name") == "sage_medication_review":
            return 200, chat_body(json.dumps({"answer": "CANNOT_TELL", "reason": "fake server"})), 0.2
        status, body, _ = default_responder(payload)
        return status, body, 0.2
    return FakeVLMServer(responder=responder)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", action="append", required=True, help="video file (repeat for several)")
    p.add_argument("--start", type=float, default=0.0, help="seconds into each clip")
    p.add_argument("--span", type=float, default=20.0, help="seconds the frames are spread over")
    p.add_argument("--n_frames", type=int, default=8)
    p.add_argument("--forms", default="tablet,direct,spoon,cup")
    p.add_argument("--repeat", type=int, default=2, help="rounds over all clips x forms (for timing)")
    p.add_argument("--cues", choices=["touch", "none"], default="touch",
                   help="what the model is told the rules saw (touch = the risky UNCONFIRMED+touch case)")
    p.add_argument("--truth", choices=["not_taken", "taken", "unknown"], default="unknown",
                   help="not_taken for clips with no medicine (counts wrong YES)")
    p.add_argument("--prompt", default=None, help="prompt file (default: the configured one)")
    p.add_argument("--base_url", default=None, help="default: the configured / VLM-branch default (loopback only)")
    p.add_argument("--timeout", type=float, default=120.0, help="per-request timeout for this test")
    p.add_argument("--rotate", type=int, choices=sorted(ROTATIONS), default=None)
    p.add_argument("--no_pose", action="store_true", help="send whole frames (no upper-body crop)")
    p.add_argument("--no_fall_check", action="store_true")
    p.add_argument("--fake", action="store_true", help="use the local fake server (checks the script, no model)")
    args = p.parse_args(argv)
    args.forms = [f.strip() for f in args.forms.split(",") if f.strip()]
    bad = [f for f in args.forms if f not in FORMS]
    if bad:
        p.error(f"unknown form(s) {bad}; choose from {sorted(FORMS)}")

    if args.fake:
        with _fake_server() as srv:
            s = run(args, srv.url)
    else:
        from src.vlm.client import DEFAULT_BASE_URL
        s = run(args, args.base_url or load_config().vlm_review.base_url or DEFAULT_BASE_URL)
    path = write_report(s)
    for c in s["checks"]:
        print(f"{'PASS' if c['pass'] else 'FAIL'}  {c['check']}")
    print(f"answers {s['answers']}; p50 {s['latency_p50_s']}, p95 {s['latency_p95_s']} s; report {path}")
    return 0 if all(c["pass"] for c in s["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
