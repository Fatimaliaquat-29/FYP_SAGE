"""Rules + MOCK VLM evaluation: false Taken before/after, caregiver burden, added latency.

    python -m src.adherence.eval.vlm_mock_eval            # dev: compare settings, pick one
    python -m src.adherence.eval.vlm_mock_eval --final    # + the picked setting once on test seeds

MOCK VLM + SYNTHETIC SEQUENCES. These numbers show how the combination policy
and the frame/crop/prompt settings react to a VLM that behaves like the ASSUMED
profiles in mock_vlm.py. They are NOT evidence of real VLM accuracy; that needs
labelled real footage (Toyota Smarthome and our own clips, still pending).

Settings compared on DEV seeds only: prompt profile (med-v1, med-v2) x frames
(4, 6, 8) x crop (full_frame, upper_body_zone). Selection rule, fixed before the
run: false Taken after the VLM step must not be higher than before it; among
those, lowest false Taken, then lowest caregiver burden, then highest recall.
"""

import argparse
import json
import math
import random
import time

from ..combine import combine, wants_review
from ..config import REPO_ROOT, load_config
from ..decision import decide
from ..events import SAYS_TAKEN, TAKEN, UNCONFIRMED
from ..vlm_review import episode_span, interpret, make_parser, select_frames, touch_seen
from . import synthetic
from .metrics import wilson
from .mock_vlm import MockConfig, MockVLM, coverage, pixel_factor

OUT_DIR = REPO_ROOT / "results" / "medication_adherence"
SEEDS = {"dev": range(0, 60), "test": range(100000, 100100)}
DOSES_PER_DAY = 3
OBJECT_M = 0.06            # mouth + pill/spoon region (assumed)
UPPER_BODY_ZONE_M = 1.0    # width of upper body + medication zone box (assumed)
CAVEAT = ("**MOCK VLM + SYNTHETIC SEQUENCES. NOT evidence of real VLM accuracy.** The mock answers from "
          "assumed profiles (src/adherence/eval/mock_vlm.py); real accuracy needs labelled real footage "
          "(Toyota Smarthome and our own clips, still pending).")

# ASSUMED share of each scenario in an ordinary day, for the caregiver-burden estimate.
DAY_MIX = {
    "tablet_one_pill": 0.28, "tablet_three_pills_one_go": 0.14, "tablet_three_pills_separately": 0.05,
    "syrup_direct": 0.05, "syrup_spoon_one": 0.05, "syrup_cup": 0.02, "tablet_with_meal": 0.08,
    "tablet_late": 0.04, "tablet_no_drink": 0.04, "skipped_visible": 0.06, "skipped_not_visible": 0.03,
    "touch_only": 0.03, "pill_dropped": 0.02, "touch_then_snack": 0.02, "drink_only_no_touch": 0.03,
    "snack_no_touch": 0.03, "person_leaves_after_touch": 0.01, "not_swallowed": 0.02,
}


def object_px(cfg, crop):
    """Pixels the face/hand region gets in the frame sent to the VLM."""
    cam, vr = cfg.camera, cfg.vlm_review
    f = (cam.frame_width / 2.0) / math.tan(math.radians(cam.horizontal_fov_deg) / 2.0)
    native = f * OBJECT_M / cam.distance_m
    if crop == "full_frame":
        side = max(cam.frame_width, cam.frame_height)
    else:
        side = f * UPPER_BODY_ZONE_M / cam.distance_m * (1 + 2 * vr.crop_pad_frac)
        side = min(max(side, vr.crop_min_px), min(cam.frame_width, cam.frame_height))
    return native * min(1.0, vr.max_side / side)


def evidence_times(rule, cfg):
    """Times of the in-memory evidence frames for this dose (clip_fps around the first touch)."""
    vr = cfg.vlm_review
    if not rule.episodes:
        return []
    t_touch = min(e.t_touch for e in rule.episodes)
    step = 1.0 / vr.clip_fps
    n = int((vr.clip_before_s + vr.clip_after_s) / step)
    start = t_touch - vr.clip_before_s
    return [start + i * step for i in range(n + 1)]


def run(cfg, split, prompt_version, mock_seed=0, noise="nominal"):
    parser = make_parser(200)
    mock = MockVLM(MockConfig(profile=prompt_version, timeout_s=float(cfg.vlm_review.timeout_s)), seed=mock_seed)
    px = object_px(cfg, cfg.vlm_review.crop)
    pf = pixel_factor(px, mock.cfg)
    rows = []
    for sc in synthetic.SCENARIOS:
        for seed in SEEDS[split]:
            dose, obs, vis, intake = synthetic.build(sc, seed, cfg, noise, with_truth=True)
            rule = decide(dose, obs, vis, cfg)
            row = {"scenario": sc.name, "seed": seed, "truth_taken": sc.truth_taken, "known_limit": sc.known_limit,
                   "group": sc.group, "rule": rule.outcome, "final": rule.outcome, "asked": False,
                   "answer": None, "latency_s": 0.0, "status": "not_asked"}
            if wants_review(rule.outcome, cfg):
                span = episode_span(rule) or (rule.window_start, rule.window_end)
                pool = evidence_times(rule, cfg)
                vis_ok = {round(t) for t, v in vis if v}
                pool = [t for t in pool if round(t / 5.0) * 5 in vis_ok or not vis]
                _, times = select_frames(pool, pool, span[0], span[1], cfg.vlm_review.n_frames)
                lo, hi = span[0] - cfg.vlm_review.clip_before_s, span[1] + cfg.vlm_review.clip_after_s
                seen_intake = [(a, b) for a, b in intake if lo <= a <= hi]
                clarity = coverage(times, seen_intake, span, mock.cfg.cover_margin_s) * pf if times else 0.0
                status, text, lat = mock.draw(bool(seen_intake), clarity)
                if status == "timeout":
                    result = {"ok": False, "error": "timeout", "status": "done"}
                else:
                    try:
                        result = {"ok": True, "parsed": parser(text), "status": "done"}
                    except Exception as exc:
                        result = {"ok": False, "error": f"parse: {exc}", "status": "done"}
                answer, _, error = interpret(result)
                touch = touch_seen(rule)
                after = touch and min(e.t_touch for e in rule.episodes) > rule.window_end
                final, _ = combine(rule.outcome, answer, touch, cfg, touch_after_window=after)
                row.update(final=final, asked=True, answer=answer, latency_s=lat,
                           status="timeout" if status == "timeout" else ("parse_error" if error else "answered"),
                           n_frames=len(times))
            rows.append(row)
    return rows


def _rate(rows, hit):
    k = sum(1 for r in rows if hit(r))
    p, lo, hi = wilson(k, len(rows))
    return {"k": k, "n": len(rows), "rate": p, "low": lo, "high": hi}


def burden(rows, key, n_boot=1000, seed=0):
    """Unconfirmed doses per day sent to the caregiver (DAY_MIX x DOSES_PER_DAY), with a bootstrap CI."""
    by = {}
    for r in rows:
        by.setdefault(r["scenario"], []).append(1 if r[key] == UNCONFIRMED else 0)

    def est(groups):
        return DOSES_PER_DAY * sum(w * (sum(groups[s]) / len(groups[s])) for s, w in DAY_MIX.items() if groups.get(s))

    point = est(by)
    rng = random.Random(seed)
    boots = sorted(est({s: [rng.choice(v) for _ in v] for s, v in by.items()}) for _ in range(n_boot))
    return {"per_day": point, "low": boots[int(0.025 * n_boot)], "high": boots[int(0.975 * n_boot) - 1]}


def summarize(rows):
    not_taken = [r for r in rows if not r["truth_taken"] and not r["known_limit"]]
    tablet = [r for r in rows if r["scenario"] in ("tablet_one_pill", "tablet_three_pills_one_go",
                                                      "tablet_three_pills_separately")]
    taken_all = [r for r in rows if r["truth_taken"]]
    asked = [r for r in rows if r["asked"]]
    lats = sorted(r["latency_s"] for r in asked if r["status"] != "timeout")
    pct = lambda q: lats[min(len(lats) - 1, int(q * (len(lats) - 1) + 0.5))] if lats else None
    return {
        "false_taken_before": _rate(not_taken, lambda r: r["rule"] in SAYS_TAKEN),
        "false_taken_after": _rate(not_taken, lambda r: r["final"] in SAYS_TAKEN),
        "tablet_recall_before": _rate(tablet, lambda r: r["rule"] == TAKEN),
        "tablet_recall_after": _rate(tablet, lambda r: r["final"] == TAKEN),
        "taken_recall_before": _rate(taken_all, lambda r: r["rule"] in SAYS_TAKEN),
        "taken_recall_after": _rate(taken_all, lambda r: r["final"] in SAYS_TAKEN),
        "burden_before": burden(rows, "rule"),
        "burden_after": burden(rows, "final"),
        "reviews": len(asked),
        "answers": {a: sum(1 for r in asked if r["answer"] == a) for a in ("YES", "NO", "CANNOT_TELL")},
        "timeouts": sum(1 for r in asked if r["status"] == "timeout"),
        "parse_errors": sum(1 for r in asked if r["status"] == "parse_error"),
        "latency_p50_s": pct(0.5), "latency_p95_s": pct(0.95),
        "known_limit_called_taken_after": _rate([r for r in rows if r["known_limit"]],
                                                lambda r: r["final"] in SAYS_TAKEN),
        # Where the extra false Taken comes from: the VLM's YES on a dose that was not taken.
        "vlm_yes_on_not_taken": _rate([r for r in not_taken if r["asked"]], lambda r: r["answer"] == "YES"),
        "false_taken_created_by_vlm": _rate(not_taken, lambda r: r["rule"] not in SAYS_TAKEN
                                            and r["final"] in SAYS_TAKEN),
        "false_taken_removed_by_vlm": _rate(not_taken, lambda r: r["rule"] in SAYS_TAKEN
                                            and r["final"] not in SAYS_TAKEN),
    }


def measure_plumbing(n=15):
    """Real worker + client + strict parser against the local fake server (no model): overhead per review."""
    import numpy as np
    from src.vlm.fake_server import FakeVLMServer, chat_body
    from ..events import ContainerTouch, DoseOutcome, Episode, MouthContact
    from ..vlm_review import MedicationReviewer

    ans = json.dumps({"answer": "YES", "reason": "plumbing check"})
    frames = [np.full((512, 512, 3), 90, dtype=np.uint8) for _ in range(6)]
    times = [float(i * 4) for i in range(6)]
    ep = Episode(form="tablet", method="oral", t_touch=0.0, t_end=20.0, status="complete", n_mouth_contacts=1,
                 has_drink=True, evidence=[ContainerTouch(0.0), MouthContact(5.0, 6.0)])
    out = []
    with FakeVLMServer(responder=lambda p: (200, chat_body(ans), 0.0)) as srv:
        cfg = load_config(overrides={"vlm_review.base_url": srv.url, "vlm_review.max_reviews_per_hour": 1000,
                                     "vlm_review.fall_cooldown_s": 0.0})
        rev = MedicationReviewer(cfg)
        for i in range(n):
            outcome = DoseOutcome(dose_id=f"p{i}", outcome=TAKEN, window_start=0, window_end=3600, form="tablet",
                                  method="tablet", confidence=0.9, episodes=[ep])
            box = {}
            t0 = time.perf_counter()
            job = rev.request(outcome, frames, times, lambda a, r, e, info: box.update(a=a, e=e))
            job.wait(10)
            out.append((time.perf_counter() - t0) * 1000.0)
            assert box.get("a") == "YES", box
        rev.worker.stop()
    out.sort()
    return {"n": n, "mean_ms": sum(out) / n, "p95_ms": out[min(n - 1, int(0.95 * (n - 1) + 0.5))]}


def _fmt(m):
    return f"{100 * m['rate']:.1f}% ({m['k']}/{m['n']}; CI {100 * m['low']:.1f}-{100 * m['high']:.1f}%)"


def _fmt_b(b):
    return f"{b['per_day']:.2f}/day (CI {b['low']:.2f}-{b['high']:.2f})"


def compare(split="dev"):
    results = []
    for prompt in ("med-v1", "med-v2"):
        for n in (4, 6, 8):
            for crop in ("full_frame", "upper_body_zone"):
                cfg = load_config(overrides={"vlm_review.enabled": True, "vlm_review.n_frames": n,
                                             "vlm_review.crop": crop})
                s = summarize(run(cfg, split, prompt))
                results.append({"prompt": prompt, "n_frames": n, "crop": crop,
                                "object_px": round(object_px(cfg, crop), 1), **s})
    ok = [r for r in results if r["false_taken_after"]["rate"] <= r["false_taken_before"]["rate"]]
    best = min(ok or results, key=lambda r: (r["false_taken_after"]["rate"], r["burden_after"]["per_day"],
                                             -r["taken_recall_after"]["rate"]))
    return results, best


def what_if_strict(best, split="dev"):
    """For information only: the picked setting with the stricter row
    unconfirmed_and_yes_with_touch = UNCONFIRMED (NOT the agreed policy)."""
    cfg = load_config(overrides={"vlm_review.enabled": True, "vlm_review.n_frames": best["n_frames"],
                                 "vlm_review.crop": best["crop"],
                                 "combination.unconfirmed_and_yes_with_touch": UNCONFIRMED})
    return summarize(run(cfg, split, best["prompt"]))


def write_report(results, best, final=None, plumbing=None, strict=None):
    L = ["# Medication VLM step: mock evaluation", "", CAVEAT, "",
         "Selection (fixed before running, DEV seeds only): false Taken after the VLM step must not exceed "
         "before; then lowest false Taken, lowest caregiver burden, highest recall.", "",
         f"Caregiver burden = Unconfirmed doses per day sent to the caregiver, assuming {DOSES_PER_DAY} doses a "
         "day and the scenario mix in `DAY_MIX` (an assumption).", "",
         "## Settings compared (dev)", "",
         "| Prompt | Frames | Crop | Face/hand px | False Taken before | False Taken after | Burden before | "
         "Burden after | Taken recall after | CANNOT_TELL share |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        ct = r["answers"]["CANNOT_TELL"] / max(1, r["reviews"])
        mark = " **(picked)**" if r is best else ""
        L.append(f"| {r['prompt']}{mark} | {r['n_frames']} | {r['crop']} | {r['object_px']} | "
                 f"{100 * r['false_taken_before']['rate']:.1f}% | {100 * r['false_taken_after']['rate']:.1f}% | "
                 f"{r['burden_before']['per_day']:.2f} | {r['burden_after']['per_day']:.2f} | "
                 f"{100 * r['taken_recall_after']['rate']:.1f}% | {100 * ct:.0f}% |")
    L += ["", "## Why the picked setting wins (on the mock)", "",
          f"- Picked: prompt **{best['prompt']}**, **{best['n_frames']} frames**, crop **{best['crop']}** "
          f"(face/hand region about {best['object_px']} px in the sent frame).",
          "- Crop: shrinking the whole 1080p frame to 512 px leaves the face/hand region a few pixels wide, so the "
          "mock rarely has clear evidence; the upper-body/zone crop keeps it legible. This follows from geometry "
          "plus the ASSUMED pixel curve, not from a real model.",
          "- Frames: more frames make it more likely one lands on the 1-2 s moment the medicine reaches the mouth "
          "(frames are 1 per second around the touch). This part is real timing arithmetic on the synthetic "
          "sequences.",
          "- Prompt: v2 is ASSUMED to guess less (more CANNOT_TELL, fewer confident wrong YES). Under the policy "
          "a wrong YES on an Unconfirmed dose with a touch becomes a false Taken, so fewer guesses means fewer "
          "false Taken. Whether Qwen3-VL really behaves like v2's profile is unknown until real footage exists.",
          ""]
    L += ["## The agreed policy can raise false Taken", "",
          f"- Picked setting on dev: false Taken {100 * best['false_taken_before']['rate']:.1f}% before the VLM step, "
          f"{100 * best['false_taken_after']['rate']:.1f}% after. Created by the VLM: "
          f"{_fmt(best['false_taken_created_by_vlm'])}; removed by it: {_fmt(best['false_taken_removed_by_vlm'])}.",
          f"- Cause: the row *rules UNCONFIRMED + VLM YES + touch seen -> TAKEN*. Most not-taken doses with a "
          f"touch (bottle moved, pill dropped, snack after touching) are UNCONFIRMED, so every wrong YES becomes "
          f"a false Taken. The mock says YES on {_fmt(best['vlm_yes_on_not_taken'])} of reviewed not-taken doses.",
          "- Rule of thumb: the extra false Taken is roughly (share of not-taken doses that reach the VLM as "
          "UNCONFIRMED with a touch) x (VLM false-YES rate). To keep the added false Taken under 1%, the real "
          "VLM's false-YES rate on such clips must be about 1% or lower: measure it on real footage before "
          "switching the VLM on."]
    if strict:
        L += [f"- What-if (NOT the agreed policy, information only): with that row set to UNCONFIRMED, false "
              f"Taken after = {_fmt(strict['false_taken_after'])}, burden {_fmt_b(strict['burden_after'])}, "
              f"tablet recall {_fmt(strict['tablet_recall_after'])}."]
    L.append("")
    if final:
        f = final["summary"]
        L += [f"## Picked setting on TEST seeds (run once)", "",
              f"1. **False Taken:** before the VLM step {_fmt(f['false_taken_before'])}; "
              f"after {_fmt(f['false_taken_after'])}.",
              f"2. **Caregiver burden:** before {_fmt_b(f['burden_before'])}; after {_fmt_b(f['burden_after'])}.",
              f"3. **Recall:** tablet before {_fmt(f['tablet_recall_before'])}, after {_fmt(f['tablet_recall_after'])}; "
              f"all taken doses before {_fmt(f['taken_recall_before'])}, after {_fmt(f['taken_recall_after'])}.",
              f"4. **Reviews:** {f['reviews']} sent; answers {f['answers']}; timeouts {f['timeouts']}; "
              f"unreadable answers {f['parse_errors']} (all counted as CANNOT_TELL).",
              f"5. **Added latency (mock service time):** p50 {f['latency_p50_s']:.1f} s, p95 {f['latency_p95_s']:.1f} s "
              "per reviewed dose; the dose's final outcome is emitted that much later. Fall detection is not "
              "delayed (separate thread; see the fall-latency benchmark).",
              f"6. Known limit (pill to mouth, not swallowed) still called taken after the VLM: "
              f"{_fmt(f['known_limit_called_taken_after'])}: the VLM cannot see swallowing either.", ""]
    if plumbing:
        L += ["## Plumbing overhead (real worker + client + parser, local fake server, no model)", "",
              f"- {plumbing['n']} reviews of 6 frames: mean {plumbing['mean_ms']:.1f} ms, p95 "
              f"{plumbing['p95_ms']:.1f} ms per review on top of model time.", ""]
    L += ["## Real llama-server smoke test", "",
          "Not run: no llama-server was running on this machine and no Qwen3-VL weights are cached (starting "
          "one would download about 3.3 GB). The HTTP path was exercised end to end against the local fake "
          "server instead (above and in tests/test_adherence_vlm.py)."]
    (OUT_DIR / "vlm_mock_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Rules + mock VLM evaluation (NOT real VLM accuracy)")
    ap.add_argument("--final", action="store_true", help="also run the picked setting once on test seeds")
    args = ap.parse_args()
    t0 = time.perf_counter()
    results, best = compare("dev")
    final = None
    if args.final:
        cfg = load_config(overrides={"vlm_review.enabled": True, "vlm_review.n_frames": best["n_frames"],
                                     "vlm_review.crop": best["crop"]})
        final = {"setting": {k: best[k] for k in ("prompt", "n_frames", "crop")},
                 "summary": summarize(run(cfg, "test", best["prompt"], mock_seed=1))}
    plumbing = measure_plumbing()
    strict = what_if_strict(best)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "vlm_mock_eval.json").write_text(json.dumps({"dev": results, "picked": {k: best[k] for k in (
        "prompt", "n_frames", "crop")}, "test": final, "plumbing": plumbing, "what_if_strict_dev": strict},
        indent=1, default=str), encoding="utf-8")
    write_report(results, best, final, plumbing, strict)
    print(f"picked {best['prompt']} / {best['n_frames']} frames / {best['crop']} "
          f"({time.perf_counter() - t0:.0f} s); wrote {OUT_DIR / 'vlm_mock_eval.md'}")


if __name__ == "__main__":
    main()
