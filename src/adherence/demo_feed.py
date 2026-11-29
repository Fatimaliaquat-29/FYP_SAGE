"""Feed a LOCAL dashboard with realistic medication outcomes (demo / plumbing check).

    set SAGE_DASHBOARD_API_KEY=<the dashboard's API key>
    python -m src.adherence.demo_feed --base-url http://127.0.0.1:5055 --patient P001 --days 3

SYNTHETIC SEQUENCES + MOCK VLM. Each dose goes through the real pieces: the
synthetic scenario generator, the rules (decision.decide), the shared VLMWorker
with the mock VLM as its transport, the agreed combination policy, the audit
record and the real DashboardSink in "post" mode (loopback URLs only). Nothing
here is a real camera observation; the dashboard rows say "provisional_rules"
and the source is "demo:synthetic+mock-vlm".

It searches seeds until every outcome type (TAKEN, LATE, MISSED, UNCONFIRMED,
DOUBLE_DOSE, UNKNOWN) is present and at least ``--min-unconfirmed`` doses are
UNCONFIRMED, so the review list has items.
"""

import argparse
import json
import random
from datetime import datetime, timedelta, timezone

from .combine import audit_record, combine, wants_review
from .config import load_config
from .decision import decide
from .eval import synthetic
from .eval.mock_vlm import MockConfig, MockVLM
from .events import OUTCOMES, UNCONFIRMED
from .vlm_review import TASK, episode_span, interpret, make_parser, touch_seen
from .dashboard_adapter import DashboardSink
from src.vlm.worker import VLMWorker

# Doses are named by time of day; the form (tablet/syrup) comes from each scenario.
DOSE_TIMES = (("morning_dose", 8, 0), ("lunch_dose", 13, 0), ("evening_dose", 20, 0))
SCENARIO_POOL = {
    "morning_dose": ["tablet_one_pill", "tablet_three_pills_one_go", "tablet_late", "skipped_visible",
                        "touch_only", "tablet_double_dose", "tablet_no_drink", "pill_dropped"],
    "lunch_dose": ["syrup_spoon_one", "syrup_spoon_two", "syrup_pour_not_taken", "syrup_touch_then_soup",
                    "skipped_not_visible"],
    "evening_dose": ["tablet_one_pill", "touch_then_snack", "tablet_with_meal", "skipped_visible",
                       "person_leaves_after_touch", "tablet_late"],
}


def run_dose(scenario, seed, cfg, worker, mock_seed):
    """Rule outcome -> (mock) VLM via the real worker -> combined final outcome with audit."""
    dose, obs, vis, intake = synthetic.build(scenario, seed, cfg, "nominal", with_truth=True)
    outcome = decide(dose, obs, vis, cfg)
    if not wants_review(outcome.outcome, cfg):
        outcome.audit = audit_record(outcome)
        return outcome
    span = episode_span(outcome) or (outcome.window_start, outcome.window_end)
    meta = {"visible_truth": bool([1 for a, _ in intake if span[0] - 60 <= a <= span[1] + 180]),
            "clarity": 0.9, "seed": mock_seed}
    job = worker.submit_adherence(TASK, {"frames": None}, parser=make_parser(), meta=meta)
    job.wait(30)
    answer, reason, error = interpret(job.result)
    touch = touch_seen(outcome)
    after = touch and min(e.t_touch for e in outcome.episodes) > outcome.window_end
    final, row = combine(outcome.outcome, answer, touch, cfg, touch_after_window=after)
    outcome.audit = audit_record(outcome, answer, reason or "(mock) see clip", error,
                                 {"status": job.result.get("status"), "touch_seen": touch,
                                  "prompt_version": "med-v2 (mock)", "n_frames": cfg.vlm_review.n_frames},
                                 final, row)
    outcome.outcome = final
    return outcome


def plan(days, seed, cfg, min_unconfirmed):
    """Pick scenarios per dose slot until every outcome type appears."""
    for attempt in range(200):
        rng = random.Random(f"{seed}:{attempt}")
        mock = MockVLM(MockConfig(profile="med-v2", p_timeout=0.05, p_garbage=0.03), seed=attempt)
        worker = VLMWorker(mock.transport(), adherence_per_hour=10 ** 6, adherence_queue_max=50, fall_cooldown_s=0)
        try:
            doses = []
            for day in range(days):
                for dose_id, hh, mm in DOSE_TIMES:
                    name = rng.choice(SCENARIO_POOL[dose_id])
                    out = run_dose(synthetic.SCENARIO_BY_NAME[name], rng.randrange(10 ** 6), cfg, worker, attempt)
                    doses.append((day, dose_id, hh, mm, name, out))
        finally:
            worker.stop()
        finals = [o.outcome for *_, o in doses]
        if set(OUTCOMES) <= set(finals) and finals.count(UNCONFIRMED) >= min_unconfirmed:
            return doses, attempt
    raise RuntimeError("no seed produced every outcome type; raise --days")


def main():
    ap = argparse.ArgumentParser(description="Feed a local dashboard with synthetic + mock-VLM medication outcomes")
    ap.add_argument("--base-url", default="http://127.0.0.1:5000")
    ap.add_argument("--patient", default="P001")
    ap.add_argument("--days", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--min-unconfirmed", type=int, default=3)
    ap.add_argument("--api-key-env", default="SAGE_DASHBOARD_API_KEY")
    ap.add_argument("--dry-run", action="store_true", help="print the records instead of sending")
    args = ap.parse_args()
    cfg = load_config(overrides={"vlm_review.enabled": True, "dashboard.enabled": True,
                                 "dashboard.mode": "dry_run" if args.dry_run else "post",
                                 "dashboard.base_url": args.base_url, "dashboard.patient": args.patient,
                                 "dashboard.api_key_env": args.api_key_env})
    doses, attempt = plan(args.days, args.seed, cfg, args.min_unconfirmed)
    today = datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
    sent = []
    for day, dose_id, hh, mm, name, out in doses:
        due_local = today - timedelta(days=args.days - day) + timedelta(hours=hh, minutes=mm)
        offset = due_local.timestamp() - synthetic.DUE_T     # synthetic clock -> real epoch
        out.dose_id = f"{dose_id}_{due_local:%Y%m%d}"
        sink = DashboardSink(cfg, to_epoch=lambda t, o=offset: t + o,
                             clock=lambda o=offset, w=out.window_end: w + o + 3600)
        res = sink.send(out, source="demo:synthetic+mock-vlm")
        sent.append({"dose": out.dose_id, "scenario": name, "rule": out.rule_outcome, "final": out.outcome,
                     "vlm": out.audit.get("vlm_answer"), "result": {k: res.get(k) for k in ("sent", "status",
                                                                                         "dry_run", "reason")}})
    print(json.dumps({"seed_attempt": attempt, "doses": sent}, indent=1))
    ok = all(s["result"].get("sent") or s["result"].get("dry_run") for s in sent)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
