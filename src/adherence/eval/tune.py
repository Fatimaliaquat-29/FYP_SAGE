"""Grid search of sequence-rule thresholds on DEV data only.

    python -m src.adherence.eval.tune

Dev = synthetic dev seeds + Clemson TRAIN split. The test split is never read.
Selection rule (set before running): keep only settings whose dev false Taken
meets the v1 gates (synthetic <= 1.0% with upper 95% <= 2.0%; Clemson
incidental touch <= 2.0% with upper 95% <= 4.0%), then pick the highest mean
Taken recall over tablet, syrup-direct, syrup-spoon and Clemson dose-in-meal.

touch_to_first_mouth_max_s is not searched below 15 s on purpose: the
synthetic scenarios place the pill 3-10 s after the touch, which is OUR
assumption, and real child-proof caps can take 10-20 s to open. Tuning below
that would only fit our own simulator.
"""

import itertools
import json
from concurrent.futures import ProcessPoolExecutor

from ..config import load_config
from . import clemson_suite
from .metrics import summarize_clemson, summarize_synthetic
from .run_eval import OUT_DIR, run_clemson, run_synthetic

GRID = {
    "sequence.touch_to_first_mouth_max_s": [15.0, 20.0, 30.0],
    "sequence.extra_contacts_allowed": [0, 1, 2],
    "meal": [("off", 2), ("on", 2), ("on", 3)],
    "sequence.drink_within_s": [60.0, 90.0],
    "sequence.pour_to_mouth_max_s": [10.0, 20.0],
}
SYNTH_RUNS = 50
CLEMSON_REPS = 1

_COURSES = None


def _init():
    global _COURSES
    _COURSES = clemson_suite.load_courses("train")


def _overrides(combo):
    ov = {}
    for key, value in combo.items():
        if key == "meal":
            ov["sequence.meal_guard_enabled"] = value[0] == "on"
            ov["sequence.meal_min_contacts"] = value[1]
        else:
            ov[key] = value
    return ov


def score(combo):
    cfg = load_config(overrides=_overrides(combo))
    s = summarize_synthetic(run_synthetic(cfg, "dev", "nominal", SYNTH_RUNS))
    c = summarize_clemson(run_clemson(cfg, "dev", "nominal", CLEMSON_REPS, courses=_COURSES))
    ok = (s["false_taken"]["rate"] <= 0.010 and s["false_taken"]["high"] <= 0.020
          and c["false_taken_incidental"]["rate"] <= 0.020 and c["false_taken_incidental"]["high"] <= 0.040)
    recalls = [s["taken_recall_tablet"]["rate"], s["taken_recall_syrup_direct"]["rate"],
               s["taken_recall_syrup_spoon"]["rate"], c["taken_recall_meal_dose"]["rate"]]
    return {"combo": combo, "overrides": _overrides(combo), "meets_false_taken": ok,
            "mean_recall": sum(recalls) / len(recalls),
            "synthetic_false_taken": s["false_taken"]["rate"],
            "clemson_false_taken": c["false_taken_incidental"]["rate"],
            "tablet": recalls[0], "syrup_direct": recalls[1], "syrup_spoon": recalls[2],
            "clemson_meal_dose": recalls[3]}


def main():
    keys = list(GRID)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(GRID[k] for k in keys))]
    with ProcessPoolExecutor(initializer=_init) as pool:
        results = list(pool.map(score, combos))
    results.sort(key=lambda r: (not r["meets_false_taken"], -r["mean_recall"]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "tuning_dev.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    lines = ["# Threshold tuning on DEV data (synthetic dev seeds + Clemson train)", "",
             "PROXY DATA. Selection: v1 false-Taken gates must hold on dev; then highest mean recall.", "",
             f"{len(results)} settings tried, {sum(r['meets_false_taken'] for r in results)} meet the "
             "false-Taken gates.", "",
             "| # | meets FT | mean recall | synth FT | Clemson FT | tablet | syrup direct | syrup spoon | "
             "Clemson dose in meal | settings |", "|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(results[:15], 1):
        lines.append(f"| {i} | {'yes' if r['meets_false_taken'] else 'no'} | {r['mean_recall']:.3f} | "
                     f"{100 * r['synthetic_false_taken']:.1f}% | {100 * r['clemson_false_taken']:.1f}% | "
                     f"{100 * r['tablet']:.1f}% | {100 * r['syrup_direct']:.1f}% | {100 * r['syrup_spoon']:.1f}% | "
                     f"{100 * r['clemson_meal_dose']:.1f}% | {r['overrides']} |")
    best_off = max((r for r in results if not r["overrides"]["sequence.meal_guard_enabled"]),
                   key=lambda r: r["clemson_meal_dose"])
    lines += ["", "Best Clemson dose-in-meal recall with the meal guard OFF (any false Taken):", "",
              f"- recall {100 * best_off['clemson_meal_dose']:.1f}%, Clemson false Taken "
              f"{100 * best_off['clemson_false_taken']:.1f}%, synthetic false Taken "
              f"{100 * best_off['synthetic_false_taken']:.1f}% -- settings {best_off['overrides']}"]
    (OUT_DIR / "tuning_dev.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:22]))
    print(lines[-1])


if __name__ == "__main__":
    main()
