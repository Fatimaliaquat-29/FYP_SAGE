"""Run the proxy evaluation suites and write a report.

    python -m src.adherence.eval.run_eval --split dev            # tuning view
    python -m src.adherence.eval.run_eval --split test --tag final

dev  = synthetic dev seeds + Clemson TRAIN split (tuning allowed)
test = synthetic test seeds + Clemson TEST split (report once, never tune on it)

Every number in the report is PROXY data (synthetic sequences / Clemson
wrist-sensor timing). None of it is evidence of real medication-detection
accuracy; the report says so at the top and next to each section.
"""

import argparse
import json
import time
from pathlib import Path

from ..config import REPO_ROOT, load_config
from ..decision import decide
from . import clemson_suite, synthetic
from .metrics import (G1_GATES, G2_GATES, PRED_COLUMNS, check_gates, summarize_clemson,
                      summarize_synthetic)

OUT_DIR = REPO_ROOT / "results" / "medication_adherence"
SEEDS = {"dev": range(0, 100), "test": range(100000, 100100)}
CLEMSON_SPLIT = {"dev": "train", "test": "test"}
CAVEAT = ("**PROXY DATA. Not evidence of real medication-detection accuracy.** Synthetic event "
          "sequences and Clemson wrist-sensor timing test the sequence logic only; real accuracy "
          "needs Toyota Smarthome and our own labelled footage.")


def run_synthetic(cfg, split="dev", noise="nominal", runs=None):
    seeds = list(SEEDS[split])[: runs or None]
    rows = []
    for sc in synthetic.SCENARIOS:
        for seed in seeds:
            dose, obs, vis = synthetic.build(sc, seed, cfg, noise)
            out = decide(dose, obs, vis, cfg)
            rows.append({"scenario": sc.name, "seed": seed, "outcome": out.outcome, "reason": out.reason,
                         "expected": sc.expected, "truth_taken": sc.truth_taken, "group": sc.group,
                         "known_limit": sc.known_limit})
    return rows


def run_clemson(cfg, split="dev", noise="nominal", reps=2, max_courses=None, courses=None):
    courses = courses if courses is not None else clemson_suite.load_courses(CLEMSON_SPLIT[split])
    keys = sorted(courses)[: max_courses or None]
    rows = []
    for key in keys:
        for rep in range(reps):
            for sc in clemson_suite.SCENARIOS:
                dose, obs, vis, truth = clemson_suite.build(courses[key], sc, f"{key[0]}/{key[1]}/{rep}", noise)
                out = decide(dose, obs, vis, cfg)
                rows.append({"scenario": sc, "course": f"{key[0]}/{key[1]}", "rep": rep,
                             "outcome": out.outcome, "reason": out.reason, "truth_taken": truth})
    return rows


def evaluate(cfg, split, synth_runs=None, clemson_reps=2, include_dim=True):
    t0 = time.perf_counter()
    res = {"split": split}
    res["synthetic_nominal"] = summarize_synthetic(run_synthetic(cfg, split, "nominal", synth_runs))
    res["synthetic_stress"] = summarize_synthetic(run_synthetic(cfg, split, "stress", synth_runs))
    res["clemson_nominal"] = summarize_clemson(run_clemson(cfg, split, "nominal", clemson_reps))
    if include_dim:
        res["synthetic_dim"] = summarize_synthetic(run_synthetic(cfg, split, "dim", synth_runs))
        res["clemson_dim"] = summarize_clemson(run_clemson(cfg, split, "dim", clemson_reps))
    res["gates_g1"] = check_gates(res["synthetic_nominal"], G1_GATES)
    res["gates_g2"] = check_gates(res["clemson_nominal"], G2_GATES)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return res


# --- report -------------------------------------------------------------------

def _fmt(m):
    if m["rate"] is None:
        return "n/a (n=0)"
    return f"{100 * m['rate']:.1f}% ({m['k']}/{m['n']}; 95% CI {100 * m['low']:.1f}-{100 * m['high']:.1f}%)"


def _gate_table(gates):
    lines = ["| Metric | Value | Threshold | n | Result |", "|---|---|---|---|---|"]
    for g in gates:
        v = "n/a" if g["value"] is None else f"{100 * g['value']:.1f}%"
        label = g["metric"] + ("" if g["field"] == "rate" else f" ({'upper 95%' if g['field'] == 'high' else g['field']})")
        lines.append(f"| {label} | {v} | {g['op']} {100 * g['threshold']:.1f}% | {g['n']} | "
                     f"{'PASS' if g['pass'] else '**FAIL**'} |")
    return "\n".join(lines)


def _confusion_table(conf, row_title):
    lines = [f"| {row_title} | " + " | ".join(PRED_COLUMNS) + " |",
             "|---|" + "---|" * len(PRED_COLUMNS)]
    for k, row in conf.items():
        lines.append(f"| {k} | " + " | ".join(str(row[c]) for c in PRED_COLUMNS) + " |")
    return "\n".join(lines)


def write_report(res, path, title, extra=""):
    s, c = res["synthetic_nominal"], res["clemson_nominal"]
    L = [f"# {title}", "", CAVEAT, "",
         f"Split: **{res['split']}** (synthetic seeds {res['split']}, Clemson "
         f"{CLEMSON_SPLIT[res['split']]} split). Criteria: docs/MEDICATION_EVAL_CRITERIA.md v1.", ""]
    if extra:
        L += [extra, ""]
    L += ["## 1. False Taken (the dangerous error)", "",
          f"- Synthetic, all not-taken scenarios (nominal noise): {_fmt(s['false_taken'])}",
          f"- Clemson meal + incidental container touch: {_fmt(c['false_taken_incidental'])}",
          f"- Clemson meal only (no touch): {_fmt(c['false_taken_meal_only'])}",
          f"- Known limit, pill to mouth but not swallowed, called taken: "
          f"{_fmt(s['known_limit_not_swallowed_called_taken'])} (the camera cannot see swallowing)", "",
          "## 2. Missed-dose detection", "",
          f"- Skipped dose, person visible -> MISSED: {_fmt(s['missed_detection'])}",
          f"- Skipped dose, person visible -> MISSED or UNCONFIRMED: {_fmt(s['missed_or_unconfirmed'])}",
          f"- Person not visible -> UNKNOWN: {_fmt(s['unknown_when_not_visible'])}; never MISSED: "
          f"{_fmt(s['never_missed_when_not_visible'])}", "",
          "## 3. Pill / eating / drinking confusion", "",
          "Synthetic scenarios grouped by what really happened (nominal noise):", "",
          _confusion_table(s["confusion"], "Truth"), "",
          "Clemson meals (real bite timing):", "",
          _confusion_table(c["confusion"], "Scenario"), "",
          "Other recall numbers (synthetic, nominal):", "",
          f"- Tablet taken on time -> TAKEN: {_fmt(s['taken_recall_tablet'])}",
          f"- Syrup from the bottle -> TAKEN: {_fmt(s['taken_recall_syrup_direct'])}",
          f"- Syrup by spoon -> TAKEN: {_fmt(s['taken_recall_syrup_spoon'])}",
          f"- Syrup by cup -> TAKEN: {_fmt(s['taken_recall_syrup_cup'])}",
          f"- Late dose -> LATE: {_fmt(s['late'])}; double dose -> DOUBLE_DOSE: {_fmt(s['double_dose'])}",
          f"- Clemson dose inside a meal -> TAKEN: {_fmt(c['taken_recall_meal_dose'])}",
          f"- Share of truly taken doses left UNCONFIRMED (synthetic): {_fmt(s['unconfirmed_share_of_taken'])}", ""]
    if "synthetic_dim" in res:
        d, cd = res["synthetic_dim"], res["clemson_dim"]
        L += ["## 4. Dim light (SYNTHETIC stand-in)", "",
              "No real low-light footage exists yet. 'Dim' = more missed and confused detections in the "
              "simulation, not real dark video.", "",
              f"- False Taken, synthetic dim: {_fmt(d['false_taken'])}",
              f"- False Taken, Clemson incidental touch, dim noise: {_fmt(cd['false_taken_incidental'])}",
              f"- Tablet -> TAKEN, dim: {_fmt(d['taken_recall_tablet'])}",
              f"- Skipped -> MISSED, dim: {_fmt(d['missed_detection'])}",
              f"- Clemson dose in meal -> TAKEN, dim: {_fmt(cd['taken_recall_meal_dose'])}", ""]
    st = res["synthetic_stress"]
    L += ["## Stress noise (reported, not gated)", "",
          f"- False Taken: {_fmt(st['false_taken'])}; tablet -> TAKEN: {_fmt(st['taken_recall_tablet'])}", "",
          "## Gates", "", "G1 synthetic (nominal):", "", _gate_table(res["gates_g1"]), "",
          "G2 Clemson:", "", _gate_table(res["gates_g2"]), "",
          "## Per-scenario outcomes (synthetic, nominal)", "",
          "| Scenario | Expected | Matches expected | Outcomes |", "|---|---|---|---|"]
    for name, dist in s["per_scenario"].items():
        exp = next(sc.expected for sc in synthetic.SCENARIOS if sc.name == name)
        L.append(f"| {name} | {exp} | {_fmt(s['expected_match'][name])} | {dist} |")
    L += ["", f"Run time: {res['seconds']} s."]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Medication adherence proxy evaluation")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--config", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--synth-runs", type=int, default=None)
    ap.add_argument("--clemson-reps", type=int, default=2)
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = evaluate(cfg, args.split, args.synth_runs, args.clemson_reps)
    tag = args.tag or args.split
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"eval_{tag}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    write_report(res, OUT_DIR / f"eval_{tag}.md", f"Medication adherence proxy evaluation ({tag})")
    fails = [g for g in res["gates_g1"] + res["gates_g2"] if not g["pass"]]
    print(f"wrote {OUT_DIR / f'eval_{tag}.md'}  ({res['seconds']} s); failing gates: {len(fails)}")
    for g in fails:
        print(f"  FAIL {g['metric']}.{g['field']} = {g['value']} (needs {g['op']} {g['threshold']})")


if __name__ == "__main__":
    main()
