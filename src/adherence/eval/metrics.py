"""Rates with Wilson intervals, the G1/G2 gate checks, and confusion tables.

Gate thresholds are copied from docs/MEDICATION_EVAL_CRITERIA.md v1 (written
before any test was run). Change them there, with a dated v2, never here alone.
"""

import math
from collections import Counter, defaultdict

from ..events import DOUBLE_DOSE, LATE, MISSED, SAYS_TAKEN, TAKEN, UNCONFIRMED, UNKNOWN

PRED_COLUMNS = ("Taken", "Unconfirmed", "Missed", "Unknown")


def pred_column(outcome):
    if outcome in SAYS_TAKEN:
        return "Taken"
    return {UNCONFIRMED: "Unconfirmed", MISSED: "Missed", UNKNOWN: "Unknown"}[outcome]


def wilson(k, n, z=1.96):
    """(rate, low, high) for k successes in n; (None, None, None) when n == 0."""
    if n == 0:
        return None, None, None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def rate(rows, hit):
    n = len(rows)
    k = sum(1 for r in rows if hit(r))
    p, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": p, "low": lo, "high": hi}


# --- G1 synthetic ---------------------------------------------------------------

def summarize_synthetic(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["scenario"]].append(r)
    pick = lambda *names: [r for n in names for r in by.get(n, [])]
    not_taken = [r for r in rows if not r["truth_taken"] and not r["known_limit"]]
    s = {
        "false_taken": rate(not_taken, lambda r: r["outcome"] in SAYS_TAKEN),
        "taken_recall_tablet": rate(pick("tablet_one_pill", "tablet_three_pills_one_go",
                                         "tablet_three_pills_separately"), lambda r: r["outcome"] == TAKEN),
        "taken_recall_syrup_direct": rate(pick("syrup_direct", "syrup_direct_then_water"),
                                          lambda r: r["outcome"] == TAKEN),
        "taken_recall_syrup_spoon": rate(pick("syrup_spoon_one", "syrup_spoon_two"),
                                         lambda r: r["outcome"] == TAKEN),
        "taken_recall_syrup_cup": rate(pick("syrup_cup"), lambda r: r["outcome"] == TAKEN),
        "missed_detection": rate(pick("skipped_visible"), lambda r: r["outcome"] == MISSED),
        "missed_or_unconfirmed": rate(pick("skipped_visible"), lambda r: r["outcome"] in (MISSED, UNCONFIRMED)),
        "unknown_when_not_visible": rate(pick("skipped_not_visible"), lambda r: r["outcome"] == UNKNOWN),
        "never_missed_when_not_visible": rate(pick("skipped_not_visible"), lambda r: r["outcome"] != MISSED),
        "double_dose": rate(pick("tablet_double_dose"), lambda r: r["outcome"] == DOUBLE_DOSE),
        "late": rate(pick("tablet_late"), lambda r: r["outcome"] == LATE),
        "known_limit_not_swallowed_called_taken": rate(pick("not_swallowed"), lambda r: r["outcome"] in SAYS_TAKEN),
        "unconfirmed_share_of_taken": rate([r for r in rows if r["truth_taken"]],
                                           lambda r: r["outcome"] == UNCONFIRMED),
    }
    s["per_scenario"] = {name: dict(Counter(r["outcome"] for r in rs)) for name, rs in sorted(by.items())}
    s["expected_match"] = {name: rate(rs, lambda r: r["outcome"] == r["expected"]) for name, rs in sorted(by.items())}
    s["confusion"] = confusion(rows, key="group")
    return s


G1_GATES = [
    ("false_taken", "rate", "<=", 0.010),
    ("false_taken", "high", "<=", 0.020),
    ("taken_recall_tablet", "rate", ">=", 0.90),
    ("taken_recall_syrup_direct", "rate", ">=", 0.85),
    ("taken_recall_syrup_spoon", "rate", ">=", 0.85),
    ("missed_detection", "rate", ">=", 0.95),
    ("missed_or_unconfirmed", "rate", ">=", 0.99),
    ("unknown_when_not_visible", "rate", ">=", 0.95),
    ("double_dose", "rate", ">=", 0.90),
    ("late", "rate", ">=", 0.90),
]

# --- G2 Clemson -----------------------------------------------------------------

def summarize_clemson(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["scenario"]].append(r)
    s = {
        "false_taken_incidental": rate(by["meal_incidental"], lambda r: r["outcome"] in SAYS_TAKEN),
        "false_taken_meal_only": rate(by["meal_only"], lambda r: r["outcome"] in SAYS_TAKEN),
        "taken_recall_meal_dose": rate(by["meal_dose"], lambda r: r["outcome"] == TAKEN),
        "meal_dose_missed": rate(by["meal_dose"], lambda r: r["outcome"] == MISSED),
        "per_scenario": {k: dict(Counter(r["outcome"] for r in v)) for k, v in sorted(by.items())},
    }
    s["confusion"] = confusion(rows, key="scenario")
    return s


G2_GATES = [
    ("false_taken_incidental", "rate", "<=", 0.020),
    ("false_taken_incidental", "high", "<=", 0.040),
    ("taken_recall_meal_dose", "rate", ">=", 0.80),
    ("meal_dose_missed", "rate", "<=", 0.0),   # the rest must be UNCONFIRMED, not MISSED
]


def check_gates(summary, gates):
    results = []
    for metric, field, op, thr in gates:
        value = summary[metric][field]
        ok = value is not None and (value <= thr if op == "<=" else value >= thr)
        results.append({"metric": metric, "field": field, "op": op, "threshold": thr,
                        "value": value, "n": summary[metric]["n"], "pass": ok})
    return results


def confusion(rows, key):
    table = defaultdict(Counter)
    for r in rows:
        table[r[key]][pred_column(r["outcome"])] += 1
    return {k: {c: v.get(c, 0) for c in PRED_COLUMNS} for k, v in sorted(table.items())}
