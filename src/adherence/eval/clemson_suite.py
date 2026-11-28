"""Clemson Cafeteria timing -> eating-confuser scenarios (suite G2).

PROXY DATA. Clemson is wrist-sensor data with bite labels and NO video. Here
its real bite and drink TIMES (and which hand) become mouth-contact streams,
so the sequence rule faces real eating rhythms. It says nothing about how well
a camera detects those contacts; detection noise is simulated.

For each course (one meal) three scenarios, each with the meal inside a dose
window:
  meal_only        no container touch                    -> truth: not taken
  meal_incidental  touch at a random moment of the meal  -> truth: not taken
  meal_dose        touch -> pill -> drink inserted        -> truth: taken
Tuning may use the TRAIN split only; the TEST split is reported once.
"""

import csv
import random
from collections import defaultdict
from pathlib import Path

from ..config import REPO_ROOT
from ..decision import DoseEntry
from ..events import KIND_DRINK, KIND_SHORT, ContainerTouch, MouthContact

DEFAULT_BITES = REPO_ROOT / "datasets" / "clemson_cafeteria" / "bites.csv"
DUE_T = 3600.0
MEAL_OFFSET_S = -600.0          # meal starts 10 min before the due time
SCENARIOS = ("meal_only", "meal_incidental", "meal_dose")
NOISE = {"nominal": dict(p_miss=0.10, p_flip=0.10, jitter_s=0.5),
         "dim": dict(p_miss=0.25, p_flip=0.20, jitter_s=1.0)}


def load_courses(split, bites_path=DEFAULT_BITES):
    """{(participant, course): [(time_s, is_drink, hand), ...]} for one split."""
    path = Path(bites_path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run python src/data_processing/clemson_cafeteria.py")
    courses = defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] != split:
                continue
            hand = row["hand"] if row["hand"] in ("left", "right") else "any"
            courses[(row["participant"], row["course"])].append(
                (float(row["time_s"]), row["is_drink"] == "1", hand))
    return {k: sorted(v) for k, v in courses.items() if v}


def _meal_contacts(intakes, rng, noise, offset):
    out = []
    for t, is_drink, hand in intakes:
        if rng.random() < noise["p_miss"]:
            continue
        kind = KIND_DRINK if is_drink else KIND_SHORT
        if rng.random() < noise["p_flip"]:
            kind = KIND_SHORT if kind == KIND_DRINK else KIND_DRINK
        dur = rng.uniform(2.0, 4.0) if kind == KIND_DRINK else rng.uniform(0.6, 1.8)
        s = t + offset + rng.gauss(0, noise["jitter_s"])
        out.append(MouthContact(t_start=s, t_end=s + dur, kind=kind, hand=hand))
    return out


def build(intakes, scenario, seed, noise_level="nominal"):
    """(DoseEntry, observations, visibility, truth_taken) for one course."""
    rng = random.Random(f"clemson:{scenario}:{seed}:{noise_level}")
    noise = NOISE[noise_level]
    first = intakes[0][0]
    offset = DUE_T + MEAL_OFFSET_S - first
    obs = _meal_contacts(intakes, rng, noise, offset)
    t_first, t_last = intakes[0][0] + offset, intakes[-1][0] + offset
    hand = "right" if rng.random() < 0.8 else "left"
    truth = False
    if scenario == "meal_incidental":
        obs.append(ContainerTouch(t=rng.uniform(t_first, max(t_first + 1, t_last)), hand=hand))
    elif scenario == "meal_dose":
        t = rng.uniform(t_first, max(t_first + 1, t_last))
        obs.append(ContainerTouch(t=t, hand=hand))
        tp = t + rng.uniform(2, 8)
        if rng.random() >= noise["p_miss"]:
            obs.append(MouthContact(t_start=tp, t_end=tp + rng.uniform(0.6, 1.5), kind=KIND_SHORT, hand=hand))
        td = tp + rng.uniform(5, 30)
        if rng.random() >= noise["p_miss"]:
            kind = KIND_DRINK if rng.random() >= noise["p_flip"] else KIND_SHORT
            obs.append(MouthContact(t_start=td, t_end=td + rng.uniform(2.0, 4.0), kind=kind, hand=hand))
        truth = True
    elif scenario != "meal_only":
        raise KeyError(scenario)
    vis = [(float(t), True) for t in range(0, int(4 * 3600) + 1, 5)]
    dose = DoseEntry(dose_id=f"{scenario}#{seed}", due_t=DUE_T, form="tablet", method="oral", n_expected=1)
    return dose, obs, vis, truth
