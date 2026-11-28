"""
clemson_cafeteria.py
====================
Index the Clemson Cafeteria dataset into flat tables the adherence work can use.

What the download actually contains (checked on the copy in this repo):

    raw/all-data/pNNN/cK/<yyyymmddhhmmssfff>.txt      one recording per course
        7 whitespace-separated columns, one row per sample:
          0-2  wrist accelerometer x, y, z   (raw sensor values, not g)
          3-5  wrist gyroscope yaw, pitch, roll (raw sensor values, rest ~1.24)
          6    tray scale weight in grams (rises when the tray is put down,
               falls as food is eaten)
    raw/all-gt-bites/pNNN/cK/gt_union.txt              one label file per course
        tab-separated: bite_no, sample_index, hand, utensil, container, food

It is wrist-IMU + scale data. There is NO video, so pose/MediaPipe cannot be
run on it. What it is good for here is the timing and the ordering of intake
gestures: how often bites happen, how drinks are mixed in with them, how many
hand-to-mouth contacts a meal has. Those set priors for the sequence rule.

pNNN = participant, cK = course (a participant going back for a second plate
gets c2, and so on). Splits are made by PARTICIPANT so one person's courses
never land on both sides.

Label quirks this handles (all seen in the real files):
  * mixed case ("Plate", "Right", "Fork")         -> lower-cased
  * trailing spaces and trailing tabs             -> stripped
  * a row made only of tabs (p014/c1)             -> skipped, counted
  * a row with empty hand/utensil/container       -> kept, field left ""

Usage (from the repo root):
    python src/data_processing/clemson_cafeteria.py
    python src/data_processing/clemson_cafeteria.py --root datasets/clemson_cafeteria --test-fraction 0.2 --seed 0

Writes into --root:  meals.csv, bites.csv, splits.json, summary.json
The raw/ folder is only read, never changed.
"""

import argparse
import csv
import json
import random
import statistics
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO_ROOT / "datasets" / "clemson_cafeteria"

# Sample rate stated in the dataset's paper. The files carry no timestamps per
# row, so every time in seconds below depends on this number.
SAMPLE_RATE_HZ = 15.0

# A "drink" is any intake from these containers. The labels have no separate
# drink flag; this is the only way to tell drinks from bites.
DRINK_CONTAINERS = frozenset({"glass", "mug"})

GT_FIELDS = ("bite_no", "sample_index", "hand", "utensil", "container", "food")
IMU_COLUMNS = ("acc_x", "acc_y", "acc_z", "gyro_yaw", "gyro_pitch", "gyro_roll", "scale_g")


def parse_gt_line(line):
    """Return one label row as a dict, or None for a blank/tab-only row.

    Raises ValueError when the row has content but no usable sample index.
    """
    fields = [f.strip() for f in line.rstrip("\r\n").split("\t")]
    while fields and fields[-1] == "":
        fields.pop()
    if not fields:
        return None
    if len(fields) < 2:
        raise ValueError(f"label row has no sample index: {line!r}")
    fields += [""] * (len(GT_FIELDS) - len(fields))
    if len(fields) > len(GT_FIELDS):
        # Extra tab-separated text: treat it as part of the food name.
        fields = fields[:5] + [" ".join(f for f in fields[5:] if f)]
    row = dict(zip(GT_FIELDS, fields))
    row["bite_no"] = int(row["bite_no"]) if row["bite_no"] else None
    row["sample_index"] = int(row["sample_index"])
    for key in ("hand", "utensil", "container", "food"):
        row[key] = row[key].lower()
    row["is_drink"] = row["container"] in DRINK_CONTAINERS
    return row


def read_gt(path):
    """Read a gt_union.txt file. Returns (rows, n_skipped_blank_rows)."""
    rows, skipped = [], 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            row = parse_gt_line(line)
            if row is None:
                skipped += 1
            else:
                rows.append(row)
    return rows, skipped


def read_imu(path):
    """Load one recording as an (N, 7) float array; columns are IMU_COLUMNS."""
    import numpy as np

    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != len(IMU_COLUMNS):
        raise ValueError(f"{path}: expected {len(IMU_COLUMNS)} columns, got {data.shape[1]}")
    return data


def _count_lines(path):
    with open(path, "rb") as fh:
        return sum(1 for line in fh if line.strip())


def iter_courses(raw_dir):
    """Yield (participant, course, data_path, gt_path) for every course, sorted."""
    data_root = Path(raw_dir) / "all-data"
    gt_root = Path(raw_dir) / "all-gt-bites"
    for course_dir in sorted(p for p in data_root.glob("p*/c*") if p.is_dir()):
        participant, course = course_dir.parent.name, course_dir.name
        data_files = sorted(course_dir.glob("*.txt"))
        if len(data_files) != 1:
            raise ValueError(f"{course_dir}: expected 1 data file, found {len(data_files)}")
        gt_path = gt_root / participant / course / "gt_union.txt"
        if not gt_path.is_file():
            raise FileNotFoundError(f"no label file for {participant}/{course}: {gt_path}")
        yield participant, course, data_files[0], gt_path


def assign_splits(participants, test_fraction=0.2, seed=0):
    """Split participant ids into train/test. Same inputs always give the same split."""
    people = sorted(set(participants))
    rng = random.Random(seed)
    rng.shuffle(people)
    n_test = max(1, round(len(people) * test_fraction)) if people else 0
    test = set(people[:n_test])
    return {p: ("test" if p in test else "train") for p in people}


def _start_time(data_path):
    """'20120201113500388' -> '2012-02-01T11:35:00.388' (the recording start)."""
    s = data_path.stem
    if len(s) != 17 or not s.isdigit():
        return ""
    return f"{s[0:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}:{s[10:12]}:{s[12:14]}.{s[14:17]}"


def _quantiles(values):
    if not values:
        return {}
    v = sorted(values)
    pick = lambda q: round(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))], 2)
    return {"p10": pick(0.10), "p50": pick(0.50), "p90": pick(0.90), "n": len(v)}


def build_index(root=DEFAULT_ROOT, test_fraction=0.2, seed=0):
    root = Path(root)
    raw_dir = root / "raw"
    courses = list(iter_courses(raw_dir))
    if not courses:
        raise FileNotFoundError(f"no courses found under {raw_dir / 'all-data'}")
    split_of = assign_splits([c[0] for c in courses], test_fraction, seed)

    meals, bites = [], []
    problems = []
    skipped_blank = 0
    intake_gaps, drink_gaps = [], []

    for participant, course, data_path, gt_path in courses:
        n_samples = _count_lines(data_path)
        rows, skipped = read_gt(gt_path)
        skipped_blank += skipped
        indices = [r["sample_index"] for r in rows]
        if indices != sorted(indices):
            problems.append(f"{participant}/{course}: sample indices not in order")
        if indices and (min(indices) < 0 or max(indices) >= n_samples):
            problems.append(f"{participant}/{course}: sample index outside 0..{n_samples - 1}")

        times = [i / SAMPLE_RATE_HZ for i in indices]
        intake_gaps += [b - a for a, b in zip(times, times[1:])]
        drink_times = [t for t, r in zip(times, rows) if r["is_drink"]]
        drink_gaps += [b - a for a, b in zip(drink_times, drink_times[1:])]

        split = split_of[participant]
        n_drinks = sum(r["is_drink"] for r in rows)
        meals.append({
            "participant": participant,
            "course": course,
            "split": split,
            "data_file": data_path.relative_to(root).as_posix(),
            "gt_file": gt_path.relative_to(root).as_posix(),
            "start_time": _start_time(data_path),
            "n_samples": n_samples,
            "duration_s": round(n_samples / SAMPLE_RATE_HZ, 1),
            "n_intakes": len(rows),
            "n_bites": len(rows) - n_drinks,
            "n_drinks": n_drinks,
        })
        for r, t in zip(rows, times):
            bites.append({
                "participant": participant,
                "course": course,
                "split": split,
                "bite_no": r["bite_no"],
                "sample_index": r["sample_index"],
                "time_s": round(t, 3),
                "hand": r["hand"],
                "utensil": r["utensil"],
                "container": r["container"],
                "food": r["food"],
                "is_drink": int(r["is_drink"]),
            })

    _write_csv(root / "meals.csv", meals)
    _write_csv(root / "bites.csv", bites)

    train = sorted(p for p, s in split_of.items() if s == "train")
    test = sorted(p for p, s in split_of.items() if s == "test")
    (root / "splits.json").write_text(json.dumps({
        "unit": "participant",
        "seed": seed,
        "test_fraction": test_fraction,
        "train": train,
        "test": test,
    }, indent=2) + "\n", encoding="utf-8")

    summary = {
        "sample_rate_hz_assumed": SAMPLE_RATE_HZ,
        "drink_containers": sorted(DRINK_CONTAINERS),
        "participants": len(split_of),
        "participants_train": len(train),
        "participants_test": len(test),
        "courses": len(meals),
        "courses_by_number": dict(sorted(Counter(m["course"] for m in meals).items())),
        "intakes": len(bites),
        "drinks": sum(b["is_drink"] for b in bites),
        "hours_recorded": round(sum(m["duration_s"] for m in meals) / 3600, 1),
        "blank_label_rows_skipped": skipped_blank,
        "vocab": {
            k: dict(Counter(b[k] for b in bites).most_common())
            for k in ("hand", "utensil", "container")
        },
        "seconds_between_consecutive_intakes": _quantiles(intake_gaps),
        "seconds_between_consecutive_drinks": _quantiles(drink_gaps),
        "problems": problems,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                    help="dataset folder that contains raw/all-data and raw/all-gt-bites")
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    s = build_index(args.root, args.test_fraction, args.seed)
    print(f"{s['participants']} participants ({s['participants_train']} train / "
          f"{s['participants_test']} test), {s['courses']} courses, {s['intakes']} intakes "
          f"({s['drinks']} drinks), {s['hours_recorded']} h")
    print(f"wrote meals.csv, bites.csv, splits.json, summary.json to {args.root}")
    if s["problems"]:
        print("PROBLEMS:")
        for p in s["problems"]:
            print("  " + p)


if __name__ == "__main__":
    main()
