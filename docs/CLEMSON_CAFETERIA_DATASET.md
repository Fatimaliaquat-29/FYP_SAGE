# Clemson Cafeteria dataset

Used by the medication-adherence work for **intake timing and sequence**:
how often hand-to-mouth contacts happen, how drinks are mixed in with bites,
and how many repeated contacts a meal has (repeated contacts = eating).

## It is wrist-sensor data, not video

The download contains a wrist-worn motion sensor (IMU) and a tray scale. It has
**no video**, so MediaPipe or YOLO cannot be run on it. It can give timing
numbers for the sequence rule, but it cannot be used to build or test the
camera-based hand-to-mouth detector. That has to come from Toyota Smarthome
and our own footage.

## Where it lives

The data is git-ignored (`datasets/` is in `.gitignore`), so it has to be copied in on each machine:

```
datasets/clemson_cafeteria/
  raw/                       # the download, never edited
    all-data/pNNN/cK/<yyyymmddhhmmssfff>.txt
    all-gt-bites/pNNN/cK/gt_union.txt
  meals.csv                  # one row per course    (generated)
  bites.csv                  # one row per intake    (generated)
  splits.json                # train/test participants (generated)
  summary.json               # counts, vocab, timing (generated)
```

To rebuild the generated files: `python src/data_processing/clemson_cafeteria.py`
(about 2 s). `pNNN` is the participant, `cK` the course (going back for a
second plate gives `c2`). The filename is the recording start time.

## File formats

**`all-data/.../*.txt`**: 7 columns, one row per sample, 15 Hz (the rate the
dataset's paper states; the files have no per-row timestamps):

| col | meaning |
|---|---|
| 0–2 | accelerometer x, y, z, raw sensor values, not converted to g |
| 3–5 | gyroscope yaw, pitch, roll, raw values (rest is about 1.24) |
| 6 | tray scale in grams |

**`gt_union.txt`**: tab-separated `bite_no, sample_index, hand, utensil, container, food`.
`sample_index` is a row number in the matching data file; seconds = index / 15.

There is no drink label. `bites.csv` sets `is_drink = 1` when the container is
`glass` or `mug`.

## What is in it (generated `summary.json`)

| | |
|---|---|
| Participants | 271 (217 train / 54 test, split by participant, seed 0) |
| Courses | 518 (c1 271, c2 192, c3 48, c4 6, c5 1) |
| Recorded | 117.9 h |
| Intakes | 24,085, of which 3,714 drinks (glass 3,598, mug 116) |
| Hand | right 18,768 · left 3,922 · both 1,395 |
| Utensil | hand 10,989 · fork 10,306 · spoon 2,388 · chopsticks 400 · knife 2 |
| Gap between intakes | p10 4.3 s · median 11.1 s · p90 26.6 s |
| Gap between drinks | p10 5.7 s · median 48.7 s · p90 178.6 s |

## Checks done on the raw files

- Every course has exactly one data file and one label file.
- Every `sample_index` is inside its recording and in order.
- Label cleanup done by the loader (the raw files are not changed): mixed case
  (`Plate`, `Right`, `Fork`) lower-cased; trailing spaces/tabs stripped; one
  tab-only row in `p014/c1` skipped; one row in `p016/c1` with trailing tabs kept.

## Caveats

- Cafeteria meals with a close-up wrist sensor are not elderly people taking pills
  on camera. Use these numbers as starting values, then re-tune on Toyota Smarthome
  and our own footage.
- `utensil = hand` covers both finger food and lifting a glass. Use `container`
  to tell them apart.
- Keep the 54 test participants out of all threshold tuning.
