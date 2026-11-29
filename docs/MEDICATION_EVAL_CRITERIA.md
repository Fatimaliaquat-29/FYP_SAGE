# Medication adherence: pass/fail criteria (v1, written BEFORE any test was run)

Written 2026-11-28, before any code for the feature was run or any number was seen.
**Do not edit these thresholds after seeing results.** If a threshold turns out to be wrong,
add a dated v2 section below that says why. Never change v1 in place.

## Read this first: what the numbers can and cannot show

Until Toyota Smarthome and our own footage arrive, every suite below runs on **proxy data**:
synthetic event sequences, Clemson Cafeteria timing (wrist-sensor labels, no video), and
COCO bottle/cup images. These suites test that **the logic and the software work as designed**.
They are **not evidence of real medication-detection accuracy**, and every report must say so
next to every number.

## Outcomes being scored (per dose window)
`TAKEN`, `LATE`, `MISSED`, `UNCONFIRMED`, `DOUBLE_DOSE`, `UNKNOWN`.

- **False Taken** = any dose window whose truth is "not taken" but the system said
  `TAKEN`, `LATE` or `DOUBLE_DOSE`. This is the dangerous error: the caregiver is told a dose was
  taken when it was not.
- `UNCONFIRMED` is a safe answer (it goes to the VLM or the caregiver) but it costs caregiver
  time, so its share is reported too.
- Every rate is reported with its count `n` and a 95% Wilson interval.

## Report order (every report)
1. False Taken
2. Missed-dose detection
3. Pill / eating / drinking confusion table
4. Results in dim light

---

## Proxy suites (runnable now)

### G1 Synthetic event sequences (logic test)
Generated scenarios with a noise model (missed and false mouth contacts, timing jitter,
pill/drink lift confusion, visibility drop-outs). Seeds are split into **dev seeds** (allowed for
tuning) and **test seeds** (reported once, never tuned on). At least 100 runs per scenario on the
test seeds, at the "nominal" noise level.

| Check | Pass if |
|---|---|
| False Taken over all not-taken scenarios | ≤ 1.0 %, and Wilson upper bound ≤ 2.0 % |
| Taken recall (tablet, truth taken on time → `TAKEN`) | ≥ 90 % |
| Taken recall, each syrup method (direct, spoon) | ≥ 85 % |
| Skipped dose, person visible → `MISSED` | ≥ 95 % |
| Skipped dose, person visible → `MISSED` or `UNCONFIRMED` | ≥ 99 % |
| Person not visible, no touch → `UNKNOWN` (never `MISSED`) | ≥ 95 % |
| Two doses in one window → `DOUBLE_DOSE` | ≥ 90 % |
| Dose after the window, inside the grace period → `LATE` | ≥ 90 % |

**Known limit, reported but not gated:** a pill brought to the mouth and not swallowed looks
the same as a taken pill to the camera. It is expected to come out `TAKEN`. Its rate is reported
as a limitation, not hidden.

A "stress" noise level is also run and reported, but not gated.

### G2 Clemson-timing sequences (eating confuser test)
Real bite and drink times from Clemson (wrist-sensor labels) become mouth-contact streams.
Tuning is allowed on the **train split (217 participants) only**. The **test split
(54 participants)** is reported once.

- **Meal + incidental container touch** (the person touches the medicine spot during a meal
  but takes no medicine). Pass if false Taken ≤ 2.0 % and Wilson upper bound ≤ 4.0 %.
- **Meal + a real dose inserted** (touch → pill → drink placed inside the meal). Pass if
  Taken recall ≥ 80 %. The rest must be `UNCONFIRMED`, not `MISSED`.
- The confusion table (bite / drink / dose → Taken / Unconfirmed / ignored) is reported.

### G3 Container detector, COCO bottle/cup proxy
**Report only, no accuracy gate.** The pretrained `yolov8n.pt` was trained on COCO train2017,
which is where the local `datasets/coco_subset` images come from. Any score on them is
optimistic, and drink bottles are not medicine containers.

| Check | Pass if |
|---|---|
| Builds the dataset, trains, evaluates, runs inference end to end with no network access | runs |
| Crop-mode inference maps boxes back to full-frame coordinates correctly | unit tests pass |
| Reported: mAP50 per class, recall by object size, normal vs synthetic-dim images | present in report |

"Dim" here means COCO images darkened in software (gamma plus sensor noise). ExDark is not on
this machine, and downloading it is not allowed in this session. Synthetic dimming is not real
low light, and the report must say so.

### G4 Phase 0 pose-visibility gate (decides whether the fallback is needed)
Run on the existing team clips. Frames are sampled at about 2 per second, and only frames where
MediaPipe finds a person are counted. A frame is **usable** when at least one hand point (wrist
or index finger) and a mouth point (a mouth corner, or the nose) both have visibility ≥ 0.5.

| Check | Pass if |
|---|---|
| Median usable-frame share across clips, native resolution | ≥ 80 % |
| Median usable-frame share across clips, downscaled to simulate 4 m | ≥ 70 % |

If either check fails, the **fallback path is switched on by default** (a cup or container box
next to the face counts as a mouth contact, and unclear clips go to the VLM). **Provisional:**
the existing clips were not filmed from a high corner, so this gate must be re-run on the
Phase 1 pilot footage before it is trusted.

### G5 Fall detection must not regress
| Check | Pass if |
|---|---|
| Pre-existing test suite | every test that passed before this work still passes |
| Fall code paths | no diff against `HEAD` in `realtime_fall_detection.py`, `src/posture/`, `src/gait/`, `src/detection/`, `models/` |
| Adherence monitor cost per frame (pose features + sequence logic, no container model), this laptop CPU | mean ≤ 3 ms and p95 ≤ 6 ms |
| Container model | runs every N seconds on crops; its cost per frame, averaged over the run, is measured and reported |
| Default state | adherence is off unless its feature flag is set |

---

## Real-data criteria (PROPOSED: team sign-off needed; apply when Smarthome and our footage arrive)
Scored per dose window on the **held-out actors and sessions only**.

| Check | Pass if |
|---|---|
| False Taken | ≤ 2 %, Wilson upper bound ≤ 5 % (needs about 100 or more not-taken windows for the bound to mean anything) |
| Missed dose → `MISSED` or `UNCONFIRMED` | ≥ 95 % |
| Missed dose → `MISSED` | ≥ 90 % |
| Taken recall | ≥ 80 %, with `UNCONFIRMED` ≤ 20 % of taken doses |
| Eating → Taken, drinking → Taken | each ≤ 2 % |
| Dim light | false Taken still ≤ 2 %; Taken recall no more than 15 points below normal light |
| Container detector (real classes) | recall at IoU 0.5 ≥ 0.80 for `pill_bottle` and `syrup_bottle` on held-out sessions, reported per class and per camera distance |

Events labelled `unsure = 1` are counted and reported in their own row, never dropped silently.

---

## v2-toyota (2026-11-29): Toyota Smarthome gates, written BEFORE the data arrived

Added, not edited: v1 above stays exactly as written. Written before any Toyota clip was seen
(the download is expected about 2026-12-01). Applies to `python -m src.adherence.eval.toyota_eval`.
Do not change these thresholds after seeing results; add a dated v3 instead.

**Scope and limits.** Toyota Smarthome (Das et al., ICCV 2019) shows real people in real homes
doing daily activities, including taking pills, eating and drinking, filmed by fixed cameras.
It has **no marked medicine spot**, so the primary mode inserts an *assumed container touch* at
the start of every clip and the rules judge only the hand-to-mouth sequence. That is the worst
case for eating and drinking (they get the touch for free), so a pass here is meaningful for
the confusion gates, but recall in this mode says nothing about touch detection.

**What is scored.** One dose window per trimmed clip, scheduled form tablet/oral. Truth from the
action label through `configs/toyota_eval.yaml: label_map` (pill / eating / drinking / other),
which must be checked by a person (`label_map_verified: true`) before any test run.
**Split:** the dataset's own cross-subject protocol if the download provides it (verified by the
dry run), otherwise by person. Tuning on train subjects only; the test subjects are run **once**
(the tool refuses a second test run unless a new dated version is added here first).

| Gate (test subjects, assumed-touch mode) | Pass if |
|---|---|
| False Taken, all clips that are not pill-taking | ≤ 2 % and Wilson upper bound ≤ 5 % |
| Eating → Taken | ≤ 2 % |
| Drinking → Taken | ≤ 2 % |
| Pill-taking → TAKEN or LATE (recall) | ≥ 80 % |
| Pill-taking → UNCONFIRMED | ≤ 20 % |

Reported alongside, not gated: the full confusion table with Wilson intervals, the median share
of frames with hand and mouth both visible, results per camera, and (if a person marks medicine
spots per camera) the same table in zone mode.

**Known reason the recall gate may fail by design:** the tablet rule needs a drink after the pill
(`sequence.tablet_requires_drink`, PROPOSED). If Toyota's pill clips often end before a drink,
recall will be low for that reason; the report must say how many pill clips show no drink.
