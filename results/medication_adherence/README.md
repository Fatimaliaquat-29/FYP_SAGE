# Medication adherence: results index (2026-11-28)

**PROXY DATA ONLY.** Synthetic event sequences, Clemson Cafeteria wrist-sensor timing, COCO bottle/cup
images and existing team clips that contain no medicine. **None of these numbers is evidence of real
medication-detection accuracy.** Real numbers need Toyota Smarthome and our own labelled footage.
Criteria (written before any test ran): `docs/MEDICATION_EVAL_CRITERIA.md` v1.

| File | What |
|---|---|
| `baseline_passed_tests_before_adherence.txt` | the 304 tests that passed before any adherence code existed (G5) |
| `eval_dev_v0_initial.md/.json` | first run, untuned rules, dev split |
| `eval_dev_v1_logic_fixes.md/.json` | after two logic fixes, dev split (also the tuned setting) |
| `tuning_dev.md/.json` | 108-setting grid search, dev only |
| `eval_test_final.md/.json` | **the one run on the held-out test split** (synthetic test seeds, Clemson test participants) |
| `container_proxy_eval.md/.json`, `container_proxy_train.log` | container detector pipeline on COCO bottle/cup (G3) |
| `phase0_visibility.md/.json`, `phase0_run.log` | pose visibility on existing team clips (G4) |

## Iterations (dev split unless marked)

| Metric | v0 initial (dev) | v1 logic fixes = tuned (dev) | final (TEST, once) |
|---|---|---|---|
| synthetic: false Taken | 1.1% | 0.6% | 1.1% |
| Clemson: false Taken, incidental touch in a meal | 1.1% | 1.1% | 0.0% |
| synthetic: tablet -> TAKEN | 61.3% | 61.3% | 56.7% |
| synthetic: syrup from bottle -> TAKEN | 80.5% | 83.0% | 80.0% |
| synthetic: syrup by spoon -> TAKEN | 84.5% | 85.0% | 86.0% |
| synthetic: syrup by cup -> TAKEN | 77.0% | 77.0% | 69.0% |
| synthetic: skipped dose -> MISSED | 100.0% | 100.0% | 100.0% |
| synthetic: not visible -> UNKNOWN | 100.0% | 100.0% | 100.0% |
| synthetic: double dose -> DOUBLE_DOSE | 36.0% | 36.0% | 34.0% |
| synthetic: late -> LATE | 67.0% | 67.0% | 62.0% |
| Clemson: dose inside a meal -> TAKEN | 6.9% | 6.9% | 7.7% |
| synthetic dim: false Taken | 0.6% | 0.5% | 1.5% |
| synthetic dim: tablet -> TAKEN | 35.0% | 35.0% | 33.7% |
| **gates passed** | 7 / 14 | 9 / 14 | **8 / 14** |

- **v0 → v1 (logic fixes, not tuning):** (1) syrup from the bottle: water drunk after the bottle no longer
  counts as an extra contact; (2) syrup by spoon/cup: the spoonful must come from the hand that handled the
  bottle. Fix (2) removed 8 of 12 false Taken on dev.
- **Tuning:** the grid (dev only) found no setting that raises recall while keeping the false-Taken limits;
  the v1 values were already best. Turning the meal guard off raises "dose in a meal" recall to 75% but makes
  an incidental touch during a meal "Taken" 23% of the time, so the guard stays on.
- **Dev 0.6% → test 1.1% synthetic false Taken:** 7 vs 12 cases out of 1100; the intervals overlap. The point
  value sits right at the 1.0% gate, so the gate fails on test while its upper-bound check passes.

## Phase 0 (G4): pose visibility on existing team clips
- Median share of usable frames (a hand point and a mouth point both visible): **100% native, 100% at a
  simulated 4 m → PASS**, so the fallback (cup/container next to the face) stays off by default.
- Only **31 of 119 clips** were counted: 87 have a stored rotation nobody has checked by eye, and G4 leaves them
  out. As a check, all 117 clips with a person give the same medians (100% / 100%).
- The spread is wide: a quarter of counted clips are below 65% usable at 4 m (sitting clips seen side-on, a dim
  clip, the obstructed TV_Lounge_2 shots).
- Provisional: none of these clips is a high-corner view or contains medicine. Re-run on the pilot footage.

## G3: container detector pipeline (COCO bottle/cup PROXY, report only)
- Built (1840/273/239 images), trained (3 epochs, CPU, offline) and evaluated end to end: pipeline gate met.
  Weights: `runs/container_proxy/proxy/weights/best.pt` (git-ignored).
- Test mAP50 **0.301** normal (bottle 0.318, cup 0.283) → **0.193** on software-darkened images (−36%).
- Recall by size (normal): objects **under 16 px: 5% bottle, 11% cup**; 16-32 px: 22% / 24%; 32-96 px: 48% / 29%.
  A pill bottle at 3-5 m is 11-19 px wide in 1080p, which is exactly where recall collapses, hence full-resolution
  crops around hands/zone instead of shrinking the frame.
- 3 epochs re-learn a new 2-class head from COCO weights; more epochs (GPU/Colab) would score higher. None of this
  measures medicine containers; drink bottles only, and the pretrained weights saw these images.
- Crop-mode inference on a real team frame: 78 ms per crop after a one-off ~2.7 s warm-up; at one run every 3 s
  that is ~0.9 ms per frame averaged at 30 fps.

## G5: fall detection untouched
- All 304 tests that passed before this work still pass; 401 pass now (97 new adherence tests). The same 4
  failures and 7 errors as before remain, all TensorFlow/MediaPipe imports blocked by Windows Application
  Control on this machine.
- No change under `realtime_fall_detection.py`, `src/posture`, `src/gait`, `src/detection`, `models/`
  (checked by `tests/test_adherence_isolation.py`).
- Monitor cost: 0.13 ms mean, 0.22 ms p95 per processed frame (budget 3 / 6 ms); about 1 ms on real
  MediaPipe output from a team clip.

## What the failures mean
- **Tablet recall (~57-61%), double dose (34%), late (62%):** the tablet rule needs three separate detections
  (touch, pill contact, drink). At the simulated 10% miss and 10% mix-up per detection, about a third of real
  doses come out UNCONFIRMED. That is the safe direction (VLM/caregiver), but it fails the 90% gate. Double dose
  and late need two/one full sequences, so they inherit the same loss. The real per-detection rates are unknown
  until our footage exists.
- **Dose inside a meal (7.7%):** timing alone cannot tell "touched the bottle, then the next bite, then a sip"
  from "took a pill, then water". These go to UNCONFIRMED by design.
- **Remaining false Taken (test):** mostly `pill_dropped` (7/100): touch, then a face touch by the same hand,
  then water. Evidence that would fix it is not in contact timing: the hand travelling straight from the
  container to the mouth, or the VLM. To be measured on pilot footage.
