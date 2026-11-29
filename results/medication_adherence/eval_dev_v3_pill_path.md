# Medication adherence proxy evaluation (dev_v3_pill_path)

**PROXY DATA. Not evidence of real medication-detection accuracy.** Synthetic event sequences and Clemson wrist-sensor timing test the sequence logic only; real accuracy needs Toyota Smarthome and our own labelled footage.

Split: **dev** (synthetic seeds dev, Clemson train split). Criteria: docs/MEDICATION_EVAL_CRITERIA.md v1.

## 1. False Taken (the dangerous error)

- Synthetic, all not-taken scenarios (nominal noise): 0.3% (3/1100; 95% CI 0.1-0.8%)
- Clemson meal + incidental container touch: 0.0% (0/842; 95% CI 0.0-0.5%)
- Clemson meal only (no touch): 0.0% (0/842; 95% CI 0.0-0.5%)
- Known limit, pill to mouth but not swallowed, called taken: 61.0% (61/100; 95% CI 51.2-70.0%) (the camera cannot see swallowing)

## 2. Missed-dose detection

- Skipped dose, person visible -> MISSED: 100.0% (100/100; 95% CI 96.3-100.0%)
- Skipped dose, person visible -> MISSED or UNCONFIRMED: 100.0% (100/100; 95% CI 96.3-100.0%)
- Person not visible -> UNKNOWN: 100.0% (100/100; 95% CI 96.3-100.0%); never MISSED: 100.0% (100/100; 95% CI 96.3-100.0%)

## 3. Pill / eating / drinking confusion

Synthetic scenarios grouped by what really happened (nominal noise):

| Truth | Taken | Unconfirmed | Missed | Unknown |
|---|---|---|---|---|
| drink | 0 | 0 | 200 | 0 |
| eat | 0 | 193 | 107 | 0 |
| none | 0 | 0 | 100 | 100 |
| take_medicine_syrup | 404 | 74 | 22 | 0 |
| take_medicine_tablet | 324 | 341 | 35 | 0 |
| touch_only | 64 | 405 | 27 | 4 |

Clemson meals (real bite timing):

| Scenario | Taken | Unconfirmed | Missed | Unknown |
|---|---|---|---|---|
| meal_dose | 0 | 842 | 0 | 0 |
| meal_incidental | 0 | 842 | 0 | 0 |
| meal_only | 0 | 0 | 842 | 0 |

Other recall numbers (synthetic, nominal):

- Tablet taken on time -> TAKEN: 56.7% (170/300; 95% CI 51.0-62.2%)
- Syrup from the bottle -> TAKEN: 78.5% (157/200; 95% CI 72.3-83.6%)
- Syrup by spoon -> TAKEN: 85.0% (170/200; 95% CI 79.4-89.3%)
- Syrup by cup -> TAKEN: 77.0% (77/100; 95% CI 67.8-84.2%)
- Late dose -> LATE: 62.0% (62/100; 95% CI 52.2-70.9%); double dose -> DOUBLE_DOSE: 34.0% (34/100; 95% CI 25.5-43.7%)
- Clemson dose inside a meal -> TAKEN: 0.0% (0/842; 95% CI 0.0-0.5%)
- Share of truly taken doses left UNCONFIRMED (synthetic): 34.6% (415/1200; 95% CI 31.9-37.3%)

## 4. Dim light (SYNTHETIC stand-in)

No real low-light footage exists yet. 'Dim' = more missed and confused detections in the simulation, not real dark video.

- False Taken, synthetic dim: 0.1% (1/1100; 95% CI 0.0-0.5%)
- False Taken, Clemson incidental touch, dim noise: 0.0% (0/842; 95% CI 0.0-0.5%)
- Tablet -> TAKEN, dim: 30.7% (92/300; 95% CI 25.7-36.1%)
- Skipped -> MISSED, dim: 100.0% (100/100; 95% CI 96.3-100.0%)
- Clemson dose in meal -> TAKEN, dim: 0.0% (0/842; 95% CI 0.0-0.5%)

## Stress noise (reported, not gated)

- False Taken: 0.6% (7/1100; 95% CI 0.3-1.3%); tablet -> TAKEN: 35.7% (107/300; 95% CI 30.5-41.2%)

## Gates

G1 synthetic (nominal):

| Metric | Value | Threshold | n | Result |
|---|---|---|---|---|
| false_taken | 0.3% | <= 1.0% | 1100 | PASS |
| false_taken (upper 95%) | 0.8% | <= 2.0% | 1100 | PASS |
| taken_recall_tablet | 56.7% | >= 90.0% | 300 | **FAIL** |
| taken_recall_syrup_direct | 78.5% | >= 85.0% | 200 | **FAIL** |
| taken_recall_syrup_spoon | 85.0% | >= 85.0% | 200 | PASS |
| missed_detection | 100.0% | >= 95.0% | 100 | PASS |
| missed_or_unconfirmed | 100.0% | >= 99.0% | 100 | PASS |
| unknown_when_not_visible | 100.0% | >= 95.0% | 100 | PASS |
| double_dose | 34.0% | >= 90.0% | 100 | **FAIL** |
| late | 62.0% | >= 90.0% | 100 | **FAIL** |

G2 Clemson:

| Metric | Value | Threshold | n | Result |
|---|---|---|---|---|
| false_taken_incidental | 0.0% | <= 2.0% | 842 | PASS |
| false_taken_incidental (upper 95%) | 0.5% | <= 4.0% | 842 | PASS |
| taken_recall_meal_dose | 0.0% | >= 80.0% | 842 | **FAIL** |
| meal_dose_missed | 0.0% | <= 0.0% | 842 | PASS |

## Per-scenario outcomes (synthetic, nominal)

| Scenario | Expected | Matches expected | Outcomes |
|---|---|---|---|
| drink_only_no_touch | MISSED | 100.0% (100/100; 95% CI 96.3-100.0%) | {'MISSED': 100} |
| not_swallowed | TAKEN | 61.0% (61/100; 95% CI 51.2-70.0%) | {'TAKEN': 61, 'UNCONFIRMED': 32, 'MISSED': 7} |
| person_leaves_after_touch | UNCONFIRMED | 95.0% (95/100; 95% CI 88.8-97.8%) | {'UNCONFIRMED': 95, 'UNKNOWN': 4, 'MISSED': 1} |
| pill_dropped | UNCONFIRMED | 93.0% (93/100; 95% CI 86.3-96.6%) | {'UNCONFIRMED': 93, 'MISSED': 7} |
| skipped_not_visible | UNKNOWN | 100.0% (100/100; 95% CI 96.3-100.0%) | {'UNKNOWN': 100} |
| skipped_visible | MISSED | 100.0% (100/100; 95% CI 96.3-100.0%) | {'MISSED': 100} |
| snack_no_touch | MISSED | 100.0% (100/100; 95% CI 96.3-100.0%) | {'MISSED': 100} |
| syrup_cup | TAKEN | 77.0% (77/100; 95% CI 67.8-84.2%) | {'UNCONFIRMED': 20, 'TAKEN': 77, 'MISSED': 3} |
| syrup_direct | TAKEN | 72.0% (72/100; 95% CI 62.5-79.9%) | {'TAKEN': 72, 'MISSED': 7, 'UNCONFIRMED': 21} |
| syrup_direct_then_water | TAKEN | 85.0% (85/100; 95% CI 76.7-90.7%) | {'TAKEN': 85, 'UNCONFIRMED': 11, 'MISSED': 4} |
| syrup_pour_not_taken | UNCONFIRMED | 90.0% (90/100; 95% CI 82.6-94.5%) | {'UNCONFIRMED': 90, 'MISSED': 7, 'TAKEN': 3} |
| syrup_spoon_one | TAKEN | 81.0% (81/100; 95% CI 72.2-87.5%) | {'TAKEN': 81, 'MISSED': 5, 'UNCONFIRMED': 14} |
| syrup_spoon_two | TAKEN | 89.0% (89/100; 95% CI 81.4-93.7%) | {'TAKEN': 89, 'UNCONFIRMED': 8, 'MISSED': 3} |
| syrup_touch_then_soup | UNCONFIRMED | 97.0% (97/100; 95% CI 91.5-99.0%) | {'UNCONFIRMED': 97, 'MISSED': 3} |
| syrup_water_from_bottle_no_touch | MISSED | 100.0% (100/100; 95% CI 96.3-100.0%) | {'MISSED': 100} |
| tablet_double_dose | DOUBLE_DOSE | 34.0% (34/100; 95% CI 25.5-43.7%) | {'TAKEN': 54, 'DOUBLE_DOSE': 34, 'UNCONFIRMED': 12} |
| tablet_late | LATE | 62.0% (62/100; 95% CI 52.2-70.9%) | {'LATE': 62, 'UNCONFIRMED': 35, 'MISSED': 3} |
| tablet_no_drink | UNCONFIRMED | 90.0% (90/100; 95% CI 82.6-94.5%) | {'UNCONFIRMED': 90, 'TAKEN': 4, 'MISSED': 6} |
| tablet_one_pill | TAKEN | 51.0% (51/100; 95% CI 41.3-60.6%) | {'MISSED': 6, 'TAKEN': 51, 'UNCONFIRMED': 43} |
| tablet_three_pills_one_go | TAKEN | 61.0% (61/100; 95% CI 51.2-70.0%) | {'TAKEN': 61, 'UNCONFIRMED': 36, 'MISSED': 3} |
| tablet_three_pills_separately | TAKEN | 58.0% (58/100; 95% CI 48.2-67.2%) | {'TAKEN': 58, 'UNCONFIRMED': 34, 'MISSED': 8} |
| tablet_with_meal | UNCONFIRMED | 91.0% (91/100; 95% CI 83.8-95.2%) | {'UNCONFIRMED': 91, 'MISSED': 9} |
| touch_only | UNCONFIRMED | 95.0% (95/100; 95% CI 88.8-97.8%) | {'UNCONFIRMED': 95, 'MISSED': 5} |
| touch_then_snack | UNCONFIRMED | 96.0% (96/100; 95% CI 90.2-98.4%) | {'UNCONFIRMED': 96, 'MISSED': 4} |

Run time: 35.0 s.
