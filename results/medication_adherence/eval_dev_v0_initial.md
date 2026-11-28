# Medication adherence proxy evaluation (dev_v0_initial)

**PROXY DATA. Not evidence of real medication-detection accuracy.** Synthetic event sequences and Clemson wrist-sensor timing test the sequence logic only; real accuracy needs Toyota Smarthome and our own labelled footage.

Split: **dev** (synthetic seeds dev, Clemson train split). Criteria: docs/MEDICATION_EVAL_CRITERIA.md v1.

## 1. False Taken (the dangerous error)

- Synthetic, all not-taken scenarios (nominal noise): 1.1% (12/1100; 95% CI 0.6-1.9%)
- Clemson meal + incidental container touch: 1.1% (9/842; 95% CI 0.6-2.0%)
- Clemson meal only (no touch): 0.0% (0/842; 95% CI 0.0-0.5%)
- Known limit, pill to mouth but not swallowed, called taken: 62.0% (62/100; 95% CI 52.2-70.9%) (the camera cannot see swallowing)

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
| take_medicine_syrup | 407 | 71 | 22 | 0 |
| take_medicine_tablet | 346 | 319 | 35 | 0 |
| touch_only | 74 | 395 | 27 | 4 |

Clemson meals (real bite timing):

| Scenario | Taken | Unconfirmed | Missed | Unknown |
|---|---|---|---|---|
| meal_dose | 58 | 784 | 0 | 0 |
| meal_incidental | 9 | 833 | 0 | 0 |
| meal_only | 0 | 0 | 842 | 0 |

Other recall numbers (synthetic, nominal):

- Tablet taken on time -> TAKEN: 61.3% (184/300; 95% CI 55.7-66.7%)
- Syrup from the bottle -> TAKEN: 80.5% (161/200; 95% CI 74.5-85.4%)
- Syrup by spoon -> TAKEN: 84.5% (169/200; 95% CI 78.8-88.9%)
- Syrup by cup -> TAKEN: 77.0% (77/100; 95% CI 67.8-84.2%)
- Late dose -> LATE: 67.0% (67/100; 95% CI 57.3-75.4%); double dose -> DOUBLE_DOSE: 36.0% (36/100; 95% CI 27.3-45.8%)
- Clemson dose inside a meal -> TAKEN: 6.9% (58/842; 95% CI 5.4-8.8%)
- Share of truly taken doses left UNCONFIRMED (synthetic): 32.5% (390/1200; 95% CI 29.9-35.2%)

## 4. Dim light (SYNTHETIC stand-in)

No real low-light footage exists yet. 'Dim' = more missed and confused detections in the simulation, not real dark video.

- False Taken, synthetic dim: 0.6% (7/1100; 95% CI 0.3-1.3%)
- False Taken, Clemson incidental touch, dim noise: 3.0% (25/842; 95% CI 2.0-4.3%)
- Tablet -> TAKEN, dim: 35.0% (105/300; 95% CI 29.8-40.6%)
- Skipped -> MISSED, dim: 100.0% (100/100; 95% CI 96.3-100.0%)
- Clemson dose in meal -> TAKEN, dim: 10.0% (84/842; 95% CI 8.1-12.2%)

## Stress noise (reported, not gated)

- False Taken: 2.0% (22/1100; 95% CI 1.3-3.0%); tablet -> TAKEN: 39.7% (119/300; 95% CI 34.3-45.3%)

## Gates

G1 synthetic (nominal):

| Metric | Value | Threshold | n | Result |
|---|---|---|---|---|
| false_taken | 1.1% | <= 1.0% | 1100 | **FAIL** |
| false_taken (upper 95%) | 1.9% | <= 2.0% | 1100 | PASS |
| taken_recall_tablet | 61.3% | >= 90.0% | 300 | **FAIL** |
| taken_recall_syrup_direct | 80.5% | >= 85.0% | 200 | **FAIL** |
| taken_recall_syrup_spoon | 84.5% | >= 85.0% | 200 | **FAIL** |
| missed_detection | 100.0% | >= 95.0% | 100 | PASS |
| missed_or_unconfirmed | 100.0% | >= 99.0% | 100 | PASS |
| unknown_when_not_visible | 100.0% | >= 95.0% | 100 | PASS |
| double_dose | 36.0% | >= 90.0% | 100 | **FAIL** |
| late | 67.0% | >= 90.0% | 100 | **FAIL** |

G2 Clemson:

| Metric | Value | Threshold | n | Result |
|---|---|---|---|---|
| false_taken_incidental | 1.1% | <= 2.0% | 842 | PASS |
| false_taken_incidental (upper 95%) | 2.0% | <= 4.0% | 842 | PASS |
| taken_recall_meal_dose | 6.9% | >= 80.0% | 842 | **FAIL** |
| meal_dose_missed | 0.0% | <= 0.0% | 842 | PASS |

## Per-scenario outcomes (synthetic, nominal)

| Scenario | Expected | Matches expected | Outcomes |
|---|---|---|---|
| drink_only_no_touch | MISSED | 100.0% (100/100; 95% CI 96.3-100.0%) | {'MISSED': 100} |
| not_swallowed | TAKEN | 62.0% (62/100; 95% CI 52.2-70.9%) | {'TAKEN': 62, 'UNCONFIRMED': 31, 'MISSED': 7} |
| person_leaves_after_touch | UNCONFIRMED | 95.0% (95/100; 95% CI 88.8-97.8%) | {'UNCONFIRMED': 95, 'UNKNOWN': 4, 'MISSED': 1} |
| pill_dropped | UNCONFIRMED | 89.0% (89/100; 95% CI 81.4-93.7%) | {'UNCONFIRMED': 89, 'TAKEN': 4, 'MISSED': 7} |
| skipped_not_visible | UNKNOWN | 100.0% (100/100; 95% CI 96.3-100.0%) | {'UNKNOWN': 100} |
| skipped_visible | MISSED | 100.0% (100/100; 95% CI 96.3-100.0%) | {'MISSED': 100} |
| snack_no_touch | MISSED | 100.0% (100/100; 95% CI 96.3-100.0%) | {'MISSED': 100} |
| syrup_cup | TAKEN | 77.0% (77/100; 95% CI 67.8-84.2%) | {'UNCONFIRMED': 20, 'TAKEN': 77, 'MISSED': 3} |
| syrup_direct | TAKEN | 81.0% (81/100; 95% CI 72.2-87.5%) | {'TAKEN': 81, 'MISSED': 7, 'UNCONFIRMED': 12} |
| syrup_direct_then_water | TAKEN | 80.0% (80/100; 95% CI 71.1-86.7%) | {'TAKEN': 80, 'UNCONFIRMED': 16, 'MISSED': 4} |
| syrup_pour_not_taken | UNCONFIRMED | 85.0% (85/100; 95% CI 76.7-90.7%) | {'UNCONFIRMED': 85, 'MISSED': 7, 'TAKEN': 8} |
| syrup_spoon_one | TAKEN | 81.0% (81/100; 95% CI 72.2-87.5%) | {'TAKEN': 81, 'MISSED': 5, 'UNCONFIRMED': 14} |
| syrup_spoon_two | TAKEN | 88.0% (88/100; 95% CI 80.2-93.0%) | {'TAKEN': 88, 'UNCONFIRMED': 9, 'MISSED': 3} |
| syrup_touch_then_soup | UNCONFIRMED | 97.0% (97/100; 95% CI 91.5-99.0%) | {'UNCONFIRMED': 97, 'MISSED': 3} |
| syrup_water_from_bottle_no_touch | MISSED | 100.0% (100/100; 95% CI 96.3-100.0%) | {'MISSED': 100} |
| tablet_double_dose | DOUBLE_DOSE | 36.0% (36/100; 95% CI 27.3-45.8%) | {'TAKEN': 54, 'DOUBLE_DOSE': 36, 'UNCONFIRMED': 10} |
| tablet_late | LATE | 67.0% (67/100; 95% CI 57.3-75.4%) | {'LATE': 67, 'UNCONFIRMED': 30, 'MISSED': 3} |
| tablet_no_drink | UNCONFIRMED | 89.0% (89/100; 95% CI 81.4-93.7%) | {'UNCONFIRMED': 89, 'TAKEN': 5, 'MISSED': 6} |
| tablet_one_pill | TAKEN | 55.0% (55/100; 95% CI 45.2-64.4%) | {'MISSED': 6, 'TAKEN': 55, 'UNCONFIRMED': 39} |
| tablet_three_pills_one_go | TAKEN | 62.0% (62/100; 95% CI 52.2-70.9%) | {'TAKEN': 62, 'UNCONFIRMED': 35, 'MISSED': 3} |
| tablet_three_pills_separately | TAKEN | 67.0% (67/100; 95% CI 57.3-75.4%) | {'TAKEN': 67, 'UNCONFIRMED': 25, 'MISSED': 8} |
| tablet_with_meal | UNCONFIRMED | 91.0% (91/100; 95% CI 83.8-95.2%) | {'UNCONFIRMED': 91, 'MISSED': 9} |
| touch_only | UNCONFIRMED | 95.0% (95/100; 95% CI 88.8-97.8%) | {'UNCONFIRMED': 95, 'MISSED': 5} |
| touch_then_snack | UNCONFIRMED | 96.0% (96/100; 95% CI 90.2-98.4%) | {'UNCONFIRMED': 96, 'MISSED': 4} |

Run time: 38.2 s.
