# Medication adherence proxy evaluation (test_final)

**PROXY DATA. Not evidence of real medication-detection accuracy.** Synthetic event sequences and Clemson wrist-sensor timing test the sequence logic only; real accuracy needs Toyota Smarthome and our own labelled footage.

Split: **test** (synthetic seeds test, Clemson test split). Criteria: docs/MEDICATION_EVAL_CRITERIA.md v1.

## 1. False Taken (the dangerous error)

- Synthetic, all not-taken scenarios (nominal noise): 1.1% (12/1100; 95% CI 0.6-1.9%)
- Clemson meal + incidental container touch: 0.0% (0/194; 95% CI 0.0-1.9%)
- Clemson meal only (no touch): 0.0% (0/194; 95% CI 0.0-1.9%)
- Known limit, pill to mouth but not swallowed, called taken: 56.0% (56/100; 95% CI 46.2-65.3%) (the camera cannot see swallowing)

## 2. Missed-dose detection

- Skipped dose, person visible -> MISSED: 100.0% (100/100; 95% CI 96.3-100.0%)
- Skipped dose, person visible -> MISSED or UNCONFIRMED: 100.0% (100/100; 95% CI 96.3-100.0%)
- Person not visible -> UNKNOWN: 100.0% (100/100; 95% CI 96.3-100.0%); never MISSED: 100.0% (100/100; 95% CI 96.3-100.0%)

## 3. Pill / eating / drinking confusion

Synthetic scenarios grouped by what really happened (nominal noise):

| Truth | Taken | Unconfirmed | Missed | Unknown |
|---|---|---|---|---|
| drink | 0 | 0 | 200 | 0 |
| eat | 1 | 190 | 109 | 0 |
| none | 0 | 0 | 100 | 100 |
| take_medicine_syrup | 401 | 75 | 24 | 0 |
| take_medicine_tablet | 315 | 350 | 35 | 0 |
| touch_only | 67 | 410 | 22 | 1 |

Clemson meals (real bite timing):

| Scenario | Taken | Unconfirmed | Missed | Unknown |
|---|---|---|---|---|
| meal_dose | 15 | 179 | 0 | 0 |
| meal_incidental | 0 | 194 | 0 | 0 |
| meal_only | 0 | 0 | 194 | 0 |

Other recall numbers (synthetic, nominal):

- Tablet taken on time -> TAKEN: 56.7% (170/300; 95% CI 51.0-62.2%)
- Syrup from the bottle -> TAKEN: 80.0% (160/200; 95% CI 73.9-85.0%)
- Syrup by spoon -> TAKEN: 86.0% (172/200; 95% CI 80.5-90.1%)
- Syrup by cup -> TAKEN: 69.0% (69/100; 95% CI 59.4-77.2%)
- Late dose -> LATE: 62.0% (62/100; 95% CI 52.2-70.9%); double dose -> DOUBLE_DOSE: 34.0% (34/100; 95% CI 25.5-43.7%)
- Clemson dose inside a meal -> TAKEN: 7.7% (15/194; 95% CI 4.7-12.4%)
- Share of truly taken doses left UNCONFIRMED (synthetic): 35.4% (425/1200; 95% CI 32.8-38.2%)

## 4. Dim light (SYNTHETIC stand-in)

No real low-light footage exists yet. 'Dim' = more missed and confused detections in the simulation, not real dark video.

- False Taken, synthetic dim: 1.5% (17/1100; 95% CI 1.0-2.5%)
- False Taken, Clemson incidental touch, dim noise: 1.0% (2/194; 95% CI 0.3-3.7%)
- Tablet -> TAKEN, dim: 33.7% (101/300; 95% CI 28.6-39.2%)
- Skipped -> MISSED, dim: 100.0% (100/100; 95% CI 96.3-100.0%)
- Clemson dose in meal -> TAKEN, dim: 7.7% (15/194; 95% CI 4.7-12.4%)

## Stress noise (reported, not gated)

- False Taken: 1.3% (14/1100; 95% CI 0.8-2.1%); tablet -> TAKEN: 45.3% (136/300; 95% CI 39.8-51.0%)

## Gates

G1 synthetic (nominal):

| Metric | Value | Threshold | n | Result |
|---|---|---|---|---|
| false_taken | 1.1% | <= 1.0% | 1100 | **FAIL** |
| false_taken (upper 95%) | 1.9% | <= 2.0% | 1100 | PASS |
| taken_recall_tablet | 56.7% | >= 90.0% | 300 | **FAIL** |
| taken_recall_syrup_direct | 80.0% | >= 85.0% | 200 | **FAIL** |
| taken_recall_syrup_spoon | 86.0% | >= 85.0% | 200 | PASS |
| missed_detection | 100.0% | >= 95.0% | 100 | PASS |
| missed_or_unconfirmed | 100.0% | >= 99.0% | 100 | PASS |
| unknown_when_not_visible | 100.0% | >= 95.0% | 100 | PASS |
| double_dose | 34.0% | >= 90.0% | 100 | **FAIL** |
| late | 62.0% | >= 90.0% | 100 | **FAIL** |

G2 Clemson:

| Metric | Value | Threshold | n | Result |
|---|---|---|---|---|
| false_taken_incidental | 0.0% | <= 2.0% | 194 | PASS |
| false_taken_incidental (upper 95%) | 1.9% | <= 4.0% | 194 | PASS |
| taken_recall_meal_dose | 7.7% | >= 80.0% | 194 | **FAIL** |
| meal_dose_missed | 0.0% | <= 0.0% | 194 | PASS |

## Per-scenario outcomes (synthetic, nominal)

| Scenario | Expected | Matches expected | Outcomes |
|---|---|---|---|
| drink_only_no_touch | MISSED | 100.0% (100/100; 95% CI 96.3-100.0%) | {'MISSED': 100} |
| not_swallowed | TAKEN | 56.0% (56/100; 95% CI 46.2-65.3%) | {'TAKEN': 56, 'UNCONFIRMED': 41, 'MISSED': 3} |
| person_leaves_after_touch | UNCONFIRMED | 96.0% (96/100; 95% CI 90.2-98.4%) | {'UNCONFIRMED': 96, 'MISSED': 3, 'UNKNOWN': 1} |
| pill_dropped | UNCONFIRMED | 87.0% (87/100; 95% CI 79.0-92.2%) | {'UNCONFIRMED': 87, 'MISSED': 6, 'TAKEN': 7} |
| skipped_not_visible | UNKNOWN | 100.0% (100/100; 95% CI 96.3-100.0%) | {'UNKNOWN': 100} |
| skipped_visible | MISSED | 100.0% (100/100; 95% CI 96.3-100.0%) | {'MISSED': 100} |
| snack_no_touch | MISSED | 100.0% (100/100; 95% CI 96.3-100.0%) | {'MISSED': 100} |
| syrup_cup | TAKEN | 69.0% (69/100; 95% CI 59.4-77.2%) | {'TAKEN': 69, 'MISSED': 4, 'UNCONFIRMED': 27} |
| syrup_direct | TAKEN | 84.0% (84/100; 95% CI 75.6-89.9%) | {'TAKEN': 84, 'UNCONFIRMED': 12, 'MISSED': 4} |
| syrup_direct_then_water | TAKEN | 76.0% (76/100; 95% CI 66.8-83.3%) | {'TAKEN': 76, 'UNCONFIRMED': 14, 'MISSED': 10} |
| syrup_pour_not_taken | UNCONFIRMED | 93.0% (93/100; 95% CI 86.3-96.6%) | {'UNCONFIRMED': 93, 'TAKEN': 3, 'MISSED': 4} |
| syrup_spoon_one | TAKEN | 79.0% (79/100; 95% CI 70.0-85.8%) | {'TAKEN': 79, 'UNCONFIRMED': 18, 'MISSED': 3} |
| syrup_spoon_two | TAKEN | 93.0% (93/100; 95% CI 86.3-96.6%) | {'UNCONFIRMED': 4, 'TAKEN': 93, 'MISSED': 3} |
| syrup_touch_then_soup | UNCONFIRMED | 95.0% (95/100; 95% CI 88.8-97.8%) | {'UNCONFIRMED': 95, 'MISSED': 5} |
| syrup_water_from_bottle_no_touch | MISSED | 100.0% (100/100; 95% CI 96.3-100.0%) | {'MISSED': 100} |
| tablet_double_dose | DOUBLE_DOSE | 34.0% (34/100; 95% CI 25.5-43.7%) | {'TAKEN': 48, 'UNCONFIRMED': 17, 'DOUBLE_DOSE': 34, 'MISSED': 1} |
| tablet_late | LATE | 62.0% (62/100; 95% CI 52.2-70.9%) | {'LATE': 62, 'UNCONFIRMED': 32, 'MISSED': 6} |
| tablet_no_drink | UNCONFIRMED | 97.0% (97/100; 95% CI 91.5-99.0%) | {'UNCONFIRMED': 97, 'TAKEN': 1, 'MISSED': 2} |
| tablet_one_pill | TAKEN | 56.0% (56/100; 95% CI 46.2-65.3%) | {'TAKEN': 56, 'UNCONFIRMED': 36, 'MISSED': 8} |
| tablet_three_pills_one_go | TAKEN | 49.0% (49/100; 95% CI 39.4-58.7%) | {'MISSED': 8, 'UNCONFIRMED': 43, 'TAKEN': 49} |
| tablet_three_pills_separately | TAKEN | 65.0% (65/100; 95% CI 55.3-73.6%) | {'TAKEN': 65, 'UNCONFIRMED': 32, 'MISSED': 3} |
| tablet_with_meal | UNCONFIRMED | 93.0% (93/100; 95% CI 86.3-96.6%) | {'UNCONFIRMED': 93, 'MISSED': 7} |
| touch_only | UNCONFIRMED | 93.0% (93/100; 95% CI 86.3-96.6%) | {'UNCONFIRMED': 93, 'MISSED': 6, 'TAKEN': 1} |
| touch_then_snack | UNCONFIRMED | 95.0% (95/100; 95% CI 88.8-97.8%) | {'UNCONFIRMED': 95, 'MISSED': 4, 'TAKEN': 1} |

Run time: 124.3 s.
