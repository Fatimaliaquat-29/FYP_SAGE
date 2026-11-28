# Threshold tuning on DEV data (synthetic dev seeds + Clemson train)

PROXY DATA. Selection: v1 false-Taken gates must hold on dev; then highest mean recall.

108 settings tried, 32 meet the false-Taken gates.

| # | meets FT | mean recall | synth FT | Clemson FT | tablet | syrup direct | syrup spoon | Clemson dose in meal | settings |
|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | 0.595 | 0.5% | 1.7% | 62.0% | 81.0% | 88.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 30.0, 'sequence.extra_contacts_allowed': 1, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 60.0, 'sequence.pour_to_mouth_max_s': 20.0} |
| 2 | yes | 0.595 | 0.5% | 1.7% | 62.0% | 81.0% | 88.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 30.0, 'sequence.extra_contacts_allowed': 1, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 90.0, 'sequence.pour_to_mouth_max_s': 20.0} |
| 3 | yes | 0.590 | 0.4% | 1.7% | 62.0% | 81.0% | 86.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 30.0, 'sequence.extra_contacts_allowed': 1, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 60.0, 'sequence.pour_to_mouth_max_s': 10.0} |
| 4 | yes | 0.590 | 0.4% | 1.7% | 62.0% | 81.0% | 86.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 30.0, 'sequence.extra_contacts_allowed': 1, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 90.0, 'sequence.pour_to_mouth_max_s': 10.0} |
| 5 | yes | 0.585 | 0.4% | 1.4% | 62.0% | 81.0% | 84.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 15.0, 'sequence.extra_contacts_allowed': 1, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 60.0, 'sequence.pour_to_mouth_max_s': 20.0} |
| 6 | yes | 0.585 | 0.4% | 1.4% | 62.0% | 81.0% | 84.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 15.0, 'sequence.extra_contacts_allowed': 1, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 90.0, 'sequence.pour_to_mouth_max_s': 20.0} |
| 7 | yes | 0.585 | 0.4% | 1.7% | 62.0% | 81.0% | 84.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 15.0, 'sequence.extra_contacts_allowed': 2, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 60.0, 'sequence.pour_to_mouth_max_s': 20.0} |
| 8 | yes | 0.585 | 0.4% | 1.7% | 62.0% | 81.0% | 84.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 15.0, 'sequence.extra_contacts_allowed': 2, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 90.0, 'sequence.pour_to_mouth_max_s': 20.0} |
| 9 | yes | 0.585 | 0.5% | 1.4% | 62.0% | 81.0% | 84.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 20.0, 'sequence.extra_contacts_allowed': 1, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 60.0, 'sequence.pour_to_mouth_max_s': 20.0} |
| 10 | yes | 0.585 | 0.5% | 1.4% | 62.0% | 81.0% | 84.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 20.0, 'sequence.extra_contacts_allowed': 1, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 90.0, 'sequence.pour_to_mouth_max_s': 20.0} |
| 11 | yes | 0.585 | 0.5% | 1.7% | 62.0% | 81.0% | 84.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 20.0, 'sequence.extra_contacts_allowed': 2, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 60.0, 'sequence.pour_to_mouth_max_s': 20.0} |
| 12 | yes | 0.585 | 0.5% | 1.7% | 62.0% | 81.0% | 84.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 20.0, 'sequence.extra_contacts_allowed': 2, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 90.0, 'sequence.pour_to_mouth_max_s': 20.0} |
| 13 | yes | 0.580 | 0.2% | 1.4% | 62.0% | 81.0% | 82.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 15.0, 'sequence.extra_contacts_allowed': 1, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 60.0, 'sequence.pour_to_mouth_max_s': 10.0} |
| 14 | yes | 0.580 | 0.2% | 1.4% | 62.0% | 81.0% | 82.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 15.0, 'sequence.extra_contacts_allowed': 1, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 90.0, 'sequence.pour_to_mouth_max_s': 10.0} |
| 15 | yes | 0.580 | 0.2% | 1.7% | 62.0% | 81.0% | 82.0% | 6.9% | {'sequence.touch_to_first_mouth_max_s': 15.0, 'sequence.extra_contacts_allowed': 2, 'sequence.meal_guard_enabled': True, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 60.0, 'sequence.pour_to_mouth_max_s': 10.0} |

Best Clemson dose-in-meal recall with the meal guard OFF (any false Taken):

- recall 75.3%, Clemson false Taken 23.0%, synthetic false Taken 2.2% -- settings {'sequence.touch_to_first_mouth_max_s': 30.0, 'sequence.extra_contacts_allowed': 2, 'sequence.meal_guard_enabled': False, 'sequence.meal_min_contacts': 2, 'sequence.drink_within_s': 90.0, 'sequence.pour_to_mouth_max_s': 20.0}
