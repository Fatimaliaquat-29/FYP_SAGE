# Posture review: wrong sitting/standing labels, and ghost skeletons (2026-11-13)

**PROVISIONAL.** Measured on the team's 64 ground-truth clips (Testing/, 13,796 scored frames) and the 6 empty-room clips
(yolo_testing/Reserved/Empty, 4,101 frames). The rule's thresholds were chosen on these same clips, so the gains below
are in-sample. They still need confirming on new footage.

## 1. Short answer

- **Sitting shown as standing (the problem seen in the demo):** fixed for most frames by a new "knee level" rule.
  Sitting frames labelled Standing went from **610 to 211**, and sitting recall from **44% to 68%**. Fall detection is
  unchanged: 18 of 32 falls caught and 7 of 32 no-fall clips with a false alarm, both before and after; no clip's fall
  result changed. The rule is on in the dashboard and off by default elsewhere (`ENABLE_KNEE_LEVEL_RULE`).
- **Ghost skeletons on the sofa/chair:** MediaPipe draws a skeleton in **140 of 4,101 empty-room frames**, and the
  heuristic turns them into **519 fall-flagged frames and 5 fall alerts** in two empty rooms. The YOLO person check the
  dashboard already uses removes **all 5 alerts and all 140 skeletons**. The realtime view now also stops drawing a
  skeleton that has no person box behind it (before, it drew the skeleton with a "pose ignored" note).
- **MediaPipe's own confidence settings are not a free fix.** At 0.7 they remove every ghost, but they also lose real
  people, mostly people lying down (lying frames read as "Unknown": 260 → 855–948). Not adopted.

## 2. Why sitting was read as standing

The heuristic decides Standing/Sitting from the knee and hip angles, and when it cannot (ankles or a knee hidden) it
falls back to rules that were measured to be unreliable. Each frame's rule was checked against the ground truth:

| rule that decided the frame | frames | correct |
|---|---|---|
| torso tilted past 45° (Lying) | 3,588 | 96% |
| knee and hip angles (Standing) | 3,265 | 92% |
| **trunk upright, legs hidden → "Standing"** | 2,621 | **66%** |
| **body shorter than when standing → "Sitting"** | 1,438 | **28%** |
| knee or hip angle bent (Sitting) | 488 | 50% |
| trunk tilted, legs hidden → "Sitting" | 442 | 29% |

506 of the 610 "sitting shown as standing" frames came from the third row: the legs were not clearly visible, the
trunk was upright, so the person was called Standing. The fourth row is a fallback that compares the current body
height with the tallest height seen; it is wrong 72% of the time.

The 2D knee angle is also a weak signal from the front: a seated person facing the camera has their thigh pointing at
the lens, so the knee looks almost straight in the image.

## 3. The fix: knee level

`knee_drop` = how far the visible knee(s) are below the hips in the image, divided by the torso length. It needs the
hips and **one** visible knee (no ankle, no second knee). Standing, the thigh hangs down (knee about 0.7 torso lengths
below the hip); seated, the thigh is roughly level, whichever way the person faces.

How well single measurements separate sitting from standing (upright trunk, 4,544 frames, best threshold each):

| measurement | frames where it exists | balanced accuracy |
|---|---|---|
| 2D knee angle (current primary rule) | 2,053 | 85% |
| 2D hip angle | 2,689 | 95% |
| **knee_drop (new)** | **3,653** | **96%** (threshold 0.55) |
| MediaPipe 3D thigh angle (not used yet, see section 6) | 4,544 | 97% |

Rule (`src/posture/pipeline_utils.py`, all behind `ENABLE_KNEE_LEVEL_RULE`):
- trunk upright and `knee_drop <= 0.45` → **Sitting**, before the "legs hidden → Standing" rule;
- `knee_drop >= 0.55` → **Standing** instead of the unreliable body-height fallback, but only if the body is at least
  0.75 of this person's standing height. Without that check, someone lying with their feet towards the camera (knees
  "below" the hips in the image) was read as Standing: 547 → 966 frames; with it, 440.

Posture results, same 64 clips, MediaPipe defaults:

| | before | after |
|---|---|---|
| overall accuracy | 71.9% | **73.8%** |
| Standing recall | 83.5% | 81.2% |
| Sitting recall | 44.3% | **68.1%** |
| Lying recall | 67.9% | 68.0% |
| sitting shown as standing | 610 | **211** |
| lying shown as standing | 547 | **440** |
| lying shown as sitting | 970 | 1,067 |
| falls caught / no-fall clips with an alarm | 18/32, 7/32 | 18/32, 7/32 |

Biggest gains: Fast_Sit 0 → 65%, SitFast_GetupFast 34 → 94%, Sit_1 and Sit_2 66 → 100%, Bed_lie 39 → 69%.
Worse: S0722_newTest 79 → 73% (but its ground truth marks a person sitting in a chair as Standing, e.g. frame 1242:
checked by eye) and Other_occluded_crouch 60 → 58%.

Standing recall drops 2 points almost entirely because of S0722_newTest. Without that clip, Standing recall goes up
(87.4% → 88.3%).

## 4. Ghost skeletons

| | empty-room frames | with a skeleton | fall-flagged frames | fall alerts |
|---|---|---|---|---|
| MediaPipe defaults, no person check | 4,101 | 140 | 519 | 5 |
| MediaPipe confidence 0.7 (detection + presence) | 4,101 | 0 | 0 | 0 |
| MediaPipe detection confidence 0.7 only | 4,101 | 0 | 0 | 0 |
| **defaults + the dashboard's YOLO person check** | 4,101 | **0 drawn** | **0 counted** | **0** |

The DCOS detector found no person in any of the 4,101 empty frames (conf 0.4), which is what makes the person check
work. The two 0.7 settings fail on real people instead:

| setting (64 labelled clips) | posture accuracy | lying frames "Unknown" | falls caught | no-fall alarms |
|---|---|---|---|---|
| defaults | 71.9% | 260 | 18/32 | 7/32 |
| confidence 0.7 | 68.4% | 948 | 19/32 | 8/32 |
| detection confidence 0.7 only | 70.2% | 855 | not scored separately | |

## 5. Changed files

- `src/posture/pipeline_utils.py`: `knee_drop` measured every frame (stored in the row), the rule and its constants
  (`ENABLE_KNEE_LEVEL_RULE = False`, `KNEE_DROP_SITTING_MAX = 0.45`, `KNEE_DROP_STANDING_MIN = 0.55`,
  `KNEE_STANDING_MIN_HEIGHT = 0.75`). With the flag off, behaviour is identical to before (repo tests: 16 passed).
- `dashboard/sage_dashboard/demo_service.py`: turns the rule on; does not draw a skeleton the person check rejected.
  Dashboard tests: 521 passed.

## 6. Not done / next

- **3D thigh angle.** MediaPipe's 3D landmarks separate sitting from standing even better (97%), and they exist when
  the knee is hidden (98% sitting / 94% standing at 35° on the 891 frames with no visible knee). The heuristic does
  not receive 3D landmarks today; adding them is a bigger change and should be its own step.
- **Lying shown as sitting** (about 1,000 frames) is now the largest remaining posture error, mostly people lying on a
  sofa or bed seen from the side or feet-first.
- **S0722_newTest's ground truth** should be re-checked (sitting labelled as standing).
- Confirm on footage that was not used here.

## Files

`harness.py` (replays cached keypoints through the unchanged scorer), `analyse.py`, `sep.py`, `feat2d.py`, `feat3d.py`
(measurements), `extract.py` (keypoints in each setting; `cache_x/`), `ghost.py`, `ghost_dashboard.py`,
`try_flags.py`, `knee_rule_results.json`, `ghost_results.json`, `ghost_dashboard_results.json`.
