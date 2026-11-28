# S.A.G.E. medication-event labelling spec: v0.2 DRAFT (needs group sign-off)

Everyone who labels a medication-adherence clip or draws a container box follows this page. Agree it **before filming**, then re-check it after the pilot (Phase 1). Items marked **PROPOSED** are suggested answers to the open questions; the group accepts or changes each one and records who decided, as with D1 in `LABELLING_SPEC.md`.

**v0.2 (2026-11-28):** syrup added. `take_pill` is now `take_medicine` with `form` and `method` columns; `n_pills` is now `n_doses` (pills or spoonfuls); new container class `syrup_bottle`; column lists now match `src/adherence/data/custom_footage.py`, which checks them, and the templates in `docs/templates/`.

## Why this exists
For the person detector, boxes were drawn for months without a written rule, and the held-out set ended up following different rules in different clips. This spec makes the medication labels follow one rule from the first clip.

## Scope
- **Event labels** (one row per event): `take_medicine`, `eat`, `drink`, `other_hand_to_mouth`.
- **Container boxes** (drawn in CVAT): `pill_bottle`, `blister_pack`, `pill_organizer`, `syrup_bottle` (PROPOSED).
- **Dose windows** (one row per expected dose): used to score missed doses.
- **Sessions** (one row per recording session): who, where, camera, light, train/test.

## Forms and methods (from the medication schedule, never guessed)
| `form` | `method` | What it looks like |
|---|---|---|
| `tablet` | `oral` | touch container → pill(s) to mouth → drink of water |
| `liquid` | `direct` | touch syrup bottle → the same bottle at the mouth → put down (water afterwards optional) |
| `liquid` | `spoon` | touch bottle → pour into a spoon (both hands at the bottle) → spoon to mouth, once per spoonful |
| `liquid` | `cup` | touch bottle → pour into a small measuring cup → cup to mouth |

## Event rules
1. **`take_medicine`** starts at the **first touch of the medicine container** and ends when the **hand leaves the mouth after the last step**: the follow-up drink for tablets, otherwise the last pill, sip or spoonful. If the container touch is out of view, start at the first moment the medicine-taking is visible and tag `occ`.
2. **Several pills or spoonfuls in one go = ONE `take_medicine` event** (PROPOSED). Write the count in `n_doses` (leave blank if you cannot count). The caregiver cares about the dose, and the system must not call a 3-pill dose "repeated, so eating".
3. **The drink after a pill or a syrup is part of `take_medicine`, not a separate `drink` row** (PROPOSED). Set `has_drink = 1`. Decide this by watching the clip, not by counting seconds.
4. **Pill dropped, pill brought to the mouth and not swallowed, syrup poured and not taken**: label `take_medicine` with `completed = 0` and say what happened in `notes` (PROPOSED). These are the most important clips in the set: a system that reports them as taken makes the dangerous error. Do not mark them `unsure` just because the medicine did not go in.
5. **Syrup volume is never labelled.** Neither people nor the camera can measure it from the video. Label the method only.
6. **`eat`** covers a whole run of bites. The run **ends after 60 s with no bite** (PROPOSED). In the Clemson data, 99% of gaps between bites are under 64 s, so 60 s rarely splits one meal in two. One bite on its own is still an `eat` event. Soup or yoghurt with a spoon is `eat`, even though it looks like a syrup spoonful.
7. **`drink`**: a cup, glass or bottle at the mouth that is **not** part of a `take_medicine`. Drinking water from a bottle is `drink`, even though it looks like syrup from the bottle. A drink in the middle of a meal is its own `drink` row, and the `eat` run continues around it (overlap allowed for `drink` inside `eat` only; PROPOSED).
8. **`other_hand_to_mouth`**: the hand reaches the mouth and nothing is eaten or drunk, e.g. wiping the mouth, covering a cough, touching the face.
9. **Container touched, no medicine taken** (moved, dusted, picked up and put down): **no event row**. It is covered by the dose-window sheet (`expected = missed`) and must not be scored as taken.
10. **Partly hidden** (chair back, body turned away, face hidden from the high camera): **label it** if you can still tell what the event is, and tag `occ = partial` or `heavy` (PROPOSED). Use `unsure = 1` only when you cannot tell **which label** it is.
11. **Dim footage**: label on a brightened copy (gamma ~0.5 or CLAHE), never on the raw dark video alone. Set `light = dim`.
12. **Anything you cannot decide**: `unsure = 1` and a note. Unsure events are left out of training. In scoring they are **counted and reported in their own row**, never silently dropped.
13. **Times**: find the event at normal speed, then step frame by frame to set `start_s` and `end_s`. Times are seconds from the start of the clip file, to 0.1 s.

## Event sheet: `labels/events.csv` (one row per event)
`event_id, clip, actor_id, session_id, camera, camera_distance_m, light, start_s, end_s, label, form, method, container, vessel, n_doses, has_drink, completed, occ, unsure, labeller, notes`

| Column | Values |
|---|---|
| `label` | `take_medicine`, `eat`, `drink`, `other_hand_to_mouth` |
| `form`, `method` | only on `take_medicine` rows; see the table above |
| `container` | `pill_bottle`, `blister_pack`, `pill_organizer`, `syrup_bottle`, `none` |
| `vessel` | `cup`, `glass`, `bottle`, `spoon`, `none` (what reached the mouth) |
| `n_doses` | pills or spoonfuls; blank if you cannot count |
| `has_drink`, `completed` | `0`/`1`, required on `take_medicine` rows |
| `occ` | `none`, `partial`, `heavy` |
| `light` | `normal`, `dim` |
| `unsure` | `0`/`1` |

**Tool:** a spreadsheet (Google Sheets or Excel) is enough. Make the columns in the table drop-down lists so typos cannot get in, and export to CSV. Switch to a timeline tool such as ELAN only if setting times in a video player becomes slow or error-prone in the pilot. Our own footage may go in a shared Google Sheet; **Toyota Smarthome labels and frames may not** (its licence forbids sharing).

`camera_distance_m` is the tape-measured distance from the camera to where the person sits to take medicine.

Check a filled sheet with: `python -m src.adherence.data.custom_footage --check`.

## Dose-window sheet: `labels/dose_windows.csv` (one row per expected dose)
`clip, dose_id, window_start_s, window_end_s, form, method, n_expected, expected, notes`

`expected` is one of `taken`, `missed`, `not_completed`, `late`, `double_dose`, `not_visible`. Missed doses have no event to label, so this sheet is the only way to score missed-dose detection. Every scene with a scheduled dose gets a row, including scenes where the actor deliberately skips it.

## Sessions sheet: `sessions.csv` (one row per recording session)
`session_id, date, room, actor_id, camera_id, camera_distance_m, camera_height_m, camera_elevation_deg, light, split, notes`

`split` is `train` or `test`. Decide it on day one. A held-out (`test`) actor must never appear in a `train` session; the check script refuses it.

## Container box rules (CVAT)
1. Classes, numbered from 0 for the separate container model: `0 pill_bottle`, `1 blister_pack`, `2 pill_organizer`, `3 syrup_bottle`. **Do not** add them to `src/detection/sage_classes.py`. That list belongs to the person/fall model. Export as "YOLO 1.1" so `obj.names` lists them in this order.
2. Tightest box around the visible container. It stops at the frame edge. Held in hand: box the container, not the hand.
3. `pill_organizer`: box the whole organizer, even with one lid open.
4. **No box** (not a class yet; add a note): a blister pack still inside its cardboard box, loose pills, spoons, measuring cups, a water bottle.
5. Containers barely move, so use CVAT's interpolation: box the first and last frame of a still stretch and check a few frames in between. Re-box whenever it is picked up.
6. Dark frames: same as person rule 6 (brightened copy, tag `lowlight = 1`). Not identifiable, so `unsure = 1` and no box.
7. Use a CVAT you run on your own computer for **our** footage if possible. Never put Toyota Smarthome frames in any online tool.

Full checklist: `docs/MEDICATION_CVAT_CHECKLIST.md`.

## Two-labeller check (Phase 3, step 2)
Two people label the same 20 events without talking. Pass (PROPOSED):
- same `label` on at least 18 of 20 events, and
- `start_s` and `end_s` within 1 s of each other on at least 18 of 20.

On a fail, write the reason for each disagreement into this spec, bump the version, and repeat on 20 new events.

## Still to decide
- [ ] Rules 2, 3, 4, 10: accept the PROPOSED answers or change them.
- [ ] Rule 6: is 60 s right for our actors' snacking? Check in the pilot.
- [ ] Rule 7: may a `drink` row overlap an `eat` row, or does a drink split the meal?
- [ ] `syrup_bottle` as a container class (v0.2).
- [ ] Two-labeller pass thresholds (18/20, 1 s).
- [ ] Measure the real camera distance, height and angle; enter them in `sessions.csv` and `configs/adherence.yaml`.

## Container size in pixels (estimate)
High corner camera, about 69° horizontal field of view, landscape 1920×1080. A pill bottle is about 4 × 7 cm.

| Distance | In the 1080p frame | Whole frame resized to 640 | Whole frame resized to 1280 |
|---|---|---|---|
| 3 m | ~18 × 32 px | ~6 × 11 px | ~12 × 21 px |
| 4 m | ~14 × 24 px | ~5 × 8 px | ~9 × 16 px |
| 5 m | ~11 × 19 px | ~4 × 6 px | ~7 × 13 px |

At 3–5 m a bottle is only a few pixels wide in a shrunk frame, so the container model crops the full-resolution area around the hands and the medication spot (`src/adherence/container_detector.py`). Draw boxes on the full-resolution video.

## Evidence behind the numbers
Clemson Cafeteria train split (217 participants, wrist-sensor bite labels; see `CLEMSON_CAFETERIA_DATASET.md`):
- Gap between consecutive bites or drinks: median 11.1 s, 95th percentile 35 s, 99th percentile 64 s.
- With a 60 s cut-off, 10% of eating runs are a single bite; 34% have 3 or fewer contacts in their first 60 s. **Counting contacts alone cannot tell an early meal from a 2–3-pill dose**, so the container touch is the main evidence.
- A drink follows a bite after a median of 15 s, so "drink within T s" also happens during meals and does not prove a pill on its own.
- Proxy evaluation (results/medication_adherence/tuning_dev.md): with the meal guard off, a dose taken in the middle of a meal is recognised 75% of the time but an incidental touch during a meal is called "taken" 23% of the time. Mid-meal doses therefore go to the VLM / caregiver.
