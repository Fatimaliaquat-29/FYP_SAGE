# Medication filming protocol: high corner camera (Phase 1 pilot, Phase 2 full)

For the group members who film. Labelling rules: `MEDICATION_LABELLING_SPEC.md`. Pass/fail rules: `MEDICATION_EVAL_CRITERIA.md`.

## 1. Camera set-up (same for every session)
- **Mount high in a corner**, looking down and across the room, like the final edge device: about 2.2–2.6 m up, tilted down 30–45°. Fix it to the wall or a tall stand. **Never hand-held** (see `recording_camera_placement.md`).
- **The pill-taking seat 3–5 m from the camera**, nearer 3 m where the room allows: at 5 m a pill bottle is only ~11 px wide.
- **1080p (1920×1080), landscape, 30 fps.** Not 4K (files too large), not portrait (rotation trouble, see `src/detection/footage_rotation.py`). Same phone model for all sessions if possible.
- **Measure and write down** in `sessions.csv`: camera height (m), distance to the seat (tape measure, m), tilt angle (phone level app, degrees).
- **Medication zone:** at the start of each session, film 5 s of the empty table/nightstand with the medicines in their usual place. This frame is used to mark the zone rectangle (`configs/adherence.yaml` → `zone.rect`).
- The person's **face and both hands must be in view** when seated. Check on the phone screen before recording. Nothing between the camera and the seat (no chair back, lamp or shelf edge in front).

## 2. Lighting
Film every scene list in **normal light** (room lights on, curtains open) and a subset in **dim light** (one lamp, curtains closed, roughly evening level). Write `light = normal|dim` in `sessions.csv`. Never film into a window.

## 3. People
- At least **6 actors**, more if possible. Mix of left- and right-handed, glasses / no glasses.
- **Decide the held-out actors on day one**: at least 2 actors are `test` only. They are filmed in their own sessions and never appear in a `train` session. Write it in `sessions.csv` before filming starts.
- Every actor signs the group's consent form. Clips stay on the group's local disks (git-ignored `datasets/`), never on public cloud links.

## 4. Phase 1 pilot (one room, one day)
About **20 pill-taking, 20 drinking and 20 snacking events**, plus 5 skipped doses, all in normal light and one room. Then:
1. Run the whole chain on them (Phase 0 gate script, monitor, sequence rule).
2. Label them with the spec; two people label the same 20 events.
3. Fix the labelling rules and thresholds **before** the full session. Write what changed in the spec.

## 5. Phase 2 shot list
Each line is one clip of 1–3 minutes. The actor starts seated or walking in, and does the action at a random moment, not at second 0. Film each scene **at least 3 times per actor**, in normal light; scenes marked (D) also in dim light.

**Taking medicine** (one `take_medicine` event + a dose window with `expected = taken`)
1. (D) 1 tablet from a pill bottle, then a glass of water
2. (D) 2–3 tablets in one go from a weekly pill organizer, then water
3. 2–3 tablets one at a time, then water
4. Tablet from a blister pack, then water
5. (D) Syrup straight from the bottle (`liquid/direct`)
6. Syrup straight from the bottle, then water
7. (D) Syrup with a spoon, 1 spoonful (`liquid/spoon`)
8. Syrup with a spoon, 2 spoonfuls
9. Syrup with a measuring cup (`liquid/cup`)
10. Tablet taken during a meal (eating before and after)
11. Dose taken late (well after the agreed "due" time; note the time)
12. Two doses in one window (double dose)

**Not taking medicine, on purpose** (these test the dangerous error; dose window `expected = missed` or `not_completed`)
13. (D) Skipped dose: the person sits nearby, never touches the medicine
14. (D) Container moved or dusted, nothing taken
15. Pill dropped on the floor, then water drunk anyway (`completed = 0`)
16. Pill brought to the mouth and taken out again (`completed = 0`; the camera is not expected to catch this, it is recorded to measure it)
17. Syrup poured into the spoon, then put down untaken (`completed = 0`)
18. Person picks up the medicine and leaves the room with it
19. Person not in the room for the whole window (`expected = not_visible`)

**Look-alikes** (no medicine at all)
20. (D) Drinking water from a glass
21. (D) Drinking water from a bottle (looks like syrup from the bottle)
22. Snacking: biscuits or nuts, a run of bites
23. Soup or yoghurt with a spoon (looks like syrup by spoon)
24. Touching the face, wiping the mouth, coughing into the hand

**Hard views**
25. Scenes 1, 5 and 13 with the body turned away (side-on to the camera)
26. Scenes 1 and 13 partly hidden by a chair back

## 6. After each session
- Copy the clips to `datasets/sage_medication/clips/<session_id>/`; name them `<session_id>_<scene number>_<take>.mp4`.
- Fill `sessions.csv` the same day (distance, height, angle, light, split).
- Do not edit or trim clips. Label times are seconds from the start of the original file.
- Run `python -m src.adherence.data.custom_footage --check` once labels exist.
