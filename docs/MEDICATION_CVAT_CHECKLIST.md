# CVAT checklist: medicine-container boxes

Use with `MEDICATION_LABELLING_SPEC.md` (box rules). Tick every line for each task.

## Before you start (once per task)
- [ ] Our own footage only. **Never upload Toyota Smarthome frames** to CVAT or any other online tool (licence).
- [ ] CVAT runs on your own computer (`docker compose up`), or the team agreed in writing to use cvat.ai for our footage.
- [ ] Labels created in this exact order: `pill_bottle`, `blister_pack`, `pill_organizer`, `syrup_bottle`.
- [ ] The task holds clips from ONE split (train or test). Check `sessions.csv`; never mix held-out sessions into a train task.
- [ ] Task name = `<session_id>_<clip>` so boxes can be traced back.
- [ ] Dim clips: open the brightened copy (gamma ~0.5 or CLAHE) for labelling; boxes keep the same coordinates.

## While labelling
- [ ] Tightest box around the **visible** container; stops at the frame edge.
- [ ] Held in hand: box the container, not the hand.
- [ ] `pill_organizer`: the whole organizer, even with a lid open.
- [ ] No box for: a blister pack inside its cardboard box, loose pills, spoons, measuring cups, water bottles. Add a note instead.
- [ ] Use **track** mode with interpolation: keyframe at the start and end of every still stretch, and a new keyframe whenever the container is picked up or put down.
- [ ] Scrub through the interpolated frames: fix any box that has drifted off the container.
- [ ] Container fully hidden (behind the hand, out of frame): mark the track **outside** for those frames; do not guess a box.
- [ ] Cannot tell what it is: attribute `unsure = 1`, no class guess.
- [ ] Dark frames you labelled on the brightened copy: attribute `lowlight = 1`.

## Before export
- [ ] Every track has a class from the four above (no default "object" label).
- [ ] Spot-check 10 random frames per clip.
- [ ] Export format **"YOLO 1.1"**; unzip to `datasets/sage_medication/labels/container_boxes/`.
- [ ] Run `python -m src.adherence.data.custom_footage --check`. `obj.names` must list the classes in the order above.

## Two-labeller check (first 20 events)
- [ ] Two people box the same clip without talking.
- [ ] Compare: same class on each container, boxes overlapping (IoU ≥ 0.5) on at least 90% of sampled frames (PROPOSED).
- [ ] Write every disagreement and its fix into the spec, then continue.
