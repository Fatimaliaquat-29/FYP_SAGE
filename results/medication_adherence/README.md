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

## VLM step (added after merging the VLM and dashboard branches)

**MOCK VLM + SYNTHETIC SEQUENCES: NOT evidence of real VLM accuracy.** Files: `vlm_mock_eval.md/.json`
(settings compared on dev, picked one run once on test), `fall_latency_benchmark.md/.json`.

| Picked on dev, run once on test (med-v2, 8 frames, upper-body crop) | Rules only | Rules + mock VLM |
|---|---|---|
| False Taken (not-taken doses) | 1.1% (12/1100; CI 0.6-1.9%) | 2.7% (30/1100; CI 1.9-3.9%) |
| Caregiver burden (Unconfirmed/day, 3 doses/day, assumed day mix) | 1.22 (CI 1.13-1.31) | 0.78 (CI 0.70-0.87) |
| Taken recall, all taken doses | 59.7% | 71.7% |
| Added time to a reviewed dose's final outcome (mock) | – | p50 3.9 s, p95 9.2 s |

- **The agreed policy raises false Taken unless the real VLM almost never says a wrong YES.** The extra
  false Taken comes from *rules UNCONFIRMED + VLM YES + touch seen -> TAKEN*. Roughly, added false Taken =
  (share of not-taken doses reaching the VLM as UNCONFIRMED with a touch) x (VLM false-YES rate); keeping it
  under 1% needs a false-YES rate of about 1%. The mock (v2 profile) has 5%. What-if, information only: with
  that row set to UNCONFIRMED, false Taken after = 0.0% on dev but burden rises to 1.20/day.
- Crop matters most on the mock: shrinking the whole 1080p frame to 512 px leaves the face/hand region about
  6 px; the upper-body/zone crop keeps it about 20 px (geometry + an ASSUMED pixel curve). 8 frames beat 4
  because frames are 1 per second and the pill moment lasts 1-2 s (real timing arithmetic).
- Plumbing (real worker + client + strict parser + local fake server, no model): about 17 ms per review.
- Fall detection is not slowed: fall step 0.530 ms alone vs 0.512 ms with the monitor + a busy VLM worker
  (team clip, 3 rounds; difference is noise). Also guarded by `tests/test_adherence_isolation.py`.
- No real llama-server smoke test yet. Tried 2026-11-29 on the dev laptop: Windows Smart App Control (enforce
  mode) blocks `llama-server.exe` from loading its DLLs (exit 0xC0E90002, Code Integrity events 3033/3077), and
  the laptop has no NVIDIA GPU. Decision: run it on the team's NVIDIA laptop with
  `src/adherence/eval/vlm_smoke.py` (checked here against the fake server only: all 6 checks pass):
  ```
  python vlm_eval/llama_server.py start      # first start downloads Qwen3-VL-4B Q4_K_M (~3.3 GB)
  python -m src.adherence.eval.vlm_smoke --video "Testing/Hussain Testing 7-23-26/normal.mp4" --video "Testing/Hussain Testing 7-23-26/old.mp4" --truth not_taken
  python vlm_eval/llama_server.py stop
  ```
  It writes `vlm_smoke_<date>.md/.json` here (text answers and timings only, no images). Team clips contain no
  medicine, so any YES is a wrong YES; a few clips are a smoke signal, not an accuracy measurement.

## Team clips: false-Taken check on real people (2026-11-29)

**Real people, NO medication events: false Taken only, never recall.** Dose windows, medicine spots and dose
forms are made up (`configs/adherence_team_clips.yaml`, split written before any result). Files:
`team_clips_<tag>.md/.json`, categories for checking in `team_clips_categories.csv`.

| Run | Clips | Windows | False Taken | Fall clips with a Taken |
|---|---|---|---|---|
| dev v0 (settings as before) | 83 | 996 | 4 (0.4%, CI 0.1-0.8%) | 3 |
| dev, posture guard 60° | 83 | 996 | 2 | 1 |
| dev, bottle contact ≥ 1.0 s | 83 | 996 | 2 | 1 |
| dev, both (now the defaults) | 83 | 996 | 1 (Deep_Bend) | 0 |
| **held-out, once, final settings** | 33 | 396 | **0** (Wilson 0-1.0%) | 0 |

Synthetic dev cost of the bottle minimum: syrup-from-bottle recall 83.0% → 78.5% (`eval_dev_v2_*`). Pill-path
check (off, design only): `team_clips_dev_pill_path.*`, `eval_dev_v3_*` (assumed hand paths). Live hook latency:
`medication_live_latency.md` (43.0 vs 42.9 ms per frame). Toyota: harness ready, no data yet
(`docs/MEDICATION_COMMANDS.md`, section "Toyota Smarthome on arrival").
