# Phase 7 DECISION RULE (written 2026-11-13 00:25, before any phase-7 training run started)

**PROVISIONAL:** held-out labels follow no consistent written convention (docs/LABELLING_SPEC.md v0.1 draft).

**Baseline = DCOS** from phase 6 (benchmarks/phase6_sweep/runs/DCOS/weights/best.pt = models/yolov8n_sage_v8_dcos.pt:
sage_v8_fixclips data, YOLOv8n from COCO weights, 30 epochs, batch 16, AdamW lr0 0.000588 momentum 0.9, cosine
schedule to lrf 0.01, warmup 3, patience 10, seed 0). DCOS is NOT retrained under its own name.

**Runs** (each changes exactly one thing vs DCOS; everything else identical). Every phase-7 run also uses 1 loader
worker for training images instead of 0. That only changes how fast images are read and the order of random numbers,
not the recipe; run S0W exists to check that claim.

| run | the one change | question |
|---|---|---|
| S0W | nothing (seed 0 again) | does the loader change matter? how far apart do two "identical" trainings land? |
| S1 | seed 1 | how big is training luck? |
| SM | YOLOv8s (11.1 M weights) instead of YOLOv8n (3.0 M), batch 8 | does a bigger model find the people we miss? |
| ROT | 30% of training images turned 90 degrees (boxes turned too) | does seeing "lying" orientations help fallen people? |
| DARK | 30% of training images darkened (gamma 1.3-2.3, gain 0.5-0.9, noise) | does it help dim rooms? |
| LRH | lr0 0.000294 (half) | the range test (lr_range_test.csv) puts 0.000588 at the top edge of the useful range |
| FRZ | freeze=10 (backbone keeps COCO weights) | are our labels damaging the COCO person features? |
| NM7 | sofa/table named "couch"/"dining table" while training | Ultralytics copies only 5 of 7 COCO class rows otherwise |

SM uses batch 8 because batch 16 does not fit beside a second run on the 6 GB GPU. Phase 6 showed batch 8 vs 16 makes
no difference (gradients are accumulated to 64 images either way), so SM is still read as "model size".

Runs not in the first queue (LRA, E60) run only if time remains. Combination runs (ROTDARK, SMROT, SM2) may be added
after seeing single-run results; they are **exploratory** and will be labelled so.

## Primary rule (person), unchanged from phases 5 and 6
Run X is "clearly better than DCOS" only if, on round6_heldout AND reserved388_partial, an exact two-sided McNemar test
on per-box person hits (DCOS vs X, IoU 0.5, conf 0.4, imgsz 640) gives p < 0.05 with X hitting more boxes. "Clearly
worse" is the mirror. Anything else is "no clear difference".
Control: A must reproduce 58/93, 107/249, 50/226 (checked from the cached phase-6 scoring of A, same harness).

## New in this phase: the luck band
McNemar treats each trained model as fixed; it cannot tell a real effect from a lucky training run. So:
the **luck band** on each set = lowest to highest person hits among the DCOS-recipe runs (DCOS, S0W, S1).
- A run is called **promising** only if it is above the band on reserved388_partial or round6_heldout, is not below
  the band on any of heldout_objects / reserved388_partial / round6_heldout, and has at most 2 of 4,101 empty-room
  frames with a false person.
- If S0W or S1 themselves differ from DCOS with McNemar p < 0.05 on a set, that set's single-run differences of the
  same size are reported as "within training luck", whatever their p-value.

## Pre-stated questions for the two augmentation runs
- **ROT:** pooled person hits on the fall clips (With_people_TV_Lounge_1_Fall, With_people_TV_Lounge_2_Fall,
  With_people_Bedroom_Fall) and Laying_Dim_HM, DCOS vs ROT, exact McNemar. "Helps lying people" only if p < 0.05 with
  ROT ahead AND ROT's total there is above the best DCOS-recipe replicate.
- **DARK:** person hits on Laying_Dim_HM and on exdark_test, same test and same replicate condition.

## Secondary (reported, not decisive)
Beds and other classes per set, false person boxes, box fit (phase-5 method), val mAP50 / mAP50-95 (same val set for
all), speed of the candidate on this laptop (ms per frame, GPU and CPU) for SM.

## What will NOT happen automatically
No model is swapped into the dashboard or `models/` by this phase. The result is a recommendation.

---

## Addendum: learning-rate schedule runs (phase 7b), written 2026-11-17 00:18 before training

Suggested by Sir Khurram (co-advisor): adjust the learning rate during training (step decay), early stopping, and
cosine annealing with its period. Each run changes only the schedule; data, seed 0, lr0 0.000588, AdamW, 30 epochs,
warm-up 3, 1 loader worker are as in the other phase-7 runs.

| run | schedule |
|---|---|
| STEP | lr0 for epochs 1-20, lr0/10 for 21-30; early stopping patience 10 |
| PLAT | lr0; divided by 10 when total validation loss has not improved (relative 1e-4) for 3 epochs after warm-up, floor lr0*0.01; patience 10 |
| SGDR | cosine lr0 -> lr0*0.01 restarted every 10 epochs (3 cycles); patience 30 so no cycle is cut; best.pt keeps the best epoch |
| S1 | DCOS unchanged, seed 1: with DCOS it gives the luck band (two runs of the same recipe) |

Questions and how they are answered (stated before any result exists):

1. **Does a schedule lower the validation loss?** Measure: lowest total validation loss (box + cls + dfl, as logged)
   over the run. "Lower" only if it is below BOTH DCOS (2.915) and S1. Otherwise: within training luck.
2. **Does it improve validation accuracy?** Same test on best-epoch val mAP50-95 (DCOS 0.415): above both DCOS and S1.
3. **Is it better at finding people (adoption for the dashboard)?** The original rule above, unchanged: exact McNemar
   on per-box person hits, round6_heldout + reserved388_partial, vs DCOS, read together with the luck band.

A lower loss alone does not change the dashboard model; question 3 decides that. If none of the three schedules
passes question 1, the report says the schedule is not what limits the loss.
