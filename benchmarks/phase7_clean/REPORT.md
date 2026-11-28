# Phase 7: review of the detector training, and a clean training round (2026-11-13)

**All held-out scores are PROVISIONAL** (the held-out labels follow no written convention yet).
**Status (2026-11-17 11:10):** all planned phase-7 runs that were started are done and scored: ROT, DARK, the
three learning-rate schedules (section 6) and the seed replicate S1. DCOS stays. Section 5.3 is corrected by S1.

## 1. Short answer

- **Our recipe is already close to what the guidance recommends:** start from COCO weights (not from scratch), AdamW at
  a fixed learning rate, warm-up, a cosine schedule, early stopping, a fixed validation set. Nothing in it is wrong.
- **The learning rate is fine.** A learning-rate range test on the DCOS recipe (section 3) shows the loss is low and
  flat from about 2e-4 to 6e-4 and rises above about 8e-4. Ours (5.9e-4) is at the top of the good range; phase 6's
  doubled rate (1.2e-3) was past it, which is why it gave nothing. A lower rate (2.9e-4, run LRH) is the only rate
  change worth testing; it is queued.
- **Training longer will not help:** DCOS's validation score is flat from epoch 22 to 30.
- **The real weaknesses are data, not settings:** people lying down (TV-lounge falls 18/97 and 17/35 found, the dim
  lying clip 4/153) and dim rooms. So tonight tests two techniques aimed at exactly that: turning training images 90°
  (ROT) and darkening them (DARK), plus a seed replicate to measure luck and a bigger model.
- **Results: nothing tried beats DCOS, so DCOS stays.** Turning images (ROT) found far more people lying in the dim
  room (4 → 32 of 153) but fewer elsewhere; darkening (DARK) made no clear difference; the three learning-rate
  schedules (section 6) moved the validation loss by about 1% and found fewer people. A second DCOS training with
  another seed (S1) matched DCOS, so DCOS's lead is its recipe, not luck (section 5.3).
- **Overnight problems (my mistake):** I ran two trainings at once with an extra loader process each. The laptop ran
  out of memory: the bigger-model run crashed at 00:58 and the seed run then froze for 4.5 hours. Fixed at 05:52:
  runs now go one at a time.

## 2. Review of what we implemented (phases 3-6), against current guidance

| practice | guidance | ours | verdict |
|---|---|---|---|
| start from pretrained weights | strongly recommended ([Ultralytics tips](https://docs.ultralytics.com/guides/model-training-tips)) | COCO YOLOv8n | good |
| optimizer and rate set explicitly | `optimizer=auto` ignores lr0 ([cfg docs](https://docs.ultralytics.com/usage/cfg)) | AdamW, lr0 pinned since phase 3 | good (we found this ourselves in phase 3) |
| learning rate chosen by a test | LR range test, Smith 2017 | never tested until tonight | **done tonight: 5.9e-4 is fine** |
| warm-up | default 3 epochs; ~1 is often enough for fine-tuning ([fine-tuning guide](https://docs.ultralytics.com/guides/finetuning-guide)) | 3 epochs | fine |
| schedule | cosine or linear | cosine since DCOS | good |
| batch size | largest that fits | 16; updates are averaged over 64 images anyway (nbs) | fine |
| early stopping | patience | patience 10 | fine |
| one change at a time, decision rule written first, same harness | good experimental practice | yes, every phase | good |
| **more than one training seed** | differences of ~1 mAP between single runs are often seed noise ([e.g.](https://arxiv.org/pdf/2505.20612)) | **one seed per setting so far** | **gap: replicate runs queued (S0W, S1)** |
| model size | YOLOv8s: 44.9 vs 37.3 COCO mAP, 11.2 M vs 3.2 M weights, ~2x slower | nano only | **gap: SM run (crashed, re-queue)** |
| targeted augmentation for known failures | low-light (gamma) augmentation helps dark detection in published work ([ERUP-YOLO](https://arxiv.org/pdf/2411.02799)); rotation is used for fallen people | default augmentation only | **gap: ROT and DARK runs tonight** |
| data loader speed | | 0 workers: the GPU waited for images (3.0 batches/s with 0 workers, 8.6 with 2, 12.8 with 4) | 1 worker now (4.1 it/s alone); more needs more RAM |
| class rows from COCO | | only 5 of 7 class rows start from COCO ("sofa"/"table" vs "couch"/"dining table") | small; NM7 run queued |

## 3. Learning-rate range test

![LR range test](lr_range_test.png)

The rate was raised a little after every batch for one pass over the data (1e-6 → 3e-2), starting from the same COCO
weights and data as DCOS. Where the loss starts rising, the rate is too high. `lr_range_test.py`, `lr_range_test.csv`.

## 4. Runs (each changes one thing vs DCOS; rule in DECISION_RULE.md, written before training)

| run | change | status |
|---|---|---|
| ROT | 30% of training images turned 90° (lying orientation) | done 08:00, scored: not adopted |
| DARK | 30% of training images darkened | done 12:50, scored: not adopted |
| S1 | seed 1 (luck) | **froze** at epoch 2 behind the crash; killed by the 5 h cap. To re-run |
| SM | YOLOv8s (bigger model) | **crashed** at epoch 2 (GPU error, out of memory with two runs). To re-run alone |
| S0W, LRH, FRZ, NM7 | see DECISION_RULE.md | not started |

Each run takes about 2.3 hours alone (YOLOv8s about twice that). The remaining six need roughly 16 hours of laptop
time; they can run over the next nights with `supervise_p7.py` set to one lane.

## 5. Results

Full tables in `RESULTS.md`. Images: `person_recall_by_set.png`, `training_curves.png`.

### 5.1 ROT (30% of training images turned 90°): not adopted

People found, IoU 0.5 (the luck band is a single run until the seed replicates are trained):

| set | N | DCOS | ROT | ROT-only / DCOS-only boxes | exact McNemar p |
|---|---|---|---|---|---|
| round6_heldout | 226 | 53 | **83** | 30 / 0 | 1.9e-09 |
| reserved388_partial | 249 | 148 | 93 | 0 / 55 | 5.6e-17 |
| heldout_objects | 93 | 60 | 46 | 0 / 14 | 1.2e-04 |
| exdark_test | 346 | 217 | 195 | 10 / 32 | 9.4e-04 |
| cauca_s10 | 419 | 419 | 419 | 0 / 0 | 1 |

- **Decision rule:** significantly better on one decision set and significantly worse on the other, so "no clear
  difference" and DCOS stays.
- **Pre-stated question (does it help lying people?):** no. On the three fall clips plus Laying_Dim_HM, ROT found 85
  people against DCOS's 98. The rule needed ROT ahead.
- **Where it helped and where it hurt:** the dim lying clip Laying_Dim_HM went from 4 to 32 of 153, but
  With_people_Bedroom_Fall dropped from 59 to 20 of 62 and Bedroom_Sit from 23 to 9 of 24. ROT also put 13 false
  person boxes on heldout_objects (DCOS: 2). No false person boxes in the 4,101 empty-room frames.
- **Validation score:** mAP50 0.571 vs DCOS 0.573, so the validation set does not see either effect.
- **Reading:** turning 30% of images teaches lying people in some scenes but costs upright and bed scenes. A much
  smaller share (for example 10%) is the follow-up worth trying; 30% is not.

### 5.2 DARK (30% of training images darkened): not adopted

| set | N | DCOS | DARK | DARK-only / DCOS-only boxes | exact McNemar p |
|---|---|---|---|---|---|
| round6_heldout | 226 | 53 | 54 | 2 / 1 | 1 |
| reserved388_partial | 249 | 148 | 109 | 0 / 39 | 3.6e-12 |
| heldout_objects | 93 | 60 | 59 | 0 / 1 | 1 |
| exdark_test | 346 | 217 | 223 | 24 / 18 | 0.44 |
| cauca_s10 | 419 | 419 | 419 | 0 / 0 | 1 |

- **Decision rule:** worse on reserved388_partial and no different on round6_heldout, so DCOS stays.
- **Pre-stated question (does it help dim rooms?):** no clear effect. Laying_Dim_HM went from 4 to 6 of 153 and
  ExDark from 217 to 223 (p = 0.44); neither is significant.
- No false person boxes in the empty rooms; validation mAP50 0.567 vs DCOS 0.573.

### 5.3 One clip decides most of the comparison (corrected 2026-11-17 by the seed replicate S1)

Almost all of the runs' losses on reserved388_partial come from one clip, With_people_Bedroom_Fall (62 people):

| model | Bedroom_Fall people found |
|---|---|
| A (v7) / C (phase 5) | 21 / 21 |
| **DCOS** / **S1** (same recipe, seed 0 / seed 1) | **59** / **56** |
| ROT / DARK | 20 / 22 |
| STEP / PLAT / SGDR (section 6) | 22 / 20 / 40 |

On 2026-11-13 this report suggested DCOS's 59 might be luck. **S1 shows it is not:** retrained with another seed,
the same recipe finds 56. The DCOS recipe finds this person reliably, and every change tried so far (augmentation or
schedule) loses most of them. Why that one clip is so fragile is not known yet; it is worth looking at its frames.

### 5.4 Next steps

1. Look at Bedroom_Fall's frames: why does every change lose that person while the DCOS recipe keeps them?
2. ROT at a smaller share (for example 10%), since its dim-lying-clip gain was large and real.
3. SM (YOLOv8s), LRH, FRZ, NM7 as queued, one at a time, heavy apps closed.

## 6. Phase 7b: learning-rate schedules (Sir Khurram's suggestions, 2026-11-17)

Three runs changed only the learning-rate schedule; S1 (DCOS again, seed 1) measures training luck. Rule written
before training: `DECISION_RULE.md`, addendum. Losses are the three logged losses added (box + cls + dfl); DCOS's
box loss alone is the 0.887 discussed in the meeting.

![schedule curves](schedule_curves.png)

| run | schedule | lowest val loss | best val mAP50-95 | people: reserved388 / round6 (vs DCOS 148 / 53) |
|---|---|---|---|---|
| DCOS | cosine, one 30-epoch period | 2.915 | 0.415 | 148 / 53 |
| S1 | DCOS, seed 1 | 2.951 | 0.415 | 144 / 51 (not different, p 0.22 / 0.5) |
| STEP | lr0 for 20 epochs, then lr0/10 | **2.883** | 0.413 | 110 / 55 (worse, p 7e-11 / not different) |
| PLAT | /10 when val loss stalls 3 epochs (cut at epochs 14 and 22) | 2.929 | 0.411 | 106 / 52 (worse / not different) |
| SGDR | cosine restarted every 10 epochs | 2.920 | 0.408 | 126 / 55 (worse / not different) |

Answers to the pre-stated questions:

1. **Lower validation loss?** Luck band (DCOS, S1) = 2.915-2.951. Only **STEP** is below it (2.883), by 0.032: about
   the same size as the gap between the two seeds (0.036), so it is a weak result that would need a second STEP seed.
   PLAT and SGDR are inside the band.
2. **Higher validation accuracy?** No. All three are below both DCOS and S1 (0.415).
3. **Better at finding people?** No. All three are significantly worse on reserved388_partial, almost entirely on
   Bedroom_Fall (section 5.3), and not different on round6_heldout.

What the curves show:

- **Early stopping** never triggered: validation accuracy was still improving at epoch 30 in every run, and each
  run's best epoch was saved anyway. It costs nothing to keep on; it does not change these models.
- **SGDR restarts** (epochs 11 and 21) make the training loss jump and the accuracy drop, then recover, as the SGDR
  paper warns. Its first cycle reached 0.402 at epoch 9, ahead of DCOS at that point, but the later cycles did not
  end higher than DCOS's single long cycle.
- **Validation loss** for every run, including both DCOS seeds, flattens at 2.9-3.0 after about epoch 15, whatever
  the schedule does. The schedule moves it by about 1%. What limits it is not the schedule.
- **A lower loss is not a better detector here:** ROT has the lowest validation loss of all runs (2.827) and finds the
  fewest people on reserved388_partial (93). The loss should be read alongside accuracy and people found.

**Verdict:** DCOS's cosine schedule stays. Of Sir's suggestions, early stopping is already in place, the cosine
formula is what DCOS uses, and step decay gives a slightly lower validation loss but not a better model.
