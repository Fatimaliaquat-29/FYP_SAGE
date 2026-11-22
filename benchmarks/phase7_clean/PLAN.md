# Phase 7 PLAN (2026-11-13 night): a clean training round on top of DCOS

Requested by Hussain: review what we implemented, check how such models are trained best, and run a clean training
with a well-chosen learning rate and other techniques.

## What the review of phases 3-6 says (before any new run)
- **Learning rate is not the bottleneck.** LR x2 gave nothing in phase 6. Tonight's range test (`lr_range_test.py`,
  one pass, rate raised from 1e-6 to 0.03): the loss falls fastest between about 3e-5 and 2e-4, is lowest near 4e-4
  and rises above about 7e-4. Our 0.000588 is at the top edge of the useful range; LR x2 was past it. So the only
  learning-rate run worth doing is a lower one (LRH, 0.000294).
- **Training length is not the bottleneck either.** DCOS's val mAP is flat from epoch 22 to 30 (0.570-0.575).
- **Nobody has measured training luck.** Every earlier comparison is one run per setting.
- **Model size was never tried in training**, although the October run showed a stock small model (yolo26s, never
  trained by us) finding 153/249 people on reserved388_partial, more than any nano model we have trained.
- **The misses are lying people** (TV-lounge falls 18/97 and 17/35, Laying_Dim_HM 4/153), not standing or sitting ones.
- **Two of seven class rows start from scratch**: Ultralytics copies COCO's class rows by name, and "sofa"/"table"
  are "couch"/"dining table" in COCO (log line "Remapped 5/7 cls head rows").

## Design
- Baseline = phase-6 DCOS (not retrained). Each run changes one thing (table in DECISION_RULE.md).
- Base args are read from phase 6's `train_DCOS_effective_args.json`; `train_p7.py` applies the one change.
- ROT and DARK change the batch on the GPU after the normal augmentation (callback in `train_p7.py`); validation
  images are never changed. Checked by eye on training batches before launch (boxes turn with the images).
- **Loader:** the image loader was the bottleneck (3.0 batches/s with 0 workers, 8.6 with 2, 12.8 with 4;
  `loader_speed.json`). But each worker process reserves several GB of Windows commit memory (the WinError 1455
  crashes of earlier phases), so every run uses 1 training worker and validation loads in the main process.
  Measured 4.1 it/s alone (was about 2.6-3.0).
- Two lanes share the GPU (`supervise_p7.py`, `queue.json`): lane 0 = S1, ROT, LRH, FRZ; lane 1 = SM, DARK, S0W, NM7.
- Scoring: `score_p7.py` (phase-5/6 harness unchanged; A, C, DCOS scores are the cached phase-6 ones) after every run.

## Caveat known in advance
Even with two replicates the luck band is a rough guide (3 runs). Runs late in the queue may not finish by morning;
they are then reported as not done and nothing is inferred from partial curves.
