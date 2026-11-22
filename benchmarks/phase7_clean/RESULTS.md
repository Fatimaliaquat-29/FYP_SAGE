# Phase 7 RESULTS (updated after every finished run)

**PROVISIONAL:** every score in this phase is provisional. The held-out labels follow no consistent written convention (spec: docs/LABELLING_SPEC.md, v0.1 draft).

Generated 2026-11-17T11:07:19. Same harness as phases 5 and 6 (conf 0.4, imgsz 640, greedy same-class matching, exact McNemar). Rule: DECISION_RULE.md (written before training). Baseline = DCOS.

| model | what it is |
|---|---|
| A | v7 (13 classes, old data) |
| C | phase-5 model (linear schedule, without the 4 clips) |
| DCOS | baseline: phase-6 DCOS (4 clips re-added + cosine schedule), seed 0 |
| S1 | DCOS recipe again, seed 1 (replicate) |
| ROT | + turn 30% of training images 90 degrees (lying orientation) |
| DARK | + darken 30% of training images (dim rooms) |
| STEP | schedule: lr0 for 20 epochs, then lr0/10 (step decay) |
| PLAT | schedule: lr0, divided by 10 when validation loss stalls 3 epochs |
| SGDR | schedule: cosine with warm restarts every 10 epochs |

## Control (A, person, IoU 0.5)

| set | recorded | measured | ok |
|---|---|---|---|
| heldout_objects | 58/93 | 58/93 | yes |
| reserved388_partial | 107/249 | 107/249 | yes |
| round6_heldout | 50/226 | 50/226 | yes |

## Verdicts vs DCOS (person, IoU 0.5, round6_heldout + reserved388_partial)

- **S1 (DCOS recipe again, seed 1 (replicate)): no clear difference.** round6_heldout: S1-only 0 vs DCOS-only 2, p = 0.5; reserved388_partial: S1-only 1 vs DCOS-only 5, p = 0.219
- **ROT (+ turn 30% of training images 90 degrees (lying orientation)): no clear difference.** round6_heldout: ROT-only 30 vs DCOS-only 0, p = 1.86e-09; reserved388_partial: ROT-only 0 vs DCOS-only 55, p = 5.55e-17
- **DARK (+ darken 30% of training images (dim rooms)): no clear difference.** round6_heldout: DARK-only 2 vs DCOS-only 1, p = 1; reserved388_partial: DARK-only 0 vs DCOS-only 39, p = 3.64e-12
- **STEP (schedule: lr0 for 20 epochs, then lr0/10 (step decay)): no clear difference.** round6_heldout: STEP-only 2 vs DCOS-only 0, p = 0.5; reserved388_partial: STEP-only 1 vs DCOS-only 39, p = 7.46e-11
- **PLAT (schedule: lr0, divided by 10 when validation loss stalls 3 epochs): no clear difference.** round6_heldout: PLAT-only 0 vs DCOS-only 1, p = 1; reserved388_partial: PLAT-only 0 vs DCOS-only 42, p = 4.55e-13
- **SGDR (schedule: cosine with warm restarts every 10 epochs): no clear difference.** round6_heldout: SGDR-only 2 vs DCOS-only 0, p = 0.5; reserved388_partial: SGDR-only 1 vs DCOS-only 23, p = 2.98e-06

## People found, IoU 0.5 (decision threshold)

"luck band" = lowest to highest score among the runs of the unchanged DCOS recipe (DCOS, S1). A run inside the band is not distinguishable from training luck on that set.

| set | N | A | C | DCOS | S1 | ROT | DARK | STEP | PLAT | SGDR | luck band |
|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout_objects | 93 | 58 (fp 1) | 54 (fp 1) | 60 (fp 2) | 60 (fp 2) | 46 (fp 13) | 59 (fp 1) | **61** (fp 4) | 58 (fp 1) | 59 (fp 2) | 60–60 |
| reserved388_partial | 249 | 107 (fp 3) | 104 (fp 12) | 148 (fp 4) | 144 (fp 23) | 93 (fp 5) | 109 (fp 4) | 110 (fp 7) | 106 (fp 34) | 126 (fp 13) | 144–148 |
| round6_heldout | 226 | 50 (fp 0) | 51 (fp 1) | 53 (fp 6) | 51 (fp 0) | **83** (fp 3) | **54** (fp 8) | **55** (fp 1) | 52 (fp 4) | **55** (fp 0) | 51–53 |
| cauca_s10 | 419 | 202 (fp 1) | 419 (fp 0) | 419 (fp 0) | 419 (fp 0) | 419 (fp 0) | 419 (fp 0) | 419 (fp 0) | 419 (fp 1) | 419 (fp 0) | 419–419 |
| exdark_test | 346 | 198 (fp 66) | 204 (fp 44) | 217 (fp 50) | 214 (fp 43) | 195 (fp 39) | **223** (fp 56) | 202 (fp 43) | 193 (fp 42) | 201 (fp 49) | 214–217 |

Bold = above the luck band. Paired vs DCOS (run-only / DCOS-only boxes, exact McNemar p):

| set | S1 | ROT | DARK | STEP | PLAT | SGDR |
|---|---|---|---|---|---|---|
| heldout_objects | 0 / 0, p 1 | 0 / 14, p 0.000122 | 0 / 1, p 1 | 1 / 0, p 1 | 0 / 2, p 0.5 | 0 / 1, p 1 |
| reserved388_partial | 1 / 5, p 0.219 | 0 / 55, p 5.55e-17 | 0 / 39, p 3.64e-12 | 1 / 39, p 7.46e-11 | 0 / 42, p 4.55e-13 | 1 / 23, p 2.98e-06 |
| round6_heldout | 0 / 2, p 0.5 | 30 / 0, p 1.86e-09 | 2 / 1, p 1 | 2 / 0, p 0.5 | 0 / 1, p 1 | 2 / 0, p 0.5 |
| cauca_s10 | 0 / 0, p 1 | 0 / 0, p 1 | 0 / 0, p 1 | 0 / 0, p 1 | 0 / 0, p 1 | 0 / 0, p 1 |
| exdark_test | 16 / 19, p 0.736 | 10 / 32, p 0.000941 | 24 / 18, p 0.441 | 17 / 32, p 0.0444 | 14 / 38, p 0.0012 | 14 / 30, p 0.0226 |

## People found per clip (IoU 0.5)

| set | clip | N | A | C | DCOS | S1 | ROT | DARK | STEP | PLAT | SGDR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reserved388_partial | With_people_Bedroom_Fall | 62 | 21 | 21 | 59 | 56 | 20 | 22 | 22 | 20 | 40 |
| reserved388_partial | With_people_Bedroom_Sit | 24 | 21 | 18 | 23 | 23 | 9 | 22 | 24 | 21 | 23 |
| reserved388_partial | With_people_Bedroom_Walk | 14 | 14 | 14 | 14 | 14 | 14 | 14 | 14 | 14 | 14 |
| reserved388_partial | With_people_TV_Lounge_1_Fall | 97 | 18 | 18 | 18 | 18 | 17 | 17 | 17 | 17 | 17 |
| reserved388_partial | With_people_TV_Lounge_1_Sit | 16 | 16 | 15 | 16 | 16 | 16 | 16 | 16 | 16 | 15 |
| reserved388_partial | With_people_TV_Lounge_1_Walk | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| reserved388_partial | With_people_TV_Lounge_2_Fall | 35 | 16 | 17 | 17 | 16 | 16 | 17 | 16 | 17 | 16 |
| round6_heldout | Behind_Bed_HM | 73 | 48 | 47 | 49 | 48 | 51 | 48 | 50 | 49 | 49 |
| round6_heldout | Laying_Dim_HM | 153 | 2 | 4 | 4 | 3 | 32 | 6 | 5 | 3 | 6 |

## Beds found (IoU 0.5)

| set | N | A | C | DCOS | S1 | ROT | DARK | STEP | PLAT | SGDR |
|---|---|---|---|---|---|---|---|---|---|---|
| heldout_objects | 86 | 7 | 0 | 3 | 18 | 1 | 15 | 1 | 7 | 2 |
| reserved388_partial | 128 | 19 | 1 | 44 | 22 | 11 | 36 | 5 | 9 | 8 |
| round6_heldout | 298 | 146 | 145 | 296 | 295 | 296 | 296 | 296 | 296 | 287 |

## Empty-room person false positives (4,101 frames)

| model | frames with a person box | boxes |
|---|---|---|
| A | 0/4101 | 0 |
| C | 0/4101 | 0 |
| DCOS | 0/4101 | 0 |
| S1 | 0/4101 | 0 |
| ROT | 0/4101 | 0 |
| DARK | 0/4101 | 0 |
| STEP | 0/4101 | 0 |
| PLAT | 0/4101 | 0 |
| SGDR | 0/4101 | 0 |

## Other classes, IoU 0.5 (tp/N, fp)

| set | class | A | C | DCOS | S1 | ROT | DARK | STEP | PLAT | SGDR |
|---|---|---|---|---|---|---|---|---|---|---|
| heldout_objects | bed | 7/86 (fp 35) | 0/86 (fp 39) | 3/86 (fp 27) | 18/86 (fp 21) | 1/86 (fp 3) | 15/86 (fp 36) | 1/86 (fp 0) | 7/86 (fp 20) | 2/86 (fp 52) |
| heldout_objects | chair | 18/90 (fp 14) | 19/90 (fp 8) | 18/90 (fp 3) | 18/90 (fp 22) | 18/90 (fp 0) | 18/90 (fp 10) | 18/90 (fp 16) | 23/90 (fp 0) | 19/90 (fp 18) |
| heldout_objects | sofa | 168/276 (fp 36) | 155/276 (fp 18) | 171/276 (fp 26) | 167/276 (fp 24) | 174/276 (fp 20) | 169/276 (fp 19) | 133/276 (fp 4) | 172/276 (fp 24) | 143/276 (fp 5) |
| heldout_objects | table | 8/94 (fp 1) | 4/94 (fp 27) | 7/94 (fp 17) | 1/94 (fp 28) | 6/94 (fp 16) | 0/94 (fp 18) | 1/94 (fp 11) | 0/94 (fp 26) | 2/94 (fp 19) |
| reserved388_partial | bed | 19/128 (fp 62) | 1/128 (fp 54) | 44/128 (fp 41) | 22/128 (fp 50) | 11/128 (fp 14) | 36/128 (fp 47) | 5/128 (fp 0) | 9/128 (fp 22) | 8/128 (fp 59) |
| reserved388_partial | chair | 18/90 (fp 19) | 19/90 (fp 49) | 18/90 (fp 11) | 18/90 (fp 104) | 18/90 (fp 0) | 18/90 (fp 60) | 18/90 (fp 36) | 23/90 (fp 17) | 19/90 (fp 64) |
| reserved388_partial | sofa | 231/450 (fp 98) | 228/450 (fp 57) | 265/450 (fp 87) | 265/450 (fp 63) | 235/450 (fp 71) | 281/450 (fp 69) | 185/450 (fp 39) | 248/450 (fp 72) | 223/450 (fp 62) |
| reserved388_partial | table | 8/94 (fp 7) | 4/94 (fp 28) | 7/94 (fp 19) | 1/94 (fp 28) | 6/94 (fp 17) | 0/94 (fp 18) | 1/94 (fp 11) | 0/94 (fp 26) | 2/94 (fp 19) |
| round6_heldout | bed | 146/298 (fp 0) | 145/298 (fp 0) | 296/298 (fp 1) | 295/298 (fp 40) | 296/298 (fp 0) | 296/298 (fp 0) | 296/298 (fp 0) | 296/298 (fp 1) | 287/298 (fp 18) |
| round6_heldout | chair | 326/443 (fp 2) | 374/443 (fp 25) | 438/443 (fp 3) | 441/443 (fp 1) | 436/443 (fp 3) | 440/443 (fp 2) | 439/443 (fp 3) | 438/443 (fp 5) | 436/443 (fp 4) |
| exdark_test | chair | 99/225 (fp 69) | 117/225 (fp 43) | 125/225 (fp 55) | 117/225 (fp 55) | 117/225 (fp 59) | 122/225 (fp 48) | 110/225 (fp 43) | 119/225 (fp 39) | 114/225 (fp 52) |
| exdark_test | table | 29/183 (fp 29) | 65/183 (fp 18) | 71/183 (fp 38) | 78/183 (fp 35) | 66/183 (fp 23) | 71/183 (fp 17) | 74/183 (fp 23) | 69/183 (fp 25) | 69/183 (fp 24) |
| exdark_test | bottle | 73/211 (fp 64) | 92/211 (fp 44) | 110/211 (fp 53) | 102/211 (fp 47) | 101/211 (fp 47) | 105/211 (fp 70) | 107/211 (fp 48) | 102/211 (fp 47) | 103/211 (fp 49) |
| exdark_test | cup | 55/199 (fp 35) | 99/199 (fp 41) | 94/199 (fp 46) | 91/199 (fp 37) | 86/199 (fp 45) | 101/199 (fp 40) | 94/199 (fp 36) | 93/199 (fp 32) | 97/199 (fp 38) |

## Person box fit on own footage (phase-5 box_fit method; 475 labelled people)

| model | matched | median coverage | good | tight (<90% covered) | loose (>25% extra) | very loose (>2x) |
|---|---|---|---|---|---|---|
| A | 159 | 93% | 80 | 65 | 14 | 2 |
| C | 165 | 95% | 92 | 59 | 24 | 10 |
| DCOS | 201 | 91% | 96 | 92 | 14 | 0 |
| S1 | 196 | 93% | 96 | 91 | 11 | 0 |
| ROT | 176 | 92% | 85 | 75 | 17 | 0 |
| DARK | 169 | 92% | 89 | 68 | 13 | 1 |
| STEP | 167 | 94% | 94 | 62 | 11 | 1 |
| PLAT | 193 | 93% | 94 | 66 | 37 | 33 |
| SGDR | 189 | 90% | 87 | 95 | 15 | 1 |

## Val metrics (same val set for C, DCOS and every phase-7 run; best.pt epoch)

| model | best epoch | epochs run | mAP50 | mAP50-95 |
|---|---|---|---|---|
| C | 24 | 30 | 0.586 | 0.424 |
| DCOS | 29 | 30 | 0.573 | 0.415 |
| S1 | 29 | 30 | 0.576 | 0.415 |
| ROT | 30 | 30 | 0.571 | 0.412 |
| DARK | 30 | 30 | 0.567 | 0.408 |
| STEP | 29 | 30 | 0.570 | 0.413 |
| PLAT | 22 | 30 | 0.579 | 0.411 |
| SGDR | 30 | 30 | 0.571 | 0.408 |

## Losses (box + cls + dfl, as logged; lowest validation loss and the last epoch)

| model | epochs | lowest val loss (epoch) | last val loss | last train loss | last lr |
|---|---|---|---|---|---|
| DCOS | 30 | 2.915 (19) | 2.940 | 2.420 | 7.5e-06 |
| S1 | 30 | 2.951 (27) | 2.958 | 2.420 | 7.5e-06 |
| ROT | 30 | 2.827 (27) | 2.828 | 2.700 | 7.5e-06 |
| DARK | 30 | 2.905 (25) | 2.922 | 2.480 | 7.5e-06 |
| STEP | 30 | 2.883 (27) | 2.898 | 2.513 | 5.9e-05 |
| PLAT | 30 | 2.929 (19) | 2.943 | 2.553 | 5.9e-06 |
| SGDR | 30 | 2.920 (18) | 2.985 | 2.485 | 2e-05 |
