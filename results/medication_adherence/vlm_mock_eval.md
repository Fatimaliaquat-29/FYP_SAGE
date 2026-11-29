# Medication VLM step: mock evaluation

**MOCK VLM + SYNTHETIC SEQUENCES. NOT evidence of real VLM accuracy.** The mock answers from assumed profiles (src/adherence/eval/mock_vlm.py); real accuracy needs labelled real footage (Toyota Smarthome and our own clips, still pending).

Selection (fixed before running, DEV seeds only): false Taken after the VLM step must not exceed before; then lowest false Taken, lowest caregiver burden, highest recall.

Caregiver burden = Unconfirmed doses per day sent to the caregiver, assuming 3 doses a day and the scenario mix in `DAY_MIX` (an assumption).

## Settings compared (dev)

| Prompt | Frames | Crop | Face/hand px | False Taken before | False Taken after | Burden before | Burden after | Taken recall after | CANNOT_TELL share |
|---|---|---|---|---|---|---|---|---|---|
| med-v1 | 4 | full_frame | 5.6 | 0.5% | 18.3% | 1.15 | 0.99 | 61.5% | 36% |
| med-v1 | 4 | upper_body_zone | 20.5 | 0.5% | 14.8% | 1.15 | 0.84 | 68.9% | 28% |
| med-v1 | 6 | full_frame | 5.6 | 0.5% | 16.2% | 1.15 | 1.01 | 61.7% | 34% |
| med-v1 | 6 | upper_body_zone | 20.5 | 0.5% | 6.5% | 1.15 | 0.86 | 69.0% | 22% |
| med-v1 | 8 | full_frame | 5.6 | 0.5% | 16.2% | 1.15 | 0.99 | 62.1% | 34% |
| med-v1 | 8 | upper_body_zone | 20.5 | 0.5% | 6.5% | 1.15 | 0.84 | 73.6% | 18% |
| med-v2 | 4 | full_frame | 5.6 | 0.5% | 5.6% | 1.15 | 1.16 | 59.7% | 71% |
| med-v2 | 4 | upper_body_zone | 20.5 | 0.5% | 4.8% | 1.15 | 0.95 | 68.5% | 53% |
| med-v2 | 6 | full_frame | 5.6 | 0.5% | 4.7% | 1.15 | 1.18 | 59.6% | 69% |
| med-v2 | 6 | upper_body_zone | 20.5 | 0.5% | 2.6% | 1.15 | 0.85 | 70.6% | 40% |
| med-v2 | 8 | full_frame | 5.6 | 0.5% | 4.7% | 1.15 | 1.16 | 60.7% | 67% |
| med-v2 **(picked)** | 8 | upper_body_zone | 20.5 | 0.5% | 2.6% | 1.15 | 0.75 | 75.3% | 33% |

## Why the picked setting wins (on the mock)

- Picked: prompt **med-v2**, **8 frames**, crop **upper_body_zone** (face/hand region about 20.5 px in the sent frame).
- Crop: shrinking the whole 1080p frame to 512 px leaves the face/hand region a few pixels wide, so the mock rarely has clear evidence; the upper-body/zone crop keeps it legible. This follows from geometry plus the ASSUMED pixel curve, not from a real model.
- Frames: more frames make it more likely one lands on the 1-2 s moment the medicine reaches the mouth (frames are 1 per second around the touch). This part is real timing arithmetic on the synthetic sequences.
- Prompt: v2 is ASSUMED to guess less (more CANNOT_TELL, fewer confident wrong YES). Under the policy a wrong YES on an Unconfirmed dose with a touch becomes a false Taken, so fewer guesses means fewer false Taken. Whether Qwen3-VL really behaves like v2's profile is unknown until real footage exists.

## The agreed policy can raise false Taken

- Picked setting on dev: false Taken 0.5% before the VLM step, 2.6% after. Created by the VLM: 2.6% (17/660; CI 1.6-4.1%); removed by it: 0.5% (3/660; CI 0.2-1.3%).
- Cause: the row *rules UNCONFIRMED + VLM YES + touch seen -> TAKEN*. Most not-taken doses with a touch (bottle moved, pill dropped, snack after touching) are UNCONFIRMED, so every wrong YES becomes a false Taken. The mock says YES on 5.0% (17/338; CI 3.2-7.9%) of reviewed not-taken doses.
- Rule of thumb: the extra false Taken is roughly (share of not-taken doses that reach the VLM as UNCONFIRMED with a touch) x (VLM false-YES rate). To keep the added false Taken under 1%, the real VLM's false-YES rate on such clips must be about 1% or lower: measure it on real footage before switching the VLM on.
- What-if (NOT the agreed policy, information only): with that row set to UNCONFIRMED, false Taken after = 0.0% (0/660; CI 0.0-0.6%), burden 1.20/day (CI 1.07-1.32), tablet recall 60.6% (109/180; CI 53.3-67.4%).

## Picked setting on TEST seeds (run once)

1. **False Taken:** before the VLM step 1.1% (12/1100; CI 0.6-1.9%); after 2.7% (30/1100; CI 1.9-3.9%).
2. **Caregiver burden:** before 1.22/day (CI 1.13-1.31); after 0.78/day (CI 0.70-0.87).
3. **Recall:** tablet before 56.7% (170/300; CI 51.0-62.2%), after 72.7% (218/300; CI 67.4-77.4%); all taken doses before 59.7% (716/1200; CI 56.9-62.4%), after 71.7% (860/1200; CI 69.1-74.1%).
4. **Reviews:** 1775 sent; answers {'YES': 672, 'NO': 559, 'CANNOT_TELL': 544}; timeouts 54; unreadable answers 53 (all counted as CANNOT_TELL).
5. **Added latency (mock service time):** p50 3.9 s, p95 9.2 s per reviewed dose; the dose's final outcome is emitted that much later. Fall detection is not delayed (separate thread; see the fall-latency benchmark).
6. Known limit (pill to mouth, not swallowed) still called taken after the VLM: 68.0% (68/100; CI 58.3-76.3%): the VLM cannot see swallowing either.

## Plumbing overhead (real worker + client + parser, local fake server, no model)

- 15 reviews of 6 frames: mean 17.4 ms, p95 19.5 ms per review on top of model time.

## Real llama-server smoke test

Not run: no llama-server was running on this machine and no Qwen3-VL weights are cached (starting one would download about 3.3 GB). The HTTP path was exercised end to end against the local fake server instead (above and in tests/test_adherence_vlm.py).
