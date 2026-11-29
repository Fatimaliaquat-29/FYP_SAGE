# Live medication hook: fall-loop latency (step 6)

Clip `yolo_testing\Training\With people\people_top_loungeSit.MOV`, 3 rounds, ABAB order, no pacing, object detection off.

| | Loop time per frame (median of rounds) | Rounds |
|---|---|---|
| Without the medication hook | 43.0 ms | 42.7, 43.1, 43.0 |
| With the medication hook | 42.9 ms | 42.9, 42.8, 42.9 |

Hook's own time per frame: mean 0.158 ms, p95 0.385 ms, max 34.76 ms over 2289 calls; status: watching 1 dose(s) today; errors: 0.
