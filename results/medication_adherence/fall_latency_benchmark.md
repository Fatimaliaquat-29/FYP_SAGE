# Fall-detection latency with medication adherence running (benchmark)

Clip: `Testing\Hussain Testing 7-23-26\normal.mp4`, 384 frames x 3 rounds, alternating modes. Fall step = build_pose_row + classify_posture_and_fall (heuristic), as in realtime_fall_detection.run(). Mode B also runs AdherenceMonitor.push and keeps the VLM worker busy with medication reviews.

| Mode | Fall step mean | Fall step p95 | Fall step max |
|---|---|---|---|
| A: fall only | 0.530 ms | 0.826 ms | 1.66 ms |
| B: fall + adherence + busy VLM worker | 0.512 ms | 0.715 ms | 1.93 ms |

- Change in the fall step's mean: -0.018 ms; p95: -0.112 ms.
- Fall step + monitor together in mode B: mean 0.542 ms, p95 0.780 ms (the monitor runs after the fall decision, so it never delays the alert itself).
- MediaPipe (shared by both, ~tens of ms per frame on CPU) is outside both numbers.
