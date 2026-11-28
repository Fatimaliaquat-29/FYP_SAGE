# Container detector: COCO bottle/cup PROXY (suite G3)

**Report only, no accuracy gate.** These are drink bottles and cups, not medicine containers. The pretrained yolov8n.pt was trained on COCO train2017, where these images come from, so the scores are optimistic. 'Dim' means the same test images darkened in software, not real low-light footage (ExDark is not on this machine).

Weights: `runs\container_proxy\proxy\weights\best.pt`, imgsz 640.

| Test set | mAP50 | mAP50-95 | AP50 bottle | AP50 cup |
|---|---|---|---|---|
| normal | 0.301 | 0.176 | 0.318 | 0.283 |
| dim_synthetic | 0.193 | 0.107 | 0.194 | 0.192 |

Recall at IoU 0.5 by object size (normal):

| Class | tiny <16px | small 16-32px | medium 32-96px | large >96px |
|---|---|---|---|---|
| bottle | 5% (2/44) | 22% (29/132) | 48% (86/181) | 33% (14/42) |
| cup | 11% (6/54) | 24% (25/105) | 29% (50/170) | 21% (15/71) |

Recall at IoU 0.5 by object size (dim_synthetic):

| Class | tiny <16px | small 16-32px | medium 32-96px | large >96px |
|---|---|---|---|---|
| bottle | 0% (0/44) | 9% (12/132) | 24% (43/181) | 14% (6/42) |
| cup | 2% (1/54) | 13% (14/105) | 18% (30/170) | 10% (7/71) |

Why this matters for the corner camera: a pill bottle at 3-5 m is about 11-18 px wide in a 1080p frame. Look at the 'tiny' and 'small' columns: that is the size the detector must handle, which is why inference runs on full-resolution crops around the hands and the medication spot, not on the whole frame shrunk to 640.
