"""Draw cached landmarks on one frame of a clip (local debugging only; writes to the scratchpad given as argv[3])."""
import pickle, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness
cid, frame_no, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
variant = sys.argv[4] if len(sys.argv) > 4 else None
c = harness.clips()[cid]
blob = pickle.loads((c["cache"] if variant is None else Path(__file__).parent / "cache_x" / f"{cid}__{variant}.pkl").read_bytes())
row = blob["rows"][frame_no - 1]
cap = cv2.VideoCapture(c["video"]); cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no - 1); ok, img = cap.read(); cap.release()
h, w = img.shape[:2]
for i in range(33):
    x, y, v = row.get(f"lm_{i}_x"), row.get(f"lm_{i}_y"), row.get(f"lm_{i}_visibility")
    if x == x:
        col = (0, 255, 255) if v >= 0.5 else (0, 0, 255)
        cv2.circle(img, (int(x * w), int(y * h)), 8, col, -1)
        if i in (11, 12, 23, 24, 25, 26, 27, 28):
            cv2.putText(img, str(i), (int(x * w) + 8, int(y * h)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
s = 960 / max(h, w)
cv2.imwrite(out, cv2.resize(img, (int(w * s), int(h * s))))
print(w, h, {k: round(row[k], 2) for k in ("lm_23_y", "lm_25_y", "lm_11_y", "lm_25_visibility", "lm_27_visibility") if row.get(k) == row.get(k)})
