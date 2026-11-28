import pickle, sys
from pathlib import Path
import numpy as np
frames = pickle.load(open(Path(__file__).parent / "frames_baseline.pkl", "rb"))
frames = [f for f in frames if not f["_ignore"] and f["_gt"] in ("Standing", "Sitting", "Lying")]
V = 0.5
def P(f, i):
    v = f.get(f"lm_{i}_visibility", np.nan)
    x, y = f.get(f"lm_{i}_x", np.nan), f.get(f"lm_{i}_y", np.nan)
    if not (v >= V) or not (-0.1 <= x <= 1.1 and -0.1 <= y <= 1.1): return None
    return np.array([x, y], float)
def mid(a, b): return None if a is None or b is None else (a + b) / 2
def feats(f):
    sh, hp = mid(P(f, 11), P(f, 12)), mid(P(f, 23), P(f, 24))
    out = {"knee_drop": np.nan, "thigh_len": np.nan, "ankle_drop": np.nan, "knees": 0, "ankles": 0}
    if sh is None or hp is None: return out
    torso = float(np.linalg.norm(sh - hp))
    if torso < 1e-3: return out
    ks = [k for k in (P(f, 25), P(f, 26)) if k is not None]
    aks = [a for a in (P(f, 27), P(f, 28)) if a is not None]
    out["knees"], out["ankles"] = len(ks), len(aks)
    if ks:
        out["knee_drop"] = float(np.mean([k[1] - hp[1] for k in ks]) / torso)
        out["thigh_len"] = float(np.mean([np.linalg.norm(k - hp) for k in ks]) / torso)
    if aks:
        out["ankle_drop"] = float(np.mean([a[1] - hp[1] for a in aks]) / torso)
    return out
for f in frames: f.update(feats(f))
def pct(v):
    v = np.array([x for x in v if not np.isnan(x)])
    return "n=%5d  p5 %5.2f p10 %5.2f  p25 %5.2f  p50 %5.2f  p75 %5.2f  p90 %5.2f p95 %5.2f" % (len(v), *np.percentile(v, [5, 10, 25, 50, 75, 90, 95])) if len(v) else "n=0"
up = [f for f in frames if not np.isnan(f.get("torso_angle", np.nan)) and f["torso_angle"] < 45]
print("frames with torso upright (<45 deg):", len(up))
for key in ("knee_drop", "thigh_len", "ankle_drop"):
    print(f"\n{key} by GT (torso angle < 45)")
    for gt in ("Standing", "Sitting", "Lying"):
        print(f"  {gt:9s}", pct([f[key] for f in up if f["_gt"] == gt]))
print("\nknee/ankle availability by GT (all frames with shoulders+hips):")
for gt in ("Standing", "Sitting", "Lying"):
    sel = [f for f in frames if f["_gt"] == gt and not np.isnan(f.get("torso_angle", np.nan))]
    n = len(sel)
    print(f"  {gt:9s} n={n} knees>=1: {100*sum(f['knees']>=1 for f in sel)/n:.0f}%  both knees: {100*sum(f['knees']==2 for f in sel)/n:.0f}%  ankles>=1: {100*sum(f['ankles']>=1 for f in sel)/n:.0f}%  both ankles: {100*sum(f['ankles']==2 for f in sel)/n:.0f}%")
for tag in ("torso_only_standing", "fallback_height_sitting", "angle_sitting", "angle_standing", "torso_only_sitting"):
    print(f"\nwithin tag {tag}: knee_drop")
    for gt in ("Standing", "Sitting", "Lying"):
        print(f"  {gt:9s}", pct([f["knee_drop"] for f in frames if f["_gt"] == gt and (f.get("other_labels") or "").split(",")[0] == tag]))
