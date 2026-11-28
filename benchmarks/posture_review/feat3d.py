import pickle, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
frames = pickle.load(open(Path(__file__).parent / f"frames_{sys.argv[1] if len(sys.argv) > 1 else chr(98)+chr(97)+chr(115)+chr(101)+chr(108)+chr(105)+chr(110)+chr(101)}.pkl", "rb"))
frames = [f for f in frames if not f["_ignore"] and f["_gt"] in ("Standing", "Sitting", "Lying")]
has_world = sum(1 for f in frames if not np.isnan(f.get("lm_23_world_x", np.nan)))
print("frames", len(frames), "with world landmarks", has_world)
def W(f, i): return np.array([f.get(f"lm_{i}_world_x", np.nan), f.get(f"lm_{i}_world_y", np.nan), f.get(f"lm_{i}_world_z", np.nan)], float)
def ang(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if not nu > 1e-9 or not nv > 1e-9: return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1, 1))))
DOWN = np.array([0, 1, 0.0])     # world y grows downward (image convention)
def feats(f):
    sh, hp = (W(f, 11) + W(f, 12)) / 2, (W(f, 23) + W(f, 24)) / 2
    out = {"torso3d": ang(sh - hp, -DOWN)}
    th = [ang(W(f, k) - W(f, h), DOWN) for h, k in ((23, 25), (24, 26))]
    out["thigh3d"] = float(np.nanmean(th)) if not all(np.isnan(th)) else np.nan
    kn = [ang(W(f, h) - W(f, k), W(f, a) - W(f, k)) for h, k, a in ((23, 25, 27), (24, 26, 28))]
    out["knee3d"] = float(np.nanmean(kn)) if not all(np.isnan(kn)) else np.nan
    hipa = [ang(W(f, s) - W(f, h), W(f, k) - W(f, h)) for s, h, k in ((11, 23, 25), (12, 24, 26))]
    out["hip3d"] = float(np.nanmean(hipa)) if not all(np.isnan(hipa)) else np.nan
    out["legvis"] = float(np.nanmean([f.get(f"lm_{i}_visibility", np.nan) for i in (25, 26, 27, 28)]))
    out["kneevis"] = float(np.nanmean([f.get(f"lm_{i}_visibility", np.nan) for i in (25, 26)]))
    return out
for f in frames: f.update(feats(f))
def pct(v): 
    v = np.array([x for x in v if not np.isnan(x)])
    return "n=%5d  p10 %6.1f  p25 %6.1f  p50 %6.1f  p75 %6.1f  p90 %6.1f" % (len(v), *np.percentile(v, [10, 25, 50, 75, 90])) if len(v) else "n=0"
for key in ("thigh3d", "knee3d", "hip3d", "torso3d"):
    print(f"\n{key} by GT (all frames with landmarks)")
    for gt in ("Standing", "Sitting", "Lying"):
        print(f"  {gt:9s}", pct([f[key] for f in frames if f["_gt"] == gt]))
for tag in ("torso_only_standing", "torso_only_sitting", "fallback_height_sitting", "angle_sitting", "angle_standing", "fallback_height_standing"):
    print(f"\nwithin tag {tag}:")
    for key in ("thigh3d", "knee3d", "torso3d", "kneevis"):
        for gt in ("Standing", "Sitting", "Lying"):
            sel = [f[key] for f in frames if f["_gt"] == gt and (f.get("other_labels") or "").split(",")[0] == tag]
            print(f"  {key:8s} {gt:9s}", pct(sel))
pickle.dump(frames, open(Path(__file__).parent / "frames_feat.pkl", "wb"))
