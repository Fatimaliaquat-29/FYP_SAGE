"""How well does each single feature separate GT Sitting from GT Standing on upright-torso frames?"""
import pickle, sys
from pathlib import Path
import numpy as np
frames = pickle.load(open(Path(__file__).parent / "frames_feat.pkl", "rb"))
fr = [f for f in frames if f["_gt"] in ("Standing", "Sitting") and f["_clip"] != "S0722_newTest"
      and f.get("torso_angle") == f.get("torso_angle") and f["torso_angle"] < 45]
V = 0.5
def knee_drop(f):
    def P(i):
        v = f.get(f"lm_{i}_visibility", np.nan); x, y = f.get(f"lm_{i}_x", np.nan), f.get(f"lm_{i}_y", np.nan)
        return None if not (v >= V) or not (-0.1 <= x <= 1.1 and -0.1 <= y <= 1.1) else np.array([x, y])
    pts = {i: P(i) for i in (11, 12, 23, 24, 25, 26)}
    if any(pts[i] is None for i in (11, 12, 23, 24)): return np.nan
    sh, hp = (pts[11] + pts[12]) / 2, (pts[23] + pts[24]) / 2
    ks = [pts[i] for i in (25, 26) if pts[i] is not None]
    t = np.linalg.norm(sh - hp)
    return np.nan if not ks or t < 1e-6 else float(np.mean([k[1] - hp[1] for k in ks]) / t)
for f in fr: f["knee_drop"] = knee_drop(f)
def best(key, sitting_is_low, grid):
    rows = [(f[key], f["_gt"] == "Sitting") for f in fr if f.get(key) == f.get(key)]
    n = len(rows); ns = sum(s for _, s in rows)
    out = []
    for t in grid:
        tp = sum(1 for v, s in rows if s and ((v <= t) if sitting_is_low else (v >= t)))
        tn = sum(1 for v, s in rows if not s and not ((v <= t) if sitting_is_low else (v >= t)))
        out.append((0.5 * (tp / ns + tn / (n - ns)), t, tp / ns, tn / (n - ns)))
    b = max(out)
    return f"{key:10s} available on {n:5d} of {len(fr)} frames ({ns} sitting): best balanced acc {100*b[0]:.1f}% at {b[1]} (sitting recall {100*b[2]:.0f}%, standing recall {100*b[3]:.0f}%)", out
for key, low, grid in (("thigh3d", False, range(20, 71, 5)), ("hip3d", True, range(100, 161, 5)), ("knee3d", True, range(100, 161, 5)),
                       ("knee_drop", True, [x / 100 for x in range(20, 71, 5)]), ("knee_angle", True, range(100, 161, 5)), ("hip_angle", True, range(100, 161, 5))):
    s, out = best(key, low, grid); print(s)
    print("     " + "  ".join(f"{t}:{100*a:.0f}" for a, t, _, _ in out))
# legs hidden (no knee with visibility >= 0.5): only the 3D guess is available
hid = [f for f in fr if f["knee_drop"] != f["knee_drop"]]
print(f"\nNo visible knee: {len(hid)} frames ({sum(f['_gt']=='Sitting' for f in hid)} sitting)")
for t in (30, 35, 40, 45, 50):
    tp = sum(1 for f in hid if f["_gt"] == "Sitting" and f["thigh3d"] >= t); ns = sum(f["_gt"] == "Sitting" for f in hid)
    tn = sum(1 for f in hid if f["_gt"] == "Standing" and f["thigh3d"] < t); nst = len(hid) - ns
    print(f"   thigh3d >= {t}: sitting recall {100*tp/max(1,ns):.0f}%, standing recall {100*tn/max(1,nst):.0f}%")
by = {}
for f in hid: by.setdefault(f["_clip"], []).append(f)
for c, v in sorted(by.items(), key=lambda kv: -len(kv[1]))[:12]:
    print(f"   {c:40s} n={len(v):4d} sitting {sum(f['_gt']=='Sitting' for f in v):4d}  thigh3d p50 standing {np.median([f['thigh3d'] for f in v if f['_gt']=='Standing'] or [np.nan]):5.1f} sitting {np.median([f['thigh3d'] for f in v if f['_gt']=='Sitting'] or [np.nan]):5.1f}")
