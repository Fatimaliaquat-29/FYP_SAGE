import pickle, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
name = sys.argv[1] if len(sys.argv) > 1 else "baseline"
frames = pickle.load(open(Path(__file__).parent / f"frames_{name}.pkl", "rb"))
frames = [f for f in frames if not f["_ignore"] and f["_gt"] in ("Standing", "Sitting", "Lying")]
print(len(frames), "scored frames")
for gt in ("Sitting", "Standing", "Lying"):
    for pred in ("Standing", "Sitting", "Lying", "Unknown"):
        if pred == gt: continue
        sel = [f for f in frames if f["_gt"] == gt and f["posture_label"] == pred]
        if len(sel) < 100: continue
        tags = Counter((f.get("other_labels") or "").split(",")[0] for f in sel)
        clips = Counter(f["_clip"] for f in sel)
        print(f"\nGT {gt} -> pred {pred}: {len(sel)} frames")
        print("  tags:", dict(tags.most_common(8)))
        print("  clips:", dict(clips.most_common(10)))
# tag reliability: for each tag, how often the predicted label equals GT
print("\nTag reliability (label when the tag fired vs GT):")
by = defaultdict(Counter)
for f in frames:
    by[(f.get("other_labels") or "").split(",")[0]][f["_gt"] == f["posture_label"]] += 1
for t, c in sorted(by.items(), key=lambda kv: -sum(kv[1].values())):
    n = sum(c.values()); print(f"  {t or '(none)':28s} n={n:5d} correct {100*c[True]/n:5.1f}%")
