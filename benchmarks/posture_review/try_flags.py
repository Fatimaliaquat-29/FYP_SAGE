"""A/B a set of pipeline_utils flags on the cached keypoints.  python try_flags.py [variant|-] FLAG=value ..."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness
import src.posture.pipeline_utils as pu
variant = None if len(sys.argv) < 2 or sys.argv[1] == "-" else sys.argv[1]
flags = dict(a.split("=", 1) for a in sys.argv[2:])
dump = flags.pop("DUMP", None)
for k, v in flags.items():
    setattr(pu, k, json.loads(v))
res, frames = harness.run(variant=variant, keep_frames=bool(dump))
if dump:
    import pickle
    pickle.dump(frames, open(Path(__file__).resolve().parent / f"frames_{dump}.pkl", "wb"))
harness.show(res, f"{variant or 'oct-cache'} {flags}")
BAD_GT = ("S0722_newTest",)
res2, _ = harness.run(variant=variant, skip=BAD_GT)
harness.show(res2, "  same, without S0722_newTest (its ground truth is wrong)")
