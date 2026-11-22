"""How fast does the training data loader feed batches with 0, 2 and 4 worker processes?
Reads the hardlink copy sage_v8_fixclips only (its label cache already exists). No training.
Usage: python -u loader_speed.py   (cwd = phase7_clean)"""
import json
import time
from pathlib import Path

from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset

ROOT = Path(r"D:\FYP\PROJECT FILES\main")
DATA = ROOT / "datasets" / "sage_v8_fixclips" / "data.yaml"
N = 40


def main():
    data = check_det_dataset(str(DATA))
    cfg = get_cfg(overrides={"imgsz": 640, "batch": 16, "workers": 0, "data": str(DATA), "seed": 0})
    out = {}
    for workers in (0, 2, 4):
        ds = build_yolo_dataset(cfg, data["train"], 16, data, mode="train", stride=32)
        dl = build_dataloader(ds, 16, workers, shuffle=True, rank=-1)
        it = iter(dl)
        next(it)                                   # first batch pays the worker start-up cost
        t0 = time.time()
        for _ in range(N):
            next(it)
        dt = time.time() - t0
        out[workers] = round(N / dt, 2)
        print(f"workers={workers}: {N / dt:.2f} batches/s ({16 * N / dt:.0f} images/s)", flush=True)
        del it, dl, ds
    Path("loader_speed.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
