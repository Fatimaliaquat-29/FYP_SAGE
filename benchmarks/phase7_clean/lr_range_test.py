"""Learning-rate range test (Smith 2017, "Cyclical Learning Rates") for the DCOS recipe.

Starts from the same weights and data as DCOS and raises the learning rate a little after every optimizer step,
from 1e-6 to 0.03 (exponentially), recording the training loss. The useful range is where the loss falls
fastest; the rate where it starts to rise is too high. Warm-up, EMA-based validation and the scheduler are off for
this test only; nothing here is used as a model.

Usage: python -u lr_range_test.py [fraction]   (cwd = phase7_clean). Writes lr_range_test.csv and lr_range_test.png.
"""
import csv
import json
import math
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(r"D:\FYP\PROJECT FILES\main")
OUT = ROOT / "benchmarks" / "phase7_clean"
BASE = ROOT / "benchmarks" / "phase6_sweep" / "train_DCOS_effective_args.json"
LR_MIN, LR_MAX = 1e-6, 3e-2


def main():
    fraction = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    base = json.loads(BASE.read_text(encoding="utf-8"))
    args = dict(base["effective_args"])
    args.update({"project": str(OUT / "runs"), "name": "LR_RANGE_TEST", "exist_ok": True, "epochs": 1,
                 "fraction": fraction, "warmup_epochs": 0.0, "val": False, "plots": False, "save": False,
                 "workers": 2, "lr0": LR_MIN, "cos_lr": False, "close_mosaic": 0})
    rows, state = [], {"step": 0, "total": None}

    def on_train_batch_start(trainer):
        if state["total"] is None:
            state["total"] = len(trainer.train_loader)
        t = state["step"] / max(1, state["total"] - 1)
        lr = LR_MIN * (LR_MAX / LR_MIN) ** t
        for g in trainer.optimizer.param_groups:
            g["lr"] = lr
        state["lr"] = lr

    def on_train_batch_end(trainer):
        li = trainer.loss_items                                          # box, cls, dfl of this batch
        if isinstance(li, dict):
            if state["step"] == 0:
                print("loss keys:", list(li.keys()), flush=True)
            li = [li[k] for k in list(li.keys())[:3]]
            items = [float(v.detach().float().mean().cpu()) if hasattr(v, "detach") else float(v) for v in li]
        else:
            items = li.detach().float().cpu().tolist()
        rows.append({"step": state["step"], "lr": state["lr"], "box": items[0], "cls": items[1], "dfl": items[2],
                     "total": sum(items)})
        state["step"] += 1
        if state["step"] % 100 == 0:
            print(f"step {state['step']} lr {state['lr']:.6f} loss {sum(items):.3f}", flush=True)

    def save():
        with open(OUT / "lr_range_test.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    model = YOLO(base["starting_weights"])
    model.add_callback("on_train_batch_start", on_train_batch_start)
    model.add_callback("on_train_batch_end", on_train_batch_end)
    model.add_callback("on_train_epoch_end", lambda trainer: save())
    try:
        model.train(**args)
    except Exception as exc:        # a diverged loss can break the end-of-training steps; the curve is already saved
        print(f"training ended with {type(exc).__name__}: {exc}", flush=True)
    with open(OUT / "lr_range_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} steps recorded", flush=True)


if __name__ == "__main__":
    main()
