"""Phase 7: one-change-at-a-time runs against baseline DCOS (phase 6).

Base args = phase 6 DCOS's effective args (benchmarks/phase6_sweep/train_DCOS_effective_args.json), so the recipe is
identical; each run changes exactly one thing (see RUNS) plus project/name. Never trains on original datasets
(sage_v8_fixclips is a hardlink copy).

Two runs change the training images on the GPU, after the normal Ultralytics augmentation, through a callback
(no new package, no new dataset copy):
  ROT   each training image is turned 90 degrees left or right with probability 0.3 (boxes turned with it: exact for
        axis-aligned boxes), so the model sees people in a lying orientation.
  DARK  each training image is darkened with probability 0.3 (gamma 1.3-2.3, gain 0.5-0.9, sensor-like noise), so the
        model sees dim rooms.
Validation images are never changed.

Three runs change only the learning-rate schedule (phase 7b, Sir Khurram's suggestions, 2026-11-17). Ultralytics sets
the rate at the start of every epoch to lr0 * lf(epoch), and warm-up aims at the same lf(epoch); these runs replace lf:
  STEP  constant lr0 for 20 epochs, then lr0/10 (step decay)
  PLAT  constant lr0; divided by 10 when the total validation loss has not improved for 3 epochs (after warm-up),
        never below lr0*lrf (the DCOS floor). Like torch ReduceLROnPlateau(factor=0.1, patience=3)
  SGDR  cosine annealing with warm restarts, period 10 epochs (3 cycles), same lr0 -> lr0*lrf range as DCOS;
        patience 30 so early stopping cannot cut a cycle short (best.pt still keeps the best epoch)

Usage: python -u train_p7.py <RUN> [--resume]   (cwd = phase7_clean)
"""
import json
import math
import sys
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

ROOT = Path(r"D:\FYP\PROJECT FILES\main")
OUT = ROOT / "benchmarks" / "phase7_clean"
BASE = ROOT / "benchmarks" / "phase6_sweep" / "train_DCOS_effective_args.json"
RUNS = {
    "S0W": {},                                           # the DCOS recipe unchanged (seed 0); only the loader workers differ
    "S1": {"seed": 1},                                   # same recipe as DCOS, another seed: how big is luck?
    "SM": {"_weights": str(OUT / "weights" / "yolov8s.pt"), "batch": 8},   # bigger model (11.1 M weights vs 3.0 M)
    "ROT": {"_aug": "rot90"},
    "DARK": {"_aug": "dark"},
    "FRZ": {"freeze": 10},                               # keep the COCO backbone fixed, train neck + head only
    "LRH": {"lr0": 0.000294},                            # half the rate: just below the loss minimum of the range test
    "LRA": {"lr0": 0.000909},                            # the Ultralytics formula rate for 7 classes (range test: too high)
    "E60": {"epochs": 60},
    "NM7": {"data": str(OUT / "data_coco_names.yaml")},  # same data; sofa/table named as in COCO so all 7 head rows start from COCO
    "ROTDARK": {"_aug": "rot90+dark"},                   # exploratory combinations (only if the single runs justify them)
    "SMROT": {"_weights": str(OUT / "weights" / "yolov8s.pt"), "batch": 8, "_aug": "rot90"},
    "SM2": {"_weights": str(OUT / "weights" / "yolov8s.pt"), "batch": 8, "seed": 1},
    "STEP": {"_sched": "step"},                          # lr0 until epoch 20, then lr0/10
    "PLAT": {"_sched": "plateau"},                       # lr0, /10 when val loss stalls 3 epochs
    "SGDR": {"_sched": "sgdr", "patience": 30},          # cosine with warm restarts, period 10
}
STEP_AT, STEP_FACTOR = 20, 0.1
PLAT_FACTOR, PLAT_PATIENCE, PLAT_THRESHOLD = 0.1, 3, 1e-4     # threshold: relative, as torch's default
SGDR_PERIOD = 10
WORKERS = 1          # every phase-7 run: 1 loader worker for training images (DCOS used 0). Loader speed only; see PLAN.md
AUG_P = 0.3


def rot90_batch(batch, gen):
    img, boxes, idx = batch["img"], batch["bboxes"], batch["batch_idx"]
    if img.shape[-1] != img.shape[-2]:
        return batch
    pick = torch.rand(img.shape[0], generator=gen) < AUG_P
    left = torch.rand(img.shape[0], generator=gen) < 0.5
    boxes = boxes.clone()
    for i in torch.nonzero(pick).flatten().tolist():
        k = 1 if left[i] else 3
        img[i] = torch.rot90(img[i], k, dims=(-2, -1))
        m = idx == i
        x, y, w, h = boxes[m, 0].clone(), boxes[m, 1].clone(), boxes[m, 2].clone(), boxes[m, 3].clone()
        if k == 1:      # counter-clockwise: (x, y) -> (y, 1 - x)
            boxes[m, 0], boxes[m, 1] = y, 1 - x
        else:           # clockwise: (x, y) -> (1 - y, x)
            boxes[m, 0], boxes[m, 1] = 1 - y, x
        boxes[m, 2], boxes[m, 3] = h, w
    batch["bboxes"] = boxes
    return batch


def dark_batch(batch, gen):
    img = batch["img"]
    n = img.shape[0]
    pick = torch.rand(n, generator=gen) < AUG_P
    for i in torch.nonzero(pick).flatten().tolist():
        gamma = 1.3 + 1.0 * torch.rand(1, generator=gen).item()
        gain = 0.5 + 0.4 * torch.rand(1, generator=gen).item()
        sigma = 0.02 * torch.rand(1, generator=gen).item()
        x = img[i].float().clamp(0, 1).pow(gamma) * gain
        if sigma > 0:
            noise = torch.randn(x.shape, generator=gen).to(x.device) * sigma
            x = x + noise * (0.5 + x)            # a little more noise in brighter pixels, like a sensor
        img[i] = x.clamp(0, 1).to(img.dtype)
    return batch


def install_aug(model, kind, seed):
    fns = [{"rot90": rot90_batch, "dark": dark_batch}[k] for k in kind.split("+")]

    def fn(batch, gen):
        for f in fns:
            batch = f(batch, gen)
        return batch

    def on_train_start(trainer):
        gen = torch.Generator().manual_seed(1000 + seed)
        original = trainer.preprocess_batch

        def wrapped(batch):
            batch = original(batch)
            return fn(batch, gen) if trainer.model.training else batch
        trainer.preprocess_batch = wrapped
        print(f"AUG installed: {kind}, p={AUG_P}", flush=True)
    model.add_callback("on_train_start", on_train_start)


def make_lf(kind, lrf, warmup_epochs, state):
    if kind == "step":
        return lambda e: 1.0 if e < STEP_AT else STEP_FACTOR
    if kind == "sgdr":
        return lambda e: lrf + (1 - lrf) * 0.5 * (1 + math.cos(math.pi * (e % SGDR_PERIOD) / SGDR_PERIOD))
    if kind == "plateau":
        return lambda e: state["mult"]
    raise ValueError(kind)


def install_sched(model, kind):
    """Replace Ultralytics' lf (and the LambdaLR's lambdas) every time it sets the scheduler up. PLAT's state is kept
    in <run>/plat_state.json so a resumed run continues it."""
    state = {"mult": 1.0, "best": None, "bad": 0, "history": []}

    def state_file(trainer):
        return Path(trainer.save_dir) / "plat_state.json"

    def on_pretrain_routine_start(trainer):
        original = trainer._setup_scheduler

        def setup():
            original()
            if kind == "plateau" and state_file(trainer).exists():
                state.update(json.loads(state_file(trainer).read_text(encoding="utf-8")))
            lf = make_lf(kind, trainer.args.lrf, trainer.args.warmup_epochs, state)
            trainer.lf = lf
            trainer.scheduler.lr_lambdas = [lf] * len(trainer.optimizer.param_groups)
            print(f"SCHED installed: {kind}; lf(0..29) = " + " ".join(f"{lf(e):.3g}" for e in range(30))
                  if kind != "plateau" else f"SCHED installed: plateau, mult={state['mult']}", flush=True)
        trainer._setup_scheduler = setup

    def on_fit_epoch_end(trainer):
        if kind != "plateau":
            return
        m = trainer.metrics or {}
        keys = ("val/box_loss", "val/cls_loss", "val/dfl_loss")
        if not all(k in m for k in keys):
            print(f"PLAT: val losses missing in metrics ({sorted(m)}); no change", flush=True)
            return
        loss = float(sum(float(m[k]) for k in keys))
        e = trainer.epoch
        note = "warm-up (not counted)"
        if e + 1 > trainer.args.warmup_epochs:
            if state["best"] is None or loss < state["best"] * (1 - PLAT_THRESHOLD):
                state["best"], state["bad"], note = loss, 0, "improved"
            else:
                state["bad"] += 1
                note = f"no improvement {state['bad']}/{PLAT_PATIENCE}"
                if state["bad"] >= PLAT_PATIENCE and state["mult"] > trainer.args.lrf * 1.0001:
                    state["mult"] = max(state["mult"] * PLAT_FACTOR, trainer.args.lrf)
                    state["bad"] = 0
                    note += f" -> lr x{PLAT_FACTOR}, multiplier now {state['mult']:.3g}"
        state["history"].append({"epoch": e + 1, "val_loss": round(loss, 5), "mult": state["mult"], "note": note})
        state_file(trainer).write_text(json.dumps(state, indent=1), encoding="utf-8")
        print(f"PLAT epoch {e + 1}: val loss {loss:.4f}, {note}", flush=True)

    model.add_callback("on_pretrain_routine_start", on_pretrain_routine_start)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)


def val_loader_in_main_process(model):
    """Ultralytics gives the validation loader 2x the workers. Each worker process reserves several GB of Windows
    commit memory (the WinError 1455 crashes of earlier phases), so validation images are loaded in the main process."""
    def on_pretrain_routine_start(trainer):
        original = trainer.get_dataloader

        def get_dataloader(dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "train":
                return original(dataset_path, batch_size=batch_size, rank=rank, mode=mode)
            keep, trainer.args.workers = trainer.args.workers, 0
            try:
                return original(dataset_path, batch_size=batch_size, rank=rank, mode=mode)
            finally:
                trainer.args.workers = keep
        trainer.get_dataloader = get_dataloader
    model.add_callback("on_pretrain_routine_start", on_pretrain_routine_start)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in RUNS:
        sys.exit(f"usage: train_p7.py {'|'.join(RUNS)} [--resume]")
    if Path.cwd().resolve() != OUT.resolve():
        sys.exit(f"STOP: run from {OUT}")
    run_dir = OUT / "runs" / name
    print(f"ultralytics {ultralytics.__version__}  torch {torch.__version__}  cuda {torch.cuda.is_available()}", flush=True)
    base = json.loads(BASE.read_text(encoding="utf-8"))
    change = dict(RUNS[name])
    aug = change.pop("_aug", None)
    sched = change.pop("_sched", None)
    start = change.pop("_weights", base["starting_weights"])
    seed = change.get("seed", base["effective_args"]["seed"])
    if "--resume" in sys.argv:
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            sys.exit(f"STOP: cannot resume, {last} not found")
        model = YOLO(str(last))
        val_loader_in_main_process(model)
        if aug:
            install_aug(model, aug, seed)
        if sched:
            install_sched(model, sched)
        model.train(resume=True)
        return
    if run_dir.exists():
        sys.exit(f"STOP: {run_dir} already exists")
    args = dict(base["effective_args"])
    args.update(change)
    args["workers"] = WORKERS
    args.update({"project": str(OUT / "runs"), "name": name, "exist_ok": False})
    for k, v in (a.split("=", 1) for a in sys.argv[2:] if "=" in a):     # test overrides, e.g. epochs=1 fraction=0.02
        args[k] = type(args[k])(v) if args.get(k) is not None and not isinstance(args[k], bool) else json.loads(v)
    if not Path(args["data"]).exists():
        sys.exit(f"STOP: data not found {args['data']}")
    if not Path(start).exists():
        sys.exit(f"STOP: starting weights not found {start}")
    OUT.joinpath(f"train_{args['name']}_effective_args.json").write_text(json.dumps(
        {"baseline": "phase6 DCOS", "change_vs_DCOS": RUNS[name], "aug_probability": AUG_P if aug else None, "schedule": sched,
         "starting_weights": start, "effective_args": args}, indent=2, default=str), encoding="utf-8")
    print("CHANGE vs DCOS:", RUNS[name], flush=True)
    model = YOLO(start)
    val_loader_in_main_process(model)
    if aug:
        install_aug(model, aug, seed)
    if sched:
        install_sched(model, sched)
    model.train(**args)


if __name__ == "__main__":
    main()
