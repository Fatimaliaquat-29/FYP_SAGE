"""Phase 7 images: the learning-rate range test, training curves, and people found per held-out set.

Reads lr_range_test.csv, runs/<RUN>/results.csv (DCOS's from phase 6) and p7_scores.json. Run with cwd = phase7_clean.
Writes lr_range_test.png, training_curves.png, person_recall_by_set.png.
"""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(r"D:\FYP\PROJECT FILES\main")
OUT = ROOT / "benchmarks" / "phase7_clean"
P6 = ROOT / "benchmarks" / "phase6_sweep"
# Okabe-Ito colours (distinguishable with the common colour-vision deficiencies) + a line style per run,
# so no run is identified by colour alone.
STYLE = {"DCOS": ("#000000", "-"), "S0W": ("#7a7a7a", "--"), "S1": ("#7a7a7a", ":"), "SM": ("#D55E00", "-"),
         "ROT": ("#0072B2", "-"), "DARK": ("#009E73", "-"), "LRH": ("#CC79A7", "-"), "FRZ": ("#E69F00", "-"),
         "NM7": ("#56B4E9", "-"), "LRA": ("#CC79A7", "--"), "E60": ("#E69F00", "--"),
         "ROTDARK": ("#0072B2", "--"), "SMROT": ("#D55E00", "--"), "SM2": ("#D55E00", ":"),
         "STEP": ("#CC79A7", "-."), "PLAT": ("#E69F00", "-."), "SGDR": ("#0072B2", "-.")}
SCHED_RUNS = ["DCOS", "S1", "STEP", "PLAT", "SGDR"]
INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e3e3e3"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8})


def lr_range():
    src = OUT / "lr_range_test.csv"
    if not src.exists():
        return
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(src, encoding="utf-8"))]
    ema, beta, xs, ys, raw = None, 0.95, [], [], []
    for i, r in enumerate(rows):
        t = r["total"] if math.isfinite(r["total"]) else float("nan")
        if t != t:
            continue
        ema = t if ema is None else beta * ema + (1 - beta) * t
        xs.append(r["lr"])
        ys.append(ema / (1 - beta ** (i + 1)))
        raw.append(t)
    skip = 80                                   # the first steps only show the average settling
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(xs[skip:], raw[skip:], color="#c9c9c9", linewidth=0.8, label="each batch")
    ax.plot(xs[skip:], ys[skip:], color="#0072B2", linewidth=2, label="smoothed")
    lo = min(range(skip, len(ys)), key=lambda i: ys[i])
    ax.axvline(xs[lo], color=MUTED, linewidth=1, linestyle=":")
    ax.annotate(f"lowest loss\n{xs[lo]:.1e}", (xs[lo], ys[lo]), xytext=(-70, 60), textcoords="offset points", color=MUTED,
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
    top = max(ys[skip:]) * 1.02
    for lr, name, dy in ((0.000294, "LRH 0.000294", 0.0), (0.000588, "ours 0.000588", -0.25), (0.001176, "LR2 0.001176", -0.5)):
        ax.axvline(lr, color="#D55E00", linewidth=1.2)
        ax.text(lr * 1.04, top + dy, name, color="#D55E00", va="top", fontsize=9)
    ax.set_xscale("log")
    ax.set_ylim(min(ys[skip:]) - 0.3, top + 0.1)
    ax.set_xlabel("learning rate (raised a little after every batch)")
    ax.set_ylabel("training loss (box + class + dfl)")
    ax.set_title("Learning-rate range test, DCOS recipe: the loss is flat and lowest from about 2e-4 to 6e-4, and rises above about 8e-4",
                 loc="left", fontsize=11)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "lr_range_test.png", dpi=140)
    plt.close(fig)


def results(run):
    p = (P6 if run == "DCOS" else OUT) / "runs" / run / "results.csv"
    if not p.exists():
        return None
    return [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(open(p, encoding="utf-8"))]


def curves():
    runs = [(r, results(r)) for r in STYLE]
    runs = [(r, d) for r, d in runs if d]
    if not runs:
        return
    panels = [("lr/pg0", "learning rate"), ("train/box_loss", "training box loss"),
              ("metrics/mAP50-95(B)", "validation mAP50-95"), ("val/box_loss", "validation box loss")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    for ax, (key, title) in zip(axes.flat, panels):
        for run, d in runs:
            col, ls = STYLE[run]
            x, y = [r["epoch"] for r in d], [r[key] for r in d]
            ax.plot(x, y, color=col, linestyle=ls, linewidth=2 if run != "DCOS" else 2.4, label=run)
            ax.annotate(run, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", color=col, fontsize=8, va="center")
        ax.set_title(title, loc="left", fontsize=11)
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    axes[0, 0].legend(frameon=False, ncol=3, fontsize=8)
    fig.suptitle("Phase 7 training curves (DCOS = baseline; runs still training appear as partial curves)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=140)
    plt.close(fig)


def schedules():
    """Learning-rate schedule runs (phase 7b): rate, total training loss, total validation loss, val mAP50-95."""
    runs = [(r, results(r)) for r in SCHED_RUNS]
    runs = [(r, d) for r, d in runs if d]
    if len(runs) < 2:
        return
    tot = lambda r, pre: r[f"{pre}/box_loss"] + r[f"{pre}/cls_loss"] + r[f"{pre}/dfl_loss"]
    panels = [("learning rate", lambda r: r["lr/pg0"]), ("training loss (box + cls + dfl)", lambda r: tot(r, "train")),
              ("validation loss (box + cls + dfl)", lambda r: tot(r, "val")),
              ("validation mAP50-95", lambda r: r["metrics/mAP50-95(B)"])]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    for ax, (title, f) in zip(axes.flat, panels):
        for run, d in runs:
            col, ls = STYLE[run]
            x, y = [r["epoch"] for r in d], [f(r) for r in d]
            ax.plot(x, y, color=col, linestyle=ls, linewidth=2.4 if run == "DCOS" else 2, label=run)
            ax.annotate(run, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", color=col, fontsize=8, va="center")
        ax.set_title(title, loc="left", fontsize=11)
    axes[0, 0].set_yscale("log")
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    axes[0, 0].legend(frameon=False, ncol=3, fontsize=8)
    fig.suptitle("Learning-rate schedules (DCOS = cosine baseline, S1 = DCOS with another seed)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "schedule_curves.png", dpi=140)
    plt.close(fig)


def recall():
    src = OUT / "p7_scores.json"
    if not src.exists():
        return
    res = json.loads(src.read_text(encoding="utf-8"))
    ms = [m for m in res["models"] if m not in ("A", "C")]
    sets = ["heldout_objects", "reserved388_partial", "round6_heldout", "exdark_test"]
    fig, axes = plt.subplots(1, len(sets), figsize=(3.6 * len(sets), 4.6))
    for ax, s in zip(axes, sets):
        n = res["person"][ms[0]][s][1]
        band = res["band"][s]
        ax.axhspan(band["min"] / n, band["max"] / n, color="#d9d9d9", zorder=0)
        for i, m in enumerate(ms):
            k = res["person"][m][s][0]
            col = STYLE.get(m, ("#444444", "-"))[0]
            ax.bar(i, k / n, width=0.62, color=col, zorder=2)
            ax.text(i, k / n + 0.012, str(k), ha="center", fontsize=8, color=INK)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels(ms, rotation=60, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(f"{s}\n(N = {n})", loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("share of labelled people found (IoU 0.5)")
    fig.suptitle("People found per held-out set. Grey band = spread of the unchanged DCOS recipe (training luck). PROVISIONAL labels.",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "person_recall_by_set.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    lr_range()
    curves()
    schedules()
    recall()
    print("plots written")
