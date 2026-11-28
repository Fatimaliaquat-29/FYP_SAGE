"""Phase 7 scoring: A (control), C, DCOS (baseline) and every finished phase-7 run, same harness as phases 5 and 6.

Reuses benchmarks/phase6_sweep/score_p6.py (which reuses phase5_v8/score_v8.py unchanged: prediction, matching,
exact McNemar, empty room, box fit). A, C and DCOS were scored in phase 6 with the same harness and weights; their
cached results were copied here and the A control is re-checked from them on every run of this script.
Applies DECISION_RULE.md: each run vs DCOS, plus the spread of the DCOS-recipe replicates (training luck).
Writes p7_scores.json and RESULTS.md. Run with cwd = phase7_clean.
"""
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(r"D:\FYP\PROJECT FILES\main")
OUT = ROOT / "benchmarks" / "phase7_clean"
P5 = ROOT / "benchmarks" / "phase5_v8"
P6 = ROOT / "benchmarks" / "phase6_sweep"
sys.path.insert(0, str(P6))
sys.dont_write_bytecode = True
import score_p6 as sp  # noqa: E402

sv = sp.sv
BASE = "DCOS"
REPLICATES = ["S0W", "S1"]                       # the DCOS recipe again: same seed with 2 loader workers, and seed 1
ORDER = ["A", "C", "DCOS", "S0W", "S1", "SM", "ROT", "DARK", "LRH", "FRZ", "NM7", "LRA", "E60", "ROTDARK", "SMROT", "SM2", "STEP", "PLAT", "SGDR"]
DESC = {"A": "v7 (13 classes, old data)", "C": "phase-5 model (linear schedule, without the 4 clips)",
        "DCOS": "baseline: phase-6 DCOS (4 clips re-added + cosine schedule), seed 0",
        "S0W": "DCOS recipe again, seed 0, 2 loader workers (replicate)",
        "S1": "DCOS recipe again, seed 1 (replicate)",
        "SM": "bigger model: YOLOv8s instead of YOLOv8n",
        "ROT": "+ turn 30% of training images 90 degrees (lying orientation)",
        "DARK": "+ darken 30% of training images (dim rooms)",
        "FRZ": "backbone frozen (first 10 layers keep their COCO weights)",
        "LRH": "learning rate halved (0.000294)",
        "NM7": "sofa/table named as in COCO during training (all 7 class rows start from COCO)",
        "LRA": "learning rate 0.000909 (Ultralytics formula for 7 classes)",
        "E60": "60 epochs instead of 30",
        "ROTDARK": "ROT + DARK together (exploratory)",
        "SMROT": "YOLOv8s + ROT (exploratory)",
        "SM2": "YOLOv8s again, seed 1 (replicate of SM)",
        "STEP": "schedule: lr0 for 20 epochs, then lr0/10 (step decay)",
        "PLAT": "schedule: lr0, divided by 10 when validation loss stalls 3 epochs",
        "SGDR": "schedule: cosine with warm restarts every 10 epochs"}
PERSON_SETS = ("reserved388_partial", "round6_heldout")


def weights(m):
    if m == "A":
        return sv.MODELS["A"]
    if m == "C":
        return P5 / "runs" / "C" / "weights" / "best.pt"
    if m == "DCOS":
        return P6 / "runs" / "DCOS" / "weights" / "best.pt"
    p = OUT / "runs" / m / "weights" / "best.pt"
    return p if (OUT / f"DONE_{m}").exists() and p.exists() else None


def results_csv(m):
    return {"C": P5, "DCOS": P6}.get(m, OUT) / "runs" / m / "results.csv"


sp.OUT, sp.CACHE, sp.weights, sp.results_csv = OUT, OUT / "cache", weights, results_csv


def cls_hits(hits, s, cls, thr="0.5", clip=None):
    sel = [r for r in hits.values() if r["set"] == s and r["cls"] == cls and (clip is None or r["clip"] == clip)]
    return sum(r[f"hit_iou{thr}"] for r in sel), len(sel)


def main():
    sp.CACHE.mkdir(exist_ok=True)
    gts, gt7 = {}, {}
    for s, d in sv.SETS.items():
        gts[s], _ = sv.load_set(d)
        gt7[s] = {p.name: [tuple(b) for c, b in sv.to7_gt(v, s in sv.SETS13) if c == 0] for p, v in gts[s].items()}
    ms = [m for m in ORDER if weights(m) is not None]
    for m in ms:
        cf = sp.CACHE / f"{m}.json"
        if not cf.exists() or json.loads(cf.read_text())["weights"] != str(weights(m)):
            print(f"scoring {m} ...", flush=True)
            sp.score_one(m, gts)
    cache = {m: json.loads((sp.CACHE / f"{m}.json").read_text(encoding="utf-8")) for m in ms}
    hits = {m: {(r["set"], r["image"], r["box_idx"]): r for r in sp.load_hits(m)} for m in ms}

    control = {}
    for s, (kr, nr) in sv.CONTROL.items():
        k, n = cls_hits(hits["A"], s, 0)
        control[s] = {"measured": [k, n], "recorded": [kr, nr], "reproduced": (k, n) == (kr, nr)}
    ok = all(v["reproduced"] for v in control.values())
    res = {"generated": datetime.now().isoformat(timespec="seconds"), "models": ms, "desc": DESC, "control": control,
           "cache": cache, "val": {m: sp.val_metrics(m) for m in ms}, "paired_vs_base": {}, "verdict": {},
           "box_fit": {m: sp.box_fit(m, gt7) for m in ms}, "person": {}, "bed": {}, "clips": {}, "band": {}}
    for m in ms:
        res["person"][m] = {s: cls_hits(hits[m], s, 0) for s in sv.SETS}
        res["bed"][m] = {s: cls_hits(hits[m], s, 1) for s in sv.SETS}
    clips = defaultdict(set)
    for r in hits[BASE].values():
        if r["cls"] == 0 and r["set"] in PERSON_SETS:
            clips[r["set"]].add(r["clip"])
    for s in PERSON_SETS:
        for c in sorted(clips[s]):
            res["clips"][f"{s}|{c}"] = {m: cls_hits(hits[m], s, 0, clip=c) for m in ms}
    reps = [BASE] + [m for m in REPLICATES if m in ms]
    for s in sv.SETS:
        v = [res["person"][m][s][0] for m in reps]
        res["band"][s] = {"runs": reps, "min": min(v), "max": max(v)}
    if ok:
        for m in ms:
            if m == BASE:
                continue
            pp = {f"{s}|{t}": sp.paired(hits[BASE], hits[m], s, t) for s in sv.SETS for t in sv.IOUS}
            res["paired_vs_base"][m] = pp
            res["verdict"][m] = sp.verdict({s: pp[f"{s}|0.5"] for s in sv.SETS}, BASE, m)
    (OUT / "p7_scores.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    write_md(res, ok)
    print("vs DCOS:", res["verdict"], flush=True)
    return 0 if ok else 1


def write_md(res, ok):
    ms, cache = res["models"], res["cache"]
    new = [m for m in ms if m not in ("A", "C", BASE)]
    L = ["# Phase 7 RESULTS (updated after every finished run)", "", sv.PROVISIONAL, "",
         f"Generated {res['generated']}. Same harness as phases 5 and 6 (conf 0.4, imgsz 640, greedy same-class "
         "matching, exact McNemar). Rule: DECISION_RULE.md (written before training). Baseline = DCOS.", "",
         "| model | what it is |", "|---|---|"] + [f"| {m} | {res['desc'][m]} |" for m in ms]
    L += ["", "## Control (A, person, IoU 0.5)", "", "| set | recorded | measured | ok |", "|---|---|---|---|"]
    for s, v in res["control"].items():
        L.append(f"| {s} | {v['recorded'][0]}/{v['recorded'][1]} | {v['measured'][0]}/{v['measured'][1]} | "
                 f"{'yes' if v['reproduced'] else '**NO**'} |")
    if not ok:
        L += ["", "**CONTROL FAILED: no comparison reported.**"]
        (OUT / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        return
    L += ["", "## Verdicts vs DCOS (person, IoU 0.5, round6_heldout + reserved388_partial)", ""]
    for m in new:
        pc = res["paired_vs_base"][m]
        L.append(f"- **{m} ({res['desc'][m]}): {res['verdict'][m]}.** " + "; ".join(
            f"{s}: {m}-only {pc[s + '|0.5']['b_only']} vs DCOS-only {pc[s + '|0.5']['a_only']}, "
            f"p = {pc[s + '|0.5']['mcnemar_p']:.3g}" for s in sv.DECISION_SETS))
    L += ["", "## People found, IoU 0.5 (decision threshold)", "",
          "\"luck band\" = lowest to highest score among the runs of the unchanged DCOS recipe ("
          + ", ".join(res["band"][sv.DECISION_SETS[0]]["runs"]) + "). A run inside the band is not distinguishable "
          "from training luck on that set.", "",
          "| set | N | " + " | ".join(ms) + " | luck band |", "|---|---|" + "---|" * (len(ms) + 1)]
    for s in sv.SETS:
        n = res["person"][ms[0]][s][1]
        b = res["band"][s]
        cells = []
        for m in ms:
            k = res["person"][m][s][0]
            fp = cache[m]["stats"][s]["0.5"].get("person", {}).get("fp", 0)
            mark = "**" if m in new and m not in REPLICATES and k > b["max"] else ""
            cells.append(f"{mark}{k}{mark} (fp {fp})")
        L.append(f"| {s} | {n} | " + " | ".join(cells) + f" | {b['min']}–{b['max']} |")
    L += ["", "Bold = above the luck band. Paired vs DCOS (run-only / DCOS-only boxes, exact McNemar p):", "",
          "| set | " + " | ".join(new) + " |", "|---|" + "---|" * len(new)]
    for s in sv.SETS:
        row = []
        for m in new:
            v = res["paired_vs_base"][m][f"{s}|0.5"]
            row.append(f"{v['b_only']} / {v['a_only']}, p {v['mcnemar_p']:.3g}")
        L.append(f"| {s} | " + " | ".join(row) + " |")
    L += ["", "## People found per clip (IoU 0.5)", "", "| set | clip | N | " + " | ".join(ms) + " |",
          "|---|---|---|" + "---|" * len(ms)]
    for key, v in res["clips"].items():
        s, c = key.split("|")
        L.append(f"| {s} | {c} | {v[ms[0]][1]} | " + " | ".join(str(v[m][0]) for m in ms) + " |")
    L += ["", "## Beds found (IoU 0.5)", "", "| set | N | " + " | ".join(ms) + " |", "|---|---|" + "---|" * len(ms)]
    for s in sv.SETS:
        n = res["bed"][ms[0]][s][1]
        if n:
            L.append(f"| {s} | {n} | " + " | ".join(str(res["bed"][m][s][0]) for m in ms) + " |")
    L += ["", "## Empty-room person false positives (4,101 frames)", "", "| model | frames with a person box | boxes |",
          "|---|---|---|"] + [f"| {m} | {cache[m]['empty_room']['fp_frames']}/{cache[m]['empty_room']['frames']} | "
                              f"{cache[m]['empty_room']['person_boxes']} |" for m in ms]
    L += ["", "## Other classes, IoU 0.5 (tp/N, fp)", "", "| set | class | " + " | ".join(ms) + " |",
          "|---|---|" + "---|" * len(ms)]
    for s in sv.SETS:
        if s == "cauca_s10":
            continue
        for c in sv.NAMES[1:]:
            cells, any_gt = [], False
            for m in ms:
                st = cache[m]["stats"][s]["0.5"].get(c, {"tp": 0, "fp": 0, "fn": 0})
                n = st["tp"] + st["fn"]
                any_gt |= n > 0
                cells.append(f"{st['tp']}/{n} (fp {st['fp']})")
            if any_gt:
                L.append(f"| {s} | {c} | " + " | ".join(cells) + " |")
    L += ["", "## Person box fit on own footage (phase-5 box_fit method; 475 labelled people)", "",
          "| model | matched | median coverage | good | tight (<90% covered) | loose (>25% extra) | very loose (>2x) |",
          "|---|---|---|---|---|---|---|"]
    for m in ms:
        b = res["box_fit"][m]
        if b:
            L.append(f"| {m} | {b['matched']} | {b['median_cov']:.0%} | {b['good']} | {b['tight']} | {b['loose']} | {b['very_loose']} |")
    L += ["", "## Val metrics (same val set for C, DCOS and every phase-7 run; best.pt epoch)", "",
          "| model | best epoch | epochs run | mAP50 | mAP50-95 |", "|---|---|---|---|---|"]
    for m in ms:
        v = res["val"][m]
        if v:
            L.append(f"| {m} | {v['best_epoch']} | {v['epochs_logged']} | {v['mAP50']:.3f} | {v['mAP50-95']:.3f} |")
    L += ["", "## Losses (box + cls + dfl, as logged; lowest validation loss and the last epoch)", "",
          "| model | epochs | lowest val loss (epoch) | last val loss | last train loss | last lr |",
          "|---|---|---|---|---|---|"]
    for m in ms:
        rows = loss_rows(m)
        if rows:
            low = min(rows, key=lambda r: r["val"])
            L.append(f"| {m} | {len(rows)} | {low['val']:.3f} ({low['epoch']}) | {rows[-1]['val']:.3f} | "
                     f"{rows[-1]['train']:.3f} | {rows[-1]['lr']:.2g} |")
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def loss_rows(m):
    import csv
    for d in (OUT / "runs" / m, OUT.parent / "phase6_sweep" / "runs" / m):
        p = d / "results.csv"
        if p.exists():
            out = []
            for r in csv.DictReader(open(p, encoding="utf-8")):
                r = {k.strip(): float(v) for k, v in r.items()}
                out.append({"epoch": int(r["epoch"]), "lr": r["lr/pg0"],
                            "train": r["train/box_loss"] + r["train/cls_loss"] + r["train/dfl_loss"],
                            "val": r["val/box_loss"] + r["val/cls_loss"] + r["val/dfl_loss"]})
            return out
    return []


if __name__ == "__main__":
    sys.exit(main())
