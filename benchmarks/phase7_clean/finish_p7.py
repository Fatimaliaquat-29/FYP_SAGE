"""Phase 7, morning of 2026-11-13: runs one at a time from here (two at once exhausted the 16 GB of RAM).

1. wait for the running ROT trainer (pid given) to exit; mark it DONE if best.pt exists and it exited cleanly
2. resume DARK from its last.pt (paused by hand at epoch 3), wait, mark DONE
after each run: score_p7.py and plot_p7.py. Writes to events.log like the supervisor did.

Usage: python -u finish_p7.py <ROT pid>   (cwd = phase7_clean)
"""
import csv
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r"D:\FYP\PROJECT FILES\main")
OUT = ROOT / "benchmarks" / "phase7_clean"
PY = ROOT / ".venv2" / "Scripts" / "python.exe"


def event(kind, msg):
    with open(OUT / "events.log", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {kind} {msg}\n")


def alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def epochs(run):
    rc = OUT / "runs" / run / "results.csv"
    return len(list(csv.DictReader(open(rc, encoding="utf-8")))) if rc.exists() else 0


def finished(run):
    """30 epochs logged, or Ultralytics stopped early (patience) and wrote the final validation."""
    log = (OUT / f"train_{run}.log").read_text(encoding="utf-8", errors="replace")
    return (OUT / "runs" / run / "weights" / "best.pt").exists() and (
        epochs(run) >= 30 or "epochs completed in" in log)


def score():
    for script in ("score_p7.py", "plot_p7.py"):
        with open(OUT / script.replace(".py", ".log"), "a", encoding="utf-8") as log:
            rc = subprocess.run([str(PY), "-u", str(OUT / script)], cwd=str(OUT), stdout=log, stderr=subprocess.STDOUT).returncode
        event("DONE" if rc == 0 else "FAILED", f"{script} exit {rc}")


def mark(run):
    if finished(run):
        (OUT / f"DONE_{run}").write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")
        event("DONE", f"train {run}: {epochs(run)} epochs")
        score()
    else:
        event("FAILED", f"train {run}: stopped after {epochs(run)} epochs without finishing")


def main():
    if sys.argv[1] != "dark-only":            # "dark-only": ROT already done and scored (resume after a pause)
        rot_pid = int(sys.argv[1])
        while alive(rot_pid):
            time.sleep(60)
        mark("ROT")
    event("START", "train DARK --resume (from last.pt)")
    with open(OUT / "train_DARK.log", "a", encoding="utf-8", errors="replace") as log:
        log.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} resume DARK =====\n")
        log.flush()
        rc = subprocess.run([str(PY), "-u", str(OUT / "train_p7.py"), "DARK", "--resume"], cwd=str(OUT),
                            stdout=log, stderr=subprocess.STDOUT).returncode
    event("EXIT", f"train DARK exit {rc}")
    mark("DARK")
    event("PIPELINE_END", "finish_p7 done")


if __name__ == "__main__":
    main()
