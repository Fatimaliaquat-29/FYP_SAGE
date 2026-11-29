"""Pose tracks for offline evaluation: MediaPipe landmarks per sampled frame, cached as numbers.

The cache holds landmark coordinates only (no pixels), in a git-ignored folder, so a rule
change can be re-scored without re-running pose. Frames are read and dropped in memory.
"""

import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

ROT = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}


def cache_key(key_name, path, rotation, rate_hz):
    st = Path(path).stat()
    raw = f"{key_name}|{st.st_size}|{int(st.st_mtime)}|{rotation}|{rate_hz}|{cv2.__version__}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def default_runner(path):
    from ..run_clip import PoseRunner
    return PoseRunner()


def pose_track(path, rotation, rate_hz, cache_dir, key_name=None, runner_factory=None, use_cache=True):
    """(times, landmarks N x 33 x 4 with NaN rows when no person, world N x 33 x 3, (w, h), pose seconds).

    ``runner_factory(path)`` returns an object with ``__call__(frame_bgr, ts_ms) -> (lm, world)``
    and ``close()``; the default is MediaPipe Pose (the live pipeline's model).
    """
    path = Path(path)
    cache_dir = Path(cache_dir)
    cache = cache_dir / f"{cache_key(key_name or str(path), path, rotation, rate_hz)}.npz"
    if use_cache and cache.is_file():
        z = np.load(cache)
        return z["t"], z["lm"], z["world"], tuple(int(v) for v in z["size"]), float(z["pose_s"])
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / rate_hz)))
    runner = (runner_factory or default_runner)(path)
    ts, lms, worlds, size = [], [], [], None
    t0 = time.perf_counter()
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                if rotation in ROT:
                    frame = cv2.rotate(frame, ROT[rotation])
                size = (frame.shape[1], frame.shape[0])
                t = idx / fps
                lm, world = runner(frame, int(t * 1000))
                ts.append(t)
                lms.append(lm if lm is not None else np.full((33, 4), np.nan))
                worlds.append(world if world is not None else np.full((33, 3), np.nan))
            idx += 1
    finally:
        cap.release()
        runner.close()
    pose_s = time.perf_counter() - t0
    t = np.array(ts, float)
    lm = np.array(lms, float).reshape(-1, 33, 4)
    world = np.array(worlds, float).reshape(-1, 33, 3)
    size = size or (0, 0)
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, t=t, lm=lm, world=world, size=np.array(size), pose_s=np.array(pose_s))
    return t, lm, world, size, pose_s


def push_track(monitor, track, t_end_pad=1.0):
    """Feed a cached track to an AdherenceMonitor; returns every outcome it emits."""
    t, lm, world, (w, h), _ = track
    outs = []
    for i in range(len(t)):
        has = not np.isnan(lm[i, 0, 0])
        wl = world[i] if has and not np.isnan(world[i, 0, 0]) else None
        outs += monitor.push(float(t[i]), lm[i] if has else None, world=wl, frame_size=(w, h))
    outs += monitor.finalize((float(t[-1]) if len(t) else 0.0) + t_end_pad)
    return outs
