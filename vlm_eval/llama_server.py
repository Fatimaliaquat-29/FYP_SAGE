"""Start, check and stop llama-server for the S.A.G.E. VLM -- set up for an NVIDIA GPU.

    python vlm_eval/llama_server.py check                 # preflight: exe, CUDA build, GPU, port
    python vlm_eval/llama_server.py start                 # start in the background, wait for /health
    python vlm_eval/llama_server.py status                # health + what the log says about GPU / mmproj / VRAM
    python vlm_eval/llama_server.py ask --image F.jpg     # one real image question (proves vision works)
    python vlm_eval/llama_server.py stop                  # stops ONLY the process this script started

What "running on the GPU" means here, and how it is proven (``status``):
  * the binary is a CUDA build (ggml-cuda library next to it),
  * the log says CUDA found the NVIDIA device and offloaded all layers (-ngl 99),
  * the vision projector (mmproj) loaded -- without it the model cannot see images,
  * nvidia-smi shows the VRAM in use.

Defaults: Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M (downloaded by -hf on first start,
mmproj included), context 8192, ONE slot (--parallel 1) so the whole context is
available to a request -- an 8-frame verify request is ~1.5k+ tokens and would not
fit in the 2k per-slot share llama-server gives when it splits 8192 over 4 slots.
If the GPU runs out of memory the start is retried with -c 4096.

Find the server binary via --exe, then $SAGE_LLAMA_SERVER, then PATH, then the
winget install folder. Logs and the pid file go to vlm_eval/server/ (git-ignored).
"""

import argparse
import base64
import glob
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STATE_DIR = HERE / "server"
PID_FILE = STATE_DIR / "llama_server.pid.json"
DEFAULT_HF = "Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M"
DEFAULT_PORT = 8080
DEFAULT_CTX = 8192
FALLBACK_CTX = 4096
IS_WINDOWS = os.name == "nt"
EXE_NAME = "llama-server.exe" if IS_WINDOWS else "llama-server"


# =============================================================================
# Finding the binary and what it was built for
# =============================================================================

def find_server_exe(explicit=None):
    """Path to llama-server, or None."""
    for cand in (explicit, os.environ.get("SAGE_LLAMA_SERVER")):
        if cand and Path(cand).is_file():
            return Path(cand)
    on_path = shutil.which("llama-server")
    if on_path:
        return Path(on_path)
    if IS_WINDOWS:
        base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
        hits = sorted(glob.glob(str(base / "ggml.llamacpp*" / "**" / EXE_NAME), recursive=True))
        if hits:
            return Path(hits[0])
    return None


def backend_of(exe):
    """'cuda' / 'vulkan' / 'cpu' from the ggml backend libraries shipped next to the binary.

    A statically linked build has no separate libraries; that reports 'unknown' and
    the startup log (see parse_log) is then the only evidence.
    """
    folder = Path(exe).parent
    names = {p.name.lower() for p in folder.iterdir() if p.is_file()}
    has = lambda key: any(key in n and (n.endswith(".dll") or ".so" in n) for n in names)
    if has("ggml-cuda"):
        return "cuda"
    if has("ggml-vulkan"):
        return "vulkan"
    if has("ggml-cpu") or has("ggml-base"):
        return "cpu"
    return "unknown"


def nvidia_smi():
    """List of GPUs from nvidia-smi, or None if nvidia-smi is missing/fails."""
    exe = shutil.which("nvidia-smi")
    if exe is None and IS_WINDOWS:
        for cand in (r"C:\Windows\System32\nvidia-smi.exe",
                     r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"):
            if Path(cand).is_file():
                exe = cand
                break
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return parse_nvidia_smi(out.stdout)


def parse_nvidia_smi(text):
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            gpus.append({"name": parts[0], "driver": parts[1],
                         "memory_total_mib": int(float(parts[2])), "memory_used_mib": int(float(parts[3]))})
        except ValueError:
            continue
    return gpus


def port_free(port, host="127.0.0.1"):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) != 0


# =============================================================================
# Reading the llama-server log
# =============================================================================
# Patterns follow llama.cpp's log wording as of late 2025 (ggml_cuda_init,
# load_tensors, clip/mtmd). If a future build words things differently the
# field comes back None ("not seen"), never a false "yes".

_RE_CUDA_FOUND = re.compile(r"ggml_cuda_init: found (\d+) CUDA devices?", re.I)
_RE_CUDA_DEVICE = re.compile(r"Device (\d+): (.+?), compute capability ([\d.]+)", re.I)
_RE_VULKAN = re.compile(r"ggml_vulkan: Found (\d+) Vulkan devices?", re.I)
_RE_OFFLOAD = re.compile(r"offloaded (\d+)/(\d+) layers to GPU", re.I)
_RE_GPU_BUF = re.compile(r"\b(CUDA\d+)(?:_\w+)? (?:model |KV |compute )?buffer size\s*=\s*([\d.]+) MiB", re.I)
_RE_MMPROJ = re.compile(r"(mmproj|multimodal|clip_model_loader|mtmd)", re.I)
_RE_MMPROJ_OK = re.compile(r"(\bloaded\b|model name|projector type)", re.I)
_RE_FAIL = re.compile(r"(fail|error|cannot|unable)", re.I)
_RE_MMPROJ_FILE = re.compile(r"([^\s'\"]*mmproj[^\s'\"]*\.gguf)", re.I)
_RE_CLIP_BACKEND = re.compile(r"CLIP using (\w+) backend", re.I)
_RE_OOM = re.compile(r"(out of memory|cudaMalloc failed|failed to allocate|unable to allocate|"
                     r"ErrorOutOfDeviceMemory)", re.I)
_RE_LISTENING = re.compile(r"(server is listening on|HTTP server listening)", re.I)
_RE_ERROR = re.compile(r"(error|failed|exception)", re.I)


def parse_log(text):
    """What the startup log proves. Values are None when the log says nothing either way."""
    info = {
        "cuda_devices": None, "gpu_names": [], "vulkan_devices": None,
        "layers_offloaded": None, "all_layers_on_gpu": None,
        "gpu_buffers_mib": 0.0, "mmproj_loaded": None, "mmproj_file": None, "mmproj_backend": None,
        "oom": False, "listening": False, "error_lines": [],
    }
    for line in text.splitlines():
        if m := _RE_CUDA_FOUND.search(line):
            info["cuda_devices"] = int(m.group(1))
        if m := _RE_CUDA_DEVICE.search(line):
            info["gpu_names"].append(f"{m.group(2).strip()} (cc {m.group(3)})")
        if m := _RE_VULKAN.search(line):
            info["vulkan_devices"] = int(m.group(1))
        if m := _RE_OFFLOAD.search(line):
            done, total = int(m.group(1)), int(m.group(2))
            info["layers_offloaded"] = f"{done}/{total}"
            info["all_layers_on_gpu"] = done == total and total > 0
        if m := _RE_GPU_BUF.search(line):
            info["gpu_buffers_mib"] += float(m.group(2))
        if m := _RE_MMPROJ_FILE.search(line):
            info["mmproj_file"] = m.group(1)
        if _RE_MMPROJ.search(line):
            if _RE_FAIL.search(line):
                info["mmproj_loaded"] = False
            elif _RE_MMPROJ_OK.search(line) and info["mmproj_loaded"] is not False:
                info["mmproj_loaded"] = True
        if m := _RE_CLIP_BACKEND.search(line):
            info["mmproj_backend"] = m.group(1)
            info["mmproj_loaded"] = True
        if _RE_OOM.search(line):
            info["oom"] = True
        if _RE_LISTENING.search(line):
            info["listening"] = True
        if _RE_ERROR.search(line) and len(info["error_lines"]) < 15:
            info["error_lines"].append(line.strip()[:300])
    info["gpu_buffers_mib"] = round(info["gpu_buffers_mib"], 1)
    return info


# =============================================================================
# Start / stop
# =============================================================================

def build_command(exe, hf=DEFAULT_HF, model=None, mmproj=None, ngl=99, ctx=DEFAULT_CTX,
                  port=DEFAULT_PORT, parallel=1, extra=()):
    cmd = [str(exe)]
    if model:
        cmd += ["-m", str(model)]
        if mmproj:
            cmd += ["--mmproj", str(mmproj)]
    else:
        cmd += ["-hf", hf]
        if mmproj:
            cmd += ["--mmproj", str(mmproj)]
    cmd += ["-ngl", str(ngl), "-c", str(ctx), "--port", str(port), "--host", "127.0.0.1",
            "--parallel", str(parallel), "--jinja"]
    return cmd + list(extra)


def _popen_detached(cmd, log_path):
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    kwargs = {"stdout": log, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL}
    if IS_WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | 0x00000008  # DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True
    try:
        return subprocess.Popen(cmd, **kwargs)
    finally:
        log.close()   # the child keeps its own handle


def _health(port, timeout=2.0):
    import requests
    try:
        r = requests.get(f"http://127.0.0.1:{port}/health", timeout=timeout)
        return r.status_code, r.text[:200]
    except requests.RequestException as exc:
        return None, type(exc).__name__


def pid_alive(pid):
    if IS_WINDOWS:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True)
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start(cmd, port, wait_s=1800, log_path=None, log=print, poll_s=2.0):
    """Start ``cmd`` in the background and wait for /health == 200.

    Returns a dict: ok, pid, log_path, reason, log_info. The pid file is written
    as soon as the process exists, so ``stop`` works even if waiting is interrupted.
    """
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if not port_free(port):
        return {"ok": False, "reason": f"port {port} is already in use", "pid": None, "log_path": None}
    log_path = Path(log_path or STATE_DIR / f"llama_server_{time.strftime('%Y%m%d_%H%M%S')}.log")
    try:
        proc = _popen_detached(cmd, log_path)
    except OSError as exc:
        # e.g. WinError 4551 "An Application Control policy has blocked this file"
        return {"ok": False, "reason": f"could not launch: {exc}", "pid": None, "log_path": str(log_path)}
    PID_FILE.write_text(json.dumps({"pid": proc.pid, "port": port, "cmd": cmd, "log": str(log_path),
                                    "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2), encoding="utf-8")
    log(f"started pid {proc.pid}; log: {log_path}")
    t0 = time.time()
    while time.time() - t0 < wait_s:
        code = proc.poll()
        if code is not None:
            info = parse_log(log_path.read_text(encoding="utf-8", errors="replace"))
            PID_FILE.unlink(missing_ok=True)
            return {"ok": False, "pid": proc.pid, "log_path": str(log_path), "log_info": info,
                    "reason": f"process exited with code {code}" + (" (out of memory)" if info["oom"] else "")}
        status, _ = _health(port)
        if status == 200:
            info = parse_log(log_path.read_text(encoding="utf-8", errors="replace"))
            return {"ok": True, "pid": proc.pid, "log_path": str(log_path), "log_info": info,
                    "reason": f"healthy after {time.time() - t0:.0f} s"}
        time.sleep(poll_s)
    return {"ok": False, "pid": proc.pid, "log_path": str(log_path),
            "log_info": parse_log(log_path.read_text(encoding="utf-8", errors="replace")),
            "reason": f"not healthy after {wait_s} s (still running; downloading the model can take a while)"}


def stop(log=print):
    """Stop the process recorded in the pid file -- never anything else."""
    if not PID_FILE.exists():
        log("no pid file: this script has not started a server (nothing stopped)")
        return False
    rec = json.loads(PID_FILE.read_text(encoding="utf-8"))
    pid = int(rec["pid"])
    if not pid_alive(pid):
        log(f"pid {pid} is not running any more; removing stale pid file")
        PID_FILE.unlink(missing_ok=True)
        return False
    if IS_WINDOWS:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except OSError:
            os.kill(pid, signal.SIGTERM)
    for _ in range(20):
        if not pid_alive(pid):
            break
        time.sleep(0.25)
    alive = pid_alive(pid)
    if not alive:
        PID_FILE.unlink(missing_ok=True)
    log(f"stopped pid {pid}" if not alive else f"pid {pid} did not stop")
    return not alive


# =============================================================================
# One real image question
# =============================================================================

def ask_image(base_url, image_path, question="Describe this image in one sentence.", timeout=180,
              max_tokens=120):
    """Send one image + question, return (text, latency_s). Raises on HTTP/connection errors."""
    import requests
    data = Path(image_path).read_bytes()
    mime = "image/png" if str(image_path).lower().endswith(".png") else "image/jpeg"
    payload = {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode()}},
            {"type": "text", "text": question}]}],
        "max_tokens": max_tokens, "temperature": 0.0,
    }
    t0 = time.perf_counter()
    r = requests.post(base_url.rstrip("/") + "/v1/chat/completions", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"], time.perf_counter() - t0


# =============================================================================
# CLI
# =============================================================================

def report_check(exe, port, log=print):
    problems = []
    log(f"llama-server : {exe or 'NOT FOUND (use --exe or set SAGE_LLAMA_SERVER)'}")
    if exe is None:
        problems.append("llama-server not found")
    else:
        backend = backend_of(exe)
        log(f"build backend: {backend}")
        if backend != "cuda":
            problems.append(f"this is a {backend.upper()} build, not CUDA: download a CUDA build (see README)")
    gpus = nvidia_smi()
    if gpus is None:
        log("nvidia-smi  : not found / failed  -> NVIDIA driver missing or no NVIDIA GPU")
        problems.append("nvidia-smi not available")
    else:
        for g in gpus:
            log(f"GPU         : {g['name']}  driver {g['driver']}  "
                f"{g['memory_used_mib']}/{g['memory_total_mib']} MiB used")
    free = port_free(port)
    log(f"port {port}   : {'free' if free else 'IN USE'}")
    if not free:
        problems.append(f"port {port} in use")
    return problems


def report_log(info, log=print):
    log(f"  CUDA devices in log : {info['cuda_devices']}  {info['gpu_names']}")
    if info["vulkan_devices"]:
        log(f"  Vulkan devices      : {info['vulkan_devices']}  (Vulkan build -- not CUDA)")
    log(f"  layers on GPU       : {info['layers_offloaded']}  (all: {info['all_layers_on_gpu']})")
    log(f"  GPU buffers (log)   : {info['gpu_buffers_mib']} MiB")
    log(f"  mmproj loaded       : {info['mmproj_loaded']}  file={info['mmproj_file']}  backend={info['mmproj_backend']}")
    if info["oom"]:
        log("  OUT OF MEMORY reported in log")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["check", "start", "status", "stop", "ask"])
    p.add_argument("--exe", default=None)
    p.add_argument("--hf", default=DEFAULT_HF, help="Hugging Face repo:quant for -hf (default %(default)s)")
    p.add_argument("--model", default=None, help="local .gguf (use with --mmproj) instead of -hf")
    p.add_argument("--mmproj", default=None)
    p.add_argument("--ngl", type=int, default=99)
    p.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    p.add_argument("--no_ctx_fallback", action="store_true", help=f"do not retry with -c {FALLBACK_CTX} on OOM")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--wait", type=int, default=1800, help="seconds to wait for /health")
    p.add_argument("--allow_non_cuda", action="store_true", help="start even if the build is not CUDA")
    p.add_argument("--image", default=None, help="ask: image file to send")
    p.add_argument("--question", default="Describe this image in one sentence.")
    a = p.parse_args(argv)

    if a.action == "check":
        problems = report_check(find_server_exe(a.exe), a.port)
        print("OK" if not problems else "PROBLEMS:\n  - " + "\n  - ".join(problems))
        return 0 if not problems else 1

    if a.action == "stop":
        return 0 if stop() else 1

    if a.action == "status":
        code, body = _health(a.port)
        print(f"/health on port {a.port}: {code} {body}")
        if PID_FILE.exists():
            rec = json.loads(PID_FILE.read_text(encoding="utf-8"))
            print(f"started by this script: pid {rec['pid']} (alive: {pid_alive(int(rec['pid']))})")
            print("command: " + " ".join(rec["cmd"]))
            report_log(parse_log(Path(rec["log"]).read_text(encoding="utf-8", errors="replace")))
        gpus = nvidia_smi()
        for g in gpus or []:
            print(f"nvidia-smi: {g['name']} {g['memory_used_mib']}/{g['memory_total_mib']} MiB used")
        return 0 if code == 200 else 1

    if a.action == "ask":
        if not a.image:
            p.error("ask needs --image")
        text, lat = ask_image(f"http://127.0.0.1:{a.port}", a.image, a.question)
        print(f"[{lat:.1f} s] {text}")
        return 0

    # start
    exe = find_server_exe(a.exe)
    if exe is None:
        print("llama-server not found; pass --exe or set SAGE_LLAMA_SERVER")
        return 1
    backend = backend_of(exe)
    if backend != "cuda" and not a.allow_non_cuda:
        print(f"{exe} is a {backend.upper()} build. For the NVIDIA GPU use a CUDA build (see README), "
              "or pass --allow_non_cuda to start it anyway.")
        return 1
    ctxs = [a.ctx] + ([] if a.no_ctx_fallback or a.ctx <= FALLBACK_CTX else [FALLBACK_CTX])
    for ctx in ctxs:
        cmd = build_command(exe, a.hf, a.model, a.mmproj, a.ngl, ctx, a.port)
        print("command: " + " ".join(cmd))
        res = start(cmd, a.port, wait_s=a.wait)
        print(("STARTED: " if res["ok"] else "FAILED: ") + res["reason"])
        if res.get("log_info"):
            report_log(res["log_info"])
            if res["ok"] and res["log_info"]["mmproj_loaded"] is not True:
                print("  WARNING: no sign of the vision projector in the log -- the model may not see images. "
                      "Pass --mmproj <mmproj .gguf from the same HF repo>.")
            if not res["ok"]:
                for line in res["log_info"]["error_lines"][-8:]:
                    print("  log: " + line)
        if res["ok"]:
            for g in nvidia_smi() or []:
                print(f"  nvidia-smi: {g['name']} {g['memory_used_mib']}/{g['memory_total_mib']} MiB used")
            return 0
        if not (res.get("log_info") or {}).get("oom"):
            return 1
        print(f"out of memory at -c {ctx}" + (f"; retrying with -c {FALLBACK_CTX}" if ctx != ctxs[-1] else ""))
    return 1


if __name__ == "__main__":
    sys.exit(main())
