# vlm_eval: VLM bake-off on the team's own clips

Asks a vision-language model (served by llama.cpp's `llama-server`, OpenAI-compatible API)
about every clip in `Testing/` and scores the answers against the `*_gt.csv` sidecars.

The prompts, message building and answer parsing come from `src/vlm/`, which the
dashboard pipeline also uses, so what is measured here is exactly what runs live.

## Tasks

| task | requests | what is sent | scored against |
|---|---|---|---|
| `verify` | 1 per clip | 8 frames from the window an alert would carry: the fall motion +/- 2 s; for a clip with no fall, the most fall-like movement (sitting/lying/crouching down) +/- 2 s, else the middle 4 s | the clip's `fall` / `no_fall` label |
| `describe` | 1 per GT activity stretch (non-transition, >= 1 s) | 4 frames from inside the stretch | the stretch's activity, in the dashboard vocabulary (`walking standing sitting lying fallen not_in_view unknown`) |

## How clips get their labels

Written per clip into `manifest.csv` with the reason, so a person can check it:

1. explicit fall-window columns (5-6) in an M:SS-dialect GT -> `fall`
2. seconds-dialect GT: a row whose state is `Fall` or whose label says fall/falling/fallen/fell/collapse -> `fall`; otherwise `no_fall` (deliberate lying on a bed/sofa/floor is labelled without those words)
3. M:SS dialect: upright, then a TRUE `Transition`, then `Lying` -> `fall`
4. M:SS dialect: upright then `Lying` with nothing marking how they got there -> `ambiguous` (sent, but excluded from the headline metrics)
5. otherwise `no_fall`

GT `Crouching` is scored as `sitting` (same convention as `evaluate_real_footage._STATE_TO_LABEL`;
the dashboard vocabulary has no crouching). A `Lying` stretch after the fall in a fall clip is `fallen`.

Byte-identical videos in two sessions are de-duplicated by SHA-1 (first in sorted order kept);
if their GTs disagree that is listed under *Data warnings*. A video whose name is a near-miss
of its GT (`Foward_fall.mp4` / `Forward_fall_gt.csv`) is paired with a warning.

## Setting up llama-server on an NVIDIA GPU (Windows)

The model runs inside `llama-server` (llama.cpp), not in Python, so "GPU support" means
using a **CUDA build** of llama-server. The winget package (`ggml.llamacpp`) is a
Vulkan/CPU build and will not use CUDA.

1. Install a current NVIDIA driver; `nvidia-smi` must work in a terminal.
2. From https://github.com/ggml-org/llama.cpp/releases (latest release, Assets) download
   both `llama-<build>-bin-win-cuda-12.4-x64.zip` and `cudart-llama-bin-win-cuda-12.4-x64.zip`
   (names as of late 2025; a `cuda-13.x` pair may also be listed -- use either pair, but take
   both zips from the same pair; CUDA 12.4 needs driver 551.61 or newer).
   Unzip both into ONE folder, e.g. `C:\llama.cpp\`.
3. Point the scripts at it: `$env:SAGE_LLAMA_SERVER = "C:\llama.cpp\llama-server.exe"`
   (or pass `--exe`).
4. From the repo root:

```
python vlm_eval/llama_server.py check     # must print OK: CUDA build, GPU visible, port free
python vlm_eval/llama_server.py start     # first start downloads ~3.3 GB (model + mmproj) via -hf
python vlm_eval/llama_server.py status    # CUDA device, layers on GPU (37/37), mmproj loaded, VRAM
python vlm_eval/llama_server.py ask --image some_frame.jpg
python vlm_eval/llama_server.py stop      # stops only the server this script started
```

`start` runs `llama-server -hf Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M -ngl 99 -c 8192 --port 8080
--host 127.0.0.1 --parallel 1 --jinja` in the background, logs to `vlm_eval/server/`, waits for
`/health`, and on an out-of-memory failure retries once with `-c 4096`. `--parallel 1` matters:
with several slots llama-server splits the context between them and an 8-frame verify request
(~1.5k+ tokens) may no longer fit. If `-hf` cannot download (firewall), fetch the Q4_K_M `.gguf`
and the `mmproj` `.gguf` from the same Hugging Face repo and use
`start --model <model.gguf> --mmproj <mmproj.gguf>`.

Rough VRAM budget for a 6 GB card (estimate, not measured): model ~2.5 GB + mmproj ~0.8 GB +
KV cache at 8192 context ~1.2 GB + compute buffers -> roughly 5 GB. Check the real number with
`status` (nvidia-smi) on the actual machine.

Linux / Jetson: build llama.cpp with `-DGGML_CUDA=ON`; the same script works (`llama-server`
on PATH or `SAGE_LLAMA_SERVER`).

## Run

From the repo root, with `llama-server` already running on port 8080:

```
python vlm_eval/vlm_bakeoff.py --dry_run                          # plan + previews, sends nothing
python vlm_eval/vlm_bakeoff.py --limit_clips 3 --model qwen3-vl-4b --tag smoke4b
python vlm_eval/vlm_bakeoff.py --model qwen3-vl-4b --tag q3vl4b
python -m pytest vlm_eval tests/test_vlm_core.py -q                # tests (fake server only)
```

Useful flags: `--video_root DIR` (repeatable), `--tasks verify`, `--sampling greedy|qwen_card`
(default `qwen_card` = temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5, from the
Qwen3-VL model card), `--json_mode schema|object|off` (default `schema`: grammar-constrained
JSON), `--seed`, `--timeout`, `--max_side`, `--rotate NAME=cw|ccw|180`, `--overwrite`.
`--limit_clips N` takes clips round-robin over labels so a smoke run sees falls and non-falls.

## Outputs (`vlm_eval/runs/<tag>/`)

- `summary.md`, `summary.json` -- metrics, confusion tables, per-clip answers, data warnings
- `requests.jsonl` -- one line per request: window, timestamps, GT, raw model text, parsed answer, latency, errors (no images)
- `manifest.csv` -- every discovered clip, its label and why
- `previews/` -- contact sheet of the frames sent for each clip's verify request (git-ignored: they show people)

## Metrics, plainly

- **fall clips confirmed (recall)**: fall clips the model answered `fall`
- **fall clips dismissed as no_fall**: the dangerous error if the VLM were ever allowed to suppress alerts
- **no-fall clips rejected (specificity)** / **wrongly confirmed**
- `uncertain`, unparseable answers and request errors count as neither confirming nor rejecting

The clips are the same ones the detectors were tuned on, and any prompt change made after
looking at results is tuning on the test set; bump `PROMPT_VERSION` in `src/vlm/prompts.py`
and report before/after numbers.
