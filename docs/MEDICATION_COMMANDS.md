# Medication adherence: command reference

Every command for the medication-adherence module in one place. Run from the repository root
in PowerShell, with the project environment active:

```powershell
.\.venv\Scripts\Activate.ps1
$env:YOLO_OFFLINE = "1"          # stops Ultralytics from going online
```

Ground rules (from the project brief): frames are never written to disk and are only sent to a
llama-server on the same machine; Toyota Smarthome data stays local; the **test split is run
once** at the end, never for tuning; back up the dashboard database before any migration.

---

## 1. VLM server (NVIDIA GPU laptop only)

The dev laptop cannot run it: Windows Smart App Control blocks `llama-server.exe` there and it has
no NVIDIA GPU. Do not turn Smart App Control off. Setup details: `vlm_eval/README.md`.

```powershell
python vlm_eval/llama_server.py check     # must say OK: CUDA build, GPU visible, port 8080 free
python vlm_eval/llama_server.py start     # first start downloads Qwen3-VL-4B Q4_K_M (~3.3 GB)
python vlm_eval/llama_server.py status    # CUDA device, layers on GPU, mmproj (vision) loaded, VRAM
python vlm_eval/llama_server.py ask --image some_frame.jpg --question "Describe this image in one sentence."
python vlm_eval/llama_server.py stop      # stops only the server this script started
```

## 2. Medication VLM smoke test (real model)

Needs the server from step 1. Team clips contain no medicine, so `--truth not_taken` makes any YES
count as a wrong YES. A few clips show the pipeline works with the real model; they do **not**
measure accuracy.

```powershell
python -m src.adherence.eval.vlm_smoke `
    --video "Testing/Hussain Testing 7-23-26/normal.mp4" `
    --video "Testing/Hussain Testing 7-23-26/old.mp4" `
    --truth not_taken
```

Useful options:

| Option | What it does |
|---|---|
| `--forms tablet,direct,spoon,cup` | which questions to ask (default: all four) |
| `--repeat 2` | rounds over clips x forms, for timing (default 2) |
| `--n_frames 8` | frames per review, 4-8 |
| `--start 0 --span 20` | where in each clip the frames come from (seconds) |
| `--cues touch` / `--cues none` | what the model is told the rules saw (default `touch`, the risky case) |
| `--prompt configs/vlm_prompts/medication_v1.yaml` | try the other prompt version |
| `--no_pose` | send whole frames instead of the upper-body crop |
| `--rotate 90` | for clips stored sideways |
| `--timeout 120` | per-request timeout for this test only |
| `--fake` | fake server, no model: checks the script itself (works on the dev laptop) |

Output: `results/medication_adherence/vlm_smoke_<date>.md` and `.json` (text answers and timings, no
images). Exit code 0 = every check passed.

The fall-verification bake-off from the VLM branch, for comparison:

```powershell
python vlm_eval/vlm_bakeoff.py --dry_run
python vlm_eval/vlm_bakeoff.py --limit_clips 3 --model qwen3-vl-4b --tag smoke4b
```

## 3. Switching the VLM review on in the pipeline

Only after the real model's false-YES rate is measured on labelled clips (see
`results/medication_adherence/README.md`). In `configs/adherence.yaml`:

```yaml
enabled: true            # the adherence module
vlm_review:
  enabled: true          # leave false in the committed config
  base_url: null         # null = http://127.0.0.1:8080 (loopback only)
```

Keep both `false` in anything committed.

## 4. Evaluation (proxy data)

```powershell
python -m src.adherence.eval.run_eval --split dev                  # rules on synthetic + Clemson, dev split
python -m src.adherence.eval.run_eval --split dev --tag my_change  # save under a name
python -m src.adherence.eval.tune                                  # grid search, dev only
python -m src.adherence.eval.vlm_mock_eval                         # mock VLM: compare prompts/frames/crops on dev
python -m src.adherence.phase0_visibility                          # hand/mouth visibility on team clips
python -m src.adherence.phase0_visibility --fps 2 --limit 5        # quick version
python benchmarks/adherence_fall_latency.py --rounds 3             # fall step time with/without the monitor
```

Run once only, at the end (already done 2026-11-28; a new run needs a new dated criteria version
in `docs/MEDICATION_EVAL_CRITERIA.md`):

```powershell
python -m src.adherence.eval.run_eval --split test --tag final
python -m src.adherence.eval.vlm_mock_eval --final
```

Container detector (COCO bottle/cup proxy; weights go to `runs/`, git-ignored):

```powershell
python -m src.adherence.container_training build
python -m src.adherence.container_training train --epochs 10 --device cpu   # --device 0 on a GPU
python -m src.adherence.container_training eval
python -m src.adherence.container_training build-yolo --yolo-export <CVAT "YOLO 1.1" export folder>
```

## 4b. Team clips (real people, no medicine: false Taken only)

```powershell
python -m src.adherence.eval.team_clips --categories                         # write the category CSV to check
python -m src.adherence.eval.team_clips --split dev --tag my_try             # pose cached after the first run
python -m src.adherence.eval.team_clips --split dev --set contact.max_torso_tilt_deg=45 --tag tilt45
python -m src.adherence.eval.team_clips --report-only held_out_final         # rebuild a report, re-scores nothing
```
The held-out split was run once (2026-11-29); `--set` is refused off dev.

## 4c. Toyota Smarthome on arrival (licence: local only, never to anyone else's machine)

1. Unzip to `datasets/toyota_smarthome/` on a local, NOT cloud-synced disk.
2. `python -m src.adherence.eval.toyota_eval --dry-run` and fix `configs/toyota_smarthome.yaml`
   (`filename_pattern`, `videos_dir`) and `configs/toyota_eval.yaml` until it lists no problems:
   add every action under "actions_not_covered" to `label_map`, check `cross_subject` against the subjects
   found, then set `label_map_verified: true`.
3. First look and tuning, train subjects only:
   `python -m src.adherence.eval.toyota_eval --split train --tag first_look`
   (`--set key=value --tag ...` to try a setting).
4. Once, at the end (gates: `docs/MEDICATION_EVAL_CRITERIA.md` v2-toyota):
   `python -m src.adherence.eval.toyota_eval --split test --tag final`
5. Reports are in `results/medication_adherence/toyota/` (git-ignored). Copy only aggregate numbers out;
   cite Das et al., ICCV 2019.

## 5. Running on a video

```powershell
# one clip; due time in seconds on the clip clock; zone = x_min y_min x_max y_max (0-1)
python -m src.adherence.run_clip clip --video path\to\clip.mp4 --due 60 --form tablet --zone 0.7 0.55 0.85 0.7
python -m src.adherence.run_clip clip --video path\to\clip.mp4 --due 60 --form liquid --method spoon

# all labelled own footage (needs dose_windows.csv from the labelling step)
python -m src.adherence.run_clip footage --split train
```

## 6. Dashboard

Medication is on by default. The first `run` or `demo` on a database without the medication tables backs
the database up and adds them (additive; existing tables unchanged), the same as `init-medication`.
Try things on a copy first (`--db` goes **before** the command).

```powershell
python dashboard/manage.py init-db                  # merged dashboard's own v3 -> v4 upgrade
python dashboard/manage.py init-medication          # backs up the DB, then adds the medication tables
python dashboard/manage.py new-api-key              # key the pipeline uses
python dashboard/manage.py run                      # medicines pages ON by default (2026-11-29)
python dashboard/manage.py demo                     # live demo + the medication check (setup page first)
python dashboard/manage.py run --no-medication      # fall dashboard only; or $env:SAGE_MEDICATION_ENABLED = "0"
python benchmarks/medication_live_latency.py --rounds 3   # fall-loop time with and without the hook
```
Medicines, times, windows, reminders and the medicine spot are set on
`/patients/<id>/medication/setup`; without them the pipeline falls back to the config files.

On the demo copy (made 2026-11-28, git-ignored):

```powershell
python dashboard/manage.py --db dashboard/instance/medication_demo/sage_dashboard.sqlite3 run --medication --port 5055
$env:SAGE_DASHBOARD_API_KEY = "<key from new-api-key>"
python -m src.adherence.demo_feed --base-url http://127.0.0.1:5055 --patient P001 --days 3
python -m src.adherence.demo_feed --dry-run         # print the records instead of sending
```

The demo rows are synthetic + mock VLM, not observations.

## 7. Tests

```powershell
python -m pytest tests/test_adherence_core.py tests/test_adherence_data.py tests/test_adherence_frame.py `
    tests/test_adherence_io.py tests/test_adherence_isolation.py tests/test_adherence_vlm.py -q
python -m pytest tests -q --continue-on-collection-errors   # everything (11 known failures: test_realtime_error_resilience.py)
python -m pytest vlm_eval tests/test_vlm_core.py -q # VLM branch (fake server only)
cd dashboard; python -m pytest; cd ..               # dashboard (temporary databases only)
```
