# S.A.G.E. care dashboard

A small, fully local web dashboard that shows a family caregiver how the
person they look after is doing. It shows what they are doing right now,
a daily activity report, possible falls and walking (gait) risk over
time, and updates live as new events arrive. There are placeholders for sleep and medication.

- Python + Flask, server-rendered templates, plain CSS and a small vanilla JS file. No build step.
- SQLite through Python's built-in `sqlite3` module, with plain parameterised SQL.
- Nothing is loaded from or sent to the internet. No video, frames or images are stored, only text records.

## Set up and run

Python already includes SQLite, so there is nothing extra to install for the
dashboard. If you also want to look inside the database yourself, install
the SQLite command-line tool (`winget install SQLite.SQLite` on Windows,
`sudo apt install sqlite3` on the Jetson). The dashboard does not need it.

From the repository root, with the project venv active:

```
pip install -r dashboard/requirements.txt
python dashboard/manage.py init-db            # creates the database from schema.sql, plus secret keys
python dashboard/manage.py create-user        # asks for a username, name, role and password
python dashboard/manage.py load-sample        # optional: the sample person and their history
python dashboard/manage.py run                # http://127.0.0.1:5000
```

`init-db` is safe to run again: it never deletes data or replaces keys.

### Live monitoring: activities, alerts and the realtime view

One command starts the dashboard AND a background thread that runs the
S.A.G.E. pipeline on a webcam or on the team's clips: YOLO object detection
(the phase-6 **DCOS** model), MediaPipe pose with the posture and fall
heuristics, and the GAIT walking-risk score, all on every frame.

```
python dashboard/manage.py create-user        # once; the first user is a manager (admin)
python dashboard/manage.py demo               # the team's demo clips, one after another
python dashboard/manage.py demo --camera 0    # a webcam instead
python dashboard/manage.py demo --video "yolo_testing/Reserved/With people/TV_Lounge_1_Fall.mov"
```

Then open http://127.0.0.1:5000 and sign in.

**What caregivers see (no video, ever).** The person's page has a
**Right now** box ("Nani is sitting down. Since 2:14 pm, 3 minutes so far")
and a **Daily activity** tab: how the day was spent (walking, standing,
sitting, lying down, plus how long the camera could not see them) and a
timeline of the day, with a day picker. Confirmed fall alerts appear as
before under "Please check on ...". Everything updates by itself.

**What managers also see: the Realtime view** (`/demo`, managers only).
It shows the camera feed with the object detection boxes and the pose
heuristics drawn on the same picture (skeleton, posture, fall counter,
gait, activity), with tabs for Live monitoring, Event log, Activities and
System status. It is for testing and for demonstrations. Caregivers get
"403" if they try to open it, and the menu does not show it to them.

How activities are worked out (`sage_dashboard/activity.py`):

| Activity | From |
| --- | --- |
| walking | heuristic posture Standing while the hips (sideways) or ankles (towards or away) move more than 0.45 torso lengths per second |
| standing | Standing, staying in place |
| sitting / lying | the heuristic's Sitting / Lying |
| fallen | Lying during or after a fall alert, until they get up |
| not in view | no pose and no YOLO person box |
| unknown | someone in view, pose unreadable |

A new activity is accepted only after it lasts a moment (0.4 to 1 s), so a
single odd frame does not split a stretch. Each stretch is one row in the
`activity_log` table (start, end, length); no frames are stored.

**The person check (on by default).** MediaPipe sometimes "sees" a
skeleton on a sofa after the person has walked out, and the heuristic then
reports Sitting or even a fall. So a pose only counts when a YOLO person
box backs it, or when it carries on smoothly from a pose that was backed
(the person lay down and YOLO lost them). This applies to the activities
AND to the fall alert: a fall-flagged frame only counts toward the alert
when the pose counts. `--no-person-check` turns it off. A second alert
while the person is still down from the same fall is kept in the
technical log but not sent to the caregiver again.

**Defaults changed for this demo, and why** (the 10 team clips run both
ways; a small sample of our own footage, so PROVISIONAL):

| | LSTM on, no person check (old default) | Heuristic only + person check (new default) |
| --- | --- | --- |
| Clips with a real fall that raised an alert (3: Bedroom_Fall, TV_Lounge_1_Fall, Moving_in_out_frame_withFall) | 3 | 2 (misses Moving_in_out_frame_withFall) |
| Clips with no fall that raised a false alert (6: Bedroom_Walk, Bend_pickup_normalLight, Moving_in_out_frame, Sit_Stand_AnklesInvisible, TV_Lounge_1_Sit, TV_Lounge_1_Walk) | 5 | 0 |

Also: with the LSTM on, Bedroom_Sit raised a false alert; the new default
alerts on Fall_backward_2 and Fall_from_chair_2 (not run with the LSTM);
LyingdownSlowly (lying down on purpose) raises an alert either way.

`--lstm` adds the LSTM back. The object model defaults to
`models/yolov8n_sage_v8_dcos.pt` at image size 640 and confidence 0.4 (the
settings it was scored with); `--object-model` picks another.

Other details:

- Clips are played in turn and loop; each clip is a fresh session. The
  eye-verified rotation from `src/detection/footage_rotation.py` is applied,
  so portrait phone clips are upright.
- On the development laptop (RTX 4050) the full pipeline runs at about 20
  frames per second, so 30 fps clips play at about two-thirds speed: every
  frame is processed, none are skipped. A webcam is processed as fast as
  frames arrive.
- Model loading, per-frame classification and drawing are the functions in
  `realtime_fall_detection.py` and `src/posture/pipeline_utils.py`,
  unchanged; with `--no-person-check` the fall alert is exactly that
  script's debounce (a test checks this).
- GAIT is wired as before: a separate signal that never feeds the fall
  alert.
- Technical events go to `pipeline_log` (`fall_alert`, `possible_fall`,
  `person_detected`, `person_left`, `gait_risk`), activities to
  `activity_log`, and confirmed fall alerts also to `events`, where the
  caregiver pages read them.

Options: `--video FILE [FILE ...]`, `--camera INDEX`, `--lstm`, `--no-objects`,
`--no-gait`, `--no-person-check`, `--object-model FILE`, `--patient ID`,
`--host`, `--port`. Use `--host 0.0.0.0` to open it from a phone on the same
Wi-Fi.

### Watch it update live without video (event replay)

`demo_replay.py` sends the sample events to the dashboard one at a time,
without any video processing:

```
python dashboard/manage.py --db dashboard/instance/demo.sqlite3 init-db
python dashboard/manage.py --db dashboard/instance/demo.sqlite3 create-user
python dashboard/manage.py --db dashboard/instance/demo.sqlite3 load-sample --patient-only
python dashboard/manage.py --db dashboard/instance/demo.sqlite3 run       # window 1: sign in and open the person's page
python dashboard/demo_replay.py --delay 4              # window 2
```

### All commands

| Command | What it does |
| --- | --- |
| `init-db` | Apply `schema.sql` to the database (creating it) and create `instance/secrets.json` if missing. |
| `create-user [--username U --name N --role caregiver\|admin]` | Add someone who can sign in. The password is asked for twice and not shown. |
| `set-password USERNAME` | Give someone a new password. This also lifts a sign-in lockout. |
| `list-users` | Show who can sign in. |
| `load-sample [--patient-only]` | Load `sample_data/sample_events.json`. |
| `import FILE` | Add a results file from the command line. |
| `new-api-key` | Make a new key for the pipeline and print it. |
| `run [--host 0.0.0.0] [--port 5000]` | Start the dashboard. Use `--host 0.0.0.0` to reach it from other devices on the home network. |
| `demo [--camera N \| --video FILE ...] [...]` | Start the dashboard with live processing of a webcam or clips (see above). |

Put `--db PATH` before any command to use a different database file.

## Configuration and secrets

No secret is written in the code. Each setting is read from an environment
variable first, then from `dashboard/instance/secrets.json`, which `init-db`
creates with random values. That file is git-ignored; keep it private.

| Variable | Meaning |
| --- | --- |
| `SAGE_SECRET_KEY` | Signs the sign-in cookie. |
| `SAGE_API_KEY` | Key the pipeline must send to `POST /api/events`. It is separate from user passwords. |
| `SAGE_DASHBOARD_DB` | Database file (default `dashboard/instance/sage_dashboard.sqlite3`). |
| `SAGE_INSTANCE_DIR` | Folder for the database and `secrets.json`. |
| `SAGE_TIMEZONE` | Display time zone, e.g. `Asia/Karachi` (default: the device's own). |
| `SAGE_SESSION_IDLE_MINUTES` | Sign out after this long without use (default 60). |

## Users and security

- There are two roles. **caregiver** can view everything and mark events as checked (and undo that). **admin** can also add result files and manage who can sign in (the "Who can sign in" page).
- Passwords are stored only as Werkzeug salted hashes (scrypt) and are never logged.
- A failed sign-in never says whether the username or the password was wrong. After 5 wrong attempts for a name within 15 minutes, that name is paused for 5 minutes. This applies to names that don't exist too, so it reveals nothing.
- Sessions use an HTTP-only, SameSite=Strict cookie and end after `SAGE_SESSION_IDLE_MINUTES` without use. Background live updates do not count as use, so an unattended screen signs out and says so clearly. It does not silently go stale.
- Every form and state-changing request carries a CSRF token. The only exception is `POST /api/events`, which uses the API key and accepts no cookie.
- The cookie is not marked `Secure` because the dashboard is served over plain HTTP on the home network. Put it behind HTTPS before using it anywhere else.

## Live updates

`schema.sql` keeps one counter, `data_version.revision`, which triggers raise
whenever events or people change. Open pages watch it like this:

1. **Server-Sent Events** (`/live/stream`). The stream wakes immediately when this server stores something, and checks the counter every 2 seconds so writes from another program are noticed too. Each stream lasts 5 minutes, then the browser reconnects, so threads don't pile up on the Jetson.
2. **Polling** (`/live/revision`) every 10 seconds. This is used if the stream fails three times or the browser lacks EventSource. The page tries the stream again later.

When the counter changes, the page fetches itself again and swaps in only the
parts that changed (status box, alerts, chart, latest news, results list).
Keyboard focus stays where it was. A "Live" or "Reconnecting…" label and an
"Updated" time are shown, and new alerts are announced to screen readers. If
the session has ended, the page says so and offers "Sign in again"; what was
on screen stays readable.

## Sending events: `POST /api/events`

```
POST /api/events
Authorization: Bearer <SAGE_API_KEY>        (or  X-API-Key: <key>)
Content-Type: application/json

{"event_id": "cam1-000123", "patient": "P001", "timestamp": "2026-11-02T15:42:00+05:00",
 "type": "fall", "confidence": 0.91}
```

The body is either one event object (the same fields as the import file), or
the full import format below for a batch or to add people. Every field is
validated, and the body is limited to 64 KB. Responses:

| Status | Meaning |
| --- | --- |
| `201` | Stored. |
| `200` | Already stored (duplicate `event_id`), or people only. |
| `400` | Not JSON or empty. |
| `401` | Missing or wrong key. |
| `413` | Too large. |
| `415` | Not `application/json`. |
| `422` | Nothing valid. `problems` lists each field. |
| `503` | No key configured. |

## Import file format

One UTF-8 JSON object per file:

```json
{
  "format_version": 1,
  "patients": [
    {"id": "P001", "name": "Amina Rahman", "preferred_name": "Nani", "age": 81, "room": "Ground-floor bedroom"}
  ],
  "events": [
    {"event_id": "Normal_Fall_2:f287", "patient": "P001",
     "timestamp": "2026-11-01T15:42:00+05:00", "type": "fall",
     "confidence": 0.91, "source": "video:Normal_Fall_2.mp4",
     "details": {"method": "hybrid", "frame": 287}},
    {"event_id": "walk_2026-11-02", "patient": "P001",
     "timestamp": "2026-11-02T10:05:00+05:00", "type": "gait_risk",
     "confidence": 0.8, "risk_score": 0.46}
  ]
}
```

**patients** (optional; send each person once, and sending them again updates their details)

| Field | Required | Notes |
| --- | --- | --- |
| `id` | yes | Your identifier for the person (up to 64 characters). |
| `name` | yes | Full name. |
| `preferred_name` | no | What the family calls them, used in sentences and buttons ("I've checked on Nani"). If missing, the first name is used. |
| `age` | no | Whole number from 0 to 130. |
| `room` | no | Where the camera is. |

**events**

| Field | Required | Notes |
| --- | --- | --- |
| `patient` | yes | A patient `id` from this file or one added earlier. |
| `timestamp` | yes | ISO 8601. Include the offset. Without one, it is read as this device's local time. More than one day in the future is rejected. |
| `type` | yes | `fall` or `gait_risk`. |
| `confidence` | yes | 0 to 1. |
| `risk_score` | for `gait_risk` | 0 to 1, from `GaitRiskAssessor.assess_risk()["risk_score"]`. |
| `severity` | no | `low`, `medium` or `high`. If missing, falls are `high`; for gait, a risk below 0.4 is `low`, 0.4 to 0.7 is `medium`, and 0.7 or above is `high`. |
| `event_id` | recommended | A stable id. Sending the same id again is skipped. Without one, an event is a duplicate when its patient, timestamp and type all match. |
| `source`, `description`, `details` | no | `description` replaces the built-in wording. `details` is any JSON object up to 10 KB, and must never contain images. |

Bad records are reported (in plain words on screen, and in technical detail
from the API and command line) and skipped; valid ones are still stored.

## Database

`schema.sql` is the single source of truth (schema version 4): tables `patients`, `users`,
`login_failures`, `imports`, `events` (including `checked_at` and
`checked_by`, which record who pressed "I've checked" and when) and
`data_version`, plus `pipeline_log` (technical events from live processing) and
`activity_log` (what the person was doing); running `init-db` on an older
database adds them without touching data,
plus indexes, CHECK constraints and foreign keys. It is
commented column by column. All SQL is in `sage_dashboard/queries.py` as
fixed, parameterised strings. Optional filters use
`(:x IS NULL OR col = :x)` and lists are passed through `json_each`, so no
SQL is built at run time. If the database is missing or was not set up,
every page shows a friendly "not ready yet" message instead of an error.

## Tests

```
pip install -r dashboard/requirements.txt
python -m playwright install chromium     # once, for the browser tests
cd dashboard
python -m pytest
```

Each test uses a temporary database built from `schema.sql` and a temporary
instance folder, so the real database and keys are never touched.

## Medication adherence (optional, off by default)

`python dashboard/manage.py init-medication` backs up the database, then adds one table
(`schema_medication.sql`; existing tables and the schema version are untouched). Start with
`python dashboard/manage.py run --medication` (or `SAGE_MEDICATION_ENABLED=1`) to get the patient
"Medicines" tab, the "Medicines to check" review list and `POST /api/medication` for the pipeline.
With the flag off nothing changes. Details: `docs/MEDICATION_DASHBOARD_INTEGRATION.md`.

## Not built yet

- Connecting the real SAGE pipeline. It needs to `POST` each event to `/api/events` with the API key; nothing else changes.
- Sleep monitoring. The overview shows a "Not available yet" card in its place. Medication has an
  optional first version (above), on provisional rules.
- HTTPS and a production WSGI server, for use outside a single home network.
