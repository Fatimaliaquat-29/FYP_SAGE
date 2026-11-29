# Medication adherence on the caregiver dashboard

Built on `medical_adherence` (after merging `origin/main`'s dashboard). **Additive and behind a feature
flag:** with the flag off, every existing route, table and page behaves exactly as before (checked by
`dashboard/tests/test_dash_medication.py`, which renders real pages with the committed templates swapped in
and requires identical HTML).

## Switching it on
```
python dashboard/manage.py init-medication      # backs up the database to instance/backups/, then adds one table
python dashboard/manage.py run --medication     # or set SAGE_MEDICATION_ENABLED=1
```
`init-medication` only adds `medication_doses` (with its indexes and two triggers) from
`dashboard/schema_medication.sql`. It changes no existing table and leaves the schema version at 4, so an
install without the flag never notices it. It is safe to run again.

Note: a database still on schema v3 (like the one in `dashboard/instance/` on this machine) needs the
dashboard's own `init-db` first; that v3 to v4 step belongs to the merged dashboard work, not to medication.

## What the caregiver sees
- **Patient tab "Medicines"** (`/patients/<id>/medication`): one row per dose window: the result (Taken /
  Taken late / Missed / Not confirmed / Possible double dose / Could not see), the method (tablet, syrup from
  the bottle / by spoon / by cup), the vision check's answer (Yes / No / Could not tell / Not asked) with its
  one-line reason, marked "Suggestion only", and "The rules first said ..." whenever the VLM changed the
  outcome. A dose the VLM moved to Taken never claims "the camera saw it".
- **"Medicines to check"** in the main menu (`/medication/review`): every UNCONFIRMED dose not yet checked,
  for all patients, with the rules' reason and the vision check's answer, and an "I've checked" button
  (CSRF-protected; undo on the patient tab).
- The overview's former "Medicines: not available yet" card links to the tab when the flag is on.

## Pipeline -> dashboard
- `src/adherence/dashboard_adapter.py` builds one record per final dose outcome with the full audit trail
  (rule outcome, VLM answer, VLM reason, policy row, final outcome, prompt version, frame count) and
  `DashboardSink` sends it to `POST /api/medication` with the same API key as `/api/events`
  (`$SAGE_DASHBOARD_API_KEY`). Loopback URLs only. Default mode is `dry_run` (local JSON lines).
- The database refuses any row where a MISSED or UNKNOWN rule outcome was changed (CHECK constraint), and the
  API refuses records containing frames or images.
- Repeats are skipped by `dose_key`. The `events` table is unchanged: `type: "medication"` is still refused
  there (422), on purpose.

## Files
`dashboard/schema_medication.sql`, `dashboard/sage_dashboard/medication.py` (blueprint; its SQL lives in
`queries.py` per the dashboard's rule), `templates/medication.html`, `templates/medication_review.html`.
Small additive edits: `__init__.py` (flag + conditional registration), `auth.py` (the ingest endpoint joins
the API-key/CSRF-exempt sets, as `/api/events` is), `queries.py` (a medication section at the end),
`_patient_tabs.html`, `base.html`, `patient.html` (links shown only with the flag on), `manage.py`
(`init-medication`, `run --medication`).

## Demo run (2026-11-28)
A copy of the real database was made in `dashboard/instance/medication_demo/` (git-ignored; the real file
was backed up first and never written to), upgraded with `init-db`, migrated with `init-medication`, and
served on 127.0.0.1:5055 with the flag on. `python -m src.adherence.demo_feed` sent 12 dose outcomes made
by the real pipeline pieces (synthetic sequences, rules, VLMWorker with the MOCK VLM, combination policy,
DashboardSink) covering all six outcome types and 3 UNCONFIRMED. Every old page and API answered 200, the
35 existing events were intact, `/api/events` still accepted a fall event, and the new pages showed the
outcomes, VLM answers/reasons and the review list. These rows are synthetic + mock-VLM, not observations.

## Caregiver setup, missed-dose alerts, live check (2026-11-29)
- **Setup** (`/patients/<id>/medication/setup`): per medicine the name, how it is taken (tablet / syrup from the
  bottle / by spoon / by cup), pills or spoonfuls per dose, times (24-hour), minutes before/after and late grace,
  and a reminder switch (off by default). Refused: empty names, bad times, out-of-range minutes, windows that
  overlap each other or another medicine (also across midnight). The medicine spot is dragged on one still
  picture and stored as four fractions of the frame (0-1, inside the frame, at least 2% per side).
- **Stored, exactly:** tables `medication_plans`, `medication_plan_times`, `medication_spots`,
  `medication_alerts` (added by `init-medication`, which backs up first; existing tables and the schema version
  unchanged) and ONE local picture per person in `instance/medication_snapshots/` (replaced on upload,
  deletable; served only to signed-in users, `Cache-Control: no-store`). No video.
- **Pipeline:** `GET /api/medication/setup?patient=P001` (API key, loopback) → `src/adherence/dashboard_settings.py`;
  the config files stay the fallback when the dashboard has no medicines or spot.
- **Missed-dose alerts:** only a MISSED dose (person in view, medicine not touched) raises one; the database
  refuses an alert for any other outcome, so UNKNOWN is never shown as missed. Shown with the fall alert card
  markup in its own "Medicines: please check on ..." section on the overview, with "I've checked"; the home
  page shows a "Medicine missed" line. Fall alerts, the `events` table and the status logic are untouched.
- **Live check:** `manage.py demo --medication` passes a `LiveMedicationHook` to the demo loop; it reuses the
  fall pipeline's pose, runs after fall handling, never raises, and stores outcomes like the API.
  Benchmark: 43.0 vs 42.9 ms per frame.
- Proof: `dashboard/tests/test_dash_medication_setup.py`, `test_dash_medication_live.py`; live HTTP check on the
  demo copy, 29/29; every shared template still renders byte-identical with the flag off.


## Per-person setting: medicine taken lying down (2026-11-29)

The posture guard (`contact.max_torso_tilt_deg: 60`) ignores a hand near the face while the torso is
more than 60° from upright, because falls with a hand near the face gave false Taken on the team clips.
For a person who takes medicine in bed, the caregiver ticks "sometimes takes medicine lying down or in
bed" on the setup page. That is stored in `medication_person_settings` (additive table, no row = the
default) and sent to the pipeline as `"person": {"lying_down_ok": true}` in `GET /api/medication/setup`;
the live check then runs with the guard off for that person only.
