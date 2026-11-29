-- S.A.G.E. care dashboard: medication adherence (ADDITIVE).
--
-- Applied only by `python dashboard/manage.py init-medication`, which first
-- copies the database to instance/backups/. It adds one table, its indexes and
-- two triggers. It changes NO existing table, column or index, and does NOT
-- change PRAGMA user_version (the main schema.sql stays the single source of
-- the core structure). Safe to run again: every statement uses IF NOT EXISTS.
--
-- One row per scheduled dose window, holding the whole audit trail: what the
-- rules said, what the VLM answered and why, which policy row fired, and the
-- final outcome. Text only: no video, frames or images are ever stored.

CREATE TABLE IF NOT EXISTS medication_doses (
    id            INTEGER PRIMARY KEY,
    patient_id    INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    dose_key      TEXT    NOT NULL UNIQUE                  -- stable identity; a repeat is skipped, not stored twice
                  CHECK (length(dose_key) BETWEEN 1 AND 200),
    dose_id       TEXT    NOT NULL                         -- the schedule's name for the dose, e.g. "morning_tablets"
                  CHECK (length(dose_id) BETWEEN 1 AND 100),
    window_start  TEXT    NOT NULL,                        -- dose window (UTC, "YYYY-MM-DDTHH:MM:SSZ")
    window_end    TEXT    NOT NULL,
    decided_at    TEXT    NOT NULL,                        -- when the outcome was decided (UTC)
    form          TEXT    NOT NULL CHECK (form IN ('tablet', 'liquid')),
    method        TEXT    NOT NULL CHECK (method IN ('tablet', 'from_bottle', 'spoon', 'cup')),
    rule_outcome  TEXT    NOT NULL                         -- what the rules decided before any VLM step
                  CHECK (rule_outcome IN ('TAKEN', 'LATE', 'MISSED', 'UNCONFIRMED', 'DOUBLE_DOSE', 'UNKNOWN')),
    final_outcome TEXT    NOT NULL                         -- what the caregiver is told
                  CHECK (final_outcome IN ('TAKEN', 'LATE', 'MISSED', 'UNCONFIRMED', 'DOUBLE_DOSE', 'UNKNOWN')),
    severity      TEXT    NOT NULL CHECK (severity IN ('low', 'medium', 'high')),
    confidence    REAL    NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    reason        TEXT    CHECK (reason IS NULL OR length(reason) <= 300),
    vlm_answer    TEXT    NOT NULL DEFAULT 'NOT_ASKED'
                  CHECK (vlm_answer IN ('YES', 'NO', 'CANNOT_TELL', 'NOT_ASKED')),
    vlm_reason    TEXT    CHECK (vlm_reason IS NULL OR length(vlm_reason) <= 300),
    vlm_status    TEXT    NOT NULL DEFAULT 'not_asked' CHECK (length(vlm_status) <= 40),
    policy_row    TEXT    NOT NULL DEFAULT 'not_asked' CHECK (length(policy_row) <= 60),
    touch_seen    INTEGER CHECK (touch_seen IS NULL OR touch_seen IN (0, 1)),
    description   TEXT    CHECK (description IS NULL OR length(description) <= 300),
    source        TEXT    NOT NULL CHECK (length(source) BETWEEN 1 AND 200),
    details_json  TEXT    NOT NULL DEFAULT '{}',           -- prompt version, frame count, cues (JSON text, never images)
    reviewed_at   TEXT,                                    -- caregiver pressed "I've checked" (UTC), NULL if not yet
    reviewed_by   INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at    TEXT    NOT NULL,
    -- The VLM can never turn a missed or unseen dose into something else.
    CHECK (rule_outcome NOT IN ('MISSED', 'UNKNOWN') OR final_outcome = rule_outcome),
    CHECK (reviewed_by IS NULL OR reviewed_at IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS idx_medication_patient_window ON medication_doses (patient_id, window_start);
CREATE INDEX IF NOT EXISTS idx_medication_review ON medication_doses (final_outcome, reviewed_at);

-- Open pages refresh when a dose arrives or is marked as checked.
CREATE TRIGGER IF NOT EXISTS trg_medication_insert AFTER INSERT ON medication_doses
BEGIN UPDATE data_version SET revision = revision + 1 WHERE id = 1; END;
CREATE TRIGGER IF NOT EXISTS trg_medication_update AFTER UPDATE ON medication_doses
BEGIN UPDATE data_version SET revision = revision + 1 WHERE id = 1; END;

-- ---------------------------------------------------------------------------
-- Caregiver setup and missed-dose alerts (added 2026-11-29; still ADDITIVE).
-- New tables only, all IF NOT EXISTS, so running init-medication again on a
-- database that already has medication_doses just adds these. No existing
-- table, column or index changes.
-- ---------------------------------------------------------------------------

-- One row per medicine the caregiver entered.
CREATE TABLE IF NOT EXISTS medication_plans (
    id                INTEGER PRIMARY KEY,
    patient_id        INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    name              TEXT    NOT NULL CHECK (length(trim(name)) BETWEEN 1 AND 80),
    form              TEXT    NOT NULL CHECK (form IN ('tablet', 'liquid')),
    method            TEXT    NOT NULL CHECK (method IN ('tablet', 'from_bottle', 'spoon', 'cup')),
    n_per_dose        INTEGER NOT NULL DEFAULT 1 CHECK (n_per_dose BETWEEN 1 AND 10),
    window_before_min INTEGER NOT NULL CHECK (window_before_min BETWEEN 0 AND 240),
    window_after_min  INTEGER NOT NULL CHECK (window_after_min BETWEEN 5 AND 240),
    late_grace_min    INTEGER NOT NULL CHECK (late_grace_min BETWEEN 0 AND 240),
    reminder_enabled  INTEGER NOT NULL DEFAULT 0 CHECK (reminder_enabled IN (0, 1)),   -- off by default
    created_at        TEXT    NOT NULL,
    updated_at        TEXT    NOT NULL,
    updated_by        INTEGER REFERENCES users(id) ON DELETE SET NULL,
    CHECK ((form = 'tablet' AND method = 'tablet') OR (form = 'liquid' AND method IN ('from_bottle', 'spoon', 'cup')))
);
CREATE INDEX IF NOT EXISTS idx_medication_plans_patient ON medication_plans (patient_id);

-- Scheduled times of each medicine, local clock time "HH:MM" (24-hour).
CREATE TABLE IF NOT EXISTS medication_plan_times (
    id          INTEGER PRIMARY KEY,
    plan_id     INTEGER NOT NULL REFERENCES medication_plans(id) ON DELETE CASCADE,
    time_local  TEXT    NOT NULL CHECK (time_local GLOB '[0-2][0-9]:[0-5][0-9]' AND time_local <= '23:59'),
    UNIQUE (plan_id, time_local)
);

-- The medicine spot, one per person, as fractions of the camera frame (0-1), so it
-- survives a change of resolution. snapshot_file names the one local snapshot used
-- to mark it (instance/medication_snapshots/), or NULL when there is none.
CREATE TABLE IF NOT EXISTS medication_spots (
    patient_id    INTEGER PRIMARY KEY REFERENCES patients(id) ON DELETE CASCADE,
    x_min         REAL    NOT NULL,
    y_min         REAL    NOT NULL,
    x_max         REAL    NOT NULL,
    y_max         REAL    NOT NULL,
    snapshot_file TEXT    CHECK (snapshot_file IS NULL OR length(snapshot_file) <= 100),
    snapshot_w    INTEGER CHECK (snapshot_w IS NULL OR snapshot_w > 0),
    snapshot_h    INTEGER CHECK (snapshot_h IS NULL OR snapshot_h > 0),
    updated_at    TEXT    NOT NULL,
    updated_by    INTEGER REFERENCES users(id) ON DELETE SET NULL,
    CHECK (0 <= x_min AND x_min < x_max AND x_max <= 1 AND 0 <= y_min AND y_min < y_max AND y_max <= 1)
);

-- Per-person medication settings (one row per person; no row = the defaults).
-- lying_down_ok = 1: this person may take medicine lying down or reclined, so the
-- posture guard (configs/adherence.yaml contact.max_torso_tilt_deg, 60 degrees) is off
-- for them. It is on for everyone else because a hand near the face while falling or
-- bent over gave false "taken" on the team clips.
CREATE TABLE IF NOT EXISTS medication_person_settings (
    patient_id    INTEGER PRIMARY KEY REFERENCES patients(id) ON DELETE CASCADE,
    lying_down_ok INTEGER NOT NULL DEFAULT 0 CHECK (lying_down_ok IN (0, 1)),
    updated_at    TEXT    NOT NULL,
    updated_by    INTEGER REFERENCES users(id) ON DELETE SET NULL
);

-- Missed-dose alerts, shown like fall alerts but stored apart from them (the
-- events table and fall alerts are untouched). Only a MISSED dose can raise one:
-- the person was in view and the medicine was not touched. UNKNOWN (not in view)
-- never does; the trigger below refuses it.
CREATE TABLE IF NOT EXISTS medication_alerts (
    id          INTEGER PRIMARY KEY,
    dose_row_id INTEGER NOT NULL UNIQUE REFERENCES medication_doses(id) ON DELETE CASCADE,
    patient_id  INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    kind        TEXT    NOT NULL CHECK (kind IN ('missed')),
    severity    TEXT    NOT NULL CHECK (severity IN ('medium', 'high')),
    raised_at   TEXT    NOT NULL,
    checked_at  TEXT,
    checked_by  INTEGER REFERENCES users(id) ON DELETE SET NULL,
    CHECK (checked_by IS NULL OR checked_at IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS idx_medication_alerts_open ON medication_alerts (patient_id, checked_at);

CREATE TRIGGER IF NOT EXISTS trg_medication_alert_only_missed BEFORE INSERT ON medication_alerts
WHEN (SELECT final_outcome FROM medication_doses WHERE id = NEW.dose_row_id) IS NOT 'MISSED'
BEGIN SELECT RAISE(ABORT, 'only a MISSED dose can raise a missed-dose alert'); END;

CREATE TRIGGER IF NOT EXISTS trg_medication_alert_insert AFTER INSERT ON medication_alerts
BEGIN UPDATE data_version SET revision = revision + 1 WHERE id = 1; END;
CREATE TRIGGER IF NOT EXISTS trg_medication_alert_update AFTER UPDATE ON medication_alerts
BEGIN UPDATE data_version SET revision = revision + 1 WHERE id = 1; END;
CREATE TRIGGER IF NOT EXISTS trg_medication_plan_change AFTER UPDATE ON medication_plans
BEGIN UPDATE data_version SET revision = revision + 1 WHERE id = 1; END;
