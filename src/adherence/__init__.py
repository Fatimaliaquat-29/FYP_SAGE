"""Medication adherence (branch medical_adherence). PROVISIONAL rules, see
docs/MEDICATION_LABELLING_SPEC.md and docs/MEDICATION_EVAL_CRITERIA.md.

    config             configs/adherence.yaml loader (every tunable value)
    pose_features      hand-to-mouth geometry for a high corner camera
    contact_detector   hand-to-mouth contacts + lift kind (short / drink / unknown)
    zones              medication zone: container touches and pours
    container_detector YOLO on full-resolution crops (separate model, classes from 0)
    sequence           per-form sequence rule -> intake episodes
    decision           per-dose outcome: TAKEN / LATE / MISSED / UNCONFIRMED / DOUBLE_DOSE / UNKNOWN
    monitor            streaming orchestrator, runs alongside fall detection
    vlm_review         local-only VLM second look for UNCONFIRMED doses
    dashboard_adapter  outcome -> dashboard event record (feature flag, dry run by default)
    data/              Clemson / Toyota Smarthome / custom footage loaders
    eval/              synthetic + Clemson suites, metrics, reports

Importing this package does not import MediaPipe, TensorFlow, ultralytics or
any fall-detection module; heavy imports happen only where they are used.
"""
