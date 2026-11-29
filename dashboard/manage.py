"""Set up and run the S.A.G.E. dashboard.

    python dashboard/manage.py init-db               create the database from schema.sql (safe to repeat)
    python dashboard/manage.py create-user           add someone who can sign in (asks for a password)
    python dashboard/manage.py set-password NAME     give someone a new password
    python dashboard/manage.py list-users            show who can sign in
    python dashboard/manage.py load-sample           add the sample person and their history
    python dashboard/manage.py load-sample --patient-only   add only the sample person
    python dashboard/manage.py import FILE           add a results file
    python dashboard/manage.py new-api-key           make a new key for the pipeline
    python dashboard/manage.py run [--host H] [--port P]    start the dashboard
    python dashboard/manage.py init-medication       back up the database, then add the medication table
    python dashboard/manage.py run                   medicines pages on by default (--no-medication hides them)
    python dashboard/manage.py demo [--video FILE]   start the dashboard AND live video processing
                                                     (processing begins when you press Start on /demo)

Add --db PATH before the command to use a different database file.
"""

import argparse
import os
import getpass
import json
import sys
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DASHBOARD_DIR))

from sage_dashboard import config, create_app, queries  # noqa: E402
from sage_dashboard.auth import hash_password, normalise_username, validate_new_user  # noqa: E402
from sage_dashboard.sources import JsonFileSource, ingest  # noqa: E402

SAMPLE_FILE = DASHBOARD_DIR / "sample_data" / "sample_events.json"
REPO_DIR = DASHBOARD_DIR.parent
# Played in turn when no --video or --camera is given: getting up and sitting,
# a fall with part of the body hidden, then Hammad walking and standing.
# The first clip of each group that exists on this computer is used (footage is not in git).
DEFAULT_DEMO_PLAYLIST = [
    [REPO_DIR / "Testing" / "Hussain Testing 7-30-26" / "Sit_Stand_AnklesInvisible.MOV",
     REPO_DIR / "test_footage" / "Hussain Testing 7-30-26" / "Sit_Stand_AnklesInvisible.MOV"],
    [REPO_DIR / "Testing" / "Sanawar Testing 7-25-26" / "Occluded_fall.mp4",
     REPO_DIR / "test_footage" / "Sanawar Testing 7-25-26" / "Occluded_fall.mp4"],
    [REPO_DIR / "yolo_testing" / "held_out" / "Hammad Clips" / "Standing_Walking_HM.mp4"],
]
# Kept for older notes and scripts that name it.
DEFAULT_DEMO_VIDEO = REPO_DIR / "test_footage" / "Hussain Testing 7-30-26" / "Moving_in_out_frame_withFall.MOV"


def default_playlist():
    found = []
    for group in DEFAULT_DEMO_PLAYLIST:
        hit = next((p for p in group if p.is_file()), None)
        if hit is not None:
            found.append(hit)
    if not found and DEFAULT_DEMO_VIDEO.is_file():
        found.append(DEFAULT_DEMO_VIDEO)
    return found


def _connect(args):
    try:
        return queries.connect(args.db)
    except queries.DatabaseNotReady:
        print(f"The database at {args.db} is not set up yet. Run: python dashboard/manage.py init-db",
              file=sys.stderr)
        raise SystemExit(2)


def cmd_init_db(args):
    queries.create_database(args.db)
    print(f"Database ready: {args.db}")
    path, created = config.ensure_secrets_file()
    if created:
        print(f"Created {path} with a new secret key and API key (keep this file private).")
    else:
        print(f"Keys already exist in {path}; left unchanged.")
    print("Next: python dashboard/manage.py create-user")
    return 0


def _ask(prompt, given=None):
    if given:
        return given
    return input(prompt).strip()


def _ask_password():
    for _ in range(3):
        first = getpass.getpass("Password (not shown as you type): ")
        second = getpass.getpass("Type it again: ")
        if first != second:
            print("The two passwords were not the same. Please try again.")
            continue
        return first
    raise SystemExit("Giving up after three tries.")


def cmd_create_user(args):
    conn = _connect(args)
    try:
        username = normalise_username(_ask("Username (what they type to sign in): ", args.username))
        display = _ask("Name to show on screen: ", args.name)
        role = args.role or ("admin" if queries.count_admins(conn) == 0 else "caregiver")
        if not args.role:
            answer = _ask(f"Role, 'caregiver' or 'admin' [{role}]: ")
            role = answer or role
        if queries.get_user_by_username(conn, username):
            print(f"Someone already has the username '{username}'.", file=sys.stderr)
            return 1
        password = _ask_password()
        problems = validate_new_user(username, display, password, role)
        if problems:
            for problem in problems:
                print(f"- {problem}", file=sys.stderr)
            return 1
        queries.create_user(conn, username, display, hash_password(password), role)
        print(f"Done. {display} can now sign in as '{username}' ({role}).")
        return 0
    finally:
        conn.close()


def cmd_set_password(args):
    conn = _connect(args)
    try:
        user = queries.get_user_by_username(conn, normalise_username(args.username))
        if user is None:
            print(f"No one has the username '{args.username}'.", file=sys.stderr)
            return 1
        password = _ask_password()
        problems = validate_new_user(user["username"], user["display_name"], password, user["role"])
        if problems:
            for problem in problems:
                print(f"- {problem}", file=sys.stderr)
            return 1
        queries.set_password_hash(conn, user["id"], hash_password(password))
        queries.clear_login_failures(conn, user["username"])
        print(f"Done. {user['display_name']} has a new password.")
        return 0
    finally:
        conn.close()


def cmd_list_users(args):
    conn = _connect(args)
    try:
        users = queries.list_users(conn)
        if not users:
            print("No one can sign in yet. Run: python dashboard/manage.py create-user")
        for u in users:
            print(f"{u['username']:<20} {u['role']:<10} {u['display_name']}")
        return 0
    finally:
        conn.close()


def _import_bytes(args, raw, filename):
    conn = _connect(args)
    try:
        result = ingest(conn, JsonFileSource(raw, filename=filename))
    finally:
        conn.close()
    if result.error:
        print(result.error, file=sys.stderr)
    print(f"{result.added} added, {result.duplicates} already present, {result.rejected} rejected")
    for problem in result.problems:
        print(f"  {problem.where}: {problem.technical}")
    return 1 if result.error and not (result.added or result.patients_added or result.patients_updated) else 0


def cmd_import(args):
    if not args.file.is_file():
        print(f"No such file: {args.file}", file=sys.stderr)
        return 2
    return _import_bytes(args, args.file.read_bytes(), args.file.name)


def cmd_load_sample(args):
    data = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    if args.patient_only:
        data = {"format_version": data["format_version"], "patients": data["patients"], "events": []}
    return _import_bytes(args, json.dumps(data).encode("utf-8"), SAMPLE_FILE.name)


def cmd_new_api_key(args):
    key = config.new_api_key()
    print(f"New API key saved in {config.secrets_file()}:")
    print(key)
    print("Give this key to the pipeline (header 'Authorization: Bearer <key>'). Restart the dashboard to use it.")
    if config.os.environ.get("SAGE_API_KEY"):
        print("Note: SAGE_API_KEY is set in your environment and takes priority over this file.")
    return 0


def cmd_init_medication(args):
    """Back up the database, then add the medication table (additive, safe to repeat)."""
    from sage_dashboard import medication
    if not Path(args.db).is_file():
        print(f"No database at {args.db}. Run init-db first.", file=sys.stderr)
        return 2
    backup = medication.backup_database(args.db)
    print(f"Backup written: {backup}")
    medication.apply_schema(args.db)
    print(f"Medication table ready in {args.db} (existing tables and schema version unchanged).")
    print("Start the dashboard: python dashboard/manage.py run (medicines pages are on by default)")
    return 0


def medication_on(args):
    """ON by default; --no-medication or SAGE_MEDICATION_ENABLED=0 switches it off."""
    from sage_dashboard import medication_enabled_from_env
    if getattr(args, "no_medication", False):
        os.environ["SAGE_MEDICATION_ENABLED"] = "0"
        return False
    on = getattr(args, "medication", False) or medication_enabled_from_env()
    os.environ["SAGE_MEDICATION_ENABLED"] = "1" if on else "0"
    return on


def ensure_medication_tables(db_path):
    """First start with medication on: back up the database, then add the medication tables (additive)."""
    from sage_dashboard import medication
    if not Path(db_path).is_file():
        return
    conn = queries.connect(db_path)
    try:
        ready = queries.medication_setup_ready(conn)
    finally:
        conn.close()
    if not ready:
        backup = medication.backup_database(db_path)
        medication.apply_schema(db_path)
        print(f"Medication tables added (backup first: {backup}). Existing tables unchanged.")


def cmd_run(args):
    if medication_on(args):
        ensure_medication_tables(args.db)
    app = create_app({"DATABASE": args.db})
    if not app.config.get("SECRET_KEY"):
        print("No secret key yet. Run: python dashboard/manage.py init-db", file=sys.stderr)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


def cmd_demo(args):
    """One command for the live demo: set up if needed, start processing, serve the pages."""
    from sage_dashboard import demo_service
    if args.camera is not None and args.video:
        print("Choose either --camera or --video, not both.", file=sys.stderr)
        return 2
    clips = []
    if args.camera is None:
        clips = [Path(v) for v in args.video] if args.video else default_playlist()
        if not clips:
            print("No demo footage found on this computer. Choose a clip with --video PATH "
                  "or a webcam with --camera 0", file=sys.stderr)
            return 2
        missing = [c for c in clips if not c.is_file()]
        if missing:
            print(f"Video not found: {missing[0]}. Choose one with --video PATH", file=sys.stderr)
            return 2
    queries.create_database(args.db)          # safe to repeat; adds the demo log table if missing
    config.ensure_secrets_file()
    conn = queries.connect(args.db)
    try:
        if queries.get_patient_id_by_external(conn, args.patient) is None:
            if args.patient != "P001":
                print(f"No person with id '{args.patient}'. Add them first (import or load-sample).",
                      file=sys.stderr)
                return 2
            data = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
            ingest(conn, JsonFileSource(json.dumps({"format_version": 1, "patients": data["patients"],
                                                    "events": []}).encode("utf-8"), SAMPLE_FILE.name))
        no_users = queries.count_users(conn) == 0
    finally:
        conn.close()
    if no_users:
        print("Nobody can sign in yet. In another window run: python dashboard/manage.py create-user")

    from sage_dashboard.demo_service import SagePipeline
    pipeline = SagePipeline(use_lstm=args.lstm and not args.no_lstm, use_objects=not args.no_objects,
                            object_model=args.object_model, use_gait=not args.no_gait)
    medication_hook = None
    if medication_on(args):
        ensure_medication_tables(args.db)
        from sage_dashboard.medication_live import LiveMedicationHook
        medication_hook = LiveMedicationHook(args.db, args.patient)
        print("Medication check: on (uses the medicines and spot set on the Medicines page).")
    demo_service.create_service(autostart=args.autostart, video_path=clips or None, camera=args.camera,
                                db_path=args.db, pipeline=pipeline, patient_external_id=args.patient,
                                person_check=not args.no_person_check, loop_playlist=args.loop,
                                **({"medication": medication_hook} if medication_hook is not None else {}))
    what = f"camera {args.camera}" if args.camera is not None else ", ".join(c.name for c in clips)
    host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    if args.autostart:
        print(f"Processing {what} in the background (models are loading; this can take a minute).")
    else:
        print(f"Loading the models. Nothing is processed until you press Start on the realtime view.\n"
              f"Source: {what}{' (played once; Play again replays them)' if clips and not args.loop else ''}")
    print(f"Caregiver pages: http://{host}:{args.port}/   Realtime view (managers only): http://{host}:{args.port}/demo")
    app = create_app({"DATABASE": args.db})
    try:
        # No reloader: it would start a second process with a second copy of the models.
        app.run(host=args.host, port=args.port, debug=False, threaded=True, use_reloader=False)
    finally:
        demo_service.stop_service()
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="S.A.G.E. care dashboard")
    parser.add_argument("--db", default=None, help="database file (default: dashboard/instance/sage_dashboard.sqlite3)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-db", help="create the database from schema.sql").set_defaults(func=cmd_init_db)
    p = sub.add_parser("create-user", help="add someone who can sign in")
    p.add_argument("--username")
    p.add_argument("--name")
    p.add_argument("--role", choices=queries.ROLES)
    p.set_defaults(func=cmd_create_user)
    p = sub.add_parser("set-password", help="give someone a new password")
    p.add_argument("username")
    p.set_defaults(func=cmd_set_password)
    sub.add_parser("list-users", help="show who can sign in").set_defaults(func=cmd_list_users)
    p = sub.add_parser("load-sample", help="add the sample person")
    p.add_argument("--patient-only", action="store_true", help="add the person but none of their history")
    p.set_defaults(func=cmd_load_sample)
    p = sub.add_parser("import", help="add a results file")
    p.add_argument("file", type=Path)
    p.set_defaults(func=cmd_import)
    sub.add_parser("new-api-key", help="make a new key for the pipeline").set_defaults(func=cmd_new_api_key)
    p = sub.add_parser("run", help="start the dashboard")
    p.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to reach it from your home network")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--medication", action="store_true",
                   help="medicines pages on (the default; kept for old commands)")
    p.add_argument("--no-medication", action="store_true",
                   help="hide the medicines pages (same as SAGE_MEDICATION_ENABLED=0)")
    p.set_defaults(func=cmd_run)
    sub.add_parser("init-medication",
                   help="back up the database, then add the medication table (additive, safe to repeat)"
                   ).set_defaults(func=cmd_init_medication)
    p = sub.add_parser("demo", help="start the dashboard with live video processing")
    p.add_argument("--video", nargs="+", metavar="FILE",
                   help="local video file(s) to play in turn (default: three fall clips from the team's footage)")
    p.add_argument("--autostart", action="store_true",
                   help="start processing straight away instead of waiting for Start on the realtime view")
    p.add_argument("--loop", action="store_true",
                   help="play the clips again and again instead of once per press of Start")
    p.add_argument("--camera", type=int, default=None, metavar="INDEX",
                   help="use a webcam instead of video files (0 = the first camera)")
    p.add_argument("--patient", default="P001", help="person the fall alerts and activities are about (default P001, the sample person)")
    p.add_argument("--lstm", action="store_true",
                   help="also run the LSTM, OR-ed with the heuristic (off by default: it raised false fall alerts "
                        "on sitting down and bending in the team's clips)")
    p.add_argument("--no-lstm", action="store_true", help=argparse.SUPPRESS)   # the old flag; now the default
    p.add_argument("--no-objects", action="store_true", help="turn off object detection")
    p.add_argument("--no-gait", action="store_true", help="turn off the gait risk score (it never affects fall alerts)")
    p.add_argument("--medication", action="store_true",
                   help="run the medication check (the default; kept for old commands)")
    p.add_argument("--no-medication", action="store_true",
                   help="fall detection only, no medication check (same as SAGE_MEDICATION_ENABLED=0)")
    p.add_argument("--no-person-check", action="store_true",
                   help="count every pose, even one with no YOLO person box (by default such 'ghost' poses "
                        "are ignored for activities and fall alerts)")
    p.add_argument("--object-model", default=None,
                   help="YOLO weights (default: models/yolov8n_sage_v8_dcos.pt, the phase-6 DCOS model)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.set_defaults(func=cmd_demo)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.db = args.db or config.default_database()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
