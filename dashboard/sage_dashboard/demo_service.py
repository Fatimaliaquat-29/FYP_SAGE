"""Background video processing for the live demo.

One worker thread, started once when the server starts (`manage.py demo`),
reads a local video file frame by frame, loops it forever, and for every
frame runs the EXISTING S.A.G.E. pipeline:

    MediaPipe pose -> heuristic posture/fall (OR the LSTM, if it loads)
                   -> GAIT streaming risk score (src/gait), in parallel
                   -> YOLO object detection on the same frame

Nothing here re-implements detection. Model loading, the per-frame
classification and the overlay drawing are the functions from
realtime_fall_detection.py and src/posture/pipeline_utils.py, called as
they are. The only logic reproduced here is that script's fall-alert
debounce (same constants, same rule), because its `run()` loop cannot hand
frames to a web page or loop a file.

GAIT is wired the way realtime_fall_detection.py wired it at commit
c3bd40a (the working copy of that file has since dropped it): the
StreamingGaitRiskAssessor and TorsoBaselineCalibrator from
src/gait/gait_stream.py, fed the same pose rows plus MediaPipe's 3D world
landmarks, with the same window, cadence and calibration length. It is a
separate signal: it never feeds the fall alert, and an error in it never
stops fall detection.

With `manage.py demo` the models load when the server starts, and nothing
is processed until a manager presses Start on the realtime view (the
webcam is not even opened until then). Stop ends processing and keeps the
models loaded, so Start again begins at once. Apart from those two buttons,
pages only read from the service: the latest annotated frame (kept in
memory, never written to disk), a status snapshot, and the events it
stored in the database. Opening, refreshing, switching tabs or closing
pages does not start, pause or restart it.

Timing: every frame of the clip is processed, using the clip's own
timestamps, so the heuristic and LSTM see exactly what the offline
evaluation sees. If the computer is faster than the clip, the loop waits
so playback runs at normal speed; if it is slower, playback is slowed down
rather than frames being skipped (skipping would change what the LSTM sees).
"""

import json
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from . import live, queries
from .activity import ActivityTracker
from .sources import PipelineSource, default_severity, ingest

REPO_ROOT = Path(__file__).resolve().parents[2]

# The detector chosen after the phase-6 sweep (benchmarks/phase6_sweep/REPORT.md):
# YOLOv8n, 7 classes (person, bed, chair, sofa, table, bottle, cup), run at the
# image size and confidence it was scored with. Scores there are PROVISIONAL.
DCOS_MODEL_PATH = REPO_ROOT / "models" / "yolov8n_sage_v8_dcos.pt"
DCOS_CONF = 0.4
DCOS_IMGSZ = 640

# How often the open activity row is refreshed in the database (wall seconds).
ACTIVITY_HEARTBEAT_SECONDS = 2.0

ACTIVITY_OVERLAY_LABELS = {"walking": "walking", "standing": "standing", "sitting": "sitting",
                           "lying": "lying down", "fallen": "lying after a fall alert",
                           "not_in_view": "nobody in view", "unknown": "someone in view, pose unreadable"}

# Same values as realtime_fall_detection.py (ALERT_WINDOW, ALERT_MIN_HITS,
# ALERT_HOLD_SECONDS, HISTORY_CAP). Read from that module when it loads;
# these copies only serve the tests, which never import the heavy models.
ALERT_WINDOW = 12
ALERT_MIN_HITS = 4
ALERT_HOLD_SECONDS = 5.0
HISTORY_CAP = 320

# A person must be missing from YOLO's output for this long (clip time)
# before "person_left" is logged. Stops a box flickering for a frame or two
# from producing a stream of left/detected pairs.
PERSON_ABSENT_SECONDS = 2.0
PERSON_CLASS = "person"

# GAIT settings realtime_fall_detection.py used (GAIT_REASSESS_EVERY_N_FRAMES,
# GAIT_MIN_CALIBRATION_FRAMES at c3bd40a). The window length is read from
# StreamingGaitRiskAssessor's own default, as that script did.
GAIT_REASSESS_EVERY_N_FRAMES = 15
GAIT_MIN_CALIBRATION_FRAMES = 60


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _available_signals(gait_result):
    """{signal name: risk contribution} for the gait signals this window could measure."""
    return {s["name"]: round(float(s["risk_contribution"]), 3)
            for s in gait_result.get("signals", [])
            if s.get("available") and s.get("risk_contribution") is not None}


def gait_row(row, world_landmarks, landmark_count):
    """The pose row the gait assessor reads: `row` plus MediaPipe's 3D world
    landmarks as "world_keypoints" (flat x, y, z per joint).

    This is the plumbing build_pose_row(world_landmarks=...) did at c3bd40a.
    A joint the 2D row already dropped as not visible is dropped in 3D too.
    Returned as a copy, so the row the fall detection sees is unchanged.
    """
    out = dict(row)
    if world_landmarks:
        nan = float("nan")
        world = [float(c) if c is not None else nan for xyz in world_landmarks[:landmark_count] for c in xyz]
        world += [nan] * (landmark_count * 3 - len(world))
        keypoints = row.get("keypoints") or []
        for i in range(landmark_count):
            if 2 * i >= len(keypoints) or keypoints[2 * i] != keypoints[2 * i]:  # NaN: not trusted
                world[3 * i:3 * i + 3] = [nan, nan, nan]
        out["world_keypoints"] = world
    return out


def _draw_gait(frame, gait_status):
    """The gait line of the overlay, as realtime_fall_detection._draw_gait drew it at c3bd40a."""
    import cv2
    white, amber = (255, 255, 255), (0, 165, 255)
    if not gait_status.get("running"):
        return
    if gait_status["assessments"] == 0:
        note = "" if gait_status["baseline_mode"] else " (baseline pending)"
        text, color = f"Gait: warming up{note}", white
    elif gait_status["risk_score"] is None:
        text, color = "Gait risk: n/a this window", white
    else:
        score = gait_status["risk_score"]
        note = f"  [baseline: {gait_status['baseline_mode']}]" if gait_status["baseline_mode"] else ""
        text, color = f"Gait risk: {score:.2f}{note}", amber if score >= 0.6 else white
    cv2.putText(frame, text, (12, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


class EventTracker:
    """Turns per-frame pipeline output into a small number of events.

    - fall_alert: the realtime script's debounce, unchanged: at least
      `min_hits` fall-flagged frames in the last `window` frames raises the
      alert, which then stays latched for `hold` seconds and only re-arms
      once no frame in the window is flagged.
    - possible_fall: the first fall-flagged frame of a burst while no alert
      is active. One per burst; a burst ends when the window is clear again.
    - person_detected / person_left: YOLO "person" boxes appearing, and then
      being absent for PERSON_ABSENT_SECONDS.
    - gait_risk: the first gait risk score of a pass, then each time the
      score moves into a different band (low / medium / high, the same
      cut-offs the caregiver pages use). Fresh scores arrive every 15
      frames; logging each one would bury the other events.

    Detection thresholds are not touched: this only decides how often to log.
    """

    def __init__(self, window=ALERT_WINDOW, min_hits=ALERT_MIN_HITS, hold=ALERT_HOLD_SECONDS,
                 person_absent=PERSON_ABSENT_SECONDS, person_class=PERSON_CLASS):
        self.window, self.min_hits, self.hold = window, min_hits, hold
        self.person_absent, self.person_class = person_absent, person_class
        self.reset()

    def reset(self):
        self.flags = deque(maxlen=self.window)
        self.alarm_active = False
        self.alarm_until = 0.0
        self.burst_open = False
        self.person_in_view = False
        self.person_since = None
        self.last_person_t = None
        self.hits = 0
        self.gait_score = None
        self.gait_band = None

    def update(self, t, fall_now, confidence=None, posture=None, labels="", objects=(), gait=None):
        events = []
        if gait is not None:  # a fresh GaitRiskAssessor.assess_risk() result
            score = gait.get("risk_score")
            self.gait_score = None if score is None else float(score)
            if self.gait_score is not None:
                band = default_severity("gait_risk", self.gait_score)
                if band != self.gait_band:
                    self.gait_band = band
                    events.append({"type": "gait_risk", "confidence": None,
                                   "details": {"risk_score": round(self.gait_score, 3), "band": band,
                                               "signals": _available_signals(gait)}})


        people = [o for o in objects if o.get("class") == self.person_class]
        if people:
            self.last_person_t = t
            if not self.person_in_view:
                self.person_in_view, self.person_since = True, t
                events.append({"type": "person_detected",
                               "confidence": max(o["confidence"] for o in people),
                               "details": {"people_in_view": len(people)}})
        elif self.person_in_view and t - self.last_person_t >= self.person_absent:
            events.append({"type": "person_left", "confidence": None,
                           "details": {"seconds_in_view": round(self.last_person_t - self.person_since, 1)}})
            self.person_in_view = False

        self.flags.append(1 if fall_now else 0)
        hits = sum(self.flags)
        # gait_risk_score is context only, as in realtime_fall_detection.py's
        # alert record; it never decides whether an alert fires.
        fall_details = {"posture": posture, "heuristic_labels": labels,
                        "fall_frames_in_window": hits, "window": self.window,
                        "gait_risk_score": None if self.gait_score is None else round(self.gait_score, 3)}
        if fall_now and not self.burst_open:
            self.burst_open = True
            if not self.alarm_active and hits < self.min_hits:
                events.append({"type": "possible_fall", "confidence": confidence, "details": fall_details})
        if not self.alarm_active and hits >= self.min_hits:
            self.alarm_active = True
            self.alarm_until = t + self.hold
            events.append({"type": "fall_alert", "confidence": confidence, "details": fall_details})
        elif self.alarm_active and t >= self.alarm_until and hits == 0:
            self.alarm_active = False
        if hits == 0:
            self.burst_open = False
        self.hits = hits
        return events


class SagePipeline:
    """The existing S.A.G.E. models, loaded once and run frame by frame."""

    def __init__(self, use_lstm=False, use_objects=True, object_model=None,
                 object_conf=DCOS_CONF, object_imgsz=DCOS_IMGSZ, use_gait=True):
        # use_lstm defaults to False: on the team's clips the LSTM raised fall
        # alerts on sitting down, bending and lying down slowly (see the README).
        self.use_lstm, self.use_objects, self.use_gait = use_lstm, use_objects, use_gait
        self.object_model, self.object_conf, self.object_imgsz = object_model, object_conf, object_imgsz
        self.rt = None
        self.pose = self.lstm = self.objects = None
        self.previous_rows = []
        self.gait_stream = self.gait_window = None
        self.gait = self.calibrator = None
        self.gait_error = None
        self.latest_gait = None
        self.gait_frames = self.gait_assessments = 0

    def load(self):
        # Imported here, not at the top: these libraries take a long time to
        # load and the web pages must not wait for them.
        import sys
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import realtime_fall_detection as rt
        from src.posture import pipeline_utils
        self.rt, self.pu = rt, pipeline_utils
        # Knee-level rule (benchmarks/posture_review/REPORT.md): on the 64 labelled team clips it took
        # "sitting shown as standing" from 610 to 211 frames with fall detection unchanged. It is off by
        # default in pipeline_utils so offline evaluations and LSTM training data are not affected.
        pipeline_utils.ENABLE_KNEE_LEVEL_RULE = True
        self.pose = rt._make_detector()
        self.lstm = rt._load_lstm(self.use_lstm)
        if self.object_model:
            model = Path(self.object_model)
        else:
            model = DCOS_MODEL_PATH if DCOS_MODEL_PATH.is_file() else rt.DEFAULT_OBJECT_MODEL_PATH
        self.object_model = model
        self.objects = rt._load_object_detector(self.use_objects, model, self.object_conf, self.object_imgsz)
        if self.use_gait:
            # Like the other optional parts, a gait failure must not stop fall detection.
            try:
                import inspect
                from src.gait import gait_stream
                self.gait_stream = gait_stream
                self.gait_window = inspect.signature(
                    gait_stream.StreamingGaitRiskAssessor.__init__).parameters["window_frames"].default
                self._new_gait_session()
            except Exception as exc:
                self.gait = self.calibrator = None
                self.gait_error = f"could not load: {type(exc).__name__}: {exc}"

    def _new_gait_session(self):
        # gait_stream asks for fresh instances for a new session rather than reset().
        self.gait = self.gait_stream.StreamingGaitRiskAssessor(
            window_frames=self.gait_window, reassess_every_n_frames=GAIT_REASSESS_EVERY_N_FRAMES)
        self.calibrator = self.gait_stream.TorsoBaselineCalibrator(min_run_frames=GAIT_MIN_CALIBRATION_FRAMES)
        self.latest_gait = None
        self.gait_frames = self.gait_assessments = 0

    @property
    def gait_status(self):
        if self.gait is None:
            return {"running": False, "error": self.gait_error}
        latest = self.latest_gait
        score = None if latest is None or latest.get("risk_score") is None else float(latest["risk_score"])
        return {"running": True, "error": self.gait_error, "window_frames": self.gait_window,
                "frames_buffered": min(self.gait_frames, self.gait_window),
                "reassess_every": GAIT_REASSESS_EVERY_N_FRAMES,
                "baseline_mode": self.calibrator.baseline_mode,
                "assessments": self.gait_assessments, "risk_score": score,
                "band": None if score is None else default_severity("gait_risk", score),
                "signals": _available_signals(latest) if latest else {}}

    @property
    def alert_settings(self):
        rt = self.rt
        return {"window": rt.ALERT_WINDOW, "min_hits": rt.ALERT_MIN_HITS, "hold": rt.ALERT_HOLD_SECONDS}

    @property
    def components(self):
        return {"pose": self.pose is not None,
                "heuristic": self.pose is not None,
                "lstm": self.lstm is not None,
                "object_detection": self.objects is not None,
                "object_model": Path(self.object_model).name if self.object_model else None,
                "gait": self.gait is not None}

    def reset(self):
        """A new pass through the clip is a new session (no motion across the jump)."""
        self.pu.reset_session_state()
        self.previous_rows = []
        if self.gait is not None:
            self._new_gait_session()

    def process(self, frame, stream_seconds, frame_no):
        import cv2
        import mediapipe as mp
        pu = self.pu
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                            int(stream_seconds * 1000))
        landmarks, visibility, world_landmarks = [], [], []
        if result.pose_landmarks:
            landmarks = [(lm.x, lm.y) for lm in result.pose_landmarks[0]]
            visibility = [lm.visibility for lm in result.pose_landmarks[0]]
        if result.pose_world_landmarks:
            # Computed by the same detect_for_video() call; only gait reads it.
            world_landmarks = [(lm.x, lm.y, lm.z) for lm in result.pose_world_landmarks[0]]
        row = pu.build_pose_row(timestamp=str(stream_seconds), frame=frame_no, landmarks=landmarks,
                                visibility=visibility or None, min_visibility=pu.MIN_LANDMARK_VISIBILITY)
        out = pu.classify_posture_and_fall(row, previous_rows=self.previous_rows, lstm_classifier=self.lstm)
        row.update(out)
        self.previous_rows.append(row)
        if len(self.previous_rows) > self.rt.HISTORY_CAP:
            self.previous_rows = self.previous_rows[-self.rt.HISTORY_CAP:]
        posture, fall_now = out.get("posture_label", "Unknown"), bool(out.get("fall_detected", False))
        gait = self._push_gait(gait_row(row, world_landmarks, pu.LANDMARK_COUNT), posture, fall_now, frame_no)
        objects = self.objects.detect(frame) if self.objects is not None else []
        return {"posture": posture, "fall_now": fall_now,
                "confidence": float(out.get("confidence", 0.0) or 0.0),
                "labels": out.get("other_labels", "") or "",
                "landmarks": landmarks, "visibility": visibility, "objects": objects, "gait": gait}

    def _push_gait(self, row, posture, fall_now, frame_no):
        """Feed one frame to gait, after the fall decision. Returns a fresh result or None."""
        if self.gait is None:
            return None
        try:
            if not self.calibrator.is_calibrated and self.calibrator.observe(row, posture, fall_now):
                self.gait.set_torso_baseline(self.calibrator.baseline)
            self.gait_frames += 1
            result = self.gait.push_frame(row)
        except Exception as exc:  # reported on the status page; fall detection carries on
            self.gait_error = f"frame {frame_no}: {type(exc).__name__}: {exc}"
            return None
        if result is not None:
            self.latest_gait = result
            self.gait_assessments += 1
        return result

    def annotate(self, frame, res, alarm_active, fps, hits, window):
        rt = self.rt
        rt._draw_skeleton(frame, res["landmarks"], res["visibility"], self.pu.MIN_LANDMARK_VISIBILITY)
        rt._draw_objects(frame, res["objects"])
        rt._draw_overlay(frame, res["posture"], res["fall_now"], alarm_active, fps, hits, window)
        _draw_gait(frame, self.gait_status)

    def close(self):
        if self.pose is not None:
            self.pose.close()


class VideoProcessingService:
    """Runs the pipeline in one background thread, over looping video files or a camera.

    video_path: one clip or a list of clips (a playlist). Each clip is a fresh
                session; after the last one the playlist starts again.
    camera:     a camera index (0 = the first webcam) instead of clips. Frames
                are processed as they arrive, with wall-clock timestamps.
    person_check: when object detection is running, a pose only counts if a
                YOLO person box backs it (see activity.py). This removes ghost
                skeletons on furniture, both from the activity log and from the
                fall alert. Off by default here so the alert stays exactly the
                realtime script's; manage.py demo turns it on.
    loop_playlist: start the playlist again after its last clip (the default).
                When False, processing ends after the last clip ("finished") and
                start() plays it again from the first clip.

    preload() loads the models without processing anything; start() begins
    processing; stop(close=False) ends it but keeps the models loaded.
    """

    def __init__(self, video_path=None, db_path=None, pipeline=None, patient_external_id=None,
                 max_width=960, jpeg_quality=75, pace_to_video=True, camera=None, person_check=False,
                 loop_playlist=True, medication=None):
        if camera is None and video_path is None:
            raise ValueError("give a video file (or a list of them) or a camera index")
        self.camera = camera
        if camera is None:
            clips = video_path if isinstance(video_path, (list, tuple)) else [video_path]
            self.playlist = [Path(p) for p in clips]
        else:
            self.playlist = []
        self.video_path = self.playlist[0] if self.playlist else None
        self.db_path = db_path
        self.pipeline = pipeline
        self.patient_external_id = patient_external_id
        self.max_width, self.jpeg_quality, self.pace_to_video = max_width, jpeg_quality, pace_to_video
        self.person_check = person_check
        self.loop_playlist = loop_playlist
        # Optional medication check (sage_dashboard/medication_live.py), only with MEDICATION_ENABLED.
        # It runs after fall detection on each frame and can never raise into this loop.
        self.medication = medication
        self._loaded = False
        self._load_lock = threading.Lock()
        self._preload_thread = None
        self._close_on_exit = False      # set by stop(close=True): the worker closes the models on its way out
        self._last_stream_t = -1.0       # pose tracking needs ever-rising timestamps, also across runs
        self.activity = ActivityTracker()
        self._patient_id = None
        self._activity_row = None
        self._activity_touched = 0.0
        self._down_since_alert = False   # a fall alert was sent and the person has not got up since
        self._current_source = self._source_label(self.video_path)
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self._frame_ready = threading.Condition()
        self._jpeg, self._frame_seq = None, 0
        self._state = {
            "state": "stopped", "error": None, "video": self._current_source,
            "source_kind": "camera" if camera is not None else "video",
            "playlist": [p.name for p in self.playlist],
            "started_at": None, "frames_processed": 0, "processing_fps": None, "video_fps": None,
            "frame_in_clip": 0, "frames_in_clip": None, "video_time": 0.0, "loop_number": 0,
            "posture": None, "fall_signal": False, "alarm_active": False, "fall_frames_in_window": 0,
            "people_in_view": 0, "objects": [], "components": {}, "events_logged": 0,
            "last_frame_ms": None, "alert_window": None, "alert_min_hits": None,
            "gait": {"running": False, "error": None},
            "activity": None, "activity_seconds": 0.0, "pose_confirmed": None, "person_check": person_check,
            "loop_playlist": loop_playlist, "clip_index": 0, "runs": 0, "start_requested": False,
        }

    def _source_label(self, clip):
        return f"camera {self.camera}" if self.camera is not None else Path(clip).name

    # --- lifecycle ---------------------------------------------------------------

    def preload(self):
        """Load the models in the background, then wait ("ready") for start()."""
        with self._lock:
            if self._loaded or (self._preload_thread is not None and self._preload_thread.is_alive()):
                return False
            self._state.update(state="loading", error=None)
            self._preload_thread = threading.Thread(target=self._preload, name="sage-model-loading", daemon=True)
            self._preload_thread.start()
            return True

    def _preload(self):
        try:
            self._ensure_loaded()
        except Exception as exc:
            self._set(state="error", error=f"{type(exc).__name__}: {exc}")
            return
        with self._lock:
            # If Start was pressed while loading, the worker reports from here on.
            if self._state["state"] == "loading" and not self.is_running:
                self._state["state"] = "ready"

    def _ensure_loaded(self):
        """Load the models once; later runs reuse them. Safe to call from two threads."""
        with self._load_lock:
            if self._loaded:
                return
            self._set(state="loading", error=None)
            self.pipeline.load()
            self._loaded = True
            settings = self.pipeline.alert_settings
            self._set(components=self.pipeline.components, alert_window=settings["window"],
                      alert_min_hits=settings["min_hits"], gait=self.pipeline.gait_status)

    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop.clear()
            self._close_on_exit = False
            # Report the press at once, so a reader never sees the last run's "finished".
            self._state.update(state="starting", start_requested=True, runs=self._state["runs"] + 1)
            self._thread = threading.Thread(target=self._run, name="sage-video-processing", daemon=True)
            self._thread.start()
            return True

    def stop(self, timeout=10, close=True):
        """End processing. close=True also closes the models (server shutdown);
        close=False keeps them loaded so start() begins again at once."""
        self._close_on_exit = close
        self._stop.set()
        with self._frame_ready:
            self._frame_ready.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)
        if close:
            if self._preload_thread is not None:
                self._preload_thread.join(timeout)
            with self._load_lock:
                if self._loaded and not self.is_running:
                    self._close_pipeline()

    def _close_pipeline(self):
        self._loaded = False
        try:
            self.pipeline.close()
        except Exception:
            pass

    @property
    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    # --- what the pages read ---------------------------------------------------------

    def status(self):
        with self._lock:
            snapshot = json.loads(json.dumps(self._state))
        if snapshot["state"] in ("running", "starting") and not self.is_running:
            snapshot["state"] = "stopped"
        return snapshot

    def wait_for_frame(self, after_seq, timeout=5.0):
        """Return (seq, jpeg) for a frame newer than `after_seq`, or the current one on timeout."""
        with self._frame_ready:
            if self._frame_seq <= after_seq and not self._stop.is_set():
                self._frame_ready.wait(timeout)
            return self._frame_seq, self._jpeg

    # --- the worker -------------------------------------------------------------------

    def _set(self, **values):
        with self._lock:
            self._state.update(values)

    def _open(self, cv2, index):
        """Open clip `index` of the playlist (or the camera). Returns (capture, rotation, fps, frames)."""
        rotation = None
        if self.camera is not None:
            cap = cv2.VideoCapture(self.camera)
            if not cap.isOpened():
                raise RuntimeError(f"cannot open camera {self.camera}")
        else:
            clip = self.playlist[index]
            cap = cv2.VideoCapture(str(clip))
            if not cap.isOpened():
                raise RuntimeError(f"cannot open video {clip}")
            rotation = _clip_rotation(clip)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not 1 <= fps <= 240:
            fps = 30.0
        total = None if self.camera is not None else (int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) or None)
        return cap, rotation, fps, total

    def _run(self):
        import cv2
        conn = None
        cap = None
        finished = False
        try:
            # A fresh run: its own start time (part of each caregiver alert's id) and counters.
            with self._lock:
                self._state.update(error=None, started_at=_now_iso(), frames_processed=0, processing_fps=None, frame_in_clip=0, video_time=0.0,
                                   loop_number=0, clip_index=0, posture=None, fall_signal=False,
                                   alarm_active=False, fall_frames_in_window=0, people_in_view=0, objects=[],
                                   activity=None, activity_seconds=0.0, pose_confirmed=None, last_frame_ms=None)
            self._ensure_loaded()
            settings = self.pipeline.alert_settings
            tracker = EventTracker(settings["window"], settings["min_hits"], settings["hold"])
            self._down_since_alert = False
            conn = queries.connect(self.db_path)
            closed = queries.close_open_activities(conn)   # left open by a run that did not stop cleanly
            if closed:
                live.notify()
            if self.patient_external_id:
                self._patient_id = queries.get_patient_id_by_external(conn, self.patient_external_id)
            index = 0
            cap, rotation, fps, total = self._open(cv2, index)
            self._current_source = self._source_label(self.video_path)
            self._set(state="running", video_fps=round(fps, 2), frames_in_clip=total, loop_number=1,
                      video=self._current_source, clip_index=0, start_requested=False)

            self.pipeline.reset()
            self.activity.reset()
            stream_offset = self._last_stream_t + 1.0 if self._last_stream_t >= 0 else 0.0
            loop, frame_in_clip, processed, read_failures = 1, 0, 0, 0
            fps_ema, wall_start = None, time.monotonic()
            last_tick = wall_start
            use_boxes = self.person_check and self.pipeline.components.get("object_detection")
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    if self.camera is not None:
                        # A webcam can drop a frame now and then; give up only if it stops.
                        read_failures += 1
                        if read_failures > 100:
                            raise RuntimeError(f"camera {self.camera} stopped sending frames")
                        self._stop.wait(0.02)
                        continue
                    if frame_in_clip == 0:
                        raise RuntimeError(f"no frames could be read from {self.playlist[index].name}")
                    # End of clip: the next clip (or the same one again) is a fresh session.
                    self._end_activity(conn)
                    cap.release()
                    cap = None
                    if not self.loop_playlist and index == len(self.playlist) - 1:
                        finished = True   # played once through; Start plays it again
                        break
                    stream_offset += frame_in_clip / fps + 1.0
                    index = (index + 1) % len(self.playlist)
                    cap, rotation, fps, total = self._open(cv2, index)
                    self._current_source = self._source_label(self.playlist[index])
                    loop, frame_in_clip = loop + 1, 0
                    self.pipeline.reset()
                    tracker.reset()
                    self.activity.reset()
                    self._down_since_alert = False
                    wall_start = time.monotonic()
                    self._set(loop_number=loop, video=self._current_source, video_fps=round(fps, 2),
                              frames_in_clip=total, clip_index=index)
                    continue
                read_failures = 0
                if rotation is not None:
                    frame = cv2.rotate(frame, rotation)

                frame_in_clip += 1
                if self.camera is not None:
                    video_time = time.monotonic() - wall_start
                else:
                    video_time = (frame_in_clip - 1) / fps
                t0 = time.monotonic()
                self._last_stream_t = stream_offset + video_time
                res = self.pipeline.process(frame, self._last_stream_t, frame_in_clip)

                # What the person is doing (and whether the pose is a real person).
                h, w = frame.shape[:2]
                boxes = None
                if use_boxes:
                    boxes = [(o["bbox"][0] / w, o["bbox"][1] / h, o["bbox"][2] / w, o["bbox"][3] / h)
                             for o in res["objects"] if o.get("class") == PERSON_CLASS]
                changes = self.activity.update(video_time, res["posture"], res["landmarks"], res["visibility"],
                                               boxes, tracker.alarm_active, aspect=w / h if h else 1.0)
                fall_counts = res["fall_now"] and (self.activity.pose_trusted or not use_boxes)

                if any(c["previous"] in ("fallen", "lying") and c["activity"] not in ("fallen", "lying", "unknown")
                       for c in changes):
                    self._down_since_alert = False   # they got up: the next alert is a new fall
                events = tracker.update(video_time, fall_counts, res["confidence"], res["posture"],
                                        res["labels"], res["objects"], gait=res["gait"])
                for event in events:
                    if event["type"] in ("fall_alert", "possible_fall") and use_boxes:
                        event["details"]["person_confirmed"] = True
                    if event["type"] == "fall_alert":
                        # The realtime debounce re-arms after its hold even while the person is
                        # still down. A second alert for the same fall stays in the technical
                        # log but is not sent to the caregiver again.
                        event["details"]["repeat_of_same_fall"] = self._down_since_alert
                        self._down_since_alert = True
                    self._store(conn, event, video_time, frame_in_clip, loop)
                self._log_activity(conn, changes, video_time, frame_in_clip, loop)
                if self.medication is not None:
                    self.medication.on_frame(self._last_stream_t, res["landmarks"], res["visibility"], (w, h))

                now = time.monotonic()
                if now > last_tick:
                    inst = 1.0 / (now - last_tick)
                    fps_ema = inst if fps_ema is None else 0.9 * fps_ema + 0.1 * inst
                last_tick = now
                # Shrink first, then draw, so the overlay text stays readable on large frames.
                view, drawn = frame, res
                if w > self.max_width:
                    scale = self.max_width / w
                    view = cv2.resize(frame, (self.max_width, int(h * scale)))
                    drawn = {**res, "objects": [{**o, "bbox": [v * scale for v in o["bbox"]]} for o in res["objects"]]}
                if use_boxes and res["landmarks"] and not self.activity.pose_trusted:
                    # A skeleton with no person in it (MediaPipe on a sofa or chair after the person
                    # left): it is already ignored for activities and alerts, so do not draw it either.
                    drawn = {**drawn, "landmarks": [], "visibility": [], "posture": "Unknown", "fall_now": False}
                self.pipeline.annotate(view, drawn, tracker.alarm_active, fps_ema, tracker.hits, tracker.window)
                self._draw_activity(cv2, view, res, use_boxes)
                self._publish(cv2, view)
                processed += 1
                people = [o for o in res["objects"] if o.get("class") == PERSON_CLASS]
                self._set(frames_processed=processed, processing_fps=round(fps_ema, 2) if fps_ema else None,
                          frame_in_clip=frame_in_clip, video_time=round(video_time, 2),
                          posture=res["posture"], fall_signal=res["fall_now"],
                          alarm_active=tracker.alarm_active, fall_frames_in_window=tracker.hits,
                          people_in_view=len(people),
                          objects=[{"class": o["class"], "confidence": round(o["confidence"], 2)}
                                   for o in sorted(res["objects"], key=lambda o: -o["confidence"])[:8]],
                          gait=self.pipeline.gait_status,
                          activity=self.activity.activity, activity_seconds=round(self.activity.seconds, 1),
                          pose_confirmed=(self.activity.pose_trusted if use_boxes else None),
                          last_frame_ms=round((now - t0) * 1000, 1))

                if self.pace_to_video and self.camera is None:
                    # Never run ahead of the clip's own speed.
                    ahead = (frame_in_clip / fps) - (time.monotonic() - wall_start)
                    if ahead > 0:
                        self._stop.wait(ahead)
        except Exception as exc:  # report it on the status page instead of dying silently
            self._set(state="error", error=f"{type(exc).__name__}: {exc}", start_requested=False)
            return
        finally:
            if conn is not None:
                try:
                    self._end_activity(conn)
                except Exception:
                    pass
            if cap is not None:
                cap.release()   # also switches the webcam off
            if conn is not None:
                conn.close()
            if self._close_on_exit:
                with self._load_lock:
                    if self._loaded:
                        self._close_pipeline()
            with self._frame_ready:
                self._frame_ready.notify_all()
        self._set(state="finished" if finished else "stopped", start_requested=False)

    # --- activity log -------------------------------------------------------------------

    def _log_activity(self, conn, changes, video_time, frame_no, loop):
        """Write each new stretch of activity; refresh the open one now and then."""
        for change in changes:
            if self._activity_row is not None:
                queries.end_activity(conn, self._activity_row, change["previous_seconds"])
            details = {"video_time": round(change["started"], 2), "frame": frame_no, "loop": loop}
            self._activity_row = queries.start_activity(conn, self._patient_id, change["activity"],
                                                        self._current_source,
                                                        details_json=json.dumps(details, sort_keys=True))
            self._activity_touched = time.monotonic()
            live.notify()
        if self._activity_row is not None and time.monotonic() - self._activity_touched >= ACTIVITY_HEARTBEAT_SECONDS:
            queries.touch_activity(conn, self._activity_row, self.activity.seconds)
            self._activity_touched = time.monotonic()

    def _end_activity(self, conn):
        if self._activity_row is not None:
            queries.end_activity(conn, self._activity_row, self.activity.seconds)
            self._activity_row = None
            live.notify()

    def _draw_activity(self, cv2, frame, res, use_boxes):
        """The activity line of the overlay (under the pipeline's own lines)."""
        activity = self.activity.activity
        if activity is None:
            return
        white, amber = (255, 255, 255), (0, 165, 255)
        label = ACTIVITY_OVERLAY_LABELS.get(activity, activity)
        cv2.putText(frame, f"Activity: {label} ({self.activity.seconds:.0f}s)", (12, 168),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, white, 1, cv2.LINE_AA)
        if use_boxes and res["landmarks"] and not self.activity.pose_trusted:
            cv2.putText(frame, "pose ignored: no person box", (12, 194),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, amber, 1, cv2.LINE_AA)

    def _publish(self, cv2, frame):
        h, w = frame.shape[:2]
        if w > self.max_width:
            frame = cv2.resize(frame, (self.max_width, int(h * self.max_width / w)))
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            return
        with self._frame_ready:
            self._jpeg = buf.tobytes()  # memory only; replaced by the next frame
            self._frame_seq += 1
            self._frame_ready.notify_all()

    def _store(self, conn, event, video_time, frame_no, loop):
        queries.insert_pipeline_event(conn, {
            "type": event["type"], "confidence": event["confidence"], "source": self._current_source,
            "video_time": round(video_time, 2), "frame": frame_no, "loop_number": loop,
            "details_json": json.dumps(event["details"], sort_keys=True)})
        with self._lock:
            self._state["events_logged"] += 1
        if (event["type"] == "fall_alert" and self.patient_external_id
                and not event["details"].get("repeat_of_same_fall")):
            # Confirmed alerts also go where the caregiver pages read them,
            # through the same data-source layer the live API uses.
            record = {"event_id": f"live-{self._state['started_at']}-{loop}-{frame_no}",
                      "patient": self.patient_external_id, "timestamp": _now_iso(), "type": "fall",
                      "confidence": max(0.0, min(1.0, event["confidence"] or 0.0)),
                      "source": f"live:{self._current_source}",
                      "details": {**event["details"], "video_time": round(video_time, 2),
                                  "frame": frame_no, "loop": loop}}
            ingest(conn, PipelineSource(json.dumps(record).encode("utf-8")))
        live.notify()


def _clip_rotation(clip):
    """The eye-verified rotation for a team clip (src/detection/footage_rotation.py), or None."""
    try:
        import sys
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from src.detection import footage_rotation
        return footage_rotation.get_rotation(Path(clip))
    except Exception:
        return None


# --- one service per server process ---------------------------------------------------------

_service = None
_service_lock = threading.Lock()


def start_service(**kwargs):
    """Start the single processing service, or return the one already running."""
    global _service
    with _service_lock:
        if _service is None or not _service.is_running:
            _service = VideoProcessingService(**kwargs)
            _service.start()
        return _service


def create_service(autostart=False, **kwargs):
    """Set up the single processing service. With autostart=False (manage.py demo's
    default) the models load now and processing waits for Start on the realtime view."""
    global _service
    with _service_lock:
        if _service is not None:
            _service.stop()
        _service = VideoProcessingService(**kwargs)
        if autostart:
            _service.start()
        else:
            _service.preload()
        return _service


def get_service():
    return _service


def stop_service():
    global _service
    with _service_lock:
        if _service is not None:
            _service.stop()
        _service = None
