"""
Side-view crunch counter using MediaPipe PoseLandmarker.
Supports video files and live webcam (camera index 0 or 1).
"""
import os
import time
import sys
import threading
from collections import deque
from datetime import datetime
import statistics
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
# =========================================================
# PATH CONFIGURATION
# =========================================================
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_ROOT = os.path.dirname(_THIS_DIR)
MODELS_DIR = os.path.join(_SCRIPTS_ROOT, "models")
MODEL_FILE = os.path.join(MODELS_DIR, "pose_landmarker_full.task")
ABS_IMAGES_DIR = os.path.join(_SCRIPTS_ROOT, "images", "abs")
ABS_TEST_IMAGES = os.path.join(ABS_IMAGES_DIR, "test_images")
ABS_PROCESSED_IMAGES = os.path.join(ABS_IMAGES_DIR, "processed_images")
ABS_VIDEOS_DIR = os.path.join(_SCRIPTS_ROOT, "videos", "abs")
ABS_TEST_VIDEOS = os.path.join(ABS_VIDEOS_DIR, "test_videos")
ABS_PROCESSED_VIDEOS = os.path.join(ABS_VIDEOS_DIR, "processed_videos")
def ensure_directories():
    for directory in [
        MODELS_DIR,
        ABS_TEST_IMAGES,
        ABS_PROCESSED_IMAGES,
        ABS_TEST_VIDEOS,
        ABS_PROCESSED_VIDEOS,
    ]:
        os.makedirs(directory, exist_ok=True)
ensure_directories()
def resolve_source(source_arg):
    try:
        return int(source_arg)
    except (TypeError, ValueError):
        return source_arg
       
def resolve_video_path(source):
    if isinstance(source, int):
        return source
    if os.path.exists(source):
        return source
    candidate = os.path.join(ABS_TEST_VIDEOS, source)
    if os.path.exists(candidate):
        return candidate
    candidate = os.path.join(ABS_TEST_VIDEOS, os.path.basename(source))
    if os.path.exists(candidate):
        return candidate
    return source

def _read_stable_camera_frame(cap, warmup_frames=12):
    last_frame = None
    for _ in range(warmup_frames):
        success, frame = cap.read()
        if success and frame is not None and frame.size > 0:
            last_frame = frame
    return last_frame

def open_webcam_robust(camera_index):
    """
    Open a physical/virtual webcam without changing exercise-detection logic.
    Tries common Windows backends and resolutions (push_ups style).
    """
    attempts = []
    if os.name == "nt":
        attempts.extend([
            ("DirectShow", cv2.CAP_DSHOW),
            ("Media Foundation", cv2.CAP_MSMF),
        ])
    attempts.append(("Default", cv2.CAP_ANY))
    modes = [
        (640, 480),
        (1280, 720),
        (None, None),
    ]
    best_fallback = None
    for backend_name, backend in attempts:
        for requested_width, requested_height in modes:
            cap = cv2.VideoCapture(camera_index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if requested_width is not None and requested_height is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, requested_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, requested_height)
            frame = _read_stable_camera_frame(cap)
            if frame is None:
                cap.release()
                continue
            frame_height, frame_width = frame.shape[:2]
            mean_brightness = float(frame.mean())
            actual_fps = cap.get(cv2.CAP_PROP_FPS)
            print(
                f"Camera {camera_index}: backend={backend_name}, "
                f"resolution={frame_width}x{frame_height}, "
                f"fps={actual_fps:.1f}, brightness={mean_brightness:.2f}"
            )

            if best_fallback is None:
                best_fallback = (cap, frame, backend_name)
            elif mean_brightness > 2.0:
                old_cap, _, _ = best_fallback
                old_cap.release()
                return cap, frame, backend_name
            else:
                cap.release()

            if mean_brightness > 2.0:
                return best_fallback

    if best_fallback is not None:
        cap, frame, backend_name = best_fallback
        print(
            "Warning: the camera opened, but its first frames are nearly black. "
            "Check that the camera is connected and not being used by another app."
        )
        return cap, frame, backend_name
    return None, None, None

class WebcamStream:
    """Threaded non-blocking webcam reader; keeps only the latest frame."""
    def __init__(self, cap):
        self.stream = cap
        self.grabbed, self.frame = self.stream.read()
        self.started = False
        self.read_lock = threading.Lock()
        self.frame_id = 0

    def start(self):
        if self.started:
            return self
        self.started = True
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()
        return self

    def update(self):
        while self.started:
            grabbed, frame = self.stream.read()
            if not grabbed:
                self.started = False
                break
            with self.read_lock:
                self.grabbed = grabbed
                self.frame = frame
                self.frame_id += 1

    def read(self):
        with self.read_lock:
            return (
                self.grabbed,
                self.frame.copy() if self.frame is not None else None,
                self.frame_id,
            )

    def release(self):
        self.started = False
        if hasattr(self, "thread") and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.stream.release()
# =========================================================
# SETTINGS
# =========================================================
AUTO_SELECT_SIDE = True
MANUAL_SIDE = "LEFT"
VISIBILITY_THRESHOLD = 0.50
PRESENCE_THRESHOLD = 0.50
WEBCAM_KNEE_ANKLE_VISIBILITY = 0.30
WEBCAM_KNEE_ANKLE_PRESENCE = 0.30
WEBCAM_PROCESS_FPS = 15.0
SETUP_MIN_HIP_DEG = 100.0
SETUP_CONFIRM_FRAMES = 5
SETUP_CONFIRM_SECONDS = 0.35
SETUP_LOST_GRACE_SECONDS = 0.5
SETUP_LYING_SHOULDER_HIP_Y_MAX = 0.18
LANDMARK_HOLD_SECONDS = 0.3
SIDE_RELOCK_SECONDS = 1.5
POST_UNLOCK_GUARD_SECONDS = 0.80
FORM_BREAK_SECONDS = 0.20
SCORE_MIN_VISIBILITY = 0.50
SCORE_MIN_PRESENCE = 0.50
IMPOSSIBLE_KNEE_MIN_DEG = 20.0
IMPOSSIBLE_KNEE_MAX_DEG = 178.0
IMPOSSIBLE_HIP_MIN_DEG = 25.0
WEBCAM_MAX_ANALYSIS_WIDTH = 640
WEBCAM_LANDMARK_SMOOTHING_ALPHA = 0.35
WEBCAM_ANGLE_SMOOTHING_ALPHA = 0.40
WEBCAM_MEDIAN_WINDOW_SECONDS = 0.20
WEBCAM_STAGE_VOTE_WINDOW_SECONDS = 0.20
WEBCAM_STAGE_CONFIRM_COUNT = 2
WEBCAM_WRITER_WARMUP_FRAMES = 15
WEBCAM_WRITER_FPS_MIN = 8.0
WEBCAM_WRITER_FPS_MAX = 30.0
WEBCAM_MIN_VALID_ROM_DEG = 12.0
# Form-broken Invalid only after a real curl depth (noise dips discard).
WEBCAM_MIN_FORM_INVALID_ROM_DEG = 18.0
WEBCAM_DOWN_RETURN_TOLERANCE = 6.0
WEBCAM_STAGE_RECOVER_SECONDS = 0.35
WEBCAM_LEAVE_LYING_SECONDS = 0.80
# =========================================================
# LANDMARK SMOOTHING
# =========================================================
LANDMARK_SMOOTHING_ALPHA = 0.15
ANGLE_SMOOTHING_ALPHA = 0.20
MEDIAN_WINDOW_SIZE = 7
ANGLE_DISPLAY_STEP = 2.0
MAX_ANGLE_JUMP_PER_FRAME_DEG = 20.0
# =========================================================
# BASELINE CALIBRATION (non-blocking) -- per-person "down" reference
# =========================================================
BASELINE_REFINEMENT_SECONDS = 2.5
BASELINE_SLOW_ADAPT_ALPHA = 0.05
MIN_VALID_ROM_DEG = 8.0
MIN_ATTEMPT_DIP_DEG = 3.0
FULL_REP_RATIO = 0.85
PARTIAL_REP_RATIO = 0.55
CALIBRATION_REP_COUNT = 3
TARGET_ROM_ADAPT_ALPHA = 0.15
OVER_EXTENSION_MARGIN = 10.0
ABSOLUTE_MAX_HIP_ANGLE = 170.0
ABSOLUTE_MIN_HIP_ANGLE = 40.0
# Max curl depth from baseline before "torso too close to knees".
MAX_CRUNCH_ROM_DEG = 42.0
DOWN_RETURN_TOLERANCE = 4.0
MIN_HYSTERESIS_GAP_DEG = 3.0
# =========================================================
# KNEE GATE -- fixed, absolute, independent of hip calibration.
# =========================================================
KNEE_ANGLE_MIN = 50.0
KNEE_ANGLE_MAX = 95.0
KNEE_WARNING_MARGIN = 8.0
STAGE_CONFIRM_FRAMES = 3
STAGE_CONFIRM_WINDOW_FRAMES = 5
# =========================================================
# STABILITY GUARDS
# =========================================================
MIN_FRAMES_BEFORE_TRANSITIONS = MEDIAN_WINDOW_SIZE
MIN_STAGE_DWELL_SECONDS = 0.35
# =========================================================
# END-OF-STREAM FLUSH
# =========================================================
EOF_FLUSH_MIN_RECOVERY_FRACTION = 0.30
# =========================================================
# FREEZE-FRAME OUTRO
# =========================================================
FREEZE_FRAME_SECONDS = 1.0
# =========================================================
# MEDIAPIPE LANDMARK INDEXES
# =========================================================
LEFT_SIDE = {"name": "LEFT", "shoulder": 11, "hip": 23, "knee": 25, "ankle": 27}
RIGHT_SIDE = {"name": "RIGHT", "shoulder": 12, "hip": 24, "knee": 26, "ankle": 28}
# =========================================================
# COLORS (BGR)
# =========================================================
COLOR_GOOD = (60, 200, 60)
COLOR_WARN = (30, 180, 220)
COLOR_BAD = (60, 60, 220)
COLOR_INFO = (220, 220, 220)
COLOR_TEXT = (255, 255, 255)
COLOR_TEXT_SHADOW = (0, 0, 0)

SKL_BLUE = (255, 140, 30)
SKL_GREEN = (40, 210, 60)
SKL_YELLOW = (0, 215, 255)
SKL_RED = (40, 40, 220)


def landmark_to_pixel_array(landmark, image_width, image_height):
    return np.array(
        [landmark.x * image_width, landmark.y * image_height],
        dtype=np.float64,
    )

def pixel_array_to_tuple(point):
    return (int(round(point[0])), int(round(point[1])))

def calculate_angle(a, b, c):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    vector_ba = a - b
    vector_bc = c - b
    length_ba = np.linalg.norm(vector_ba)
    length_bc = np.linalg.norm(vector_bc)
    if length_ba < 1e-8 or length_bc < 1e-8:
        return None
    cosine_angle = np.dot(vector_ba, vector_bc) / (length_ba * length_bc)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine_angle)))

def ema_smooth_point(previous_point, new_point, alpha):
    if previous_point is None:
        return new_point.copy()
    return alpha * new_point + (1.0 - alpha) * previous_point

def smooth_landmark_points(smoothed_state, raw_points, alpha):
    if smoothed_state is None:
        return {key: value.copy() for key, value in raw_points.items()}
    updated_state = {}
    for key, raw_value in raw_points.items():
        previous_value = smoothed_state.get(key)
        updated_state[key] = ema_smooth_point(previous_value, raw_value, alpha)
    return updated_state

def ema_smooth_angle(previous_angle, new_angle, alpha):
    if previous_angle is None:
        return new_angle
    return alpha * new_angle + (1.0 - alpha) * previous_angle

class RollingMedian:
    def __init__(self, window_size: int):
        self._window = deque(maxlen=window_size)
        self._window_size = window_size

    def update(self, value: float) -> float:
        self._window.append(value)
        return statistics.median(self._window)

    def reset(self):
        self._window.clear()

    @property
    def is_ready(self) -> bool:
        return len(self._window) >= self._window_size
        
class HipCalibration:
    def __init__(self, refinement_frame_budget: int, refinement_time_budget_ms=None):
        self.refinement_frame_budget = max(1, refinement_frame_budget)
        self.refinement_time_budget_ms = refinement_time_budget_ms
        self.baseline_down_angle = None
        self.baseline_locked = False
        self.frames_seen_while_down = 0
        self.down_time_accumulated_ms = 0
        self.last_observe_ms = None
        self.target_rom = None
        self.completed_rep_count = 0

    @property
    def has_baseline(self):
        return self.baseline_down_angle is not None

    def observe_down_frame(self, hip_angle, is_over_extended_this_frame, timestamp_ms=None):
        if is_over_extended_this_frame:
            if self.refinement_time_budget_ms is not None:
                self.last_observe_ms = None
            return

        if self.baseline_down_angle is None:
            self.baseline_down_angle = hip_angle
            self.frames_seen_while_down = 1
            if self.refinement_time_budget_ms is not None and timestamp_ms is not None:
                self.last_observe_ms = timestamp_ms
            return

        if not self.baseline_locked:
            if hip_angle > self.baseline_down_angle:
                self.baseline_down_angle = hip_angle
            if self.refinement_time_budget_ms is not None and timestamp_ms is not None:
                if self.last_observe_ms is not None:
                    dt = timestamp_ms - self.last_observe_ms
                    if dt > 0:
                        self.down_time_accumulated_ms += dt
                self.last_observe_ms = timestamp_ms
                if self.down_time_accumulated_ms >= self.refinement_time_budget_ms:
                    self.baseline_locked = True
            else:
                self.frames_seen_while_down += 1
                if self.frames_seen_while_down >= self.refinement_frame_budget:
                    self.baseline_locked = True
        else:
            if hip_angle > self.baseline_down_angle:
                self.baseline_down_angle += BASELINE_SLOW_ADAPT_ALPHA * (
                    hip_angle - self.baseline_down_angle
                )

    def lock_baseline_after_first_rep(self):
        self.baseline_locked = True

    def reset(self):
        self.baseline_down_angle = None
        self.baseline_locked = False
        self.frames_seen_while_down = 0
        self.down_time_accumulated_ms = 0
        self.last_observe_ms = None
        self.target_rom = None
        self.completed_rep_count = 0

    def seed_baseline(self, hip_angle, timestamp_ms=None):
        self.baseline_down_angle = hip_angle
        self.baseline_locked = False
        self.frames_seen_while_down = 1
        self.down_time_accumulated_ms = 0
        self.last_observe_ms = timestamp_ms
        self.target_rom = None
        self.completed_rep_count = 0

    def update_target_rom(self, achieved_rom):
        self.completed_rep_count += 1
        if self.target_rom is None:
            self.target_rom = achieved_rom
            return
        if achieved_rom <= self.target_rom:
            return
        if self.completed_rep_count <= CALIBRATION_REP_COUNT:
            self.target_rom = achieved_rom
        else:
            self.target_rom += TARGET_ROM_ADAPT_ALPHA * (achieved_rom - self.target_rom)

def classify_knee_position(knee_angle):
    if knee_angle < KNEE_ANGLE_MIN:
        return "Knees too tucked - move your feet farther away", True
    if knee_angle > KNEE_ANGLE_MAX:
        return "Knees too straight - bend your knees more", True
    return "Good knee bend", False

def knee_too_straight(knee_angle):
    """DIP/RISE micro-movement Invalids only care about overly straight knees."""
    return knee_angle > KNEE_ANGLE_MAX

def is_knee_warning(knee_angle):
    near_min = KNEE_ANGLE_MIN <= knee_angle <= KNEE_ANGLE_MIN + KNEE_WARNING_MARGIN
    near_max = KNEE_ANGLE_MAX - KNEE_WARNING_MARGIN <= knee_angle <= KNEE_ANGLE_MAX
    return near_min or near_max

def classify_hip_frame(hip_angle, baseline_down_angle):
    if hip_angle < ABSOLUTE_MIN_HIP_ANGLE:
        return "OVER-FLEXED", "Torso too close to the knees - do not curl so far", True
    if (
        baseline_down_angle is not None
        and hip_angle < (baseline_down_angle - MAX_CRUNCH_ROM_DEG)
    ):
        return "OVER-FLEXED", "Torso too close to the knees - do not curl so far", True
    return "OK", "", False

def score_completed_attempt(
    achieved_rom,
    hip_calibration,
    rep_broken,
    rep_error_reasons,
    valid_count,
    invalid_count,
    detail_suffix="",
    update_target=True,
    independent=False,
):
    """Apply evaluate_rep_depth + form flags. Returns updated counts and last-rep fields."""
    quality, detail, counts_as_attempt = evaluate_rep_depth(
        achieved_rom, hip_calibration, independent=independent,
    )
    last_rep_quality = None
    last_rep_detail = ""
    if not counts_as_attempt:
        return valid_count, invalid_count, last_rep_quality, last_rep_detail, quality, counts_as_attempt
    if rep_broken:
        invalid_count += 1
        last_rep_quality = "BAD"
        last_rep_detail = (
            " + ".join(rep_error_reasons) if rep_error_reasons else "Form error detected"
        )
    elif quality == "TOO_SHALLOW":
        # Video-only path; independent/webcam never returns TOO_SHALLOW.
        invalid_count += 1
        last_rep_quality = "TOO_SHALLOW"
        last_rep_detail = detail + detail_suffix
    else:
        valid_count += 1
        last_rep_quality = quality
        last_rep_detail = detail + detail_suffix
        if update_target and not independent:
            hip_calibration.update_target_rom(achieved_rom)
    return valid_count, invalid_count, last_rep_quality, last_rep_detail, quality, counts_as_attempt

def evaluate_rep_depth(achieved_rom, calibration: HipCalibration, independent=False):
    min_rom = WEBCAM_MIN_VALID_ROM_DEG if independent else MIN_VALID_ROM_DEG
    if achieved_rom < min_rom:
        return "NOISE", "Movement too small to register as a rep", False

    # Webcam: each curl is absolute ROM + form only (no target_rom coupling).
    if independent:
        return "GOOD", "Good crunch range.", True

    target_rom = calibration.target_rom
    if target_rom is None:
        return "GOOD", "Good crunch range (first rep - set as your baseline).", True

    if achieved_rom >= target_rom * FULL_REP_RATIO:
        return "GOOD", "Good crunch range.", True
    if achieved_rom >= target_rom * PARTIAL_REP_RATIO:
        pct = int(round(100 * achieved_rom / target_rom))
        return "SHALLOW", f"Valid but shallow curl (~{pct}% of your range).", True
    pct = int(round(100 * achieved_rom / target_rom))
    return "TOO_SHALLOW", f"Curl too shallow (~{pct}% of your range) - raise a bit higher.", True

def webcam_valley_counts(achieved_rom, rep_broken, min_valid, min_invalid):
    """True when a webcam valley may increment Valid or Invalid.
    Form-OK needs min_valid ROM. Form-broken needs min_invalid so tiny
    noise/adjust dips with straight knees are discarded, not Invalid.
    """
    if achieved_rom < min_valid:
        return False
    if rep_broken and achieved_rom < min_invalid:
        return False
    return True

def webcam_valley_discard_reason(achieved_rom, rep_broken, min_valid, min_invalid, score_quality_ok):
    if not score_quality_ok:
        return "occlusion"
    if achieved_rom < min_valid:
        return "noise"
    if rep_broken and achieved_rom < min_invalid:
        return "form-on-shallow"
    return None


def get_visibility(landmark):
    return float(getattr(landmark, "visibility", 0.0))


def get_presence(landmark):
    return float(getattr(landmark, "presence", 0.0))


def joint_reliability_thresholds(joint=None, for_webcam=False):
    if for_webcam and joint in ("knee", "ankle"):
        return WEBCAM_KNEE_ANKLE_VISIBILITY, WEBCAM_KNEE_ANKLE_PRESENCE
    return VISIBILITY_THRESHOLD, PRESENCE_THRESHOLD


def is_landmark_reliable(landmark, joint=None, for_webcam=False):
    vis_min, pres_min = joint_reliability_thresholds(joint, for_webcam=for_webcam)
    return (
        get_visibility(landmark) >= vis_min
        and get_presence(landmark) >= pres_min
    )


def calculate_side_score(shoulder, hip, knee, ankle, image_width, image_height):
    score = 0.0
    for landmark in (shoulder, hip, knee, ankle):
        score += get_visibility(landmark)
        score += get_presence(landmark)

    shoulder_px = landmark_to_pixel_array(shoulder, image_width, image_height)
    hip_px = landmark_to_pixel_array(hip, image_width, image_height)
    knee_px = landmark_to_pixel_array(knee, image_width, image_height)
    ankle_px = landmark_to_pixel_array(ankle, image_width, image_height)

    torso_length = np.linalg.norm(shoulder_px - hip_px)
    thigh_length = np.linalg.norm(hip_px - knee_px)
    shin_length = np.linalg.norm(knee_px - ankle_px)
    image_diagonal = np.hypot(image_width, image_height)

    if image_diagonal > 0:
        if torso_length / image_diagonal > 0.05:
            score += 0.25
        if thigh_length / image_diagonal > 0.05:
            score += 0.25
        if shin_length / image_diagonal > 0.05:
            score += 0.25
    return score


def select_best_side(landmarks, image_width, image_height, quiet=False):
    left_score = calculate_side_score(
        landmarks[LEFT_SIDE["shoulder"]], landmarks[LEFT_SIDE["hip"]],
        landmarks[LEFT_SIDE["knee"]], landmarks[LEFT_SIDE["ankle"]],
        image_width, image_height,
    )
    right_score = calculate_side_score(
        landmarks[RIGHT_SIDE["shoulder"]], landmarks[RIGHT_SIDE["hip"]],
        landmarks[RIGHT_SIDE["knee"]], landmarks[RIGHT_SIDE["ankle"]],
        image_width, image_height,
    )
    if not quiet:
        print(f"Left-side reliability score:  {left_score:.3f}")
        print(f"Right-side reliability score: {right_score:.3f}")
    return LEFT_SIDE if left_score >= right_score else RIGHT_SIDE


def side_landmarks_reliable(landmarks, side, for_webcam=False):
    for key in ("shoulder", "hip", "knee", "ankle"):
        if not is_landmark_reliable(landmarks[side[key]], joint=key, for_webcam=for_webcam):
            return False
    return True


def landmarks_score_quality_ok(landmarks, side):
    """Higher bar for mutating counts/baseline/stage votes (webcam)."""
    for key in ("hip", "knee"):
        lm = landmarks[side[key]]
        if get_visibility(lm) < SCORE_MIN_VISIBILITY:
            return False
        if get_presence(lm) < SCORE_MIN_PRESENCE:
            return False
    return True


def is_lying_side_on(landmarks, side, max_y_delta=SETUP_LYING_SHOULDER_HIP_Y_MAX):
    """True when shoulder and hip are roughly level (lying, not sitting upright)."""
    shoulder = landmarks[side["shoulder"]]
    hip = landmarks[side["hip"]]
    return abs(float(shoulder.y) - float(hip.y)) <= max_y_delta


def angles_physically_plausible(hip_angle, knee_angle):
    if hip_angle is None or knee_angle is None:
        return False
    if hip_angle < IMPOSSIBLE_HIP_MIN_DEG:
        return False
    if knee_angle < IMPOSSIBLE_KNEE_MIN_DEG or knee_angle > IMPOSSIBLE_KNEE_MAX_DEG:
        return False
    return True


def angle_jump_too_large(previous, current, max_jump=MAX_ANGLE_JUMP_PER_FRAME_DEG):
    if previous is None or current is None:
        return False
    return abs(current - previous) > max_jump


def cap_analysis_frame_size(frame, max_width=WEBCAM_MAX_ANALYSIS_WIDTH):
    """Downscale only (never upscale) so MediaPipe runs at most max_width wide."""
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame, width, height
    scale = max_width / float(width)
    new_w = max_width
    new_h = max(1, int(round(height * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, new_w, new_h


def _text_width(text, scale, thick):
    return cv2.getTextSize(str(text), cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]


def put_text(image, text, org, scale, color, thick=2):
    x, y = int(org[0]), int(org[1])
    text = str(text)
    cv2.putText(image, text, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, COLOR_TEXT_SHADOW, thick + 1, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def fit_text_to_width(text, max_width, scale, thick):
    if not text or max_width <= 0:
        return str(text or "")
    t = str(text)
    if cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] <= max_width:
        return t
    clipped = t
    while len(clipped) > 4:
        clipped = clipped[:-4] + "..."
        if cv2.getTextSize(clipped, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] <= max_width:
            return clipped
        clipped = clipped[:-3]
    return "..."


def blend_box(image, x, y, w, h, alpha=0.65, border=True):
    ih, iw = image.shape[:2]
    x = int(max(0, min(x, iw - 1)))
    y = int(max(0, min(y, ih - 1)))
    w = int(max(1, min(w, iw - x)))
    h = int(max(1, min(h, ih - y)))
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (15, 15, 15), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    if border:
        cv2.rectangle(image, (x, y), (x + w, y + h), (95, 95, 95), 1, cv2.LINE_AA)


def draw_title_pill(image, title, anchor="top_left"):
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 1100.0
    scale = max(0.60, 0.80 * S)
    thick = max(2, int(3 * S))
    px, py = int(20 * S), int(15 * S)
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    w = tw + px * 2
    h = th + py * 2
    x = 15 if anchor == "top_left" else iw - w - 15
    y = 15
    blend_box(image, x, y, w, h, alpha=0.72)
    put_text(image, title, (x + px, y + py + th), scale, COLOR_TEXT, thick)


def draw_baseline_tag(image, baseline_locked):
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 1100.0
    scale = max(0.42, 0.5 * S)
    thick = max(1, int(2 * S))
    text = "BASELINE: refining..." if not baseline_locked else "BASELINE: locked"
    color = SKL_YELLOW if not baseline_locked else COLOR_INFO
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    px, py = int(14 * S), int(10 * S)
    x = iw - (tw + px * 2) - 15
    y = 15
    blend_box(image, x, y, tw + px * 2, th + py * 2, alpha=0.65)
    put_text(image, text, (x + px, y + py + th), scale, color, thick)


def draw_position_gate_overlay(
    image,
    missing_parts,
    instruction=None,
    list_heading=None,
    valid_count=None,
    invalid_count=None,
    last_rep_quality=None,
    last_rep_detail=None,
    tip_text=None,
):
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 900.0
    scale = max(0.50, 0.65 * S)
    thick = max(1, int(2 * S))
    line_height = int(38 * S)
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (iw, ih), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.35, image, 0.65, 0, image)
    title = "POSITION YOURSELF CORRECTLY"
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale * 1.1, thick + 1)
    ty = int(ih * 0.18)
    put_text(image, title, (iw // 2 - tw // 2, ty), scale * 1.1, COLOR_WARN, thick + 1)
    if instruction is None:
        instruction = "Turn side-on to the camera so your whole body is visible."
    (iw2, _), _ = cv2.getTextSize(instruction, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    put_text(image, instruction, (iw // 2 - iw2 // 2, ty + line_height), scale, COLOR_TEXT, thick)
    if missing_parts:
        oy = ty + line_height * 2 + int(10 * S)
        heading = list_heading or "MISSING FROM FRAME:"
        (hw, _), _ = cv2.getTextSize(heading, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.85, thick)
        put_text(image, heading, (iw // 2 - hw // 2, oy), scale * 0.85, COLOR_WARN, thick)
        oy += line_height
        for part in missing_parts:
            bullet = f"  X  {part}"
            (bw, _), _ = cv2.getTextSize(bullet, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.80, thick)
            put_text(image, bullet, (iw // 2 - bw // 2, oy), scale * 0.80, COLOR_BAD, thick)
            oy += int(line_height * 0.9)

    if valid_count is not None and invalid_count is not None:
        draw_bottom_status_bar(
            image,
            valid_count,
            invalid_count,
            "SESSION  \u2192  Return to crunch position",
            COLOR_INFO,
            last_rep_quality,
            last_rep_detail or "",
            tip_text or "Keep your hands on your chest or around your neck.",
        )


def draw_crunch_skeleton(image, landmarks, side, image_width, image_height, color):
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 800.0
    line_thickness = max(3, int(5 * S))
    joint_radius = max(6, int(9 * S))
    outline = max(1, int(2 * S))

    points = {}
    for key in ("shoulder", "hip", "knee", "ankle"):
        lm = landmarks[side[key]]
        px = landmark_to_pixel_array(lm, image_width, image_height)
        points[key] = (pixel_array_to_tuple(px), get_visibility(lm))

    connections = [("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle")]
    for a, b in connections:
        (pa, va), (pb, vb) = points[a], points[b]
        if va > VISIBILITY_THRESHOLD and vb > VISIBILITY_THRESHOLD:
            cv2.line(image, pa, pb, color, line_thickness, cv2.LINE_AA)

    for key in ("shoulder", "hip", "knee", "ankle"):
        (p, v) = points[key]
        if v > VISIBILITY_THRESHOLD:
            cv2.circle(image, p, joint_radius, color, -1, cv2.LINE_AA)
            cv2.circle(image, p, joint_radius, (20, 20, 20), outline, cv2.LINE_AA)
    return points


def draw_angle_pill(image, point, angle_value, border_color):
    ex, ey = point
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 800.0
    text = f"{angle_value:.0f} deg"
    scale = max(0.38, 0.48 * S)
    thick = max(1, int(2 * S))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad_x, pad_y = int(8 * S), int(5 * S)
    pill_w, pill_h = tw + pad_x * 2, th + pad_y * 2
    px = int(ex - pill_w / 2)
    py = int(ey - pill_h - int(16 * S))
    px = max(2, min(px, iw - pill_w - 2))
    py = max(2, min(py, ih - pill_h - 2))
    overlay = image.copy()
    cv2.rectangle(overlay, (px, py), (px + pill_w, py + pill_h), (15, 15, 15), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.70, image, 0.30, 0, image)
    cv2.rectangle(image, (px, py), (px + pill_w, py + pill_h), border_color, 1, cv2.LINE_AA)
    put_text(image, text, (px + pad_x, py + pad_y + th), scale, COLOR_TEXT, thick)


def draw_bottom_status_bar(
    image, valid_count, invalid_count, live_label, live_color,
    last_rep_quality, last_rep_detail, tip_text,
):
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 1100.0
    bar_h = max(80, int(108 * S))
    y = ih - bar_h

    overlay = image.copy()
    cv2.rectangle(overlay, (0, y), (iw, ih), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.82, image, 0.18, 0, image)

    scale_big = max(0.42, 0.56 * S)
    scale_mid = max(0.36, 0.46 * S)
    scale_small = max(0.30, 0.38 * S)
    thick = max(1, int(2 * S))
    row1_y = y + int(bar_h * 0.33)
    row2_y = y + int(bar_h * 0.63)
    row3_y = y + int(bar_h * 0.90)

    (lw, _), _ = cv2.getTextSize(live_label, cv2.FONT_HERSHEY_SIMPLEX, scale_big, thick + 1)
    put_text(image, live_label, (iw // 2 - lw // 2, row1_y), scale_big, live_color, thick + 1)

    rep_parts = [
        (f"Valid: {valid_count}", SKL_GREEN),
        ("  |", COLOR_INFO),
        (f"  Invalid: {invalid_count}", SKL_RED),
    ]
    if last_rep_quality in ("GOOD", "SHALLOW"):
        rep_parts.append(("   \u2713 Last Rep: GOOD", SKL_GREEN))
        if last_rep_detail:
            clipped = fit_text_to_width(f" \u2014 {last_rep_detail}", max(10, iw // 2 - int(200 * S)), scale_mid, thick)
            rep_parts.append((clipped, COLOR_INFO))
    elif last_rep_quality in ("BAD", "TOO_SHALLOW"):
        rep_parts.append(("   \u2717 Last Rep: BAD", SKL_RED))
        if last_rep_detail:
            clipped = fit_text_to_width(f" \u2014 {last_rep_detail}", max(10, iw // 2 - int(200 * S)), scale_mid, thick)
            rep_parts.append((clipped, COLOR_WARN))

    total_w = sum(_text_width(t, scale_mid, thick) for t, _ in rep_parts)
    rx = iw // 2 - total_w // 2
    for text, color in rep_parts:
        put_text(image, text, (rx, row2_y), scale_mid, color, thick)
        rx += _text_width(text, scale_mid, thick)

    prefix = "TIP:"
    prefix_w = _text_width(prefix, scale_small, thick)
    max_tip_w = iw - prefix_w - int(80 * S)
    tip_str = fit_text_to_width(tip_text, max_tip_w, scale_small, thick)
    put_text(image, prefix, (iw // 2 - (prefix_w + _text_width(tip_str, scale_small, thick) + int(10 * S)) // 2, row3_y), scale_small, COLOR_WARN, thick)
    put_text(
        image, tip_str,
        (iw // 2 - (prefix_w + _text_width(tip_str, scale_small, thick) + int(10 * S)) // 2 + prefix_w + int(10 * S), row3_y),
        scale_small, COLOR_INFO, thick,
    )


def get_crunch_tip(reasons):
    tips = {
        "Torso too close to the knees - do not curl so far":
            "Ease off — you're curling past a safe range.",
        "Curl too shallow - raise a bit higher":
            "Curl a little higher to reach a full crunch.",
        "Knees too tucked - move your feet farther away":
            "Slide your feet a bit further from your hips.",
        "Knees too straight - bend your knees more":
            "Bend your knees closer to a right angle.",
    }
    hands_tip = "Keep your hands on your chest or around your neck."
    if not reasons:
        return hands_tip
    for reason in reasons:
        for key, tip in tips.items():
            if key in reason:
                return tip
    return hands_tip


HANDS_SETUP_INSTRUCTION = (
    "Lie side-on with knees bent. Hands on chest or around neck."
)

def get_crunch_skeleton_color(current_invalid, is_warning, stage):
    if current_invalid:
        return SKL_RED
    if is_warning:
        return SKL_YELLOW
    if stage == "down":
        return SKL_BLUE
    return SKL_GREEN


def min_stage_dwell_satisfied(
    is_webcam,
    frames_in_stage,
    min_stage_dwell_frames,
    timestamp_ms,
    dwell_start_ms,
):
    if is_webcam:
        if dwell_start_ms is None:
            return False
        return (timestamp_ms - dwell_start_ms) >= int(MIN_STAGE_DWELL_SECONDS * 1000)
    return frames_in_stage >= min_stage_dwell_frames


def main():
    model_path = MODEL_FILE
    source_arg = sys.argv[1] if len(sys.argv) > 1 else "abs3.mp4"
    source = resolve_video_path(resolve_source(source_arg))
    is_webcam = isinstance(source, int)

    raw_output_path = None
    if len(sys.argv) > 2:
        output_path = sys.argv[2]
    elif is_webcam:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(
            ABS_PROCESSED_VIDEOS, f"webcam_{stamp}_processed.mp4",
        )
        raw_output_path = os.path.join(ABS_TEST_VIDEOS, f"webcam_{stamp}.mp4")
    else:
        stem = os.path.splitext(os.path.basename(source))[0]
        output_path = os.path.join(ABS_PROCESSED_VIDEOS, f"{stem}_processed.mp4")
    if is_webcam and raw_output_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_output_path = os.path.join(ABS_TEST_VIDEOS, f"webcam_{stamp}.mp4")

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Pose model was not found:\n{model_path}")

    first_frame = None
    webcam_stream = None
    cap = None
    if is_webcam:
        cap, first_frame, camera_backend = open_webcam_robust(source)
        if cap is None or first_frame is None:
            print(
                f"Error: could not open webcam index {source}. "
                "Make sure the camera is connected and no other app is using it."
            )
            return
        print(f"Using webcam backend: {camera_backend}")
        webcam_stream = WebcamStream(cap).start()
        # Prefer a fresh live frame for size; never upscale for analysis.
        ok_live, live_frame, _ = webcam_stream.read()
        size_source = live_frame if ok_live and live_frame is not None else first_frame
        size_source = cv2.flip(size_source, 1)
        size_source, frame_width, frame_height = cap_analysis_frame_size(size_source)
        first_frame = size_source
        print(f"Webcam analysis size: {frame_width}x{frame_height}")
        fps = WEBCAM_PROCESS_FPS
        process_interval = 1.0 / WEBCAM_PROCESS_FPS
        input_label = f"webcam:{source}"
        landmark_alpha = WEBCAM_LANDMARK_SMOOTHING_ALPHA
        angle_alpha = WEBCAM_ANGLE_SMOOTHING_ALPHA
        median_window = max(3, int(round(WEBCAM_MEDIAN_WINDOW_SECONDS * WEBCAM_PROCESS_FPS)))
        min_frames_before_transitions = median_window
        stage_confirm_needed = WEBCAM_STAGE_CONFIRM_COUNT
        stage_vote_window_ms = int(WEBCAM_STAGE_VOTE_WINDOW_SECONDS * 1000)
    else:
        if not os.path.isfile(source):
            raise FileNotFoundError(f"Input video was not found:\n{source}")
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video:\n{source}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if fps <= 1 or fps > 120:
            fps = 30.0
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        process_interval = None
        input_label = source
        landmark_alpha = LANDMARK_SMOOTHING_ALPHA
        angle_alpha = ANGLE_SMOOTHING_ALPHA
        median_window = MEDIAN_WINDOW_SIZE
        min_frames_before_transitions = MIN_FRAMES_BEFORE_TRANSITIONS
        stage_confirm_needed = STAGE_CONFIRM_FRAMES
        stage_vote_window_ms = None

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    if raw_output_path:
        raw_dir = os.path.dirname(raw_output_path)
        if raw_dir:
            os.makedirs(raw_dir, exist_ok=True)

    writer = None
    raw_writer = None
    writer_fps = fps
    writer_opened = not is_webcam
    pending_writer_frames = []
    pending_raw_frames = []
    writer_warmup_start = None
    if not is_webcam:
        writer = cv2.VideoWriter(
            output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height),
        )
    window_title = "Crunch Counter (Live)" if is_webcam else "Crunch Counter"
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
    )

    locked_side = None if AUTO_SELECT_SIDE else (
        LEFT_SIDE if MANUAL_SIDE.upper() == "LEFT" else RIGHT_SIDE
    )
    stage = "down"
    reached_up = False
    rep_broken = False
    rep_error_reasons = []
    min_hip_angle_this_rep = None
    # Mid-UP multi-peak split: after recovering >= MIN_VALID_ROM from a
    # valley, a redip of >= MIN_VALID_ROM opens a new valley. Broken form
    # is scored on ascent; form-OK waits for DOWN/EOF.
    up_recover_peak = None
    up_has_recovered = False
    up_scored_valley = False
    valley_quality_ok = False
    valid_count = 0
    invalid_count = 0
    last_rep_quality = None
    last_rep_detail = ""

    refinement_frame_budget = max(1, int(round(BASELINE_REFINEMENT_SECONDS * fps)))
    refinement_time_budget_ms = (
        int(BASELINE_REFINEMENT_SECONDS * 1000) if is_webcam else None
    )
    hip_calibration = HipCalibration(refinement_frame_budget, refinement_time_budget_ms)

    stage_vote_window = deque(maxlen=STAGE_CONFIRM_WINDOW_FRAMES)
    stage_vote_times = deque()

    frames_since_track_acquired = 0
    frames_in_current_stage = 0
    stage_entered_ms = None
    min_stage_dwell_frames = max(1, int(round(MIN_STAGE_DWELL_SECONDS * fps)))

    effective_down_return_tolerance = min(
        DOWN_RETURN_TOLERANCE,
        max(1.0, MIN_VALID_ROM_DEG - MIN_HYSTERESIS_GAP_DEG),
    )
    if is_webcam:
        effective_down_return_tolerance = max(
            effective_down_return_tolerance, WEBCAM_DOWN_RETURN_TOLERANCE,
        )
    min_valid_rom_deg = WEBCAM_MIN_VALID_ROM_DEG if is_webcam else MIN_VALID_ROM_DEG
    min_form_invalid_rom_deg = WEBCAM_MIN_FORM_INVALID_ROM_DEG if is_webcam else MIN_VALID_ROM_DEG

    smoothed_landmarks = None
    smoothed_hip_angle = None
    smoothed_knee_angle = None
    hip_median = RollingMedian(median_window)
    knee_median = RollingMedian(median_window)

    last_seen_hip_angle = None
    last_accepted_hip_angle = None
    last_accepted_knee_angle = None
    form_break_since_ms = None
    stage_recover_since_ms = None
    leave_lying_since_ms = None

    last_raw_frame_for_freeze = None
    last_render_state = None
    last_annotated = None

    # Webcam: withhold skeleton until crunch setup is confirmed.
    setup_unlocked = not is_webcam
    setup_ok_frames = 0
    setup_ok_start_ms = None
    track_lost_since_ms = None
    side_unreliable_since_ms = None
    post_unlock_guard_until_ms = None
    held_landmarks = None
    held_landmarks_until_ms = None
    using_held_landmarks = False

    # ── Sub-threshold dip tracking (does NOT touch stage/reached_up/
    # rep_broken or anything the real rep state machine uses). This only
    # exists to catch movements that dip below baseline and return WITHOUT
    # ever crossing MIN_VALID_ROM_DEG -- i.e. dips the real state machine
    # never treats as a rep attempt at all. If bad knee form is seen during
    # such a dip, it is reported as its own invalid attempt.
    dip_active = False
    dip_min_hip_angle = None
    dip_saw_knee_straight = False
    # ── Rise episode tracking (mirror of dip): hip opens above baseline
    # while stage stays down. Count as invalid only when a meaningful rise
    # (span >= MIN_VALID_ROM_DEG) with bad knees settles near baseline
    # without entering a curl. UP clears rise without counting; EOF does not
    # count rise (avoids late blue-frame ticks while resting open).
    rise_active = False
    rise_max_hip_angle = None
    rise_saw_knee_straight = False
    rise_settle_frames = 0
    rise_settle_start_ms = None
    # After a rise ends, do not start another until hip drops clearly
    # below baseline — prevents double-counting one sustained open posture.
    rise_rearm = True
    prev_knee_invalid = None

    frame_index = 0
    last_process_time = 0.0
    session_start = time.monotonic()
    last_timestamp_ms = -1

    def write_output_frame(frame_to_write, raw_frame=None):
        nonlocal writer, raw_writer, writer_opened, writer_fps
        nonlocal writer_warmup_start, pending_writer_frames, pending_raw_frames
        if not is_webcam:
            writer.write(frame_to_write)
            return
        raw_to_write = raw_frame if raw_frame is not None else frame_to_write
        if writer_opened:
            writer.write(frame_to_write)
            if raw_writer is not None:
                raw_writer.write(raw_to_write)
            return
        if writer_warmup_start is None:
            writer_warmup_start = time.monotonic()
        pending_writer_frames.append(frame_to_write.copy())
        pending_raw_frames.append(raw_to_write.copy())
        if len(pending_writer_frames) < WEBCAM_WRITER_WARMUP_FRAMES:
            return
        elapsed = time.monotonic() - writer_warmup_start
        measured_fps = (
            len(pending_writer_frames) / elapsed if elapsed > 0 else WEBCAM_PROCESS_FPS
        )
        writer_fps = max(
            WEBCAM_WRITER_FPS_MIN,
            min(WEBCAM_WRITER_FPS_MAX, measured_fps),
        )
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            output_path, fourcc, writer_fps, (frame_width, frame_height),
        )
        raw_writer = cv2.VideoWriter(
            raw_output_path, fourcc, writer_fps, (frame_width, frame_height),
        )
        print(f"Webcam writer opened at {writer_fps:.1f} FPS (measured {measured_fps:.1f})")
        print(f"Raw test video path: {raw_output_path}")
        for annotated, raw in zip(pending_writer_frames, pending_raw_frames):
            writer.write(annotated)
            raw_writer.write(raw)
        pending_writer_frames.clear()
        pending_raw_frames.clear()
        writer_opened = True

    def dip_rise_scoring_allowed():
        if not is_webcam:
            return True
        if post_unlock_guard_until_ms is not None and timestamp_ms < post_unlock_guard_until_ms:
            return False
        return bool(hip_calibration.baseline_locked)

    def stage_transitions_allowed():
        if not is_webcam:
            return True
        if post_unlock_guard_until_ms is not None and timestamp_ms < post_unlock_guard_until_ms:
            return False
        return True

    def clear_annotated_hud():
        """Drop stale Valid/Last-Rep overlay so leave/setup never reuses old HUD."""
        nonlocal last_annotated, last_render_state, last_raw_frame_for_freeze
        last_annotated = None
        last_render_state = None
        last_raw_frame_for_freeze = None

    def handle_track_loss():
        nonlocal setup_unlocked, setup_ok_frames, setup_ok_start_ms, track_lost_since_ms
        nonlocal held_landmarks, held_landmarks_until_ms
        if is_webcam and setup_unlocked:
            now_ms = int((time.monotonic() - session_start) * 1000)
            if track_lost_since_ms is None:
                track_lost_since_ms = now_ms
            elapsed_ms = now_ms - track_lost_since_ms
            if elapsed_ms < int(SETUP_LOST_GRACE_SECONDS * 1000):
                reset_track_buffers(reset_setup=False)
            else:
                score_open_webcam_valley_if_any(label="track-loss")
                reset_track_buffers(reset_setup=True)
                track_lost_since_ms = None
                held_landmarks = None
                held_landmarks_until_ms = None
                clear_annotated_hud()
        else:
            reset_track_buffers(reset_setup=is_webcam and not setup_unlocked)
            if is_webcam:
                track_lost_since_ms = None
                held_landmarks = None
                held_landmarks_until_ms = None
                if not setup_unlocked:
                    clear_annotated_hud()

    def reset_track_buffers(reset_setup=False, preserve_calibration=False):
        nonlocal smoothed_landmarks, smoothed_hip_angle, smoothed_knee_angle
        nonlocal frames_since_track_acquired
        nonlocal dip_active, dip_min_hip_angle, dip_saw_knee_straight
        nonlocal rise_active, rise_max_hip_angle, rise_saw_knee_straight
        nonlocal rise_settle_frames, rise_settle_start_ms, rise_rearm
        nonlocal setup_unlocked, setup_ok_frames, setup_ok_start_ms
        nonlocal stage_entered_ms, post_unlock_guard_until_ms
        nonlocal side_unreliable_since_ms, leave_lying_since_ms
        nonlocal locked_side, stage, reached_up, rep_broken, rep_error_reasons
        nonlocal min_hip_angle_this_rep, up_recover_peak, up_has_recovered, up_scored_valley
        nonlocal valley_quality_ok
        nonlocal hip_calibration, held_landmarks, held_landmarks_until_ms
        nonlocal last_accepted_hip_angle, last_accepted_knee_angle
        nonlocal form_break_since_ms, stage_recover_since_ms
        smoothed_landmarks = None
        smoothed_hip_angle = None
        smoothed_knee_angle = None
        hip_median.reset()
        knee_median.reset()
        stage_vote_window.clear()
        stage_vote_times.clear()
        frames_since_track_acquired = 0
        dip_active = False
        dip_min_hip_angle = None
        dip_saw_knee_straight = False
        rise_active = False
        rise_max_hip_angle = None
        rise_saw_knee_straight = False
        rise_settle_frames = 0
        rise_settle_start_ms = None
        rise_rearm = True
        last_accepted_hip_angle = None
        last_accepted_knee_angle = None
        form_break_since_ms = None
        stage_recover_since_ms = None
        leave_lying_since_ms = None
        if is_webcam:
            stage_entered_ms = None
        if reset_setup and is_webcam:
            setup_unlocked = False
            setup_ok_frames = 0
            setup_ok_start_ms = None
            post_unlock_guard_until_ms = None
            side_unreliable_since_ms = None
            held_landmarks = None
            held_landmarks_until_ms = None
            if AUTO_SELECT_SIDE:
                locked_side = None
            if not preserve_calibration:
                hip_calibration.reset()
            # Abort any open curl without scoring (Valid/Invalid counts untouched).
            stage = "down"
            reached_up = False
            rep_broken = False
            rep_error_reasons = []
            min_hip_angle_this_rep = None
            up_recover_peak = None
            up_has_recovered = False
            up_scored_valley = False
            valley_quality_ok = False
            clear_annotated_hud()

    def score_open_webcam_valley_if_any(label="leave"):
        """Score an unscored webcam UP valley on leave/EOF with plausibility gates."""
        nonlocal valid_count, invalid_count, last_rep_quality, last_rep_detail
        nonlocal up_scored_valley
        if not is_webcam:
            return False
        if not reached_up or up_scored_valley:
            return False
        if min_hip_angle_this_rep is None or not hip_calibration.has_baseline:
            return False
        baseline = hip_calibration.baseline_down_angle
        valley_rom = baseline - min_hip_angle_this_rep
        max_leave_rom = MAX_CRUNCH_ROM_DEG + OVER_EXTENSION_MARGIN
        knee_for_check = (
            last_accepted_knee_angle
            if last_accepted_knee_angle is not None
            else smoothed_knee_angle
        )
        occlusion = (
            not valley_quality_ok
            or min_hip_angle_this_rep < ABSOLUTE_MIN_HIP_ANGLE
            or valley_rom > max_leave_rom
            or (
                knee_for_check is not None
                and not angles_physically_plausible(
                    min_hip_angle_this_rep, knee_for_check,
                )
            )
        )
        if occlusion:
            print(
                f"[LEAVE/EOF discard occlusion] rom={valley_rom:.1f} "
                f"min_hip={min_hip_angle_this_rep:.1f} valley_quality_ok={valley_quality_ok} "
                f"label={label}"
            )
            return False
        if not webcam_valley_counts(
            valley_rom,
            rep_broken,
            min_valid_rom_deg,
            min_form_invalid_rom_deg,
        ):
            reason = (
                "form-on-shallow"
                if rep_broken and valley_rom >= min_valid_rom_deg
                else "noise"
            )
            print(
                f"[LEAVE/EOF discard {reason}] rom={valley_rom:.1f} "
                f"rep_broken={rep_broken} label={label}"
            )
            return False
        (
            valid_count,
            invalid_count,
            scored_quality,
            scored_detail,
            quality,
            counts_as_attempt,
        ) = score_completed_attempt(
            valley_rom,
            hip_calibration,
            rep_broken,
            rep_error_reasons,
            valid_count,
            invalid_count,
            independent=True,
        )
        print(
            f"[REAL REP SCORED {label}] achieved_rom={valley_rom:.1f} "
            f"baseline={baseline:.1f} min_hip={min_hip_angle_this_rep:.1f} "
            f"quality={quality} counts_as_attempt={counts_as_attempt} "
            f"rep_broken={rep_broken} reasons={rep_error_reasons}"
        )
        if counts_as_attempt:
            last_rep_quality = scored_quality
            last_rep_detail = scored_detail
            up_scored_valley = True
            if hip_calibration.completed_rep_count == 0:
                hip_calibration.lock_baseline_after_first_rep()
        return counts_as_attempt

    def soft_relock_leave_crunch(reason="left lying crunch pose"):
        """Re-lock setup gate without wiping calibration/counts; score open valley first."""
        score_open_webcam_valley_if_any(label="leave")
        print(
            f"[SOFT RELOCK] {reason} — open rep handled, counts/calibration kept"
        )
        reset_track_buffers(reset_setup=True, preserve_calibration=True)

    def gate_hud_kwargs():
        return dict(
            valid_count=valid_count,
            invalid_count=invalid_count,
            last_rep_quality=last_rep_quality,
            last_rep_detail=last_rep_detail,
            tip_text=get_crunch_tip([]),
        )

    with vision.PoseLandmarker.create_from_options(options) as detector:
        while True:
            if first_frame is not None:
                frame = first_frame
                first_frame = None
                ok = True
            else:
                if is_webcam:
                    ok, frame, _ = webcam_stream.read()
                else:
                    ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break

            if is_webcam:
                frame = cv2.flip(frame, 1)
                capped, _, _ = cap_analysis_frame_size(frame)
                if capped.shape[1] != frame_width or capped.shape[0] != frame_height:
                    frame = cv2.resize(
                        capped, (frame_width, frame_height), interpolation=cv2.INTER_AREA,
                    )
                else:
                    frame = capped

            # Clean frame for raw test save / freeze (before any overlays).
            raw_frame = frame.copy()

            now = time.monotonic()
            if is_webcam:
                if last_process_time > 0.0 and (now - last_process_time) < process_interval:
                    if not setup_unlocked:
                        display = frame.copy()
                        draw_position_gate_overlay(
                            display,
                            [],
                            instruction=HANDS_SETUP_INSTRUCTION,
                            list_heading="SETUP CHECK:",
                            **gate_hud_kwargs(),
                        )
                    elif last_annotated is not None:
                        display = last_annotated
                    else:
                        display = frame
                    cv2.imshow(window_title, display)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue
                last_process_time = now
                timestamp_ms = int((now - session_start) * 1000)
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms
            else:
                frame_index += 1
                timestamp_ms = int((frame_index / fps) * 1000)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame = np.ascontiguousarray(rgb_frame)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            result = detector.detect_for_video(mp_image, timestamp_ms)

            using_held_landmarks = False
            if not result.pose_landmarks:
                if (
                    is_webcam
                    and setup_unlocked
                    and held_landmarks is not None
                    and held_landmarks_until_ms is not None
                    and timestamp_ms <= held_landmarks_until_ms
                ):
                    landmarks = held_landmarks
                    using_held_landmarks = True
                    track_lost_since_ms = None
                else:
                    handle_track_loss()
                    draw_position_gate_overlay(
                        frame,
                        [],
                        instruction=HANDS_SETUP_INSTRUCTION,
                        list_heading="SETUP CHECK:",
                        **gate_hud_kwargs(),
                    )
                    last_annotated = frame
                    write_output_frame(frame, raw_frame=raw_frame)
                    cv2.imshow(window_title, frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue
            else:
                track_lost_since_ms = None
                landmarks = result.pose_landmarks[0]

            # Side selection: video locks once; webcam re-selects until unlock.
            if is_webcam and not setup_unlocked:
                side = select_best_side(
                    landmarks, frame_width, frame_height, quiet=True,
                )
            elif locked_side is None:
                locked_side = select_best_side(landmarks, frame_width, frame_height)
                print(f"Side locked to: {locked_side['name']}")
                side = locked_side
            else:
                side = locked_side

            side_ok = side_landmarks_reliable(landmarks, side, for_webcam=is_webcam)
            if not side_ok:
                if (
                    is_webcam
                    and setup_unlocked
                    and held_landmarks is not None
                    and held_landmarks_until_ms is not None
                    and timestamp_ms <= held_landmarks_until_ms
                    and not using_held_landmarks
                ):
                    landmarks = held_landmarks
                    using_held_landmarks = True
                    side_ok = side_landmarks_reliable(
                        landmarks, side, for_webcam=is_webcam,
                    )

            if not side_ok:
                if is_webcam and setup_unlocked and AUTO_SELECT_SIDE:
                    if side_unreliable_since_ms is None:
                        side_unreliable_since_ms = timestamp_ms
                    elif (
                        timestamp_ms - side_unreliable_since_ms
                        >= int(SIDE_RELOCK_SECONDS * 1000)
                    ):
                        print(
                            f"Locked side {side['name']} unreliable for "
                            f"{SIDE_RELOCK_SECONDS:.1f}s — re-locking setup"
                        )
                        score_open_webcam_valley_if_any(label="side-relock")
                        reset_track_buffers(reset_setup=True)
                        track_lost_since_ms = None
                        draw_position_gate_overlay(
                            frame,
                            [],
                            instruction=HANDS_SETUP_INSTRUCTION,
                            list_heading="SETUP CHECK:",
                            **gate_hud_kwargs(),
                        )
                        last_annotated = frame
                        write_output_frame(frame, raw_frame=raw_frame)
                        cv2.imshow(window_title, frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                        continue

                if (
                    is_webcam
                    and setup_unlocked
                    and held_landmarks is not None
                    and held_landmarks_until_ms is not None
                    and timestamp_ms <= held_landmarks_until_ms
                ):
                    # Still within hold window but held side also bad — soft reset.
                    reset_track_buffers(reset_setup=False)
                else:
                    handle_track_loss()
                missing = [
                    key.capitalize()
                    for key in ("shoulder", "hip", "knee", "ankle")
                    if not is_landmark_reliable(
                        landmarks[side[key]], joint=key, for_webcam=is_webcam,
                    )
                ]
                draw_position_gate_overlay(
                    frame,
                    missing,
                    instruction=HANDS_SETUP_INSTRUCTION,
                    list_heading="SETUP CHECK:",
                    **gate_hud_kwargs(),
                )
                last_annotated = frame
                write_output_frame(frame, raw_frame=raw_frame)
                cv2.imshow(window_title, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            side_unreliable_since_ms = None
            if not using_held_landmarks:
                held_landmarks = landmarks
                if is_webcam:
                    held_landmarks_until_ms = timestamp_ms + int(
                        LANDMARK_HOLD_SECONDS * 1000
                    )

            shoulder_px = landmark_to_pixel_array(landmarks[side["shoulder"]], frame_width, frame_height)
            hip_px = landmark_to_pixel_array(landmarks[side["hip"]], frame_width, frame_height)
            knee_px = landmark_to_pixel_array(landmarks[side["knee"]], frame_width, frame_height)
            ankle_px = landmark_to_pixel_array(landmarks[side["ankle"]], frame_width, frame_height)

            raw_points = {"shoulder": shoulder_px, "hip": hip_px, "knee": knee_px, "ankle": ankle_px}
            smoothed_landmarks = smooth_landmark_points(smoothed_landmarks, raw_points, landmark_alpha)
            shoulder_px_smooth = smoothed_landmarks["shoulder"]
            hip_px_smooth = smoothed_landmarks["hip"]
            knee_px_smooth = smoothed_landmarks["knee"]
            ankle_px_smooth = smoothed_landmarks["ankle"]

            hip_angle = calculate_angle(shoulder_px_smooth, hip_px_smooth, knee_px_smooth)
            knee_angle = calculate_angle(hip_px_smooth, knee_px_smooth, ankle_px_smooth)
            if hip_angle is None or knee_angle is None:
                last_annotated = frame
                write_output_frame(frame, raw_frame=raw_frame)
                cv2.imshow(window_title, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            smoothed_hip_angle = ema_smooth_angle(smoothed_hip_angle, hip_angle, angle_alpha)
            smoothed_knee_angle = ema_smooth_angle(smoothed_knee_angle, knee_angle, angle_alpha)
            hip_angle = smoothed_hip_angle
            knee_angle = smoothed_knee_angle

            hip_angle = hip_median.update(hip_angle)
            knee_angle = knee_median.update(knee_angle)

            score_quality_ok = True
            if is_webcam:
                score_quality_ok = landmarks_score_quality_ok(landmarks, side)
                if not angles_physically_plausible(hip_angle, knee_angle):
                    score_quality_ok = False
                if angle_jump_too_large(last_accepted_hip_angle, hip_angle):
                    score_quality_ok = False
                if angle_jump_too_large(last_accepted_knee_angle, knee_angle):
                    score_quality_ok = False
                if score_quality_ok:
                    last_accepted_hip_angle = hip_angle
                    last_accepted_knee_angle = knee_angle
                elif last_accepted_hip_angle is not None and last_accepted_knee_angle is not None:
                    # Keep last accepted angles for display; skip scoring mutations.
                    hip_angle = last_accepted_hip_angle
                    knee_angle = last_accepted_knee_angle

            # Webcam crunch-setup gate: no skeleton / scoring until ready.
            if is_webcam and not setup_unlocked:
                knee_ok = KNEE_ANGLE_MIN <= knee_angle <= KNEE_ANGLE_MAX
                hip_ok = hip_angle >= SETUP_MIN_HIP_DEG
                lying_ok = is_lying_side_on(landmarks, side)
                joints_ok = side_landmarks_reliable(
                    landmarks, side, for_webcam=True,
                )
                medians_ready = hip_median.is_ready and knee_median.is_ready
                pose_ok = knee_ok and hip_ok and lying_ok and joints_ok
                if pose_ok and medians_ready:
                    if setup_ok_start_ms is None:
                        setup_ok_start_ms = timestamp_ms
                    held_ms = timestamp_ms - setup_ok_start_ms
                    if held_ms >= int(SETUP_CONFIRM_SECONDS * 1000):
                        setup_unlocked = True
                        locked_side = side
                        stage = "down"
                        reached_up = False
                        rep_broken = False
                        rep_error_reasons = []
                        min_hip_angle_this_rep = None
                        up_recover_peak = None
                        up_has_recovered = False
                        up_scored_valley = False
                        valley_quality_ok = False
                        dip_active = False
                        dip_min_hip_angle = None
                        dip_saw_knee_straight = False
                        rise_active = False
                        rise_max_hip_angle = None
                        rise_saw_knee_straight = False
                        rise_settle_frames = 0
                        rise_settle_start_ms = None
                        rise_rearm = True
                        stage_vote_window.clear()
                        frames_since_track_acquired = 0
                        frames_in_current_stage = 0
                        stage_entered_ms = timestamp_ms
                        post_unlock_guard_until_ms = timestamp_ms + int(
                            POST_UNLOCK_GUARD_SECONDS * 1000
                        )
                        leave_lying_since_ms = None
                        # Keep existing baseline/target after brief sit-up re-lock.
                        if not hip_calibration.has_baseline:
                            hip_calibration.seed_baseline(
                                hip_angle, timestamp_ms=timestamp_ms,
                            )
                        print(
                            f"Side locked to: {locked_side['name']} "
                            f"(scores at unlock)"
                        )
                        print(
                            f"Crunch setup unlocked ({side['name']} side, "
                            f"hip={hip_angle:.1f}, knee={knee_angle:.1f})"
                        )
                else:
                    setup_ok_start_ms = None
                    setup_ok_frames = 0
                    if not pose_ok:
                        reset_track_buffers(reset_setup=False)
                if not setup_unlocked:
                    setup_hints = []
                    if not knee_ok:
                        setup_hints.append("Bend knees into crunch setup (50-95 deg)")
                    if not hip_ok:
                        setup_hints.append("Lie side-on in down/ready hip position")
                    if not lying_ok:
                        setup_hints.append("Lie flat side-on (not sitting upright)")
                    if not joints_ok:
                        setup_hints.append("Keep shoulder, hip, knee, ankle visible")
                    if not setup_hints and not medians_ready:
                        setup_hints.append("Stabilizing pose measurement...")
                    if not setup_hints:
                        held_s = (
                            (timestamp_ms - setup_ok_start_ms) / 1000.0
                            if setup_ok_start_ms is not None
                            else 0.0
                        )
                        setup_hints.append(
                            f"Hold setup pose ({held_s:.1f}/{SETUP_CONFIRM_SECONDS:.1f}s)"
                        )
                    draw_position_gate_overlay(
                        frame,
                        setup_hints,
                        instruction=HANDS_SETUP_INSTRUCTION,
                        list_heading="SETUP CHECK:",
                        **gate_hud_kwargs(),
                    )
                    last_annotated = frame
                    write_output_frame(frame, raw_frame=raw_frame)
                    cv2.imshow(window_title, frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue

            # Webcam: leave lying / sit-up → soft re-lock (no phantom scores).
            # During UP, ignore lying_ok failures — shoulder rise is expected.
            if is_webcam and setup_unlocked:
                lying_ok = is_lying_side_on(landmarks, side)
                joints_ok = side_landmarks_reliable(
                    landmarks, side, for_webcam=True,
                )
                if stage == "up":
                    leave_pose = not joints_ok
                else:
                    leave_pose = (not lying_ok) or (not joints_ok)
                if not leave_pose:
                    leave_lying_since_ms = None
                else:
                    if leave_lying_since_ms is None:
                        leave_lying_since_ms = timestamp_ms
                    elif (
                        timestamp_ms - leave_lying_since_ms
                        >= int(WEBCAM_LEAVE_LYING_SECONDS * 1000)
                    ):
                        reason = (
                            "joints left crunch visibility"
                            if not joints_ok
                            else "not lying side-on"
                        )
                        soft_relock_leave_crunch(reason)
                        setup_hints = []
                        if stage != "up" and not lying_ok:
                            setup_hints.append("Lie flat side-on (not sitting upright)")
                        if not joints_ok:
                            setup_hints.append("Keep shoulder, hip, knee, ankle visible")
                        if not setup_hints:
                            setup_hints.append("Lie side-on with knees bent for crunch.")
                        draw_position_gate_overlay(
                            frame,
                            setup_hints,
                            instruction=HANDS_SETUP_INSTRUCTION,
                            list_heading="SETUP CHECK:",
                            **gate_hud_kwargs(),
                        )
                        last_annotated = frame
                        write_output_frame(frame, raw_frame=raw_frame)
                        cv2.imshow(window_title, frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                        continue

            last_seen_hip_angle = hip_angle

            frames_since_track_acquired += 1
            if is_webcam and frames_since_track_acquired == 1:
                stage_entered_ms = timestamp_ms

            display_hip_angle = round(hip_angle / ANGLE_DISPLAY_STEP) * ANGLE_DISPLAY_STEP
            display_knee_angle = round(knee_angle / ANGLE_DISPLAY_STEP) * ANGLE_DISPLAY_STEP

            if not hip_calibration.has_baseline and score_quality_ok:
                hip_calibration.baseline_down_angle = hip_angle
                hip_calibration.frames_seen_while_down = 1

            baseline_down_angle = hip_calibration.baseline_down_angle

            knee_message, knee_invalid = classify_knee_position(knee_angle)

            t_label = (
                f"{(time.monotonic() - session_start):.1f}s"
                if is_webcam
                else f"{frame_index / fps:.1f}s"
            )
            if knee_invalid != prev_knee_invalid:
                print(
                    f"[KNEE FLIP] t={t_label} knee_invalid={knee_invalid} "
                    f"knee_angle={knee_angle:.1f} hip_angle={hip_angle:.1f} "
                    f"stage={stage} baseline={baseline_down_angle:.1f}"
                )
                prev_knee_invalid = knee_invalid
            hip_state, torso_message, torso_invalid = classify_hip_frame(hip_angle, baseline_down_angle)
            torso_invalid_effective = torso_invalid and not knee_invalid
            current_frame_invalid = torso_invalid_effective or knee_invalid
            # Live skeleton feedback always; rep_broken only accumulates in UP
            # (and only after score-quality + form-break persistence on webcam).
            form_error_now = False
            form_error_msg = None
            if torso_invalid_effective:
                form_error_now = True
                form_error_msg = torso_message
            elif knee_invalid:
                form_error_now = True
                form_error_msg = knee_message

            if stage == "up" and score_quality_ok and form_error_now:
                if is_webcam:
                    if form_break_since_ms is None:
                        form_break_since_ms = timestamp_ms
                    if timestamp_ms - form_break_since_ms >= int(FORM_BREAK_SECONDS * 1000):
                        if form_error_msg not in rep_error_reasons:
                            rep_broken = True
                            rep_error_reasons.append(form_error_msg)
                else:
                    if form_error_msg not in rep_error_reasons:
                        rep_broken = True
                        rep_error_reasons.append(form_error_msg)
            elif not form_error_now:
                form_break_since_ms = None
            elif stage != "up":
                form_break_since_ms = None

            if stage == "down":
                if score_quality_ok:
                    hip_calibration.observe_down_frame(
                        hip_angle, torso_invalid or knee_invalid, timestamp_ms=timestamp_ms,
                    )
                    baseline_down_angle = hip_calibration.baseline_down_angle

                # ── SUB-THRESHOLD DIP CHECK ──────────────────────────────
                allow_dip_rise = dip_rise_scoring_allowed() and score_quality_ok
                dip_depth = baseline_down_angle - hip_angle
                if (
                    allow_dip_rise
                    and not dip_active
                    and not rise_active
                    and dip_depth >= MIN_ATTEMPT_DIP_DEG
                ):
                    dip_active = True
                    dip_min_hip_angle = hip_angle
                    dip_saw_knee_straight = knee_too_straight(knee_angle)
                    print(
                        f"[DIP START] hip={hip_angle:.1f} baseline={baseline_down_angle:.1f} "
                        f"depth={dip_depth:.1f} knee_straight_now={dip_saw_knee_straight}"
                    )
                elif dip_active:
                    if not allow_dip_rise:
                        dip_active = False
                        dip_min_hip_angle = None
                        dip_saw_knee_straight = False
                    else:
                        dip_min_hip_angle = min(dip_min_hip_angle, hip_angle)
                        dip_saw_knee_straight = (
                            dip_saw_knee_straight or knee_too_straight(knee_angle)
                        )
                        returned_to_baseline = hip_angle >= (
                            baseline_down_angle - effective_down_return_tolerance
                        )
                        if returned_to_baseline:
                            dip_rom = baseline_down_angle - dip_min_hip_angle
                            fired = dip_rom < MIN_VALID_ROM_DEG and dip_saw_knee_straight
                            print(
                                f"[DIP END] hip_now={hip_angle:.1f} min_hip={dip_min_hip_angle:.1f} "
                                f"dip_rom={dip_rom:.1f} knee_straight_seen={dip_saw_knee_straight} "
                                f"-> {'FLAGGED INVALID' if fired else 'NOT flagged (rom>=8 or knee not straight)'}"
                            )
                            if fired and not is_webcam:
                                invalid_count += 1
                                last_rep_quality = "BAD"
                                last_rep_detail = (
                                    "Knees too straight - bend your knees more "
                                    f"(movement only ~{dip_rom:.1f} deg - too small to "
                                    "register as a full rep, but bad knee form was seen)"
                                )
                            dip_active = False
                            dip_min_hip_angle = None
                            dip_saw_knee_straight = False

                # ── RISE EPISODE CHECK (mirror of dip) ───────────────────
                rise_amount = hip_angle - baseline_down_angle
                if not rise_active:
                    if hip_angle <= (baseline_down_angle - MIN_ATTEMPT_DIP_DEG):
                        rise_rearm = True
                if (
                    allow_dip_rise
                    and not rise_active
                    and not dip_active
                    and rise_rearm
                    and rise_amount >= MIN_ATTEMPT_DIP_DEG
                ):
                    rise_active = True
                    rise_rearm = False
                    rise_max_hip_angle = hip_angle
                    rise_saw_knee_straight = knee_too_straight(knee_angle)
                    rise_settle_frames = 0
                    rise_settle_start_ms = None
                    print(
                        f"[RISE START] hip={hip_angle:.1f} baseline={baseline_down_angle:.1f} "
                        f"rise={rise_amount:.1f} knee_straight_now={rise_saw_knee_straight}"
                    )
                elif rise_active:
                    if not allow_dip_rise:
                        rise_active = False
                        rise_max_hip_angle = None
                        rise_saw_knee_straight = False
                        rise_settle_frames = 0
                        rise_settle_start_ms = None
                        rise_rearm = True
                    else:
                        rise_max_hip_angle = max(rise_max_hip_angle, hip_angle)
                        rise_saw_knee_straight = (
                            rise_saw_knee_straight or knee_too_straight(knee_angle)
                        )
                        in_up_approach = hip_angle <= (
                            baseline_down_angle - MIN_VALID_ROM_DEG
                        )
                        near_baseline = abs(hip_angle - baseline_down_angle) <= (
                            effective_down_return_tolerance
                        )
                        if in_up_approach:
                            rise_settle_frames = 0
                            rise_settle_start_ms = None
                        elif near_baseline:
                            if is_webcam:
                                if rise_settle_start_ms is None:
                                    rise_settle_start_ms = timestamp_ms
                            else:
                                rise_settle_frames += 1
                        else:
                            rise_settle_frames = 0
                            rise_settle_start_ms = None

                        rise_settle_ready = min_stage_dwell_satisfied(
                            is_webcam,
                            rise_settle_frames,
                            min_stage_dwell_frames,
                            timestamp_ms,
                            rise_settle_start_ms,
                        )
                        if rise_settle_ready:
                            rise_span = rise_max_hip_angle - baseline_down_angle
                            fired = (
                                rise_saw_knee_straight
                                and rise_span >= MIN_VALID_ROM_DEG
                            )
                            print(
                                f"[RISE END] hip_now={hip_angle:.1f} max_hip={rise_max_hip_angle:.1f} "
                                f"rise_span={rise_span:.1f} knee_straight_seen={rise_saw_knee_straight} "
                                f"settle={rise_settle_frames} "
                                f"-> {'FLAGGED INVALID' if fired else 'NOT flagged (span<8 or knee not straight)'}"
                            )
                            if fired and not is_webcam:
                                invalid_count += 1
                                last_rep_quality = "BAD"
                                last_rep_detail = (
                                    "Knees too straight - bend your knees more "
                                    f"(hip opened ~{rise_span:.1f} deg above rest with bad knee form)"
                                )
                            rise_active = False
                            rise_max_hip_angle = None
                            rise_saw_knee_straight = False
                            rise_settle_frames = 0
                            rise_settle_start_ms = None
                            rise_rearm = False

            transitions_ready = (
                frames_since_track_acquired >= min_frames_before_transitions
                and hip_median.is_ready
                and min_stage_dwell_satisfied(
                    is_webcam,
                    frames_in_current_stage,
                    min_stage_dwell_frames,
                    timestamp_ms,
                    stage_entered_ms,
                )
                and stage_transitions_allowed()
                and score_quality_ok
            )
            if transitions_ready:
                if stage == "down":
                    want_up = hip_angle <= (baseline_down_angle - min_valid_rom_deg)
                    raw_next = "up" if want_up else None
                else:
                    raw_next = "down" if hip_angle >= (baseline_down_angle - effective_down_return_tolerance) else None
            else:
                raw_next = None
            if stage == "up":
                if min_hip_angle_this_rep is None:
                    min_hip_angle_this_rep = hip_angle
                    up_recover_peak = hip_angle
                    up_has_recovered = False
                    up_scored_valley = False
                    if score_quality_ok:
                        valley_quality_ok = True
                elif not up_has_recovered:
                    if hip_angle < min_hip_angle_this_rep:
                        min_hip_angle_this_rep = hip_angle
                        up_recover_peak = hip_angle
                        if score_quality_ok:
                            valley_quality_ok = True
                    else:
                        up_recover_peak = max(up_recover_peak, hip_angle)
                        if (up_recover_peak - min_hip_angle_this_rep) >= min_valid_rom_deg:
                            # Ascent confirms valley end.
                            # Webcam: mid-UP only for form-broken real depth.
                            # Form-OK Valid waits for DOWN/soft-recover.
                            # Video still scores mid-UP when form is broken.
                            if is_webcam:
                                achieved_rom_preview = (
                                    baseline_down_angle - min_hip_angle_this_rep
                                )
                                score_now = (
                                    rep_broken
                                    and achieved_rom_preview >= min_form_invalid_rom_deg
                                    and score_quality_ok
                                )
                            else:
                                score_now = rep_broken
                            if score_now:
                                achieved_rom = baseline_down_angle - min_hip_angle_this_rep
                                if is_webcam and achieved_rom < min_valid_rom_deg:
                                    print(
                                        f"[mid-UP skip noise] rom={achieved_rom:.1f} "
                                        f"< webcam min {min_valid_rom_deg:.1f}"
                                    )
                                else:
                                    (
                                        valid_count,
                                        invalid_count,
                                        scored_quality,
                                        scored_detail,
                                        quality,
                                        counts_as_attempt,
                                    ) = score_completed_attempt(
                                        achieved_rom,
                                        hip_calibration,
                                        rep_broken,
                                        rep_error_reasons,
                                        valid_count,
                                        invalid_count,
                                        update_target=not rep_broken,
                                        independent=is_webcam,
                                    )
                                    print(
                                        f"[REAL REP SCORED mid-UP ascent] achieved_rom={achieved_rom:.1f} "
                                        f"baseline={baseline_down_angle:.1f} min_hip={min_hip_angle_this_rep:.1f} "
                                        f"quality={quality} counts_as_attempt={counts_as_attempt} "
                                        f"rep_broken={rep_broken} reasons={rep_error_reasons}"
                                    )
                                    if counts_as_attempt:
                                        last_rep_quality = scored_quality
                                        last_rep_detail = scored_detail
                                        up_scored_valley = True
                                    if hip_calibration.completed_rep_count == 0:
                                        hip_calibration.lock_baseline_after_first_rep()
                                # Prevent DOWN from re-scoring this same valley.
                                min_hip_angle_this_rep = hip_angle
                                valley_quality_ok = bool(score_quality_ok)
                                rep_broken = False
                                rep_error_reasons = []
                                form_break_since_ms = None
                            else:
                                print(
                                    f"[mid-UP ascent hold] rom="
                                    f"{baseline_down_angle - min_hip_angle_this_rep:.1f} "
                                    f"min_hip={min_hip_angle_this_rep:.1f} "
                                    f"{'webcam form-OK waits DOWN' if is_webcam and not rep_broken else ('webcam shallow form hold' if is_webcam else 'form_ok — DOWN/EOF will score')}"
                                )
                            up_has_recovered = True
                            up_recover_peak = max(up_recover_peak, hip_angle)
                else:
                    up_recover_peak = max(up_recover_peak, hip_angle)
                    if hip_angle <= (up_recover_peak - min_valid_rom_deg):
                        # Redip starts a new valley; prior form-OK min is abandoned
                        # for mid-UP (DOWN only sees this new valley if no further split).
                        min_hip_angle_this_rep = hip_angle
                        up_recover_peak = hip_angle
                        up_has_recovered = False
                        up_scored_valley = False
                        valley_quality_ok = bool(score_quality_ok)
                        rep_broken = False
                        rep_error_reasons = []
                        form_break_since_ms = None
                        if score_quality_ok and torso_invalid_effective and torso_message not in rep_error_reasons:
                            if not is_webcam:
                                rep_broken = True
                                rep_error_reasons.append(torso_message)
                            else:
                                form_break_since_ms = timestamp_ms
                        if score_quality_ok and knee_invalid and knee_message not in rep_error_reasons:
                            if not is_webcam:
                                rep_broken = True
                                rep_error_reasons.append(knee_message)
                            else:
                                form_break_since_ms = timestamp_ms

            # Webcam: soft recover to DOWN when resting near baseline (blue rest).
            # Score a real unscored valley; discard noise; always force blue down.
            if is_webcam and setup_unlocked and stage == "up" and baseline_down_angle is not None:
                near_baseline = abs(hip_angle - baseline_down_angle) <= effective_down_return_tolerance
                valley_rom = (
                    baseline_down_angle - min_hip_angle_this_rep
                    if min_hip_angle_this_rep is not None
                    else 0.0
                )
                if near_baseline:
                    if stage_recover_since_ms is None:
                        stage_recover_since_ms = timestamp_ms
                    elif (
                        timestamp_ms - stage_recover_since_ms
                        >= int(WEBCAM_STAGE_RECOVER_SECONDS * 1000)
                    ):
                        if (
                            reached_up
                            and not up_scored_valley
                            and min_hip_angle_this_rep is not None
                        ):
                            discard = webcam_valley_discard_reason(
                                valley_rom,
                                rep_broken,
                                min_valid_rom_deg,
                                min_form_invalid_rom_deg,
                                score_quality_ok,
                            )
                            if discard is None and webcam_valley_counts(
                                valley_rom,
                                rep_broken,
                                min_valid_rom_deg,
                                min_form_invalid_rom_deg,
                            ):
                                (
                                    valid_count,
                                    invalid_count,
                                    scored_quality,
                                    scored_detail,
                                    quality,
                                    counts_as_attempt,
                                ) = score_completed_attempt(
                                    valley_rom,
                                    hip_calibration,
                                    rep_broken,
                                    rep_error_reasons,
                                    valid_count,
                                    invalid_count,
                                    independent=True,
                                )
                                print(
                                    f"[REAL REP SCORED soft-recover] achieved_rom={valley_rom:.1f} "
                                    f"baseline={baseline_down_angle:.1f} min_hip={min_hip_angle_this_rep:.1f} "
                                    f"quality={quality} counts_as_attempt={counts_as_attempt} "
                                    f"rep_broken={rep_broken} reasons={rep_error_reasons}"
                                )
                                if counts_as_attempt:
                                    last_rep_quality = scored_quality
                                    last_rep_detail = scored_detail
                                if hip_calibration.completed_rep_count == 0:
                                    hip_calibration.lock_baseline_after_first_rep()
                            else:
                                reason = discard or (
                                    "form-on-shallow"
                                    if rep_broken
                                    else "noise"
                                )
                                print(
                                    f"[SOFT RECOVER discard {reason}] rom={valley_rom:.1f} "
                                    f"rep_broken={rep_broken} score_quality_ok={score_quality_ok} "
                                    f"min_valid={min_valid_rom_deg:.1f} "
                                    f"min_invalid={min_form_invalid_rom_deg:.1f}"
                                )
                        print(
                            f"[STAGE SOFT RECOVER] hip={hip_angle:.1f} baseline={baseline_down_angle:.1f} "
                            f"-> down"
                        )
                        stage = "down"
                        reached_up = False
                        rep_broken = False
                        rep_error_reasons = []
                        min_hip_angle_this_rep = None
                        up_recover_peak = None
                        up_has_recovered = False
                        up_scored_valley = False
                        valley_quality_ok = False
                        form_break_since_ms = None
                        stage_recover_since_ms = None
                        frames_in_current_stage = 0
                        stage_entered_ms = timestamp_ms
                        stage_vote_window.clear()
                        stage_vote_times.clear()
                else:
                    stage_recover_since_ms = None
            else:
                stage_recover_since_ms = None

            target_stage = "up" if stage == "down" else "down"

            if transitions_ready:
                vote_hit = 1 if raw_next == target_stage else 0
                if is_webcam:
                    if vote_hit:
                        stage_vote_times.append(timestamp_ms)
                    # Drop votes outside the time window.
                    while (
                        stage_vote_times
                        and timestamp_ms - stage_vote_times[0] > stage_vote_window_ms
                    ):
                        stage_vote_times.popleft()
                    stage_vote_ready = len(stage_vote_times) >= stage_confirm_needed
                else:
                    stage_vote_window.append(vote_hit)
                    stage_vote_ready = sum(stage_vote_window) >= stage_confirm_needed
            else:
                stage_vote_window.clear()
                stage_vote_times.clear()
                stage_vote_ready = False

            if transitions_ready and stage_vote_ready:
                if target_stage == "up":
                    # Clear open rise without counting — curl quality is
                    # decided solely by REAL REP + rep_broken.
                    stage = "up"
                    reached_up = True
                    min_hip_angle_this_rep = hip_angle
                    up_recover_peak = hip_angle
                    up_has_recovered = False
                    up_scored_valley = False
                    valley_quality_ok = bool(score_quality_ok)
                    frames_in_current_stage = 0
                    stage_entered_ms = timestamp_ms
                    stage_recover_since_ms = None
                    # Fresh rep: do not carry form errors from down/rest.
                    rep_broken = False
                    rep_error_reasons = []
                    form_break_since_ms = None
                    dip_active = False
                    dip_min_hip_angle = None
                    dip_saw_knee_straight = False
                    rise_active = False
                    rise_max_hip_angle = None
                    rise_saw_knee_straight = False
                    rise_settle_frames = 0
                    rise_settle_start_ms = None
                    rise_rearm = True
                else:
                    if reached_up:
                        if up_scored_valley:
                            print(
                                f"[DOWN skip] mid-UP already scored this valley "
                                f"(min_hip={min_hip_angle_this_rep})"
                            )
                        else:
                            achieved_rom = baseline_down_angle - (
                                min_hip_angle_this_rep if min_hip_angle_this_rep is not None else hip_angle
                            )
                            # Webcam: Invalid only from rep_broken during UP, not
                            # current-frame knee state at the DOWN scoring instant.
                            # Occlusion and form-on-shallow valleys are discarded.
                            if is_webcam:
                                discard = webcam_valley_discard_reason(
                                    achieved_rom,
                                    rep_broken,
                                    min_valid_rom_deg,
                                    min_form_invalid_rom_deg,
                                    score_quality_ok,
                                )
                                if discard is not None or not webcam_valley_counts(
                                    achieved_rom,
                                    rep_broken,
                                    min_valid_rom_deg,
                                    min_form_invalid_rom_deg,
                                ):
                                    reason = discard or (
                                        "form-on-shallow"
                                        if rep_broken
                                        else "noise"
                                    )
                                    print(
                                        f"[DOWN discard {reason}] rom={achieved_rom:.1f} "
                                        f"rep_broken={rep_broken} "
                                        f"score_quality_ok={score_quality_ok}"
                                    )
                                else:
                                    (
                                        valid_count,
                                        invalid_count,
                                        scored_quality,
                                        scored_detail,
                                        quality,
                                        counts_as_attempt,
                                    ) = score_completed_attempt(
                                        achieved_rom,
                                        hip_calibration,
                                        rep_broken,
                                        rep_error_reasons,
                                        valid_count,
                                        invalid_count,
                                        independent=True,
                                    )
                                    print(
                                        f"[REAL REP SCORED] achieved_rom={achieved_rom:.1f} "
                                        f"baseline={baseline_down_angle:.1f} min_hip={min_hip_angle_this_rep:.1f} "
                                        f"quality={quality} counts_as_attempt={counts_as_attempt} "
                                        f"rep_broken={rep_broken} reasons={rep_error_reasons}"
                                    )
                                    if counts_as_attempt:
                                        last_rep_quality = scored_quality
                                        last_rep_detail = scored_detail

                                    if hip_calibration.completed_rep_count == 0:
                                        hip_calibration.lock_baseline_after_first_rep()
                            else:
                                (
                                    valid_count,
                                    invalid_count,
                                    scored_quality,
                                    scored_detail,
                                    quality,
                                    counts_as_attempt,
                                ) = score_completed_attempt(
                                    achieved_rom,
                                    hip_calibration,
                                    rep_broken,
                                    rep_error_reasons,
                                    valid_count,
                                    invalid_count,
                                    independent=False,
                                )
                                print(
                                    f"[REAL REP SCORED] achieved_rom={achieved_rom:.1f} "
                                    f"baseline={baseline_down_angle:.1f} min_hip={min_hip_angle_this_rep:.1f} "
                                    f"quality={quality} counts_as_attempt={counts_as_attempt} "
                                    f"rep_broken={rep_broken} reasons={rep_error_reasons}"
                                )
                                if counts_as_attempt:
                                    last_rep_quality = scored_quality
                                    last_rep_detail = scored_detail

                                if hip_calibration.completed_rep_count == 0:
                                    hip_calibration.lock_baseline_after_first_rep()

                    stage = "down"
                    reached_up = False
                    rep_broken = False
                    rep_error_reasons = []
                    min_hip_angle_this_rep = None
                    up_recover_peak = None
                    up_has_recovered = False
                    up_scored_valley = False
                    valley_quality_ok = False
                    form_break_since_ms = None
                    stage_recover_since_ms = None
                    frames_in_current_stage = 0
                    stage_entered_ms = timestamp_ms
                stage_vote_window.clear()
                stage_vote_times.clear()

            frames_in_current_stage += 1

            shallow_while_up = False
            if stage == "up" and baseline_down_angle is not None and min_hip_angle_this_rep is not None:
                near_rest = (
                    abs(hip_angle - baseline_down_angle) <= effective_down_return_tolerance
                )
                if not near_rest:
                    current_rom = baseline_down_angle - min_hip_angle_this_rep
                    if is_webcam:
                        # Absolute depth only; never use target_rom (independent reps).
                        # No yellow while resting near baseline (near_rest already False here).
                        shallow_while_up = current_rom < min_valid_rom_deg
                    elif hip_calibration.target_rom is not None:
                        shallow_while_up = (
                            current_rom < hip_calibration.target_rom * PARTIAL_REP_RATIO
                        )

            warning = shallow_while_up or is_knee_warning(knee_angle)

            pristine_frame_for_freeze = raw_frame

            skeleton_color = get_crunch_skeleton_color(current_frame_invalid, warning, stage)
            points = draw_crunch_skeleton(frame, landmarks, side, frame_width, frame_height, skeleton_color)
            draw_angle_pill(frame, points["hip"][0], display_hip_angle, skeleton_color)
            draw_angle_pill(frame, points["knee"][0], display_knee_angle, skeleton_color)
            draw_title_pill(frame, f"CRUNCH \u2014 {side['name']} SIDE", "top_left")
            draw_baseline_tag(frame, hip_calibration.baseline_locked)
            if current_frame_invalid:
                message = knee_message if knee_invalid else torso_message
                live_label = "FIX FORM  \u2192  " + message
                live_color = COLOR_BAD
            elif warning:
                if shallow_while_up:
                    live_label = "CHECK FORM  \u2192  Shallow curl - raise a bit higher"
                elif is_knee_warning(knee_angle):
                    live_label = "CHECK FORM  \u2192  " + knee_message
                else:
                    live_label = "CHECK FORM  \u2192  Approaching a limit"
                live_color = COLOR_WARN
            elif stage == "down":
                live_label = "GOOD  \u2192  Curl upward"
                live_color = COLOR_GOOD
            else:
                live_label = "GOOD  \u2192  Lower back down"
                live_color = COLOR_GOOD
            tip_text = get_crunch_tip(rep_error_reasons)
            if stage == "down" and not rep_error_reasons:
                tip_text = "Keep your hands on your chest or around your neck."
            draw_bottom_status_bar(
                frame, valid_count, invalid_count, live_label, live_color,
                last_rep_quality, last_rep_detail, tip_text,
            )
            last_raw_frame_for_freeze = pristine_frame_for_freeze
            last_render_state = {
                "landmarks": landmarks,
                "side": side,
                "skeleton_color": skeleton_color,
                "display_hip_angle": display_hip_angle,
                "display_knee_angle": display_knee_angle,
                "baseline_locked": hip_calibration.baseline_locked,
                "live_label": live_label,
                "live_color": live_color,
                "tip_text": tip_text,
            }

            write_output_frame(frame, raw_frame=raw_frame)
            last_annotated = frame
            cv2.imshow(window_title, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    eof_flush_credited = False
    # ── DIP-TRACKER END-OF-STREAM FLUSH (new) ────────────────────────────
    # Mirrors the main-loop rep flush directly below. If the video ends
    # while a sub-threshold dip is still open (dip_active == True), the
    # live "returned_to_baseline" check inside the loop never got a
    # chance to run, so the dip was never resolved one way or the other
    # -- it simply vanished. Resolve it here using whatever was captured
    # up to the last frame, applying the exact same rule the live DIP END
    # branch already uses.
    if dip_active and dip_min_hip_angle is not None and hip_calibration.has_baseline:
        dip_rom = hip_calibration.baseline_down_angle - dip_min_hip_angle
        fired = dip_rom < MIN_VALID_ROM_DEG and dip_saw_knee_straight
        print(
            f"[DIP EOF FLUSH] min_hip={dip_min_hip_angle:.1f} "
            f"dip_rom={dip_rom:.1f} knee_straight_seen={dip_saw_knee_straight} -> "
            f"{'FLAGGED INVALID' if fired else 'NOT flagged (rom>=8 or knee not straight)'}"
        )
        if fired and not is_webcam:
            invalid_count += 1
            last_rep_quality = "BAD"
            last_rep_detail = (
                "Knees too straight - bend your knees more "
                f"(movement only ~{dip_rom:.1f} deg - too small to register as a "
                "full rep, but bad knee form was seen; video ended before the "
                "movement fully returned to rest)"
            )
            eof_flush_credited = True

    # ── RISE-TRACKER END-OF-STREAM (debug only) ─────────────────────────
    # Do not increment invalid_count here — that caused late blue-frame
    # ticks while resting open (~162 deg) at video end. Standalone rises
    # that settle mid-video are already counted via RISE END; curls via
    # REAL REP.
    if rise_active and rise_max_hip_angle is not None and hip_calibration.has_baseline:
        rise_span = rise_max_hip_angle - hip_calibration.baseline_down_angle
        print(
            f"[RISE EOF] max_hip={rise_max_hip_angle:.1f} "
            f"rise_span={rise_span:.1f} knee_straight_seen={rise_saw_knee_straight} -> "
            f"NOT counted (EOF rise flush disabled)"
        )
    # ── MAIN REP END-OF-STREAM FLUSH ─────────────────────────────────────
    # Video: always flush a reached_up attempt (abs3 needs this).
    # Webcam: score open valley with leave gates (no mid-curl phantom Valid).
    if (
        reached_up
        and min_hip_angle_this_rep is not None
        and last_seen_hip_angle is not None
        and hip_calibration.has_baseline
    ):
        baseline_down_angle = hip_calibration.baseline_down_angle
        recovered_amount = last_seen_hip_angle - min_hip_angle_this_rep
        recovery_threshold = EOF_FLUSH_MIN_RECOVERY_FRACTION * (
            baseline_down_angle - min_hip_angle_this_rep
        )
        if is_webcam:
            print(
                f"[EOF flush check] min={min_hip_angle_this_rep:.1f} "
                f"last={last_seen_hip_angle:.1f} recovered={recovered_amount:.1f} "
                f"needed={recovery_threshold:.1f} -> webcam leave-score"
            )
            if score_open_webcam_valley_if_any(label="EOF"):
                eof_flush_credited = True
        elif up_scored_valley:
            print(
                f"[EOF flush check] min={min_hip_angle_this_rep:.1f} "
                f"last={last_seen_hip_angle:.1f} recovered={recovered_amount:.1f} "
                f"needed={recovery_threshold:.1f} -> SKIP (mid-UP already scored)"
            )
        else:
            print(
                f"[EOF flush check] min={min_hip_angle_this_rep:.1f} "
                f"last={last_seen_hip_angle:.1f} recovered={recovered_amount:.1f} "
                f"needed={recovery_threshold:.1f} -> FLUSHING (reached_up)"
            )
            achieved_rom = baseline_down_angle - min_hip_angle_this_rep
            (
                valid_count,
                invalid_count,
                scored_quality,
                scored_detail,
                quality,
                counts_as_attempt,
            ) = score_completed_attempt(
                achieved_rom,
                hip_calibration,
                rep_broken,
                rep_error_reasons,
                valid_count,
                invalid_count,
                detail_suffix=" (video ended before full return to rest)",
                independent=is_webcam,
            )
            if counts_as_attempt:
                last_rep_quality = scored_quality
                last_rep_detail = scored_detail
                eof_flush_credited = True
    if last_raw_frame_for_freeze is not None and last_render_state is not None:
        freeze_frame_count = max(1, int(round(FREEZE_FRAME_SECONDS * fps)))
        rs = last_render_state
        if eof_flush_credited:
            freeze_skeleton_color = SKL_BLUE
            freeze_live_label = "GOOD  \u2192  Rep counted"
            freeze_live_color = COLOR_GOOD
        else:
            freeze_skeleton_color = rs["skeleton_color"]
            freeze_live_label = rs["live_label"]
            freeze_live_color = rs["live_color"]

        for _ in range(freeze_frame_count):
            freeze = last_raw_frame_for_freeze.copy()
            points = draw_crunch_skeleton(
                freeze, rs["landmarks"], rs["side"], frame_width, frame_height, freeze_skeleton_color
            )
            draw_angle_pill(freeze, points["hip"][0], rs["display_hip_angle"], freeze_skeleton_color)
            draw_angle_pill(freeze, points["knee"][0], rs["display_knee_angle"], freeze_skeleton_color)
            draw_title_pill(freeze, f"CRUNCH \u2014 {rs['side']['name']} SIDE", "top_left")
            draw_baseline_tag(freeze, rs["baseline_locked"])
            draw_bottom_status_bar(
                freeze, valid_count, invalid_count, freeze_live_label, freeze_live_color,
                last_rep_quality, last_rep_detail, rs["tip_text"],
            )
            write_output_frame(freeze, raw_frame=last_raw_frame_for_freeze)

    if is_webcam:
        if writer is None and pending_writer_frames:
            writer_fps = WEBCAM_PROCESS_FPS
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                output_path, fourcc, writer_fps, (frame_width, frame_height),
            )
            raw_writer = cv2.VideoWriter(
                raw_output_path, fourcc, writer_fps, (frame_width, frame_height),
            )
            print(f"Webcam writer opened at fallback {writer_fps:.1f} FPS")
            for annotated, raw in zip(pending_writer_frames, pending_raw_frames):
                writer.write(annotated)
                raw_writer.write(raw)
            pending_writer_frames.clear()
            pending_raw_frames.clear()
        if webcam_stream is not None:
            webcam_stream.release()
    else:
        cap.release()
    if writer is not None:
        writer.release()
    if raw_writer is not None:
        raw_writer.release()
    cv2.destroyAllWindows()

    if hip_calibration.has_baseline:
        print(
            f"End-of-{'stream' if is_webcam else 'video'} state: stage={stage}, reached_up={reached_up}, "
            f"min_hip_angle_this_rep={min_hip_angle_this_rep}, "
            f"last_seen_hip_angle={last_seen_hip_angle}, "
            f"baseline={hip_calibration.baseline_down_angle:.1f}, "
            f"return_threshold={hip_calibration.baseline_down_angle - effective_down_return_tolerance:.1f}"
        )
    else:
        print(
            f"End-of-{'stream' if is_webcam else 'video'} state: stage={stage}, reached_up={reached_up}, "
            f"min_hip_angle_this_rep={min_hip_angle_this_rep}, "
            f"last_seen_hip_angle={last_seen_hip_angle}, baseline=None"
        )
    print(f"Processed video saved to: {output_path}")
    if raw_output_path:
        print(f"Raw test video saved to: {raw_output_path}")
    print(f"Valid repetitions: {valid_count}")
    print(f"Invalid repetitions: {invalid_count}")
    if hip_calibration.has_baseline:
        print(f"Final baseline (down) hip angle: {hip_calibration.baseline_down_angle:.1f} deg")
        if hip_calibration.target_rom is not None:
            print(f"Calibrated target ROM: {hip_calibration.target_rom:.1f} deg")
    print(f"=== INPUT:  {input_label}")
    print(f"=== OUTPUT: {output_path}")
    if raw_output_path:
        print(f"=== RAW:    {raw_output_path}")
if __name__ == "__main__":
    main()