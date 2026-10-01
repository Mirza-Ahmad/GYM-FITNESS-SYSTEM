"""
Dumbbell front raise counter using MediaPipe PoseLandmarker (side + front).
Supports video files and live webcam (camera index 0 or 1).
View detection (detect_view + StableViewTracker) continuously tracks side/front
with a short stability window. A confirmed view change is committed only between
repetitions, so each rep is scored entirely by the view in which it started.
Side view (unchanged):
- UNARMED -> DOWN -> UP -> DOWN (score on return to arms-down)
- Primary metric: raise angle (hip -> shoulder -> wrist)
- Form gate: elbow angle (shoulder -> elbow -> wrist) - bent elbows Invalid
- Valid / Invalid: insufficient height (under-top; peak < RAISE_TOP),
  over-raise, bent elbows, torso leaning back/forward, torso swinging.
  Torso: held lean; else swing on UP excursion; else absolute peak lean
  or setup posture (SETUP_LEAN_MIN). Lean samples only after raise
  reaches TORSO_ACTIVE_RAISE_MIN. At most one torso fault per rep.
  Leave DOWN only with near-straight elbow. 
  Bent elbows latch in UP even if arm_ok fails; ov61+er-raise needs confirms.
  Far-arm check (warn-only): does not change scoring.
Front view (v1 bilateral):
- Both arms together; scoring uses MediaPipe world-3D angles (not 2D).
- Raise: hip -> shoulder -> elbow; Elbow: shoulder -> elbow -> wrist.
- Height: min(peak_L, peak_R) >= FRONT_RAISE_TOP
- Over-raise: max(peak_L, peak_R) >= FRONT_OVER_RAISE (confirm frames)
- Bent elbows: either arm < FRONT_ELBOW_BENT_MAX for FRONT confirm frames
  while min(raise) >= FRONT_RAISE_TOP (peak-gated latch).
- Arms flared (front only): wrist moving away from the torso line, measured
  in image XY as
    flare_arm = max(0, |wrist.x - torso_cx| - |shoulder.x - torso_cx|) / width
  with torso_cx = shoulder midpoint x and width = |shoulder_L.x - shoulder_R.x|.
  Latched when max(flare_L, flare_R) >= FRONT_WRIST_FLARE_MAX for
  FRONT_FLARE_CONFIRM_FRAMES frames while min(raise) >= FRONT_RAISE_TOP.
- Uneven arms (front only): while the rep is moving, compare the two
  smoothed 3D raise angles on the same frame. A rolling window using the
  existing TOP_CONFIRM_FRAMES setting is evaluated, and the rep is flagged
  when that synchronized gap reaches FRONT_UNEVEN_PEAK_GAP_MAX. This avoids
  the old independent-peak problem where each arm could reach its own
  maximum on different frames. Skipped when Arms flared is already latched
  (flare remains the higher-priority fault).
- After view lock, if arms-down was seen then leave-down while still UNARMED,
  enter UP directly so the first raise is scored (not discarded as GET READY).
- Front-only light smoothing (median-3 + EMA 0.5); image XY for draw/gate only.
- No torso scoring on front v1.
Shared:
- Video: analysis at DEFAULT_PROCESS_FPS (15) via frame skip; writer keeps input FPS.
- Webcam: mirrored selfie view, WebcamStream, analysis at WEBCAM_PROCESS_FPS (15).
- Soft position gate; skeleton from raw MediaPipe XY (visibility-hold);
  side scoring uses angle-level median + EMA only (no position EMA lag).
"""
import argparse
import math
import os
import statistics
import threading
import time
from collections import deque
from datetime import datetime
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
# ── Path configuration ────────────────────────────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_ROOT = os.path.dirname(_THIS_DIR)
MODELS_DIR = os.path.join(_SCRIPTS_ROOT, "models")
MODEL_FILE = os.path.join(MODELS_DIR, "pose_landmarker_full.task")
MUSCLE_BUILDING_IMAGES_DIR = os.path.join(_SCRIPTS_ROOT, "images", "muscle_building")
MUSCLE_BUILDING_TEST_IMAGES = os.path.join(MUSCLE_BUILDING_IMAGES_DIR, "test_images")
MUSCLE_BUILDING_PROCESSED_IMAGES = os.path.join(
    MUSCLE_BUILDING_IMAGES_DIR, "processed_images"
)
MUSCLE_BUILDING_VIDEOS_DIR = os.path.join(_SCRIPTS_ROOT, "videos", "muscle_building")
MUSCLE_BUILDING_TEST_VIDEOS = os.path.join(MUSCLE_BUILDING_VIDEOS_DIR, "test_videos")
MUSCLE_BUILDING_PROCESSED_VIDEOS = os.path.join(
    MUSCLE_BUILDING_VIDEOS_DIR, "processed_videos"
)
def ensure_directories():
    for directory in [
        MODELS_DIR,
        MUSCLE_BUILDING_TEST_IMAGES,
        MUSCLE_BUILDING_PROCESSED_IMAGES,
        MUSCLE_BUILDING_TEST_VIDEOS,
        MUSCLE_BUILDING_PROCESSED_VIDEOS,
    ]:
        os.makedirs(directory, exist_ok=True)
ensure_directories()
# ── Landmarks and thresholds ─────────────────────────────────────────────────
LEFT_SIDE = {
    "name": "LEFT",
    "shoulder": 11,
    "elbow": 13,
    "wrist": 15,
    "hip": 23,
    "knee": 25,
    "ankle": 27,
}
RIGHT_SIDE = {
    "name": "RIGHT",
    "shoulder": 12,
    "elbow": 14,
    "wrist": 16,
    "hip": 24,
    "knee": 26,
    "ankle": 28,
}
LANDMARK_LABELS = {
    "shoulder": "Shoulder",
    "elbow": "Elbow",
    "wrist": "Wrist",
    "hip": "Hip",
    "knee": "Knee",
    "ankle": "Ankle",
}
# Raise angle (hip -> shoulder -> wrist): small at sides, ~90° at shoulder height.
RAISE_DOWN = 30.0
RAISE_LEAVE_DOWN = 35.0
RAISE_TOP = 78.0
OVER_RAISE = 110.0
# Unused for Invalid scoring (under-top is Insufficient height only).
MIN_RAISE_RANGE = 40.0
# Elbow soft-lock: bent below this is Invalid. Near-180° lockout is OK.
# 160°: Case B from webcam - catches ~159° mid-raise bends that 153° missed.
ELBOW_BENT_MAX = 157.0
ELBOW_BENT_CONFIRM_FRAMES = 2
OVER_RAISE_CONFIRM_FRAMES = 2
DEFAULT_PROCESS_FPS = 15
WEBCAM_PROCESS_FPS = 15.0
DOWN_READY_FRAMES = 4
TOP_CONFIRM_FRAMES = 3
RETURN_CONFIRM_FRAMES = 3
POST_SCORE_COOLDOWN_FRAMES = 10
POSITION_STABLE_FRAMES = 3
POSITION_LOST_RESET_FRAMES = 8
SETUP_CONFIRM_FRAMES = 4
SETUP_LOST_FRAMES = 8
# Position EMA removed (good-morning lag fix). Hold last good XY only when
# visibility drops below this; otherwise trust raw MediaPipe detections.
LANDMARK_HOLD_VISIBILITY = 0.50
ANGLE_SMOOTHING_ALPHA = 0.20
MEDIAN_WINDOW_SIZE = 7
MAX_ANGLE_JUMP_PER_FRAME_DEG = 20.0
ANGLE_DISPLAY_STEP = 2.0  # kept for compatibility; display now uses exact 0.1-degree value
ANGLE_DISPLAY_DECIMALS = 1
VISIBILITY_THRESHOLD = 0.50
DEBUG_REP_SCORING = True
RAISE_JOINT_KEYS = ("shoulder", "elbow", "wrist", "hip")
SIDE_SWITCH_MARGIN = 0.25
SIDE_LOCK_MIN_SCORE = 1.80
BAD_FLASH_FRAMES = 5
FOREARM_MIN_RATIO = 0.35
ARM_MAX_LINE_DEV = 1.25
# Far-arm motion warning (observe-only; never feeds score_attempt).
FAR_SHOULDER_VISIBILITY = 0.50   # strict anchor
FAR_DISTAL_VISIBILITY = 0.35     # soft wrist/elbow sample gate (B4 false-warn fix)
FAR_MIN_SAMPLES = 3
# far_range / primary_upper_arm_px below this => STATIC (alternating tip).
FAR_STATIC_NORM = 0.35
# Brief tip/yellow hold after rep-end STATIC proof (~0.5s at 15 FPS analysis).
ALTERNATING_HOLD_FRAMES = 8
# Torso lean / swing (side view; signed lean + facing for F/B).
NOSE_IDX = 0
TORSO_BACK_MAX = 16.0
TORSO_FORWARD_MAX = 16.0
TORSO_SWING_MAX = 12.0
TORSO_LEAN_CONFIRM_FRAMES = 2
# Lean tracking only after raise is underway (cuts early-UP camera bias).
TORSO_ACTIVE_RAISE_MIN = 50.0
# Leave-down already leaning this far (vs vertical) can count as lean when
# the opposite side never reaches TORSO_SWING_MAX (FR3 rep-7 ~9.7° forward).
SETUP_LEAN_MIN = 9.0
# ── Front-view only (never read by side score_attempt / torso path) ───────────
SIDE_VIEW_MAX_SHOULDER_WIDTH_RATIO = 0.16
FRONT_VIEW_MIN_SHOULDER_WIDTH_RATIO = 0.22
FRONT_DEPTH_MAX_Z_DIFF = 0.12

# View detection is intentionally more tolerant than exercise scoring.
# During a front<->side rotation, one shoulder or hip can briefly have lower
# visibility. The exercise position gate remains at 0.50.
VIEW_DETECT_VISIBILITY_THRESHOLD = 0.35
VIEW_LOCK_AFTER_FRAMES = 8
VIEW_SWITCH_AFTER_FRAMES = 8
# VIDEO-ONLY display grace: suppress the first-frame alignment flash while
# MediaPipe/view tracking establishes a stable pose. Scoring logic is unchanged.
VIDEO_STARTUP_DISPLAY_GRACE_FRAMES = 8
FRONT_RAISE_DOWN = 30.0
FRONT_RAISE_LEAVE_DOWN = 35.0
FRONT_RAISE_TOP = 80.0
# World-3D front gates (FR4 debug). Shoulder peaks ~90-105° raise; soft world
# elbows often dip to ~137-158° mid-rep. Over at 120 clears slight above-shoulder
# without flagging true overhead. Bent gate 130 + confirm 3 + peak-gated latch
# clears FR4 false 133° dip without mass-flagging Valid soft lockouts.
FRONT_OVER_RAISE = 120.0
FRONT_ELBOW_BENT_MAX = 130.0
FRONT_ELBOW_BENT_CONFIRM_FRAMES = 3
FRONT_POST_LOCK_DOWN_FRAMES = 2
SIDE_POST_LOCK_DOWN_FRAMES = 2
FRONT_MEDIAN_WINDOW = 3
FRONT_EMA_ALPHA = 0.5
FRONT_MAX_JUMP_DEG = 35.0
# Arms flared (wrist leaving the torso line, image XY, in shoulder-widths).
# FR7 evidence: forward raises peak ~0.35-0.49; arms out to a T ~1.23-1.40.
FRONT_WRIST_FLARE_MAX = 0.70
FRONT_FLARE_CONFIRM_FRAMES = 2
# Uneven arms: synchronized same-frame L/R raise-angle gap during movement.
# Keep the existing gate value unchanged so the symmetry fix does not retune
# any unrelated front-raise threshold.
FRONT_UNEVEN_PEAK_GAP_MAX = 15.0
DEBUG_FRONT_3D = False
# Logging only: per-rep L/R series + uneven-arms diagnostics (never scored).
DEBUG_FRONT_SERIES = True
# Angle scoring/display: scoring uses the exact latched peak; the HUD shows
# the same angle rounded to one decimal, so the screen cannot hide a sub-threshold peak.
# ── Colors (BGR) ──────────────────────────────────────────────────────────────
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

# ── UI palette (presentation only; exercise/scoring colors stay unchanged) ──
UI_PANEL = (55, 39, 27)           # BGR: consistent deep navy/slate
UI_PANEL_BORDER = (105, 125, 145)
UI_PANEL_TEXT = (245, 248, 250)
UI_PANEL_LABEL = (205, 216, 226)
UI_BOTTOM_PANEL = (35, 27, 20)    # slightly darker navy/slate
UI_BOTTOM_TEXT = (236, 241, 246)
UI_BOTTOM_MUTED = (190, 200, 210)
UI_BOTTOM_ALPHA = 0.56
UI_ANGLE_ALPHA = 0.68
# ── Pose detector ─────────────────────────────────────────────────────────────
class PoseDetector:
    def __init__(self, detection_confidence=0.7, tracking_confidence=0.7):
        self.results = None
        self.lm_list = []
        self._last_timestamp_ms = 0
        self.selected_side = None
        if not os.path.exists(MODEL_FILE):
            raise FileNotFoundError(f"Pose model file not found: {MODEL_FILE}")
        base_options = python.BaseOptions(model_asset_path=MODEL_FILE)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=detection_confidence,
            min_pose_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.pose = vision.PoseLandmarker.create_from_options(options)

    def close(self):
        self.pose.close()

    def find_pose(self, image, timestamp_ms=None, allow_side_switch=True):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        if timestamp_ms is None:
            timestamp_ms = int(time.time() * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        self.results = self.pose.detect_for_video(mp_image, timestamp_ms)
        if self.results and self.results.pose_landmarks:
            landmarks = self.results.pose_landmarks[0]
            if allow_side_switch or self.selected_side is None:
                self.selected_side = self.select_side(landmarks)
        elif allow_side_switch:
            self.selected_side = None
        return image

    def find_position(self, image):
        self.lm_list = []
        if self.results and self.results.pose_landmarks:
            height, width = image.shape[:2]
            for landmark_id, landmark in enumerate(
                self.results.pose_landmarks[0]
            ):
                cx = landmark.x * width
                cy = landmark.y * height
                self.lm_list.append(
                    [landmark_id, cx, cy, landmark.visibility]
                )
        return self.lm_list

    def find_world_position(self):
        """
        idx -> (x, y, z, visibility) in metres from pose_world_landmarks.
        Returns {} when no pose is available.
        """
        world = {}
        if self.results and getattr(self.results, "pose_world_landmarks", None):
            for idx, landmark in enumerate(self.results.pose_world_landmarks[0]):
                world[idx] = (
                    landmark.x,
                    landmark.y,
                    landmark.z,
                    landmark.visibility,
                )
        return world

    def select_side(self, landmarks):
        left_score = self.side_quality_score(landmarks, LEFT_SIDE)
        right_score = self.side_quality_score(landmarks, RIGHT_SIDE)
        if self.selected_side is not None:
            current_score = self.side_quality_score(
                landmarks, self.selected_side
            )
            other_side = (
                RIGHT_SIDE
                if self.selected_side["name"] == "LEFT"
                else LEFT_SIDE
            )
            other_score = self.side_quality_score(landmarks, other_side)
            if (
                other_score > current_score + SIDE_SWITCH_MARGIN
                and other_score >= SIDE_LOCK_MIN_SCORE
            ):
                return other_side
            if current_score >= SIDE_LOCK_MIN_SCORE:
                return self.selected_side
        if left_score >= right_score and left_score >= SIDE_LOCK_MIN_SCORE:
            return LEFT_SIDE
        if right_score > left_score and right_score >= SIDE_LOCK_MIN_SCORE:
            return RIGHT_SIDE
        return LEFT_SIDE if left_score >= right_score else RIGHT_SIDE

    def side_quality_score(self, landmarks, side):
        score = 0.0
        for key in ("shoulder", "elbow", "wrist", "hip"):
            landmark_id = side[key]
            if landmark_id < len(landmarks):
                visibility = landmarks[landmark_id].visibility
                score += max(0.0, min(1.0, visibility))
        return score
# ── Math / gate helpers ───────────────────────────────────────────────────────
def ema_smooth_angle(previous_angle, new_angle, alpha):
    if previous_angle is None:
        return new_angle
    return alpha * new_angle + (1.0 - alpha) * previous_angle

class RollingMedian:
    def __init__(self, window_size):
        self._window = deque(maxlen=window_size)
        self._window_size = window_size

    def update(self, value):
        self._window.append(value)
        return statistics.median(self._window)

    def reset(self):
        self._window.clear()

def display_angle(angle_value):
    """Return the exact scoring angle rounded only for presentation."""
    if angle_value is None:
        return None
    return round(float(angle_value), 1)

def angle_from_xy(a, b, c):
    """Angle at vertex b formed by points a-b-c (degrees)."""
    ax, ay = a
    bx, by = b
    cx, cy = c
    v1 = (ax - bx, ay - by)
    v2 = (cx - bx, cy - by)
    len1 = math.hypot(*v1)
    len2 = math.hypot(*v2)
    if len1 < 1.0 or len2 < 1.0:
        return None
    cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (len1 * len2)))
    return math.degrees(math.acos(cos_a))

def angle_3d(a, b, c):
    """Angle at b formed by 3D points a-b-c (degrees), or None if degenerate."""
    v1 = (a[0] - b[0], a[1] - b[1], a[2] - b[2])
    v2 = (c[0] - b[0], c[1] - b[1], c[2] - b[2])
    n1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2 + v1[2] ** 2)
    n2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2 + v2[2] ** 2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cos_a = (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))

def front_arm_angles_3d(world, side, min_vis=None):
    """
    Front-view scoring angles from world landmarks.
    Raise = hip -> shoulder -> elbow; elbow = shoulder -> elbow -> wrist.
    """
    if min_vis is None:
        min_vis = VISIBILITY_THRESHOLD
    if not world:
        return None, None
    try:
        hip = world[side["hip"]]
        shoulder = world[side["shoulder"]]
        elbow = world[side["elbow"]]
        wrist = world[side["wrist"]]
    except KeyError:
        return None, None
    if min(hip[3], shoulder[3], elbow[3], wrist[3]) < min_vis:
        return None, None
    raise_deg = angle_3d(hip[:3], shoulder[:3], elbow[:3])
    elbow_deg = angle_3d(shoulder[:3], elbow[:3], wrist[:3])
    return raise_deg, elbow_deg

def front_wrist_flare(raw_L, raw_R):
    """
    Front-view wrist flare for both arms, in shoulder-widths (image XY).
      torso_cx  = (shoulder_L.x + shoulder_R.x) / 2
      width     = |shoulder_L.x - shoulder_R.x|
      flare_arm = max(0, |wrist.x - torso_cx| - |shoulder.x - torso_cx|) / width
    Returns (flare_L, flare_R), or (None, None) when width is degenerate.
    """
    lsx = raw_L["shoulder"][0]
    rsx = raw_R["shoulder"][0]
    width = abs(lsx - rsx)
    if width < 1.0:
        return None, None
    cx = 0.5 * (lsx + rsx)

    def one(raw):
        sx = raw["shoulder"][0]
        wx = raw["wrist"][0]
        return max(0.0, abs(wx - cx) - abs(sx - cx)) / width

    return one(raw_L), one(raw_R)

def max_rolling_gap_mean(gaps, window_size=TOP_CONFIRM_FRAMES):
    """
    Return the largest same-frame L/R raise-angle gap averaged across a
    short consecutive window. Using TOP_CONFIRM_FRAMES reuses an existing
    temporal confirmation setting instead of introducing a new tunable
    threshold. This rejects an isolated angle spike while still detecting
    a sustained uneven-arm trajectory.
    """
    values = [float(g) for g in gaps if g is not None]
    if not values:
        return 0.0
    window = max(1, int(window_size))
    if len(values) < window:
        return max(values)
    return max(
        sum(values[i : i + window]) / window
        for i in range(len(values) - window + 1)
    )

def debug_front_angles(
    frame_index,
    raise_2d_L,
    raise_2d_R,
    elbow_2d_L,
    elbow_2d_R,
    raise_3d_L,
    raise_3d_R,
    elbow_3d_L,
    elbow_3d_R,
):
    def fmt(value):
        return "  n/a" if value is None else f"{value:6.1f}"

    print(
        f"[FRONT ANGLES] f={frame_index:5d} | raise 2D L{fmt(raise_2d_L)} R{fmt(raise_2d_R)}"
        f" | 3D L{fmt(raise_3d_L)} R{fmt(raise_3d_R)}"
        f" | elbow 2D L{fmt(elbow_2d_L)} R{fmt(elbow_2d_R)}"
        f" | 3D L{fmt(elbow_3d_L)} R{fmt(elbow_3d_R)}"
    )

def arm_landmarks_ok(shoulder, elbow, wrist):
    if shoulder is None or elbow is None or wrist is None:
        return False
    upper = math.hypot(shoulder[0] - elbow[0], shoulder[1] - elbow[1])
    forearm = math.hypot(elbow[0] - wrist[0], elbow[1] - wrist[1])
    if upper < 1.0 or forearm < 1.0:
        return False
    if forearm < FOREARM_MIN_RATIO * upper:
        return False
    sx, sy = shoulder
    ex, ey = elbow
    wx, wy = wrist
    chord_x = wx - sx
    chord_y = wy - sy
    chord_len = math.hypot(chord_x, chord_y)
    if chord_len < 1.0:
        return False
    dist = abs(chord_x * (sy - ey) - chord_y * (sx - ex)) / chord_len
    if dist > ARM_MAX_LINE_DEV * upper:
        return False
    return True

def side_raise_points_with_vis(lm_list, side):
    """Return {key: (x, y, visibility)} for raise joints, or None if incomplete."""
    points = {}
    for key in RAISE_JOINT_KEYS:
        idx = side[key]
        if idx >= len(lm_list):
            return None
        _, x, y, visibility = lm_list[idx]
        points[key] = (float(x), float(y), float(visibility))
    return points

class RaiseAngleSmoother:   
    """
    Stabilize raise/elbow ANGLES only (median + EMA + jump-cap).
    Landmark XY is raw MediaPipe with brief visibility-hold - no position EMA
    (avoids skeleton lag during the raise, same as good_morning).
    """
    def __init__(self):
        self.landmark_state = None
        self.raise_median = RollingMedian(MEDIAN_WINDOW_SIZE)
        self.elbow_median = RollingMedian(MEDIAN_WINDOW_SIZE)
        self.prev_raise_accepted = None
        self.prev_elbow_accepted = None
        self.prev_raise_ema = None
        self.prev_elbow_ema = None

    def reset(self):
        self.landmark_state = None
        self.raise_median.reset()
        self.elbow_median.reset()
        self.prev_raise_accepted = None
        self.prev_elbow_accepted = None
        self.prev_raise_ema = None
        self.prev_elbow_ema = None

    def _cap_jump(self, previous, angle):
        if previous is None or angle is None:
            return angle
        delta = angle - previous
        if abs(delta) > MAX_ANGLE_JUMP_PER_FRAME_DEG:
            return previous + math.copysign(MAX_ANGLE_JUMP_PER_FRAME_DEG, delta)
        return angle

    def _apply_visibility_hold(self, raw_points_with_vis):
        previous_state = self.landmark_state or {}
        updated_state = {}
        for key in RAISE_JOINT_KEYS:
            x, y, visibility = raw_points_with_vis[key]
            prev_accepted = previous_state.get(key)
            if visibility < LANDMARK_HOLD_VISIBILITY and prev_accepted is not None:
                updated_state[key] = prev_accepted
            else:
                updated_state[key] = (float(x), float(y))
        self.landmark_state = updated_state
        return updated_state

    def update(self, raw_points_with_vis):
        held = self._apply_visibility_hold(raw_points_with_vis)
        raise_raw = angle_from_xy(held["hip"], held["shoulder"], held["wrist"])
        elbow_raw = angle_from_xy(
            held["shoulder"], held["elbow"], held["wrist"]
        )
        if raise_raw is None or elbow_raw is None:
            return None, None
        raise_raw = self._cap_jump(self.prev_raise_accepted, raise_raw)
        elbow_raw = self._cap_jump(self.prev_elbow_accepted, elbow_raw)
        self.prev_raise_accepted = raise_raw
        self.prev_elbow_accepted = elbow_raw
        raise_med = self.raise_median.update(raise_raw)
        elbow_med = self.elbow_median.update(elbow_raw)
        self.prev_raise_ema = ema_smooth_angle(
            self.prev_raise_ema, raise_med, ANGLE_SMOOTHING_ALPHA
        )
        self.prev_elbow_ema = ema_smooth_angle(
            self.prev_elbow_ema, elbow_med, ANGLE_SMOOTHING_ALPHA
        )
        return self.prev_raise_ema, self.prev_elbow_ema


class FrontAngleSmoother:
    """Front-only median-3 + EMA(0.5) on precomputed 3D angles (~2 analysis frames lag)."""

    def __init__(self):
        self.raise_win = deque(maxlen=FRONT_MEDIAN_WINDOW)
        self.elbow_win = deque(maxlen=FRONT_MEDIAN_WINDOW)
        self.prev_raise = None
        self.prev_elbow = None
        self.raise_ema = None
        self.elbow_ema = None

    def reset(self):
        self.raise_win.clear()
        self.elbow_win.clear()
        self.prev_raise = None
        self.prev_elbow = None
        self.raise_ema = None
        self.elbow_ema = None

    @staticmethod
    def _cap(prev, value):
        if prev is None or value is None:
            return value
        delta = value - prev
        if abs(delta) > FRONT_MAX_JUMP_DEG:
            return prev + math.copysign(FRONT_MAX_JUMP_DEG, delta)
        return value

    def update(self, raise_raw, elbow_raw):
        if raise_raw is None or elbow_raw is None:
            return self.raise_ema, self.elbow_ema
        raise_raw = self._cap(self.prev_raise, float(raise_raw))
        elbow_raw = self._cap(self.prev_elbow, float(elbow_raw))
        self.prev_raise = raise_raw
        self.prev_elbow = elbow_raw
        self.raise_win.append(raise_raw)
        self.elbow_win.append(elbow_raw)
        raise_med = statistics.median(self.raise_win)
        elbow_med = statistics.median(self.elbow_win)
        self.raise_ema = ema_smooth_angle(
            self.raise_ema, raise_med, FRONT_EMA_ALPHA
        )
        self.elbow_ema = ema_smooth_angle(
            self.elbow_ema, elbow_med, FRONT_EMA_ALPHA
        )
        return self.raise_ema, self.elbow_ema


def check_position_gate(lm_list, side):
    missing = []
    for key in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        idx = side[key]
        visibility = lm_list[idx][3] if idx < len(lm_list) else 0.0
        if visibility <= VISIBILITY_THRESHOLD:
            missing.append(f'{side["name"].title()} {LANDMARK_LABELS[key]}')
    return len(missing) == 0, missing

def check_front_position_gate(lm_list):
    """Both arms + legs must be visible for front bilateral raises."""
    left_ok, left_missing = check_position_gate(lm_list, LEFT_SIDE)
    right_ok, right_missing = check_position_gate(lm_list, RIGHT_SIDE)
    missing = left_missing + right_missing
    return left_ok and right_ok, missing

def setup_pose_ok(raise_angle):
    """Soft start: arms roughly down (not a long abs-style hold)."""
    return raise_angle is not None and raise_angle <= RAISE_LEAVE_DOWN

def front_setup_pose_ok(raise_L, raise_R):
    """Front soft start: both arms roughly down."""
    return (
        raise_L is not None
        and raise_R is not None
        and raise_L <= FRONT_RAISE_LEAVE_DOWN
        and raise_R <= FRONT_RAISE_LEAVE_DOWN
    )

def skeleton_draw_ok(phase, raise_angle, arm_ok):
    """Draw eligibility from exercise state only."""
    if phase in ("DOWN", "UP"):
        return True
    return bool(arm_ok) and setup_pose_ok(raise_angle)

def current_skeleton_visibility_ok(lm_list, side):
    """Drawing-only gate: never draw a full side skeleton from occluded landmarks."""
    if not lm_list:
        return False
    for key in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        idx = side[key]
        if idx >= len(lm_list) or lm_list[idx][3] <= VISIBILITY_THRESHOLD:
            return False
    return True

def current_front_skeleton_visibility_ok(lm_list):
    """Drawing-only gate: both sides must currently be visible before drawing."""
    return (
        current_skeleton_visibility_ok(lm_list, LEFT_SIDE)
        and current_skeleton_visibility_ok(lm_list, RIGHT_SIDE)
    )

def front_skeleton_draw_ok(phase, raise_L, raise_R, arm_ok_L, arm_ok_R):
    if phase in ("DOWN", "UP"):
        return True
    return bool(arm_ok_L and arm_ok_R) and front_setup_pose_ok(raise_L, raise_R)

def midpoint(a, b):
    return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)

def view_points_from_results(results, width, height):
    """Build detect_view points (x, y, z, visibility) from PoseLandmarker results."""
    if not results or not results.pose_landmarks:
        return None
    landmarks = results.pose_landmarks[0]
    index_map = {
        "nose": NOSE_IDX,
        "left_shoulder": LEFT_SIDE["shoulder"],
        "right_shoulder": RIGHT_SIDE["shoulder"],
        "left_hip": LEFT_SIDE["hip"],
        "right_hip": RIGHT_SIDE["hip"],
    }
    points = {}
    for name, idx in index_map.items():
        if idx >= len(landmarks):
            continue
        lm = landmarks[idx]
        if lm.visibility > VIEW_DETECT_VISIBILITY_THRESHOLD:
            points[name] = (
                lm.x * width,
                lm.y * height,
                lm.z,
                lm.visibility,
            )
    return points

def detect_view(points):
    """
    Classify camera as side / front / three_quarter (bicep_curl signals).
    Side wins on any strong side signal so ambiguous width does not flip side video.
    """
    if not points:
        return "unknown", 0.0
    required = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
    if not all(k in points for k in required):
        return "unknown", 0.0

    left_shoulder = points["left_shoulder"]
    right_shoulder = points["right_shoulder"]
    left_hip = points["left_hip"]
    right_hip = points["right_hip"]

    shoulder_width_px = abs(left_shoulder[0] - right_shoulder[0])
    hip_width_px = abs(left_hip[0] - right_hip[0])

    shoulder_center = midpoint(left_shoulder, right_shoulder)
    hip_center = midpoint(left_hip, right_hip)

    torso_height_px = abs(shoulder_center[1] - hip_center[1])
    width_ratio = shoulder_width_px / (torso_height_px + 1e-9)
    hip_width_ratio = hip_width_px / (shoulder_width_px + 1e-9)

    shoulder_z_diff = abs(left_shoulder[2] - right_shoulder[2])
    hip_z_diff = abs(left_hip[2] - right_hip[2])
    avg_z_diff = (shoulder_z_diff + hip_z_diff) / 2.0

    nose = points.get("nose")
    nose_side_offset = 0.0
    if nose is not None:
        min_sh_x = min(left_shoulder[0], right_shoulder[0])
        max_sh_x = max(left_shoulder[0], right_shoulder[0])
        if nose[0] < min_sh_x:
            nose_side_offset = min_sh_x - nose[0]
        elif nose[0] > max_sh_x:
            nose_side_offset = nose[0] - max_sh_x

    nose_outside_shoulders_ratio = nose_side_offset / (shoulder_width_px + 1e-9)
    side_head_signal = nose_outside_shoulders_ratio > 0.18
    side_depth_signal = avg_z_diff >= FRONT_DEPTH_MAX_Z_DIFF

    strong_side = (
        side_head_signal
        or width_ratio <= SIDE_VIEW_MAX_SHOULDER_WIDTH_RATIO
        or hip_width_ratio <= 0.25
        or side_depth_signal
    )
    strong_front = (
        width_ratio >= FRONT_VIEW_MIN_SHOULDER_WIDTH_RATIO
        and hip_width_ratio >= 0.35
        and not side_head_signal
        and not side_depth_signal
    )

    if strong_side:
        return "side", width_ratio
    if strong_front:
        return "front", width_ratio
    return "three_quarter", width_ratio


class StableViewTracker:
    """
    Track FRONT/SIDE continuously, but defer an actual pipeline switch until
    the current repetition is safely finished.

    A candidate view must persist for VIEW_SWITCH_AFTER_FRAMES analysis frames.
    Once confirmed, it becomes pending. The main loop commits that pending view
    only while phase is UNARMED/DOWN, so a rep that began in one view can finish
    and be scored entirely by that same view. Side/front attempt metrics are
    therefore never mixed and a completed rep cannot be re-scored by the new
    view.
    """
    def __init__(
        self,
        lock_after=VIEW_LOCK_AFTER_FRAMES,
        switch_after=VIEW_SWITCH_AFTER_FRAMES,
    ):
        self.lock_after = max(1, int(lock_after))
        self.switch_after = max(1, int(switch_after))
        self.current_view = "unknown"
        self.candidate_view = "unknown"
        self.candidate_count = 0
        self.pending_view = None

    @property
    def locked_view(self):
        # Compatibility with the existing main loop.
        return None if self.current_view == "unknown" else self.current_view

    def update(self, detected_view):
        if detected_view not in ("front", "side"):
            # Keep the stable view during brief 3/4/occlusion frames.
            return self.current_view

        # Initial lock.
        if self.current_view == "unknown":
            if detected_view == self.candidate_view:
                self.candidate_count += 1
            else:
                self.candidate_view = detected_view
                self.candidate_count = 1

            if self.candidate_count >= self.lock_after:
                self.current_view = detected_view
                self.candidate_view = "unknown"
                self.candidate_count = 0
            return self.current_view

        # The confirmed active view remains authoritative while a candidate
        # switch is waiting to be committed at a rep boundary.
        if detected_view == self.current_view:
            self.candidate_view = "unknown"
            self.candidate_count = 0
            # A return to the active view cancels an uncommitted switch.
            self.pending_view = None
            return self.current_view

        if detected_view == self.candidate_view:
            self.candidate_count += 1
        else:
            self.candidate_view = detected_view
            self.candidate_count = 1

        if self.candidate_count >= self.switch_after:
            self.pending_view = detected_view

        return self.current_view

    def commit_pending(self):
        """Commit a confirmed view switch at a safe rep boundary."""
        if self.pending_view in ("front", "side"):
            self.current_view = self.pending_view
            self.pending_view = None
            self.candidate_view = "unknown"
            self.candidate_count = 0
        return self.current_view

def other_side(side):
    return RIGHT_SIDE if side["name"] == "LEFT" else LEFT_SIDE

def signed_spine_lean_deg(hip_xy, shoulder_xy):
    """
    Signed lean of hip->shoulder from image vertical (degrees).
    Positive: shoulder to the right of hip; negative: to the left.
    """
    hx, hy = hip_xy
    sx, sy = shoulder_xy
    return math.degrees(math.atan2(sx - hx, hy - sy))

def torso_facing(lm_list, side):
    """
    Side-view facing from nose vs locked shoulder.
    Returns 'left', 'right', or None when landmarks are not trusted.
    """
    sh_idx = side["shoulder"]
    if (
        NOSE_IDX >= len(lm_list)
        or sh_idx >= len(lm_list)
        or lm_list[NOSE_IDX][3] < VISIBILITY_THRESHOLD
        or lm_list[sh_idx][3] < VISIBILITY_THRESHOLD
    ):
        return None
    nose_x = lm_list[NOSE_IDX][1]
    shoulder_x = lm_list[sh_idx][1]
    return "right" if nose_x > shoulder_x else "left"

def torso_lean_direction(signed_lean, facing):
    """Map signed lean + facing to 'forward', 'backward', or None."""
    if facing is None or signed_lean is None:
        return None
    if facing == "right":
        return "forward" if signed_lean > 0 else "backward"
    if facing == "left":
        return "forward" if signed_lean < 0 else "backward"
    return None

def read_torso_lean(lm_list, side):
    """
    Returns (signed_lean, mag, direction, facing) or (None, None, None, None)
    when hip/shoulder/facing are not reliable enough for torso scoring.
    """
    sh_idx = side["shoulder"]
    hip_idx = side["hip"]
    if (
        sh_idx >= len(lm_list)
        or hip_idx >= len(lm_list)
        or lm_list[sh_idx][3] < VISIBILITY_THRESHOLD
        or lm_list[hip_idx][3] < VISIBILITY_THRESHOLD
    ):
        return None, None, None, None
    facing = torso_facing(lm_list, side)
    if facing is None:
        return None, None, None, None
    _, sx, sy, _ = lm_list[sh_idx]
    _, hx, hy, _ = lm_list[hip_idx]
    signed = signed_spine_lean_deg((hx, hy), (sx, sy))
    direction = torso_lean_direction(signed, facing)
    if direction is None:
        return None, None, None, None
    return signed, abs(signed), direction, facing

def init_torso_tracking(attempt, signed_lean, direction=None, facing=None):
    """Seed lean min/max/baseline at DOWN->UP; clear torso fault latches."""
    attempt["torso_lean_back"] = False
    attempt["torso_lean_forward"] = False
    attempt["torso_swinging"] = False
    attempt["lean_back_confirm"] = 0
    attempt["lean_forward_confirm"] = 0
    if signed_lean is None:
        attempt["lean_at_down"] = None
        attempt["lean_at_down_direction"] = None
        attempt["lean_facing"] = None
        attempt["lean_min"] = None
        attempt["lean_max"] = None
        return
    attempt["lean_at_down"] = signed_lean
    attempt["lean_at_down_direction"] = direction
    attempt["lean_facing"] = facing
    attempt["lean_min"] = signed_lean
    attempt["lean_max"] = signed_lean

def update_torso_tracking(attempt, signed_lean, mag, direction, raise_angle=None):
    """Update lean min/max; latch F/B from absolute lean vs vertical.
    Skips updates until raise_angle >= TORSO_ACTIVE_RAISE_MIN when provided.
    """
    if signed_lean is None:
        return
    if raise_angle is not None and raise_angle < TORSO_ACTIVE_RAISE_MIN:
        return
    if attempt["lean_min"] is None or signed_lean < attempt["lean_min"]:
        attempt["lean_min"] = signed_lean
    if attempt["lean_max"] is None or signed_lean > attempt["lean_max"]:
        attempt["lean_max"] = signed_lean
    if direction == "backward" and mag is not None and mag >= TORSO_BACK_MAX:
        attempt["lean_back_confirm"] += 1
        if attempt["lean_back_confirm"] >= TORSO_LEAN_CONFIRM_FRAMES:
            attempt["torso_lean_back"] = True
    else:
        attempt["lean_back_confirm"] = 0
    if direction == "forward" and mag is not None and mag >= TORSO_FORWARD_MAX:
        attempt["lean_forward_confirm"] += 1
        if attempt["lean_forward_confirm"] >= TORSO_LEAN_CONFIRM_FRAMES:
            attempt["torso_lean_forward"] = True
    else:
        attempt["lean_forward_confirm"] = 0

def lean_excursion(attempt):
    """Signed lean range during UP (lean_max - lean_min), or None."""
    lean_min = attempt.get("lean_min")
    lean_max = attempt.get("lean_max")
    if lean_min is None or lean_max is None:
        return None
    return float(lean_max) - float(lean_min)

def finalize_torso_swing(attempt):
    """Latch swing when lean excursion during UP >= TORSO_SWING_MAX."""
    exc = lean_excursion(attempt)
    if exc is not None and exc >= TORSO_SWING_MAX:
        attempt["torso_swinging"] = True

def lean_forward_comp(signed, facing):
    """Forward magnitude of a signed lean relative to vertical."""
    if signed is None or facing is None:
        return None
    if facing == "right":
        return max(0.0, float(signed))
    if facing == "left":
        return max(0.0, float(-signed))
    return None

def lean_back_comp(signed, facing):
    """Backward magnitude of a signed lean relative to vertical."""
    if signed is None or facing is None:
        return None
    if facing == "right":
        return max(0.0, float(-signed))
    if facing == "left":
        return max(0.0, float(signed))
    return None

def signed_to_forward_back_mags(lean_min, lean_max, facing):
    """
    Peak magnitudes on forward and back sides of vertical during UP.
    Facing right: forward = +signed; facing left: forward = -signed.
    """
    if lean_min is None or lean_max is None or facing is None:
        return None, None
    if facing == "right":
        forward_peak = max(0.0, float(lean_max))
        back_peak = max(0.0, float(-lean_min))
    elif facing == "left":
        forward_peak = max(0.0, float(-lean_min))
        back_peak = max(0.0, float(lean_max))
    else:
        return None, None
    return forward_peak, back_peak

def held_in_direction(lean_min, lean_max, facing, direction, threshold):
    """True if both lean extremes stay past threshold on that side."""
    if lean_min is None or lean_max is None or facing is None:
        return False
    if facing == "right":
        if direction == "backward":
            return lean_max <= -threshold and lean_min <= -threshold
        if direction == "forward":
            return lean_min >= threshold and lean_max >= threshold
    elif facing == "left":
        if direction == "backward":
            return lean_min >= threshold and lean_max >= threshold
        if direction == "forward":
            return lean_max <= -threshold and lean_min <= -threshold
    return False

def _setup_posture_lean(attempt, abs_forward, abs_back, facing):
    """
    One-sided leave-down posture vs vertical when opposite side is small.
    Returns 'forward', 'back', or None.
    """
    lean_at_down = attempt.get("lean_at_down")
    if lean_at_down is None or facing is None:
        return None
    if abs_forward is None or abs_back is None:
        return None
    setup_fwd = lean_forward_comp(lean_at_down, facing)
    setup_back = lean_back_comp(lean_at_down, facing)
    if setup_fwd is None or setup_back is None:
        return None
    if (
        setup_fwd >= SETUP_LEAN_MIN
        and abs_forward >= setup_fwd - 1.0
        and abs_back < TORSO_SWING_MAX
    ):
        return "forward"
    if (
        setup_back >= SETUP_LEAN_MIN
        and abs_back >= setup_back - 1.0
        and abs_forward < TORSO_SWING_MAX
    ):
        return "back"
    return None

def resolve_torso_fault(attempt):
    """
    At most one torso fault:
    1) held lean forward/back at TORSO_*_MAX -> static lean
    2) lean excursion during UP >= TORSO_SWING_MAX (or swing latch) -> swinging
    3) absolute peak >= lean max or live latch -> lean F/B
    4) setup posture (SETUP_LEAN_MIN) -> lean F/B
    """
    lean_min = attempt.get("lean_min")
    lean_max = attempt.get("lean_max")
    facing = attempt.get("lean_facing")
    abs_forward, abs_back = signed_to_forward_back_mags(
        lean_min, lean_max, facing
    )
    if held_in_direction(
        lean_min, lean_max, facing, "forward", TORSO_FORWARD_MAX
    ):
        return "Torso leaning forward"
    if held_in_direction(
        lean_min, lean_max, facing, "backward", TORSO_BACK_MAX
    ):
        return "Torso leaning back"
    exc = lean_excursion(attempt)
    if exc is not None and exc >= TORSO_SWING_MAX:
        return "Torso swinging"
    if attempt.get("torso_swinging"):
        return "Torso swinging"
    if abs_forward is not None and abs_forward >= TORSO_FORWARD_MAX:
        return "Torso leaning forward"
    if attempt.get("torso_lean_forward"):
        return "Torso leaning forward"
    setup = _setup_posture_lean(attempt, abs_forward, abs_back, facing)
    if setup == "forward":
        return "Torso leaning forward"
    if abs_back is not None and abs_back >= TORSO_BACK_MAX:
        return "Torso leaning back"
    if attempt.get("torso_lean_back"):
        return "Torso leaning back"
    if setup == "back":
        return "Torso leaning back"
    return None

def far_arm_lift(lm_list, far_side):
    """
    Hip-free far-arm lift proxy (y grows downward).
    Prefer shoulder->wrist; fall back to shoulder->elbow when wrist is occluded.
    Shoulder uses FAR_SHOULDER_VISIBILITY; wrist/elbow use softer FAR_DISTAL_VISIBILITY.
    """
    sh_idx = far_side["shoulder"]
    if sh_idx >= len(lm_list) or lm_list[sh_idx][3] < FAR_SHOULDER_VISIBILITY:
        return None
    _, _sx, sy, _ = lm_list[sh_idx]
    wr_idx = far_side["wrist"]
    if wr_idx < len(lm_list) and lm_list[wr_idx][3] >= FAR_DISTAL_VISIBILITY:
        _, _wx, wy, _ = lm_list[wr_idx]
        return float(sy - wy)
    el_idx = far_side["elbow"]
    if el_idx < len(lm_list) and lm_list[el_idx][3] >= FAR_DISTAL_VISIBILITY:
        _, _ex, ey, _ = lm_list[el_idx]
        return float(sy - ey)
    return None

def primary_upper_arm_px(lm_list, side):
    sh_idx = side["shoulder"]
    el_idx = side["elbow"]
    if sh_idx >= len(lm_list) or el_idx >= len(lm_list):
        return 1.0
    _, sx, sy, _ = lm_list[sh_idx]
    _, ex, ey, _ = lm_list[el_idx]
    length = math.hypot(sx - ex, sy - ey)
    return length if length >= 1.0 else 1.0

def evaluate_far_arm_static(far_lifts, primary_upper_arm_len):
    """
    Returns True if far arm looks STATIC during the UP window,
    False if MOVED, None if INSUFFICIENT_DATA.
    """
    if len(far_lifts) < FAR_MIN_SAMPLES:
        return None
    far_range = max(far_lifts) - min(far_lifts)
    norm = far_range / max(float(primary_upper_arm_len), 1.0)
    return norm < FAR_STATIC_NORM

# ── UI helpers ────────────────────────────────────────────────────────────────
def _text_width(text, scale, thick):
    return cv2.getTextSize(str(text), cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]

def put_text(image, text, org, scale, color, thick=2):
    x, y = int(org[0]), int(org[1])
    text = str(text)
    cv2.putText(
        image, text, (x + 1, y + 1),
        cv2.FONT_HERSHEY_SIMPLEX, scale, COLOR_TEXT_SHADOW, thick + 1, cv2.LINE_AA,
    )
    cv2.putText(
        image, text, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA,
    )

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
    scale = max(0.81, 1.08 * S)
    thick = max(2, int(4 * S))
    px, py = int(27 * S), int(20 * S)
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    w = tw + px * 2
    h = th + py * 2
    x = 15 if anchor == "top_left" else iw - w - 15
    y = 15
    blend_box(image, x, y, w, h, alpha=0.62)
    put_text(image, title, (x + px, y + py + th), scale, COLOR_TEXT, thick)

def draw_position_gate_overlay(image, missing_parts, has_any_person):
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 900.0
    scale = max(0.68, 0.88 * S)
    thick = max(2, int(3 * S))
    line_height = int(51 * S)
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (iw, ih), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.35, image, 0.65, 0, image)
    title = "POSITION YOURSELF CORRECTLY"
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale * 1.1, thick + 1)
    ty = int(ih * 0.18)
    put_text(image, title, (iw // 2 - tw // 2, ty), scale * 1.1, COLOR_WARN, thick + 1)
    if has_any_person:
        instruction = "Stand side-on with dumbbells at your sides."
    else:
        instruction = "Step into the frame so the camera can see you."
    (iw2, _), _ = cv2.getTextSize(instruction, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    put_text(
        image, instruction, (iw // 2 - iw2 // 2, ty + line_height), scale, COLOR_TEXT, thick
    )
    if missing_parts:
        oy = ty + line_height * 2 + int(10 * S)
        heading = "MISSING FROM FRAME:"
        (hw, _), _ = cv2.getTextSize(heading, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.85, thick)
        put_text(image, heading, (iw // 2 - hw // 2, oy), scale * 0.85, COLOR_WARN, thick)
        oy += line_height
        for part in missing_parts:
            bullet = f"  X  {part}"
            (bw, _), _ = cv2.getTextSize(bullet, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.80, thick)
            put_text(image, bullet, (iw // 2 - bw // 2, oy), scale * 0.80, COLOR_BAD, thick)
            oy += int(line_height * 0.9)
    pulse = int(abs(math.sin(time.time() * 2.5)) * 3) + 1
    cv2.rectangle(image, (pulse, pulse), (iw - pulse, ih - pulse), COLOR_WARN, pulse + 1, cv2.LINE_AA)

def draw_raise_skeleton(image, lm_list, side, color, smoothed_overrides=None):
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 800.0
    line_thickness = max(4, int(7 * S))
    joint_radius = max(8, int(12 * S))
    elbow_radius = max(12, int(18 * S))
    outline = max(2, int(3 * S))
    overrides = smoothed_overrides or {}
    points = {}
    for key in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        idx = side[key]
        if idx >= len(lm_list):
            points[key] = (0, 0, 0.0)
            continue
        _, x, y, visibility = lm_list[idx]
        if key in overrides and overrides[key] is not None:
            ox, oy = overrides[key]
            points[key] = (
                int(round(ox)),
                int(round(oy)),
                max(visibility, VISIBILITY_THRESHOLD + 0.01),
            )
        else:
            points[key] = (int(round(x)), int(round(y)), visibility)
    connections = [
        ("shoulder", "elbow"),
        ("elbow", "wrist"),
        ("shoulder", "hip"),
        ("hip", "knee"),
        ("knee", "ankle"),
    ]
    for a, b in connections:
        xa, ya, va = points[a]
        xb, yb, vb = points[b]
        if va > VISIBILITY_THRESHOLD and vb > VISIBILITY_THRESHOLD:
            cv2.line(image, (xa, ya), (xb, yb), color, line_thickness, cv2.LINE_AA)
    for key in ("shoulder", "wrist", "hip", "knee", "ankle"):
        x, y, v = points[key]
        if v > VISIBILITY_THRESHOLD:
            cv2.circle(image, (x, y), joint_radius, color, -1, cv2.LINE_AA)
            cv2.circle(image, (x, y), joint_radius, (20, 20, 20), outline, cv2.LINE_AA)
    ex, ey, ev = points["elbow"]
    if ev > VISIBILITY_THRESHOLD:
        cv2.circle(image, (ex, ey), elbow_radius, color, -1, cv2.LINE_AA)
        cv2.circle(image, (ex, ey), elbow_radius, (20, 20, 20), outline, cv2.LINE_AA)
    return points

def draw_front_raise_skeleton(image, lm_list, color):
    """Draw both arms for front bilateral view."""
    left_pts = draw_raise_skeleton(image, lm_list, LEFT_SIDE, color, None)
    right_pts = draw_raise_skeleton(image, lm_list, RIGHT_SIDE, color, None)
    return {"left": left_pts, "right": right_pts}

def ui_card_scale(image):
    """Scale metric cards from the image width so webcam/video match proportionally."""
    _ih, iw = image.shape[:2]
    return max(0.50, min(1.50, float(iw) / 1920.0))


def draw_angle_card(image, x, y, label, value, accent):
    """Shared compact metric card used identically by webcam and processed video."""
    ih, iw = image.shape[:2]
    S = ui_card_scale(image)
    card_w = max(132, int(round(270 * S)))
    card_h = max(42, int(round(58 * S)))
    x = max(8, min(int(x), iw - card_w - 8))
    y = max(8, min(int(y), ih - card_h - 8))

    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x + card_w, y + card_h), UI_PANEL, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, UI_ANGLE_ALPHA, image, 1.0 - UI_ANGLE_ALPHA, 0, image)
    cv2.rectangle(image, (x, y), (x + card_w, y + card_h), UI_PANEL_BORDER, 1, cv2.LINE_AA)

    strip_w = max(3, int(round(5 * S)))
    cv2.rectangle(image, (x, y), (x + strip_w, y + card_h), accent, -1, cv2.LINE_AA)

    label_scale = max(0.34, 0.48 * S)
    value_scale = max(0.46, 0.70 * S)
    label_thick = max(1, int(round(2 * S)))
    value_thick = max(2, int(round(3 * S)))
    pad_x = max(8, int(round(12 * S)))

    put_text(
        image, str(label),
        (x + pad_x, y + int(round(22 * S))),
        label_scale, UI_PANEL_LABEL, label_thick
    )

    value_text = "--" if value is None else f"{float(value):.1f}°"
    (vw, _), _ = cv2.getTextSize(
        value_text, cv2.FONT_HERSHEY_SIMPLEX, value_scale, value_thick
    )
    put_text(
        image, value_text,
        (x + card_w - vw - pad_x, y + int(round(45 * S))),
        value_scale, UI_PANEL_TEXT, value_thick
    )


def draw_front_angle_panel(image, raise_L, elbow_L, raise_R, elbow_R):
    """Front view: four metric cards with the same proportional layout at any resolution."""
    S = ui_card_scale(image)
    card_h = max(42, int(round(58 * S)))
    gap = max(6, int(round(9 * S)))
    card_w = max(132, int(round(270 * S)))
    margin = max(8, int(round(20 * S)))
    x = image.shape[1] - card_w - margin
    start_y = max(8, int(round(88 * S)))
    cards = [
        ("Raise Angle (L)", raise_L, SKL_BLUE),
        ("Elbow Angle (L)", elbow_L, SKL_GREEN),
        ("Raise Angle (R)", raise_R, SKL_BLUE),
        ("Elbow Angle (R)", elbow_R, SKL_GREEN),
    ]
    for i, (label, value, accent) in enumerate(cards):
        draw_angle_card(image, x, start_y + i * (card_h + gap), label, value, accent)


def draw_side_angle_panel(image, raise_angle, elbow_angle):
    """Side view: raise + elbow cards using the exact same geometry/palette as front view."""
    S = ui_card_scale(image)
    card_h = max(42, int(round(58 * S)))
    gap = max(6, int(round(9 * S)))
    card_w = max(132, int(round(270 * S)))
    margin = max(8, int(round(20 * S)))
    x = image.shape[1] - card_w - margin
    y = max(8, int(round(88 * S)))
    draw_angle_card(image, x, y, "Raise Angle", raise_angle, SKL_BLUE)
    draw_angle_card(image, x, y + card_h + gap, "Elbow Angle", elbow_angle, SKL_GREEN)


def draw_bottom_status_bar(
    image,
    valid_count,
    invalid_count,
    live_label,
    live_color,
    last_rep_quality,
    last_rep_detail,
    tip_text,
):
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 1100.0
    bar_h = max(108, int(146 * S))
    y = ih - bar_h
    overlay = image.copy()
    cv2.rectangle(overlay, (0, y), (iw, ih), UI_BOTTOM_PANEL, -1)
    cv2.addWeighted(overlay, UI_BOTTOM_ALPHA, image, 1.0 - UI_BOTTOM_ALPHA, 0, image)
    scale_big = max(0.57, 0.76 * S)
    scale_mid = max(0.49, 0.62 * S)
    scale_small = max(0.41, 0.51 * S)
    thick = max(2, int(3 * S))
    row1_y = y + int(bar_h * 0.33)
    row2_y = y + int(bar_h * 0.63)
    row3_y = y + int(bar_h * 0.90)
    (lw, _), _ = cv2.getTextSize(live_label, cv2.FONT_HERSHEY_SIMPLEX, scale_big, thick + 1)
    put_text(image, live_label, (iw // 2 - lw // 2, row1_y), scale_big, live_color, thick + 1)
    rep_parts = [
        (f"Valid: {valid_count}", UI_BOTTOM_TEXT),
        ("  |", UI_BOTTOM_MUTED),
        (f"  Invalid: {invalid_count}", UI_BOTTOM_TEXT),
    ]
    if last_rep_quality == "VALID":
        rep_parts.append(("   ✓ Last Rep: GOOD", SKL_GREEN))
    elif last_rep_quality == "BAD":
        rep_parts.append(("   ✗ Last Rep: BAD", SKL_RED))
    total_w = sum(_text_width(t, scale_mid, thick) for t, _ in rep_parts)
    rx = iw // 2 - total_w // 2
    for text, color in rep_parts:
        put_text(image, text, (rx, row2_y), scale_mid, color, thick)
        rx += _text_width(text, scale_mid, thick)
    if last_rep_quality in ("VALID", "BAD") and last_rep_detail:
        prefix = "REASON:"
        body = last_rep_detail
        reason_color = SKL_GREEN if last_rep_quality == "VALID" else SKL_RED
        body_color = reason_color
        prefix_color = reason_color
    else:
        prefix = "TIP:"
        body = tip_text
        body_color = UI_BOTTOM_TEXT
        prefix_color = UI_BOTTOM_MUTED
    prefix_w = _text_width(prefix, scale_small, thick)
    max_tip_w = iw - prefix_w - int(80 * S)
    tip_str = fit_text_to_width(body, max_tip_w, scale_small, thick)
    total_tip_w = prefix_w + int(10 * S) + _text_width(tip_str, scale_small, thick)
    tx = iw // 2 - total_tip_w // 2
    put_text(image, prefix, (tx, row3_y), scale_small, prefix_color, thick)
    put_text(
        image,
        tip_str,
        (tx + prefix_w + int(10 * S), row3_y),
        scale_small,
        body_color,
        thick,
    )

def get_skeleton_color(
    phase,
    reached_top,
    bad_flash_frames,
    elbow_bent_live=False,
    alternating_warning=False,
):
    if bad_flash_frames > 0:
        return SKL_RED
    # DOWN / UNARMED: blue immediately (elbow/alternating yellow are UP-only).
    if phase in ("DOWN", "UNARMED"):
        return SKL_BLUE
    # UP: alternating / elbow / height feedback.
    if alternating_warning:
        return SKL_YELLOW
    if elbow_bent_live:
        return SKL_YELLOW
    if reached_top:
        return SKL_GREEN
    return SKL_YELLOW

def tip_for_state(
    phase, raise_angle, elbow_angle, setup_ready, alternating_warning=False
):
    if alternating_warning:
        return "Raise both arms together for side view."
    if not setup_ready and phase == "UNARMED":
        return "Lower the dumbbells to your sides to start."
    if elbow_angle is not None and elbow_angle < ELBOW_BENT_MAX:
        return "Keep a soft but mostly straight elbow - avoid curling."
    if phase == "UP":
        if raise_angle is not None and raise_angle >= OVER_RAISE:
            return "Stop near shoulder height - do not raise overhead."
        if raise_angle is not None and raise_angle < RAISE_TOP:
            return "Raise the dumbbells forward to about shoulder height."
        return "Lower under control back to your sides."
    return "Raise both arms forward to shoulder height."

def tip_for_front_state(
    phase,
    raise_L,
    raise_R,
    elbow_L,
    elbow_R,
    setup_ready,
    flare_live=False,
    uneven_live=False,
):
    if not setup_ready and phase == "UNARMED":
        return "Face the camera with both dumbbells at your sides."
    elbow_bent = (
        (elbow_L is not None and elbow_L < FRONT_ELBOW_BENT_MAX)
        or (elbow_R is not None and elbow_R < FRONT_ELBOW_BENT_MAX)
    )
    if elbow_bent:
        return "Keep both elbows mostly straight - avoid curling."
    if phase == "UP":
        if flare_live:
            return "Keep both arms in front of you - do not raise out to the sides."
        peak_now = None
        if raise_L is not None and raise_R is not None:
            peak_now = max(raise_L, raise_R)
        min_now = None
        if raise_L is not None and raise_R is not None:
            min_now = min(raise_L, raise_R)
        if peak_now is not None and peak_now >= FRONT_OVER_RAISE:
            return "Stop near shoulder height - do not raise overhead."
        if uneven_live:
            return "Raise both arms together to the same height."
        if min_now is not None and min_now < FRONT_RAISE_TOP:
            return "Raise both dumbbells forward to about shoulder height."
        return "Lower both arms under control back to your sides."
    return "Raise both arms forward together to shoulder height."

# ── Path helpers ──────────────────────────────────────────────────────────────
def resolve_source(source_arg):
    try:
        return int(source_arg)
    except ValueError:
        return source_arg

def resolve_video_path(source):
    if isinstance(source, int):
        return source
    if os.path.exists(source):
        return source
    candidate = os.path.join(MUSCLE_BUILDING_TEST_VIDEOS, source)
    if os.path.exists(candidate):
        return candidate
    candidate = os.path.join(MUSCLE_BUILDING_TEST_VIDEOS, os.path.basename(source))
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
    Tries common Windows backends and resolutions.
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

# ── Scoring ───────────────────────────────────────────────────────────────────
def update_rep_peak(attempt, raise_angle, frame_index=None):
    """Latch the maximum scoring angle for the current rep.

    This is the single write path for the authoritative peak used by
    score_attempt(). It never decreases and cannot be replaced by a later
    lower angle in the same rep.
    """
    if raise_angle is None:
        return
    value = float(raise_angle)
    if attempt["rep_peak_raise"] is None or value > attempt["rep_peak_raise"]:
        attempt["rep_peak_raise"] = value
        if frame_index is not None:
            attempt["rep_peak_frame"] = int(frame_index)


def score_attempt(attempt):
    """
    Score exactly one completed rep from its latched peak.

    Height uses the authoritative per-rep peak angle; no rounded HUD value
    participates in scoring. The peak is expected to have been latched only
    while this rep was in UP, so one rep cannot borrow another rep's peak.
    """
    start_raise = attempt.get("rep_start_raise")
    peak_raise = attempt.get("rep_peak_raise")
    if start_raise is None or peak_raise is None:
        return None

    height_ok = float(peak_raise) >= float(RAISE_TOP)

    faults = []
    if not height_ok:
        faults.append("Insufficient height")
    if attempt["over_raise"]:
        faults.append("Over-raise")
    if attempt["elbow_bent"]:
        faults.append("Bent elbows")
    torso_fault = resolve_torso_fault(attempt)
    if torso_fault:
        faults.append(torso_fault)

    if DEBUG_REP_SCORING:
        print(
            f"[REP SCORE] start={float(start_raise):.2f} "
            f"peak={float(peak_raise):.2f} "
            f"peak_display={display_angle(peak_raise):.1f} "
            f"threshold={RAISE_TOP:.2f} "
            f"height_ok={height_ok} "
            f"peak_frame={attempt.get('rep_peak_frame')} "
            f"faults={faults or ['None']}"
        )

    if faults:
        return ("BAD", " + ".join(faults))
    return ("VALID", "Good raise")

def reset_attempt_state():
    return {
        "rep_start_raise": None,
        "rep_peak_raise": None,
        "rep_peak_frame": None,
        "rep_min_elbow": None,
        "reached_top": False,
        "top_confirm_frames": 0,
        "return_confirm_frames": 0,
        "over_raise": False,
        "elbow_bent": False,
        "over_raise_confirm": 0,
        "elbow_bent_confirm": 0,
        "rep_frame_count": 0,
        "lean_at_down": None,
        "lean_at_down_direction": None,
        "lean_facing": None,
        "lean_min": None,
        "lean_max": None,
        "torso_lean_back": False,
        "torso_lean_forward": False,
        "torso_swinging": False,
        "lean_back_confirm": 0,
        "lean_forward_confirm": 0,
    }

def reset_front_attempt_state():
    """Front bilateral attempt - no torso fields."""
    return {
        "rep_start_raise_L": None,
        "rep_start_raise_R": None,
        "rep_peak_raise_L": None,
        "rep_peak_raise_R": None,
        "rep_peak_frame": None,
        "rep_min_elbow_L": None,
        "rep_min_elbow_R": None,
        "reached_top": False,
        "top_confirm_frames": 0,
        "return_confirm_frames": 0,
        "over_raise": False,
        "elbow_bent": False,
        "over_raise_confirm": 0,
        "elbow_bent_confirm": 0,
        "rep_frame_count": 0,
        # Front flare latch (peak-gated). peak_flare is logging only.
        "arms_flared": False,
        "flare_confirm": 0,
        "peak_flare": 0.0,
        # Logging only: (frame_index, raise_L, raise_R, wrist_dy) per UP frame.
        "series": [],
    }

def update_front_rep_peaks(attempt, raise_L, raise_R, frame_index=None):
    """Latch per-arm maximum scoring angles for the current front rep."""
    updated = False
    for key, angle in (
        ("rep_peak_raise_L", raise_L),
        ("rep_peak_raise_R", raise_R),
    ):
        if angle is None:
            continue
        value = float(angle)
        if attempt[key] is None or value > attempt[key]:
            attempt[key] = value
            updated = True
    if updated and frame_index is not None:
        attempt["rep_peak_frame"] = int(frame_index)

def score_front_attempt(attempt):
    """
    Score one completed front bilateral rep.
    Height uses min(peak_L, peak_R); over-raise / bent elbows / arms flared
    are latched flags. Uneven arms uses the maximum rolling-average of the
    same-frame L/R raise difference during the moving part of the rep, rather
    than comparing two independent arm peaks that may have occurred on
    different frames. Arms flared remains higher priority than uneven arms.
    No torso faults on front v1.
    """
    start_L = attempt.get("rep_start_raise_L")
    start_R = attempt.get("rep_start_raise_R")
    peak_L = attempt.get("rep_peak_raise_L")
    peak_R = attempt.get("rep_peak_raise_R")
    if start_L is None or start_R is None or peak_L is None or peak_R is None:
        return None

    height_ok = min(float(peak_L), float(peak_R)) >= float(FRONT_RAISE_TOP)
    peak_gap = abs(float(peak_L) - float(peak_R))

    # The final uneven-arm decision is based on same-frame measurements from
    # the recorded UP trajectory. This fixes the old independent-peak issue.
    series = attempt.get("series", [])
    moving = [s for s in series if max(s[1], s[2]) >= FRONT_RAISE_LEAVE_DOWN]
    mv_gaps = [abs(s[1] - s[2]) for s in moving]
    mv_gap_mean = sum(mv_gaps) / len(mv_gaps) if mv_gaps else 0.0
    mv_gap_max = max(mv_gaps) if mv_gaps else 0.0
    rolling_gap_max = max_rolling_gap_mean(
        mv_gaps, TOP_CONFIRM_FRAMES
    )
    uneven_detected = (
        len(mv_gaps) >= TOP_CONFIRM_FRAMES
        and rolling_gap_max >= float(FRONT_UNEVEN_PEAK_GAP_MAX)
    )
    top = [s for s in series if min(s[1], s[2]) >= FRONT_RAISE_TOP]
    top_gaps = [abs(s[1] - s[2]) for s in top]
    top_gap_mean = sum(top_gaps) / len(top_gaps) if top_gaps else 0.0
    dys = [s[3] for s in moving if s[3] is not None]
    wrist_dy_max = max(dys) if dys else 0.0

    def _first_at(idx, level):
        for s in series:
            if s[idx] >= level:
                return s[0]
        return None

    def _last_at(idx, level):
        found = None
        for s in series:
            if s[idx] >= level:
                found = s[0]
        return found

    _uL = _first_at(1, FRONT_RAISE_TOP)
    _uR = _first_at(2, FRONT_RAISE_TOP)
    _dL = _last_at(1, FRONT_RAISE_TOP)
    _dR = _last_at(2, FRONT_RAISE_TOP)
    up_lag = None if _uL is None or _uR is None else _uR - _uL
    down_lag = None if _dL is None or _dR is None else _dR - _dL

    faults = []
    if not height_ok:
        faults.append("Insufficient height")
    if attempt["over_raise"]:
        faults.append("Over-raise")
    if attempt["elbow_bent"]:
        faults.append("Bent elbows")
    if attempt.get("arms_flared"):
        faults.append("Arms flared")
    elif uneven_detected:
        faults.append("Uneven arms")

    if DEBUG_REP_SCORING:
        print(
            f"[FRONT REP SCORE] start_L={float(start_L):.2f} start_R={float(start_R):.2f} "
            f"peak_L={float(peak_L):.2f} peak_R={float(peak_R):.2f} "
            f"min_peak={min(float(peak_L), float(peak_R)):.2f} "
            f"threshold={FRONT_RAISE_TOP:.2f} "
            f"height_ok={height_ok} "
            f"peak_flare={float(attempt.get('peak_flare', 0.0)):.2f} "
            f"flare_gate={FRONT_WRIST_FLARE_MAX:.2f} "
            f"peak_gap={peak_gap:.1f} "
            f"sync_gap_max={mv_gap_max:.1f} "
            f"sync_gap_roll={rolling_gap_max:.1f} "
            f"gap_gate={FRONT_UNEVEN_PEAK_GAP_MAX:.1f} "
            f"uneven_detected={uneven_detected} "
            f"peak_frame={attempt.get('rep_peak_frame')} "
            f"faults={faults or ['None']}"
        )
        print(
            f"[FRONT UNEVEN LOG] mv_gap_mean={mv_gap_mean:.1f} "
            f"mv_gap_max={mv_gap_max:.1f} top_gap_mean={top_gap_mean:.1f} "
            f"up_lag_frames={up_lag} down_lag_frames={down_lag} "
            f"wrist_dy_max={wrist_dy_max:.2f} top_frames={len(top)}"
        )
        if DEBUG_FRONT_SERIES:
            tokens = " ".join(
                f"{s[0]}:{s[1]:.0f}/{s[2]:.0f}"
                + ("" if s[3] is None else f"/{s[3]:.2f}")
                for s in series
            )
            print(f"[FRONT SERIES] {tokens}")

    if faults:
        return ("BAD", " + ".join(faults))
    return ("VALID", "Good raise")
# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Dumbbell front raise counter - side or front view "
            "(video file or live webcam). Side scores height, over-raise, "
            "bent elbows, and torso lean/swing. Front v1 scores height, "
            "over-raise, bent elbows, arms flared, and uneven arms (bilateral)."
        )
    )
    parser.add_argument(
        "source",
        nargs="?",
        default=None,
        help=(
            "Video path / bare filename under videos/muscle_building/test_videos/, "
            "or webcam index 0 / 1."
        ),
    )
    parser.add_argument(
        "output_path",
        nargs="?",
        default=None,
        help="Optional output video path or directory.",
    )
    parser.add_argument(
        "process_fps",
        nargs="?",
        default=None,
        help=f"Video analysis FPS (default: {DEFAULT_PROCESS_FPS}). Ignored for webcam.",
    )
    args = parser.parse_args()

    if args.source is None:
        print(
            "Usage: python exercise_scripts/muscle_building/dumbbell_front_raise.py "
            "<video|0|1> [output_path] [process_fps]"
        )
        print(
            "Bare filenames resolve from "
            "exercise_scripts/videos/muscle_building/test_videos/"
        )
        print("Webcam: pass camera index 0 or 1 (mirrored, analyzed at 15 FPS).")
        return

    source = resolve_video_path(resolve_source(args.source))
    is_webcam = isinstance(source, int)
    first_frame = None
    webcam_stream = None
    cap = None
    process_interval = None
    process_every = 1
    input_fps = WEBCAM_PROCESS_FPS
    total_frames = 0

    process_fps = DEFAULT_PROCESS_FPS
    if args.process_fps is not None:
        try:
            process_fps = max(1, int(float(args.process_fps)))
        except ValueError:
            process_fps = DEFAULT_PROCESS_FPS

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
        ok_live, live_frame, _ = webcam_stream.read()
        size_source = live_frame if ok_live and live_frame is not None else first_frame
        size_source = cv2.flip(size_source, 1)
        frame_height, frame_width = size_source.shape[:2]
        first_frame = size_source
        input_fps = WEBCAM_PROCESS_FPS
        process_interval = 1.0 / WEBCAM_PROCESS_FPS
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if args.output_path is None:
            output_path = os.path.join(
                MUSCLE_BUILDING_PROCESSED_VIDEOS,
                f"webcam_{stamp}_processed.mp4",
            )
        elif os.path.isdir(args.output_path):
            output_path = os.path.join(
                args.output_path, f"webcam_{stamp}_processed.mp4"
            )
        else:
            output_path = args.output_path
        print(f"Input              : webcam:{source}")
        print(f"Output video       : {output_path}")
        print(f"Analysis FPS       : {input_fps:.2f}")
        print(f"Webcam frame size  : {frame_width}x{frame_height}")
    else:
        if not os.path.exists(source):
            print(f"Error: could not open source '{args.source}'.")
            return
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Error: could not open source '{args.source}'.")
            return
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        input_fps = cap.get(cv2.CAP_PROP_FPS)
        if input_fps <= 1 or input_fps > 120:
            input_fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        process_every = max(1, int(round(input_fps / process_fps)))
        actual_process_fps = input_fps / process_every
        stem = os.path.splitext(os.path.basename(source))[0]
        if args.output_path is None:
            output_path = os.path.join(
                MUSCLE_BUILDING_PROCESSED_VIDEOS, f"{stem}_processed.mp4"
            )
        elif os.path.isdir(args.output_path):
            output_path = os.path.join(args.output_path, f"{stem}_processed.mp4")
        else:
            output_path = args.output_path
        print(f"Input video        : {source}")
        print(f"Output video       : {output_path}")
        print(f"Input FPS          : {input_fps:.2f}")
        print(f"Process every      : {process_every} frame(s)")
        print(f"Analysis FPS       : {actual_process_fps:.2f}")
        print(f"Total frames       : {total_frames}")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    writer_fps = WEBCAM_PROCESS_FPS if is_webcam else input_fps
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        writer_fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        print(f"Error: could not create processed video: {output_path}")
        if webcam_stream is not None:
            webcam_stream.release()
        elif cap is not None:
            cap.release()
        return

    window_title = (
        "Dumbbell Front Raise (Live)" if is_webcam else "Dumbbell Front Raise"
    )
    detector = PoseDetector()
    # Optional render-only detector for skipped VIDEO frames. This keeps the
    # scoring detector on its original analysis cadence while allowing the
    # renderer to verify the CURRENT frame before drawing landmarks.
    visual_detector = None
    if (not is_webcam) and process_every > 1:
        visual_detector = PoseDetector()
    angle_smoother = RaiseAngleSmoother()
    front_smoother_L = FrontAngleSmoother()
    front_smoother_R = FrontAngleSmoother()
    view_tracker = StableViewTracker(lock_after=VIEW_LOCK_AFTER_FRAMES)
    valid_count = 0
    invalid_count = 0
    phase = "UNARMED"
    down_ready_frames = 0
    setup_ready_frames = 0
    setup_lost_frames = 0
    setup_ready = False
    front_post_lock_down_frames = 0
    side_post_lock_down_frames = 0
    post_score_cooldown = 0
    posture_stable_frames = 0
    posture_lost_frames = 0
    attempt = reset_attempt_state()
    front_attempt = reset_front_attempt_state()
    last_rep_quality = None
    last_rep_detail = ""
    bad_flash_frames = 0
    last_annotated_frame = None
    frame_index = 0
    previous_side_name = None
    previous_active_view = None
    last_process_time = 0.0
    consecutive_grab_fails = 0
    user_quit = False
    # Cached HUD state for skipped (non-analyzed) frames.
    last_raise_angle = None
    last_elbow_angle = None
    last_raise_L = None
    last_raise_R = None
    last_elbow_L = None
    last_elbow_R = None
    last_side = None
    last_skeleton_color = SKL_BLUE
    last_lm_list = None
    last_skeleton_drawn = False
    last_locked_view = "unknown"
    last_live_label = "POSITION YOURSELF"
    last_live_color = COLOR_WARN
    last_tip = "Stand in side or front view with dumbbells at your sides."
    # Far-arm warn-only monitor (does not affect Valid/Invalid). Side view only.
    far_watching = False
    far_lifts = []
    far_ref_upper_arm_px = 1.0
    down_far_lifts = []
    down_far_ref_upper_arm_px = 1.0
    alternating_warning = False
    far_moved_this_up = False
    alternating_hold_frames = 0

    def apply_score(scored):
        nonlocal valid_count, invalid_count, last_rep_quality, last_rep_detail
        nonlocal bad_flash_frames, post_score_cooldown
        if scored is None:
            return
        quality, detail = scored
        last_rep_quality = quality
        last_rep_detail = detail
        post_score_cooldown = POST_SCORE_COOLDOWN_FRAMES
        if quality == "VALID":
            valid_count += 1
            bad_flash_frames = 0
        else:
            invalid_count += 1
            bad_flash_frames = BAD_FLASH_FRAMES

    def finalize_far_arm_warning():
        """Positive-proof: STATIC on full UP window only; else silent (no insuff guess)."""
        nonlocal far_watching, far_lifts, alternating_warning, far_moved_this_up
        nonlocal alternating_hold_frames, far_ref_upper_arm_px
        result = None
        if far_watching:
            result = evaluate_far_arm_static(far_lifts, far_ref_upper_arm_px)
        far_watching = False
        far_lifts = []
        far_moved_this_up = False
        if result is True:
            alternating_warning = True
            alternating_hold_frames = ALTERNATING_HOLD_FRAMES
        else:
            alternating_warning = False
            alternating_hold_frames = 0

    def start_far_arm_watch(lm_list, side):
        """Begin UP far-arm window; clear prior tip/hold for this raise."""
        nonlocal far_watching, far_lifts, far_ref_upper_arm_px, down_far_lifts
        nonlocal alternating_warning, far_moved_this_up, alternating_hold_frames
        far_watching = True
        far_lifts = []
        far_ref_upper_arm_px = primary_upper_arm_px(lm_list, side)
        down_far_lifts = []
        alternating_warning = False
        far_moved_this_up = False
        alternating_hold_frames = 0

    def arm_at_down(raise_angle, elbow_angle, clear_prior_hud=True, from_up_rep=False):
        nonlocal phase, down_ready_frames, attempt
        nonlocal last_rep_quality, last_rep_detail, bad_flash_frames
        nonlocal down_far_lifts, down_far_ref_upper_arm_px, alternating_warning
        nonlocal alternating_hold_frames
        if from_up_rep:
            finalize_far_arm_warning()
        else:
            alternating_warning = False
            alternating_hold_frames = 0
        phase = "DOWN"
        down_ready_frames = 0
        down_far_lifts = []
        down_far_ref_upper_arm_px = 1.0
        if clear_prior_hud:
            last_rep_quality = None
            last_rep_detail = ""
            bad_flash_frames = 0
        attempt = reset_attempt_state()
        attempt["rep_start_raise"] = raise_angle
        attempt["rep_peak_raise"] = raise_angle
        attempt["rep_min_elbow"] = elbow_angle

    def arm_at_down_front(raise_L, raise_R, elbow_L, elbow_R, clear_prior_hud=True):
        nonlocal phase, down_ready_frames, front_attempt
        nonlocal last_rep_quality, last_rep_detail, bad_flash_frames
        phase = "DOWN"
        down_ready_frames = 0
        if clear_prior_hud:
            last_rep_quality = None
            last_rep_detail = ""
            bad_flash_frames = 0
        front_attempt = reset_front_attempt_state()
        front_attempt["rep_start_raise_L"] = raise_L
        front_attempt["rep_start_raise_R"] = raise_R
        front_attempt["rep_peak_raise_L"] = raise_L
        front_attempt["rep_peak_raise_R"] = raise_R
        front_attempt["rep_min_elbow_L"] = elbow_L
        front_attempt["rep_min_elbow_R"] = elbow_R

    def reset_session_for_lost_position():
        nonlocal phase, down_ready_frames, setup_ready_frames, setup_lost_frames
        nonlocal setup_ready, attempt, front_attempt, previous_side_name
        nonlocal far_watching, far_lifts, down_far_lifts
        nonlocal alternating_warning, alternating_hold_frames
        nonlocal front_post_lock_down_frames
        phase = "UNARMED"
        down_ready_frames = 0
        setup_ready_frames = 0
        setup_lost_frames = 0
        setup_ready = False
        front_post_lock_down_frames = 0
        side_post_lock_down_frames = 0
        attempt = reset_attempt_state()
        front_attempt = reset_front_attempt_state()
        angle_smoother.reset()
        front_smoother_L.reset()
        front_smoother_R.reset()
        previous_side_name = None
        far_watching = False
        far_lifts = []
        down_far_lifts = []
        alternating_warning = False
        alternating_hold_frames = 0

    try:
        while True:
            if first_frame is not None:
                frame = first_frame
                first_frame = None
            elif is_webcam:
                success, frame, _ = webcam_stream.read()
                if not success or frame is None:
                    consecutive_grab_fails += 1
                    if consecutive_grab_fails > 90:
                        break
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        user_quit = True
                        break
                    continue
                consecutive_grab_fails = 0
                frame = cv2.flip(frame, 1)
            else:
                success, frame = cap.read()
                if not success or frame is None:
                    break
            if frame.shape[1] != frame_width or frame.shape[0] != frame_height:
                frame = cv2.resize(frame, (frame_width, frame_height))

            now = time.time()
            if is_webcam and process_interval is not None:
                if (
                    last_process_time > 0.0
                    and (now - last_process_time) < process_interval
                ):
                    display = (
                        last_annotated_frame
                        if last_annotated_frame is not None
                        else frame
                    )
                    cv2.imshow(window_title, display)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        user_quit = True
                        break
                    continue
                last_process_time = now
                analyze = True
            else:
                analyze = (frame_index % process_every) == 0

            image = frame.copy()
            if not analyze and last_annotated_frame is not None:
                # For VIDEO skip frames, never reuse stale landmark coordinates.
                # Ask the render-only detector about THIS exact frame. Scoring
                # state remains untouched and still runs only on analysis frames.
                held = frame.copy()
                visual_lm_list = None
                visual_raise_L = visual_elbow_L = None
                visual_raise_R = visual_elbow_R = None
                visual_raise_side = None

                if visual_detector is not None:
                    visual_ts = int(frame_index * 1000.0 / input_fps)
                    visual_detector.find_pose(
                        held, visual_ts, allow_side_switch=True
                    )
                    visual_lm_list = visual_detector.find_position(held)

                    if last_locked_view == "front":
                        world_v = visual_detector.find_world_position()
                        visual_raise_L, visual_elbow_L = front_arm_angles_3d(
                            world_v, LEFT_SIDE
                        )
                        visual_raise_R, visual_elbow_R = front_arm_angles_3d(
                            world_v, RIGHT_SIDE
                        )

                        if current_front_skeleton_visibility_ok(visual_lm_list):
                            # Use the exact display color from the last
                            # analysis frame; do not recompute it from the
                            # render-only frame. This prevents color flicker.
                            sk_color = last_skeleton_color
                            draw_front_raise_skeleton(
                                held, visual_lm_list, sk_color
                            )
                            if (
                                visual_raise_L is not None
                                and visual_elbow_L is not None
                                and visual_raise_R is not None
                                and visual_elbow_R is not None
                            ):
                                draw_front_angle_panel(
                                    held,
                                    visual_raise_L,
                                    visual_elbow_L,
                                    visual_raise_R,
                                    visual_elbow_R,
                                )

                        draw_title_pill(held, "FRONT RAISE - FRONT VIEW")

                    elif last_locked_view == "side":
                        # Rendering follows the same anatomical side as the
                        # active scoring pipeline. Do not recalculate LEFT/RIGHT
                        # on every skipped frame.
                        visual_side = last_side
                        visual_raise_side = None
                        visual_elbow_side = None
                        if (
                            visual_side is not None
                            and current_skeleton_visibility_ok(
                                visual_lm_list, visual_side
                            )
                        ):
                            raw_v = side_raise_points_with_vis(
                                visual_lm_list, visual_side
                            )
                            if raw_v is not None:
                                visual_raise_side = angle_from_xy(
                                    raw_v["hip"][:2],
                                    raw_v["shoulder"][:2],
                                    raw_v["wrist"][:2],
                                )
                                visual_elbow_side = angle_from_xy(
                                    raw_v["shoulder"][:2],
                                    raw_v["elbow"][:2],
                                    raw_v["wrist"][:2],
                                )
                                # Keep the last analysis-frame display color
                                # on skipped VIDEO frames.
                                sk_color = last_skeleton_color
                                draw_raise_skeleton(
                                    held, visual_lm_list, visual_side, sk_color, None
                                )
                                draw_side_angle_panel(held, visual_raise_side, visual_elbow_side)
                        draw_title_pill(held, "FRONT RAISE - SIDE VIEW")
                    else:
                        draw_title_pill(held, "FRONT RAISE")
                else:
                    # No visual detector is required when VIDEO analysis is
                    # already every frame. Do not draw stale landmarks.
                    if last_locked_view == "front":
                        draw_title_pill(held, "FRONT RAISE - FRONT VIEW")
                    elif last_locked_view == "side":
                        draw_title_pill(held, "FRONT RAISE - SIDE VIEW")
                    else:
                        draw_title_pill(held, "FRONT RAISE")

                draw_bottom_status_bar(
                    held,
                    valid_count,
                    invalid_count,
                    last_live_label,
                    last_live_color,
                    last_rep_quality,
                    last_rep_detail,
                    last_tip,
                )
                writer.write(held)
                cv2.imshow(window_title, held)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    user_quit = True
                    break
                frame_index += 1
                continue

            if is_webcam:
                ts = int(now * 1000.0)
            else:
                ts = int(frame_index * 1000.0 / input_fps)
            # Keep view detection continuous, but do NOT re-select the
            # anatomical LEFT/RIGHT side during an active repetition.
            # Re-selection during an elbow bend/occlusion can switch the
            # working arm, reset the angle smoother, and create false jumps.
            detector.find_pose(
                image,
                ts,
                allow_side_switch=(
                    last_locked_view == "side"
                    and phase in ("UNARMED", "DOWN")
                ),
            )
            lm_list = detector.find_position(image)
            ih, iw = image.shape[:2]
            view_points = view_points_from_results(detector.results, iw, ih)
            raw_view, _view_ratio = (
                detect_view(view_points) if view_points else ("unknown", 0.0)
            )
            locked_view = view_tracker.update(raw_view)
            # Plan: do not score until StableViewTracker has locked front or side.
            active_view = view_tracker.locked_view
            last_locked_view = active_view or locked_view or "unknown"

            # A confirmed FRONT<->SIDE candidate is committed only between
            # repetitions. This is the key isolation rule: a rep that started
            # in one view finishes/scorers in that same view, then the next rep
            # can use the newly confirmed view.
            pending_view = view_tracker.pending_view
            safe_to_switch = phase in ("UNARMED", "DOWN")
            if (
                pending_view in ("front", "side")
                and pending_view != active_view
                and safe_to_switch
            ):
                active_view = view_tracker.commit_pending()
                last_locked_view = active_view
                reset_session_for_lost_position()
                post_score_cooldown = 0
                previous_active_view = active_view

                # Invalidate previous-view render cache immediately.
                last_lm_list = None
                last_skeleton_drawn = False
                last_side = None
                last_raise_angle = None
                last_elbow_angle = None
                last_raise_L = None
                last_raise_R = None
                last_elbow_L = None
                last_elbow_R = None

                # Re-select the visible side immediately from THIS frame.
                # Do not clear it after find_pose: that creates a one-frame
                # side-landmark delay after FRONT->SIDE transitions.
                if (
                    active_view == "side"
                    and detector.results
                    and detector.results.pose_landmarks
                ):
                    detector.selected_side = detector.select_side(
                        detector.results.pose_landmarks[0]
                    )

            # Initial lock: initialize the per-view session exactly once.
            if (
                active_view in ("front", "side")
                and active_view != previous_active_view
            ):
                reset_session_for_lost_position()
                post_score_cooldown = 0
                previous_active_view = active_view

                # Invalidate the render cache when a view becomes active.
                last_lm_list = None
                last_skeleton_drawn = False
                last_side = None
                last_raise_angle = None
                last_elbow_angle = None
                last_raise_L = None
                last_raise_R = None
                last_elbow_L = None
                last_elbow_R = None

                if (
                    active_view == "side"
                    and detector.results
                    and detector.results.pose_landmarks
                ):
                    detector.selected_side = detector.select_side(
                        detector.results.pose_landmarks[0]
                    )

            if active_view not in ("front", "side"):
                if posture_lost_frames >= POSITION_LOST_RESET_FRAMES:
                    reset_session_for_lost_position()
                posture_stable_frames = 0
                posture_lost_frames += 1

                # VIDEO starts from frame 0, unlike webcam which is warmed up
                # before the first displayed frame. During this short grace
                # period keep the display clean while view tracking establishes
                # its candidate; this does not touch rep/scoring state.
                show_startup_alignment = not (
                    (not is_webcam)
                    and frame_index < VIDEO_STARTUP_DISPLAY_GRACE_FRAMES
                )
                if show_startup_alignment:
                    draw_position_gate_overlay(
                        image,
                        ["Face camera (front) or stand side-on"],
                        bool(lm_list),
                    )
                draw_title_pill(image, "FRONT RAISE")
                last_live_label = "ALIGN VIEW"
                last_live_color = COLOR_WARN
                last_tip = (
                    "Hold a clear front or side stance until the view locks."
                )
                draw_bottom_status_bar(
                    image,
                    valid_count,
                    invalid_count,
                    last_live_label,
                    last_live_color,
                    last_rep_quality,
                    last_rep_detail,
                    last_tip,
                )
                writer.write(image)
                last_annotated_frame = image.copy()
                last_lm_list = lm_list if lm_list else None
                last_side = None
                last_skeleton_drawn = False
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    user_quit = True
                    break
                frame_index += 1
                continue

            # ── Front-view bilateral pipeline (isolated from side scoring) ──
            if active_view == "front":
                gate_ok = False
                missing = []
                has_person = bool(lm_list)
                if lm_list:
                    gate_ok, missing = check_front_position_gate(lm_list)

                if gate_ok:
                    posture_lost_frames = 0
                    posture_stable_frames = min(
                        POSITION_STABLE_FRAMES, posture_stable_frames + 1
                    )
                else:
                    posture_stable_frames = 0
                    posture_lost_frames += 1
                gate_ready = (
                    gate_ok and posture_stable_frames >= POSITION_STABLE_FRAMES
                )
                if not gate_ready:
                    if posture_lost_frames >= POSITION_LOST_RESET_FRAMES:
                        reset_session_for_lost_position()
                    draw_position_gate_overlay(image, missing, has_person)
                    if current_front_skeleton_visibility_ok(lm_list):
                        draw_front_raise_skeleton(image, lm_list, SKL_BLUE)
                        world_gate = detector.find_world_position()
                        gate_raise_L, gate_elbow_L = front_arm_angles_3d(
                            world_gate, LEFT_SIDE
                        )
                        gate_raise_R, gate_elbow_R = front_arm_angles_3d(
                            world_gate, RIGHT_SIDE
                        )
                        if all(
                            v is not None
                            for v in (
                                gate_raise_L, gate_elbow_L,
                                gate_raise_R, gate_elbow_R,
                            )
                        ):
                            draw_front_angle_panel(
                                image,
                                gate_raise_L, gate_elbow_L,
                                gate_raise_R, gate_elbow_R,
                            )
                    draw_title_pill(image, "FRONT RAISE - FRONT VIEW")
                    last_live_label = "POSITION YOURSELF"
                    last_live_color = COLOR_WARN
                    last_tip = (
                        "Face the camera so both arms, hips, and legs are visible."
                    )
                    draw_bottom_status_bar(
                        image,
                        valid_count,
                        invalid_count,
                        last_live_label,
                        last_live_color,
                        last_rep_quality,
                        last_rep_detail,
                        last_tip,
                    )
                    writer.write(image)
                    last_annotated_frame = image.copy()
                    last_lm_list = lm_list if lm_list else None
                    last_side = None
                    last_skeleton_drawn = False
                    cv2.imshow(window_title, image)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        user_quit = True
                        break
                    frame_index += 1
                    continue

                raw_L = side_raise_points_with_vis(lm_list, LEFT_SIDE)
                raw_R = side_raise_points_with_vis(lm_list, RIGHT_SIDE)
                if raw_L is None or raw_R is None:
                    draw_position_gate_overlay(image, ["Arm landmarks"], True)
                    if current_front_skeleton_visibility_ok(lm_list):
                        draw_front_raise_skeleton(image, lm_list, SKL_BLUE)
                    draw_title_pill(image, "FRONT RAISE - FRONT VIEW")
                    last_live_label = "POSITION YOURSELF"
                    last_live_color = COLOR_WARN
                    last_tip = "Keep both arms and hips fully in view."
                    draw_bottom_status_bar(
                        image,
                        valid_count,
                        invalid_count,
                        last_live_label,
                        last_live_color,
                        last_rep_quality,
                        last_rep_detail,
                        last_tip,
                    )
                    writer.write(image)
                    last_annotated_frame = image.copy()
                    last_skeleton_drawn = False
                    cv2.imshow(window_title, image)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        user_quit = True
                        break
                    frame_index += 1
                    continue

                world = detector.find_world_position()
                r3_L, e3_L = front_arm_angles_3d(world, LEFT_SIDE)
                r3_R, e3_R = front_arm_angles_3d(world, RIGHT_SIDE)
                raise_L, elbow_L = front_smoother_L.update(r3_L, e3_L)
                raise_R, elbow_R = front_smoother_R.update(r3_R, e3_R)
                if DEBUG_FRONT_3D:
                    raise_2d_L = angle_from_xy(
                        (raw_L["hip"][0], raw_L["hip"][1]),
                        (raw_L["shoulder"][0], raw_L["shoulder"][1]),
                        (raw_L["wrist"][0], raw_L["wrist"][1]),
                    )
                    elbow_2d_L = angle_from_xy(
                        (raw_L["shoulder"][0], raw_L["shoulder"][1]),
                        (raw_L["elbow"][0], raw_L["elbow"][1]),
                        (raw_L["wrist"][0], raw_L["wrist"][1]),
                    )
                    raise_2d_R = angle_from_xy(
                        (raw_R["hip"][0], raw_R["hip"][1]),
                        (raw_R["shoulder"][0], raw_R["shoulder"][1]),
                        (raw_R["wrist"][0], raw_R["wrist"][1]),
                    )
                    elbow_2d_R = angle_from_xy(
                        (raw_R["shoulder"][0], raw_R["shoulder"][1]),
                        (raw_R["elbow"][0], raw_R["elbow"][1]),
                        (raw_R["wrist"][0], raw_R["wrist"][1]),
                    )
                    if frame_index % 10 == 0:
                        debug_front_angles(
                            frame_index,
                            raise_2d_L,
                            raise_2d_R,
                            elbow_2d_L,
                            elbow_2d_R,
                            raise_L,
                            raise_R,
                            elbow_L,
                            elbow_R,
                        )
                if (
                    raise_L is None
                    or elbow_L is None
                    or raise_R is None
                    or elbow_R is None
                ):
                    draw_position_gate_overlay(image, ["Arm angles"], True)
                    if current_front_skeleton_visibility_ok(lm_list):
                        draw_front_raise_skeleton(image, lm_list, SKL_BLUE)
                    draw_title_pill(image, "FRONT RAISE - FRONT VIEW")
                    last_live_label = "POSITION YOURSELF"
                    last_live_color = COLOR_WARN
                    last_tip = "Keep both arms fully in view."
                    draw_bottom_status_bar(
                        image,
                        valid_count,
                        invalid_count,
                        last_live_label,
                        last_live_color,
                        last_rep_quality,
                        last_rep_detail,
                        last_tip,
                    )
                    writer.write(image)
                    last_annotated_frame = image.copy()
                    last_skeleton_drawn = False
                    cv2.imshow(window_title, image)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        user_quit = True
                        break
                    frame_index += 1
                    continue

                # Image-XY geometry for draw gate only (not mixed into 3D scoring).
                arm_ok_L = arm_landmarks_ok(
                    (raw_L["shoulder"][0], raw_L["shoulder"][1]),
                    (raw_L["elbow"][0], raw_L["elbow"][1]),
                    (raw_L["wrist"][0], raw_L["wrist"][1]),
                )
                arm_ok_R = arm_landmarks_ok(
                    (raw_R["shoulder"][0], raw_R["shoulder"][1]),
                    (raw_R["elbow"][0], raw_R["elbow"][1]),
                    (raw_R["wrist"][0], raw_R["wrist"][1]),
                )
                arm_ok_both = arm_ok_L and arm_ok_R

                if front_setup_pose_ok(raise_L, raise_R) and arm_ok_both:
                    setup_lost_frames = 0
                    setup_ready_frames = min(
                        SETUP_CONFIRM_FRAMES, setup_ready_frames + 1
                    )
                    if setup_ready_frames >= SETUP_CONFIRM_FRAMES:
                        setup_ready = True
                elif phase == "UP" or (
                    (
                        phase in ("DOWN", "UNARMED")
                    )
                    and (
                        raise_L >= FRONT_RAISE_LEAVE_DOWN
                        or raise_R >= FRONT_RAISE_LEAVE_DOWN
                    )
                ):
                    # Mid-raise: keep DOWN/UP/UNARMED live so first raise can
                    # enter UP via post-lock arms-down fast path.
                    setup_lost_frames = 0
                else:
                    setup_ready_frames = 0
                    setup_lost_frames += 1
                    if setup_lost_frames >= SETUP_LOST_FRAMES and phase != "UP":
                        setup_ready = False
                        if phase != "UNARMED":
                            phase = "UNARMED"
                            down_ready_frames = 0
                            front_attempt = reset_front_attempt_state()

                # After view lock: remember arms-down so a leave-down that
                # happens while still UNARMED can enter UP (count first raise).
                if (
                    raise_L <= FRONT_RAISE_DOWN
                    and raise_R <= FRONT_RAISE_DOWN
                ):
                    front_post_lock_down_frames += 1

                elbow_bent_live = (
                    elbow_L < FRONT_ELBOW_BENT_MAX
                    or elbow_R < FRONT_ELBOW_BENT_MAX
                )

                # Live flare / uneven signals. Flare keeps its existing TOP
                # gate. Uneven uses the same synchronized L/R angle criterion
                # as final scoring, but can warn during the moving portion of
                # the rep instead of waiting until both arms reach their peaks.
                at_top_now = min(raise_L, raise_R) >= FRONT_RAISE_TOP
                flare_now_L, flare_now_R = front_wrist_flare(raw_L, raw_R)
                flare_live = (
                    at_top_now
                    and flare_now_L is not None
                    and max(flare_now_L, flare_now_R) >= FRONT_WRIST_FLARE_MAX
                )
                recent_gap_values = [
                    abs(s[1] - s[2])
                    for s in front_attempt.get("series", [])
                    if max(s[1], s[2]) >= FRONT_RAISE_LEAVE_DOWN
                ]
                recent_gap_values.append(abs(raise_L - raise_R))
                live_rolling_gap = max_rolling_gap_mean(
                    recent_gap_values[-TOP_CONFIRM_FRAMES:],
                    TOP_CONFIRM_FRAMES,
                )
                uneven_live = (
                    max(raise_L, raise_R) >= FRONT_RAISE_LEAVE_DOWN
                    and len(recent_gap_values) >= TOP_CONFIRM_FRAMES
                    and live_rolling_gap >= FRONT_UNEVEN_PEAK_GAP_MAX
                )

                def seed_front_up_attempt():
                    nonlocal phase, last_rep_quality, last_rep_detail
                    nonlocal bad_flash_frames, front_attempt, setup_ready
                    phase = "UP"
                    setup_ready = True
                    last_rep_quality = None
                    last_rep_detail = ""
                    bad_flash_frames = 0
                    front_attempt = reset_front_attempt_state()
                    front_attempt["rep_start_raise_L"] = raise_L
                    front_attempt["rep_start_raise_R"] = raise_R
                    update_front_rep_peaks(
                        front_attempt, raise_L, raise_R, frame_index
                    )
                    front_attempt["rep_min_elbow_L"] = elbow_L
                    front_attempt["rep_min_elbow_R"] = elbow_R
                    front_attempt["rep_frame_count"] = 1

                # UNARMED -> UP: first raise after post-lock arms-down samples.
                if (
                    phase == "UNARMED"
                    and front_post_lock_down_frames
                    >= FRONT_POST_LOCK_DOWN_FRAMES
                    and raise_L >= FRONT_RAISE_LEAVE_DOWN
                    and raise_R >= FRONT_RAISE_LEAVE_DOWN
                ):
                    seed_front_up_attempt()

                if setup_ready:
                    if post_score_cooldown > 0:
                        post_score_cooldown -= 1
                    if phase == "UP":
                        if (
                            front_attempt["rep_min_elbow_L"] is None
                            or elbow_L < front_attempt["rep_min_elbow_L"]
                        ):
                            front_attempt["rep_min_elbow_L"] = elbow_L
                        if (
                            front_attempt["rep_min_elbow_R"] is None
                            or elbow_R < front_attempt["rep_min_elbow_R"]
                        ):
                            front_attempt["rep_min_elbow_R"] = elbow_R
                        # Peak-gated bent latch: ignore non-peak landmark glitches.
                        at_peak_height = (
                            min(raise_L, raise_R) >= FRONT_RAISE_TOP
                        )
                        if elbow_bent_live and at_peak_height:
                            front_attempt["elbow_bent_confirm"] += 1
                            if (
                                front_attempt["elbow_bent_confirm"]
                                >= FRONT_ELBOW_BENT_CONFIRM_FRAMES
                            ):
                                front_attempt["elbow_bent"] = True
                        else:
                            front_attempt["elbow_bent_confirm"] = 0

                        # Peak-gated arms-flared latch (same gate as bent
                        # elbows). Shared by the arm_ok_both and no-arm_ok UP
                        # paths. Already-latched flag is never cleared here.
                        flare_L, flare_R = front_wrist_flare(raw_L, raw_R)
                        flare_max = (
                            None
                            if flare_L is None
                            else max(flare_L, flare_R)
                        )
                        if flare_max is not None and at_peak_height:
                            if flare_max > front_attempt["peak_flare"]:
                                front_attempt["peak_flare"] = flare_max
                            if flare_max >= FRONT_WRIST_FLARE_MAX:
                                front_attempt["flare_confirm"] += 1
                                if (
                                    front_attempt["flare_confirm"]
                                    >= FRONT_FLARE_CONFIRM_FRAMES
                                ):
                                    front_attempt["arms_flared"] = True
                            else:
                                front_attempt["flare_confirm"] = 0
                        else:
                            front_attempt["flare_confirm"] = 0

                        # Logging only: per-frame L/R series for this rep.
                        _sw = abs(raw_L["shoulder"][0] - raw_R["shoulder"][0])
                        _dy = (
                            abs(raw_L["wrist"][1] - raw_R["wrist"][1]) / _sw
                            if _sw >= 1.0
                            else None
                        )
                        front_attempt["series"].append(
                            (frame_index, raise_L, raise_R, _dy)
                        )

                    # Leave DOWN on raise height only (no elbow gate).
                    # arm_ok not required - bent/occluded arms still enter UP so
                    # UP elbow latch + return-to-down scoring can run.
                    if phase == "DOWN" and (
                        raise_L >= FRONT_RAISE_LEAVE_DOWN
                        and raise_R >= FRONT_RAISE_LEAVE_DOWN
                    ):
                        seed_front_up_attempt()

                if setup_ready and arm_ok_both:
                    if phase == "UNARMED":
                        if (
                            raise_L <= FRONT_RAISE_DOWN
                            and raise_R <= FRONT_RAISE_DOWN
                        ):
                            down_ready_frames += 1
                        else:
                            down_ready_frames = 0
                        if down_ready_frames >= DOWN_READY_FRAMES:
                            arm_at_down_front(
                                raise_L, raise_R, elbow_L, elbow_R,
                                clear_prior_hud=True,
                            )
                    elif phase == "DOWN":
                        if post_score_cooldown > 0:
                            if (
                                raise_L <= FRONT_RAISE_DOWN
                                and raise_R <= FRONT_RAISE_DOWN
                            ):
                                front_attempt["rep_start_raise_L"] = raise_L
                                front_attempt["rep_start_raise_R"] = raise_R
                                front_attempt["rep_peak_raise_L"] = float(raise_L)
                                front_attempt["rep_peak_raise_R"] = float(raise_R)
                                front_attempt["rep_peak_frame"] = int(frame_index)
                                front_attempt["rep_min_elbow_L"] = elbow_L
                                front_attempt["rep_min_elbow_R"] = elbow_R
                        else:
                            front_attempt["rep_start_raise_L"] = raise_L
                            front_attempt["rep_start_raise_R"] = raise_R
                            update_front_rep_peaks(
                                front_attempt, raise_L, raise_R, frame_index
                            )
                            front_attempt["rep_min_elbow_L"] = elbow_L
                            front_attempt["rep_min_elbow_R"] = elbow_R

                    elif phase == "UP":
                        front_attempt["rep_frame_count"] += 1
                        update_front_rep_peaks(
                            front_attempt, raise_L, raise_R, frame_index
                        )
                        if max(raise_L, raise_R) >= FRONT_OVER_RAISE:
                            front_attempt["over_raise_confirm"] += 1
                            if (
                                front_attempt["over_raise_confirm"]
                                >= OVER_RAISE_CONFIRM_FRAMES
                            ):
                                front_attempt["over_raise"] = True
                        else:
                            front_attempt["over_raise_confirm"] = 0

                        if min(raise_L, raise_R) >= FRONT_RAISE_TOP:
                            front_attempt["top_confirm_frames"] += 1
                            if (
                                front_attempt["top_confirm_frames"]
                                >= TOP_CONFIRM_FRAMES
                            ):
                                front_attempt["reached_top"] = True
                        else:
                            front_attempt["top_confirm_frames"] = 0

                        if (
                            raise_L <= FRONT_RAISE_DOWN
                            and raise_R <= FRONT_RAISE_DOWN
                        ):
                            front_attempt["return_confirm_frames"] += 1
                            if (
                                front_attempt["return_confirm_frames"]
                                >= RETURN_CONFIRM_FRAMES
                            ):
                                scored = score_front_attempt(
                                    front_attempt.copy()
                                )
                                apply_score(scored)
                                arm_at_down_front(
                                    raise_L,
                                    raise_R,
                                    elbow_L,
                                    elbow_R,
                                    clear_prior_hud=False,
                                )
                        else:
                            front_attempt["return_confirm_frames"] = 0

                elif setup_ready and phase == "UP" and not arm_ok_both:
                    if (
                        raise_L <= FRONT_RAISE_DOWN
                        and raise_R <= FRONT_RAISE_DOWN
                    ):
                        front_attempt["return_confirm_frames"] += 1
                        if (
                            front_attempt["return_confirm_frames"]
                            >= RETURN_CONFIRM_FRAMES
                        ):
                            scored = score_front_attempt(front_attempt)
                            apply_score(scored)
                            arm_at_down_front(
                                raise_L,
                                raise_R,
                                elbow_L,
                                elbow_R,
                                clear_prior_hud=False,
                            )
                    else:
                        front_attempt["return_confirm_frames"] = 0
                        update_front_rep_peaks(
                            front_attempt, raise_L, raise_R, frame_index
                        )
                        if max(raise_L, raise_R) >= FRONT_OVER_RAISE:
                            front_attempt["over_raise_confirm"] += 1
                            if (
                                front_attempt["over_raise_confirm"]
                                >= OVER_RAISE_CONFIRM_FRAMES
                            ):
                                front_attempt["over_raise"] = True
                        else:
                            front_attempt["over_raise_confirm"] = 0
                        if min(raise_L, raise_R) >= FRONT_RAISE_TOP:
                            front_attempt["top_confirm_frames"] += 1
                            if (
                                front_attempt["top_confirm_frames"]
                                >= TOP_CONFIRM_FRAMES
                            ):
                                front_attempt["reached_top"] = True
                        else:
                            front_attempt["top_confirm_frames"] = 0
                        front_attempt["rep_frame_count"] += 1

                sk_color = get_skeleton_color(
                    phase,
                    front_attempt.get("reached_top", False),
                    bad_flash_frames,
                    elbow_bent_live=elbow_bent_live,
                    alternating_warning=False,
                )
                last_skeleton_color = sk_color
                draw_skeleton = (
                    front_skeleton_draw_ok(
                        phase, raise_L, raise_R, arm_ok_L, arm_ok_R
                    )
                    and current_front_skeleton_visibility_ok(lm_list)
                )
                if draw_skeleton:
                    draw_front_raise_skeleton(image, lm_list, sk_color)
                    draw_front_angle_panel(
                        image, raise_L, elbow_L, raise_R, elbow_R
                    )
                if phase == "UNARMED":
                    live_label = "GET READY"
                    live_color = SKL_BLUE
                elif phase == "DOWN":
                    live_label = "READY"
                    live_color = SKL_BLUE
                elif phase == "UP" and front_attempt.get("reached_top"):
                    live_label = "GOOD HEIGHT"
                    live_color = SKL_GREEN
                elif phase == "UP":
                    live_label = "RAISING"
                    live_color = SKL_YELLOW
                else:
                    live_label = "FRONT RAISE"
                    live_color = COLOR_INFO
                tip = tip_for_front_state(
                    phase,
                    raise_L,
                    raise_R,
                    elbow_L,
                    elbow_R,
                    setup_ready,
                    flare_live=flare_live,
                    uneven_live=uneven_live,
                )
                draw_title_pill(image, "FRONT RAISE - FRONT VIEW")
                draw_bottom_status_bar(
                    image,
                    valid_count,
                    invalid_count,
                    live_label,
                    live_color,
                    last_rep_quality,
                    last_rep_detail,
                    tip,
                )
                last_raise_L = raise_L
                last_raise_R = raise_R
                last_elbow_L = elbow_L
                last_elbow_R = elbow_R
                last_raise_angle = min(raise_L, raise_R)
                last_elbow_angle = min(elbow_L, elbow_R)
                last_side = None
                last_lm_list = lm_list
                last_skeleton_drawn = draw_skeleton
                last_live_label = live_label
                last_live_color = live_color
                last_tip = tip
                if bad_flash_frames > 0:
                    bad_flash_frames -= 1
                writer.write(image)
                last_annotated_frame = image.copy()
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    user_quit = True
                    break
                frame_index += 1
                continue
            # ── Side-view pipeline (unchanged scoring / torso / far-arm) ──
            side = detector.selected_side

            # Remember arms-down samples during VIDEO startup even while the
            # strict full-body position gate is settling. This is only a
            # detector/arming state; it never scores a rep by itself.
            if (
                active_view == "side"
                and phase == "UNARMED"
                and lm_list
                and side is not None
            ):
                startup_raw = side_raise_points_with_vis(lm_list, side)
                if startup_raw is not None:
                    startup_raise = angle_from_xy(
                        startup_raw["hip"][:2],
                        startup_raw["shoulder"][:2],
                        startup_raw["wrist"][:2],
                    )
                    if startup_raise is not None and startup_raise <= RAISE_DOWN:
                        side_post_lock_down_frames = min(
                            SIDE_POST_LOCK_DOWN_FRAMES,
                            side_post_lock_down_frames + 1,
                        )
            gate_ok = False
            missing = []
            has_person = bool(lm_list)
            if lm_list and side is not None:
                gate_ok, missing = check_position_gate(lm_list, side)

            if gate_ok:
                posture_lost_frames = 0
                posture_stable_frames = min(
                    POSITION_STABLE_FRAMES, posture_stable_frames + 1
                )
            else:
                posture_stable_frames = 0
                posture_lost_frames += 1
            gate_ready = gate_ok and posture_stable_frames >= POSITION_STABLE_FRAMES
            if not gate_ready:
                if posture_lost_frames >= POSITION_LOST_RESET_FRAMES:
                    reset_session_for_lost_position()
                draw_position_gate_overlay(image, missing, has_person)
                if (
                    lm_list
                    and side is not None
                    and current_skeleton_visibility_ok(lm_list, side)
                ):
                    draw_raise_skeleton(image, lm_list, side, SKL_BLUE, None)
                draw_title_pill(image, "FRONT RAISE - SIDE VIEW")
                last_live_label = "POSITION YOURSELF"
                last_live_color = COLOR_WARN
                last_tip = "Get side-on so shoulder, elbow, wrist, and hip are visible."
                draw_bottom_status_bar(
                    image,
                    valid_count,
                    invalid_count,
                    last_live_label,
                    last_live_color,
                    last_rep_quality,
                    last_rep_detail,
                    last_tip,
                )
                writer.write(image)
                last_annotated_frame = image.copy()
                last_lm_list = lm_list if lm_list else None
                last_side = side
                last_skeleton_drawn = False
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    user_quit = True
                    break
                frame_index += 1
                continue
            if previous_side_name is not None and side["name"] != previous_side_name:
                angle_smoother.reset()
            previous_side_name = side["name"]
            raw_points = side_raise_points_with_vis(lm_list, side)
            if raw_points is None:
                draw_position_gate_overlay(image, ["Arm landmarks"], True)
                if current_skeleton_visibility_ok(lm_list, side):
                    draw_raise_skeleton(image, lm_list, side, SKL_BLUE, None)
                    raw_gate = side_raise_points_with_vis(lm_list, side)
                    if raw_gate is not None:
                        gate_raise = angle_from_xy(
                            raw_gate["hip"][:2],
                            raw_gate["shoulder"][:2],
                            raw_gate["wrist"][:2],
                        )
                        gate_elbow = angle_from_xy(
                            raw_gate["shoulder"][:2],
                            raw_gate["elbow"][:2],
                            raw_gate["wrist"][:2],
                        )
                        draw_side_angle_panel(image, gate_raise, gate_elbow)
                draw_title_pill(image, "FRONT RAISE - SIDE VIEW")
                last_live_label = "POSITION YOURSELF"
                last_live_color = COLOR_WARN
                last_tip = "Keep your working arm and hip fully in view."
                draw_bottom_status_bar(
                    image,
                    valid_count,
                    invalid_count,
                    last_live_label,
                    last_live_color,
                    last_rep_quality,
                    last_rep_detail,
                    last_tip,
                )
                writer.write(image)
                last_annotated_frame = image.copy()
                last_skeleton_drawn = False
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    user_quit = True
                    break
                frame_index += 1
                continue
            raise_angle, elbow_angle = angle_smoother.update(raw_points)
            if raise_angle is None or elbow_angle is None:
                draw_position_gate_overlay(image, ["Arm angles"], True)
                if current_skeleton_visibility_ok(lm_list, side):
                    draw_raise_skeleton(image, lm_list, side, SKL_BLUE, None)
                draw_title_pill(image, "FRONT RAISE - SIDE VIEW")
                last_live_label = "POSITION YOURSELF"
                last_live_color = COLOR_WARN
                last_tip = "Keep your working arm fully in view."
                draw_bottom_status_bar(
                    image,
                    valid_count,
                    invalid_count,
                    last_live_label,
                    last_live_color,
                    last_rep_quality,
                    last_rep_detail,
                    last_tip,
                )
                writer.write(image)
                last_annotated_frame = image.copy()
                last_skeleton_drawn = False
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    user_quit = True
                    break
                frame_index += 1
                continue

            held_points = angle_smoother.landmark_state
            arm_ok = (
                held_points is not None
                and arm_landmarks_ok(
                    held_points["shoulder"],
                    held_points["elbow"],
                    held_points["wrist"],
                )
            )
            # Soft setup gate: draw skeleton once landmarks pass; arm scoring
            # only after a short DOWN confirm (not a long strict hold).
            if setup_pose_ok(raise_angle) and arm_ok:
                setup_lost_frames = 0
                setup_ready_frames = min(
                    SETUP_CONFIRM_FRAMES, setup_ready_frames + 1
                )
                if setup_ready_frames >= SETUP_CONFIRM_FRAMES:
                    setup_ready = True
            elif phase == "UP":
                # Mid-rep: keep setup armed so skeleton stays visible.
                setup_lost_frames = 0
            else:
                setup_ready_frames = 0
                setup_lost_frames += 1
                if setup_lost_frames >= SETUP_LOST_FRAMES and phase != "UP":
                    setup_ready = False
                    if phase != "UNARMED":
                        phase = "UNARMED"
                        down_ready_frames = 0
                        attempt = reset_attempt_state()
                        far_watching = False
                        far_lifts = []
                        down_far_lifts = []
            elbow_bent_live = elbow_angle < ELBOW_BENT_MAX

            # Match the existing front-view first-rep arming behavior. If
            # arms-down was observed during startup and the user has already
            # begun the first raise, enter UP directly. All normal side scoring
            # rules still apply to the resulting rep.
            if (
                active_view == "side"
                and phase == "UNARMED"
                and side_post_lock_down_frames >= SIDE_POST_LOCK_DOWN_FRAMES
                and arm_ok
                and raise_angle >= RAISE_LEAVE_DOWN
            ):
                setup_ready = True
                phase = "UP"
                last_rep_quality = None
                last_rep_detail = ""
                bad_flash_frames = 0
                start_far_arm_watch(lm_list, side)
                attempt["rep_start_raise"] = raise_angle
                update_rep_peak(attempt, raise_angle, frame_index)
                attempt["rep_min_elbow"] = elbow_angle
                attempt["rep_frame_count"] = 1
                attempt["top_confirm_frames"] = 0
                attempt["return_confirm_frames"] = 0
                attempt["reached_top"] = False
                attempt["over_raise"] = False
                attempt["elbow_bent"] = False
                attempt["over_raise_confirm"] = 0
                attempt["elbow_bent_confirm"] = (
                    1 if elbow_angle < ELBOW_BENT_MAX else 0
                )
                signed_lean, _mag, lean_dir, lean_facing = read_torso_lean(
                    lm_list, side
                )
                init_torso_tracking(
                    attempt, signed_lean, lean_dir, lean_facing
                )
                side_post_lock_down_frames = 0

            # ── State machine (setup_ready); elbow latch does not need arm_ok ─
            if setup_ready:
                if post_score_cooldown > 0:
                    post_score_cooldown -= 1
                # Bent-elbow latch in UP even when arm_landmarks_ok fails.
                if phase == "UP":
                    if (
                        attempt["rep_min_elbow"] is None
                        or elbow_angle < attempt["rep_min_elbow"]
                    ):
                        attempt["rep_min_elbow"] = elbow_angle
                    if elbow_bent_live:
                        attempt["elbow_bent_confirm"] += 1
                        if (
                            attempt["elbow_bent_confirm"]
                            >= ELBOW_BENT_CONFIRM_FRAMES
                        ):
                            attempt["elbow_bent"] = True
                    else:
                        attempt["elbow_bent_confirm"] = 0
            if setup_ready and arm_ok:
                if phase == "UNARMED":
                    if raise_angle <= RAISE_DOWN:
                        down_ready_frames += 1
                    else:
                        down_ready_frames = 0
                    if down_ready_frames >= DOWN_READY_FRAMES:
                        arm_at_down(raise_angle, elbow_angle, clear_prior_hud=True)
                elif phase == "DOWN":
                    # Leave-down only with near-straight elbow (blocks curl-only UP).
                    if raise_angle >= RAISE_LEAVE_DOWN:
                        # Enter UP from raise height alone. A bent elbow must
                        # still count as a repetition; the existing UP-state
                        # elbow confirmation latches it as INVALID instead of
                        # silently discarding the repetition.
                        phase = "UP"
                        last_rep_quality = None
                        last_rep_detail = ""
                        bad_flash_frames = 0
                        start_far_arm_watch(lm_list, side)
                        attempt["rep_start_raise"] = (
                            attempt["rep_start_raise"]
                            if attempt["rep_start_raise"] is not None
                            else raise_angle
                        )
                        update_rep_peak(attempt, raise_angle, frame_index)
                        attempt["rep_min_elbow"] = elbow_angle
                        attempt["rep_frame_count"] = 1
                        attempt["top_confirm_frames"] = 0
                        attempt["return_confirm_frames"] = 0
                        attempt["reached_top"] = False
                        attempt["over_raise"] = False
                        attempt["elbow_bent"] = False
                        attempt["over_raise_confirm"] = 0
                        attempt["elbow_bent_confirm"] = (
                            1 if elbow_angle < ELBOW_BENT_MAX else 0
                        )
                        signed_lean, _mag, lean_dir, lean_facing = read_torso_lean(
                            lm_list, side
                        )
                        init_torso_tracking(
                            attempt, signed_lean, lean_dir, lean_facing
                        )
                    elif post_score_cooldown > 0:
                        if raise_angle <= RAISE_DOWN:
                            attempt["rep_start_raise"] = raise_angle
                            attempt["rep_peak_raise"] = float(raise_angle)
                            attempt["rep_peak_frame"] = int(frame_index)
                            attempt["rep_min_elbow"] = elbow_angle
                    else:
                        # Far arm moved while primary is static -> flag for UP UI.
                        lift = far_arm_lift(lm_list, other_side(side))
                        if lift is not None:
                            if not down_far_lifts:
                                down_far_ref_upper_arm_px = primary_upper_arm_px(
                                    lm_list, side
                                )
                            down_far_lifts.append(lift)
                            if len(down_far_lifts) >= FAR_MIN_SAMPLES:
                                down_result = evaluate_far_arm_static(
                                    down_far_lifts, down_far_ref_upper_arm_px
                                )
                                if down_result is False:
                                    alternating_warning = True
                        attempt["rep_start_raise"] = raise_angle
                        update_rep_peak(attempt, raise_angle, frame_index)
                        attempt["rep_min_elbow"] = elbow_angle

                elif phase == "UP":
                    attempt["rep_frame_count"] += 1
                    if far_watching:
                        lift = far_arm_lift(lm_list, other_side(side))
                        if lift is not None:
                            far_lifts.append(lift)
                        # Latch MOVED as soon as far range is large (kills re-warn).
                        if len(far_lifts) >= FAR_MIN_SAMPLES:
                            up_far = evaluate_far_arm_static(
                                far_lifts, far_ref_upper_arm_px
                            )
                            if up_far is False:
                                far_moved_this_up = True
                                alternating_warning = False
                    update_rep_peak(attempt, raise_angle, frame_index)
                    if raise_angle >= OVER_RAISE:
                        attempt["over_raise_confirm"] += 1
                        if (
                            attempt["over_raise_confirm"]
                            >= OVER_RAISE_CONFIRM_FRAMES
                        ):
                            attempt["over_raise"] = True
                    else:
                        attempt["over_raise_confirm"] = 0

                    signed_lean, lean_mag, lean_dir, lean_facing = read_torso_lean(
                        lm_list, side
                    )
                    if lean_facing is not None:
                        attempt["lean_facing"] = lean_facing
                    update_torso_tracking(
                        attempt, signed_lean, lean_mag, lean_dir, raise_angle
                    )

                    if raise_angle >= RAISE_TOP:
                        attempt["top_confirm_frames"] += 1
                        if attempt["top_confirm_frames"] >= TOP_CONFIRM_FRAMES:
                            attempt["reached_top"] = True
                    else:
                        attempt["top_confirm_frames"] = 0

                    if raise_angle <= RAISE_DOWN:
                        attempt["return_confirm_frames"] += 1
                        if attempt["return_confirm_frames"] >= RETURN_CONFIRM_FRAMES:
                            finalize_torso_swing(attempt)
                            completed_attempt = attempt.copy()
                            scored = score_attempt(completed_attempt)
                            apply_score(scored)
                            arm_at_down(
                                raise_angle,
                                elbow_angle,
                                clear_prior_hud=False,
                                from_up_rep=True,
                            )
                    else:
                        attempt["return_confirm_frames"] = 0
            elif setup_ready and phase == "UP" and not arm_ok:
                # Still allow return-to-down scoring when bent arm fails arm_ok.
                if raise_angle <= RAISE_DOWN:
                    attempt["return_confirm_frames"] += 1
                    if attempt["return_confirm_frames"] >= RETURN_CONFIRM_FRAMES:
                        finalize_torso_swing(attempt)
                        scored = score_attempt(attempt)
                        apply_score(scored)
                        arm_at_down(
                            raise_angle,
                            elbow_angle,
                            clear_prior_hud=False,
                            from_up_rep=True,
                        )
                else:
                    attempt["return_confirm_frames"] = 0
                    update_rep_peak(attempt, raise_angle, frame_index)
                    signed_lean, lean_mag, lean_dir, lean_facing = read_torso_lean(
                        lm_list, side
                    )
                    if lean_facing is not None:
                        attempt["lean_facing"] = lean_facing
                    update_torso_tracking(
                        attempt, signed_lean, lean_mag, lean_dir, raise_angle
                    )
                    if raise_angle >= OVER_RAISE:
                        attempt["over_raise_confirm"] += 1
                        if (
                            attempt["over_raise_confirm"]
                            >= OVER_RAISE_CONFIRM_FRAMES
                        ):
                            attempt["over_raise"] = True
                    else:
                        attempt["over_raise_confirm"] = 0
                    if raise_angle >= RAISE_TOP:
                        attempt["top_confirm_frames"] += 1
                        if attempt["top_confirm_frames"] >= TOP_CONFIRM_FRAMES:
                            attempt["reached_top"] = True
                    else:
                        attempt["top_confirm_frames"] = 0
                    attempt["rep_frame_count"] += 1
            # ── Draw HUD ────────────────────────────────────────────────────
            show_alternating = (
                (alternating_warning and phase == "UP")
                or alternating_hold_frames > 0
            )
            sk_color = get_skeleton_color(
                phase,
                attempt.get("reached_top", False),
                bad_flash_frames,
                elbow_bent_live=elbow_bent_live,
                alternating_warning=show_alternating,
            )
            last_skeleton_color = sk_color
            # Soft draw: full-body gate already passed; draw only when in-rep
            # or soft arms-down (raw MediaPipe XY; no position-EMA lag).
            draw_skeleton = (
                skeleton_draw_ok(phase, raise_angle, arm_ok)
                and current_skeleton_visibility_ok(lm_list, side)
            )
            if draw_skeleton:
                draw_raise_skeleton(image, lm_list, side, sk_color, None)
                draw_side_angle_panel(image, raise_angle, elbow_angle)
            if show_alternating:
                live_label = "Please, BOTH ARMS MOVE TOGETHER"
                live_color = SKL_YELLOW
            elif phase == "UNARMED":
                live_label = "GET READY"
                live_color = SKL_BLUE
            elif phase == "DOWN":
                live_label = "READY"
                live_color = SKL_BLUE
            elif phase == "UP" and attempt.get("reached_top"):
                live_label = "GOOD HEIGHT"
                live_color = SKL_GREEN
            elif phase == "UP":
                live_label = "RAISING"
                live_color = SKL_YELLOW
            else:
                live_label = "FRONT RAISE"
                live_color = COLOR_INFO
            tip = tip_for_state(
                phase,
                raise_angle,
                elbow_angle,
                setup_ready,
                alternating_warning=show_alternating,
            )
            draw_title_pill(image, "FRONT RAISE - SIDE VIEW")
            draw_bottom_status_bar(
                image,
                valid_count,
                invalid_count,
                live_label,
                live_color,
                last_rep_quality,
                last_rep_detail,
                tip,
            )
            last_raise_angle = raise_angle
            last_elbow_angle = elbow_angle
            last_side = side
            last_lm_list = lm_list
            last_skeleton_drawn = draw_skeleton
            last_live_label = live_label
            last_live_color = live_color
            last_tip = tip
            if bad_flash_frames > 0:
                bad_flash_frames -= 1
            if alternating_hold_frames > 0:
                alternating_hold_frames -= 1
                if alternating_hold_frames == 0:
                    alternating_warning = False
            writer.write(image)
            last_annotated_frame = image.copy()
            cv2.imshow(window_title, image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frame_index += 1
        # EOF / quit: score an open UP attempt if it was a real motion.
        # This intentionally preserves the final rep even when the video ends
        # before the normal return-to-DOWN confirmation completes.
        if phase == "UP":
            if last_locked_view == "front":
                scored = score_front_attempt(front_attempt.copy())
                apply_score(scored)
            else:
                finalize_far_arm_warning()
                finalize_torso_swing(attempt)
                completed_attempt = attempt.copy()
                scored = score_attempt(completed_attempt)
                apply_score(scored)
    finally:
        detector.close()
        if visual_detector is not None:
            visual_detector.close()
        if webcam_stream is not None:
            webcam_stream.release()
        elif cap is not None:
            cap.release()
        writer.release()
        cv2.destroyAllWindows()
    print(f"Valid reps   : {valid_count}")
    print(f"Invalid reps : {invalid_count}")
    print(f"Saved        : {output_path}")
if __name__ == "__main__":
    main()