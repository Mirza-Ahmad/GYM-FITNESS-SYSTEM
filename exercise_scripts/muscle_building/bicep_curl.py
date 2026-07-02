"""
bicep_curl_checker.py
Supports side + front bicep curl form checking.
Updates:
- Side view and front view validation preserved.
- UI cards show the actual warning/error message when an issue occurs.
- Bottom tip is kept on its own line and clipped safely if needed.
- Elbow drift direction now determined by signed ratio + facing direction
  (determine_side_facing / classify_drift_direction_by_signed_ratio)
  instead of raw z-depth, for more reliable side-view results.
- View detection (detect_view) improved: uses nose-outside-shoulder signal
  and hip-width ratio in addition to shoulder-width and z-depth heuristics.
- Front symmetry validation removed for now.
- Front elbow flare uses center-line outward distance from torso.
- Front elbow flare thresholds: GOOD <= 0.10, MINOR/WARNING <= 0.18, ERROR > 0.18.
- Video rep counting is strict: any WARNING or ERROR during a rep is counted as BAD.
STABILITY UPDATE (front-view flare false positives):
- Root cause found: flare_ratio = outward_px / shoulder_width_px is extremely
  sensitive when shoulder_width_px is small (partial rotation, distance from
  camera, momentary landmark noise). A 60-80px shoulder width turns a few
  pixels of jitter into a large ratio swing, crossing GOOD -> ERROR even when
  the person's real-world form hasn't changed.
- Fix: shoulder width is now smoothed with an EMA (FrontFormStabilizer) and a
  minimum-reliable-width guard falls back to the stabilized width whenever the
  raw per-frame width collapses. flare_ratio itself is also smoothed with an
  EMA before thresholding, so a brief noisy stretch cannot flip the
  classification by itself.
- Rep validity is no longer decided by a small fixed frame count
  (BAD_FORM_CONSECUTIVE_ERROR_FRAMES), which was effectively equivalent to a
  single ~200ms glitch at 15fps and scaled inconsistently with process_fps.
  It is now decided by elapsed time: a rep is BAD only if an ERROR condition
  is sustained continuously for CONTINUOUS_ERROR_BAD_MS, OR if ERROR time
  makes up at least ERROR_RATIO_BAD of the active (non-DOWN) curl time.
- Low-confidence frames (small/unreliable shoulder width or low landmark
  visibility) are capped at WARNING instead of ERROR, since we cannot be
  confident enough in a noisy frame to invalidate a whole rep from it.
"""
import sys
import math
import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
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
    for d in [
        MODELS_DIR,
        MUSCLE_BUILDING_TEST_IMAGES,
        MUSCLE_BUILDING_PROCESSED_IMAGES,
        MUSCLE_BUILDING_TEST_VIDEOS,
        MUSCLE_BUILDING_PROCESSED_VIDEOS,
    ]:
        os.makedirs(d, exist_ok=True)
ensure_directories()
ARM_DOWN_ANGLE = 160
ARM_UP_ANGLE = 30
SPINE_MAX_LEAN = 12
ELBOW_CENTER_RATIO = 0.12
ELBOW_MINOR_RATIO = 0.25
# Front elbow flare thresholds for video counting.
# GOOD <= 0.22, WARNING <= 0.32, ERROR > 0.32.
# The previous 0.25 ERROR threshold was too sensitive and marked nearly
# every front-view curl as BAD.
FRONT_FLARE_GOOD_RATIO = 0.22
FRONT_FLARE_MINOR_RATIO = 0.32
# ---------------------------------------------------------------------------
# Front-view measurement stability settings (new)
# ---------------------------------------------------------------------------
# EMA weight applied to each new raw shoulder-width sample. Lower = smoother/
# slower to react, higher = follows the raw signal more closely.
SHOULDER_WIDTH_SMOOTHING_ALPHA = 0.25
# EMA weight applied to each new raw flare-ratio sample.
FLARE_SMOOTHING_ALPHA = 0.35
# If the raw shoulder width in a frame drops below this fraction of the frame
# width, it's treated as unreliable and the stabilized width is used instead.
MIN_RELIABLE_SHOULDER_WIDTH_RATIO = 0.10
# If raw shoulder width drops more than this fraction below the stabilized
# value, it's also treated as an unreliable/rotated-frame reading.
MIN_RELIABLE_SHOULDER_WIDTH_DROP = 0.70
# Landmark visibility below this is considered low-confidence for flare calc.
LOW_VISIBILITY_THRESHOLD = 0.65
# Front-view left/right synchronization / symmetry thresholds.
# Single noisy frames should not make a rep bad; the counter below requires
# a sustained duration of ERROR before classifying the whole rep as BAD.
FRONT_SYMMETRY_ANGLE_GOOD_DEG = 18
FRONT_SYMMETRY_ANGLE_MINOR_DEG = 35
FRONT_SYMMETRY_WRIST_GOOD_RATIO = 0.12
FRONT_SYMMETRY_WRIST_MINOR_RATIO = 0.25
FRONT_SYMMETRY_MIN_ACTIVE_ANGLE = 65
FRONT_SYMMETRY_MAX_ACTIVE_ANGLE = 145
# ---------------------------------------------------------------------------
# Rep-validity timing settings (replaces the old fixed frame-count rule)
# ---------------------------------------------------------------------------
# A rep is BAD if ERROR persists continuously for at least this many ms.
CONTINUOUS_ERROR_BAD_MS = 350
# A rep is also BAD if ERROR time makes up at least this fraction of the
# active (non-DOWN) curling time, once enough active time has accumulated.
ERROR_RATIO_BAD = 0.30
# Minimum active curl time (ms) required before the ratio rule is evaluated,
# so a rep that's barely started isn't judged on too little data.
MIN_ACTIVE_MS_FOR_RATIO_CHECK = 250
SIDE_VIEW_MAX_SHOULDER_WIDTH_RATIO = 0.16
FRONT_VIEW_MIN_SHOULDER_WIDTH_RATIO = 0.22
SIDE_DEPTH_MIN_Z_DIFF = 0.18
FRONT_DEPTH_MAX_Z_DIFF = 0.12
Z_EPSILON = 0.005
# Side-view primary arm selection.
# Keep MediaPipe landmark visibility and use it as the main signal.
# The side with consistently higher shoulder/elbow/wrist/hip visibility is treated
# as the real camera-facing side. Z-depth is used only to corroborate/tie-break.
SIDE_ARM_VISIBILITY_LOCK_DELTA = 0.08
SIDE_ARM_DEPTH_LOCK_DELTA = 0.04
SIDE_ARM_SWITCH_DROP_FRAMES = 8
SIDE_ARM_LOCK_AFTER = 5
SIDE_ARM_VISIBILITY_WEIGHT = 0.75
SIDE_ARM_DEPTH_WEIGHT = 0.25
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
COLOR_BONE = (255, 190, 80)
COLOR_TORSO = (255, 255, 255)
COLOR_DROP = (220, 220, 220)
COLOR_JOINT = (255, 255, 255)
COLOR_GOOD = (60, 200, 60)
COLOR_INFO = (220, 220, 220)
COLOR_WARN = (30, 180, 220)
COLOR_BAD = (60, 60, 220)
COLOR_TEXT = (255, 255, 255)
COLOR_TEXT_SHADOW = (0, 0, 0)
LEVEL_GOOD = "GOOD"
LEVEL_INFO = "INFO"
LEVEL_WARNING = "WARNING"
LEVEL_ERROR = "ERROR"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/"
    "pose_landmarker_full.task"
)
def ensure_model_downloaded():
    if not os.path.exists(MODEL_FILE):
        print(f"Downloading pose model to {MODEL_FILE} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        print("Download complete.")
    return MODEL_FILE
    
def xy(p):
    return p[0], p[1]

def midpoint(a, b):
    return (
        (a[0] + b[0]) / 2.0,
        (a[1] + b[1]) / 2.0,
        (a[2] + b[2]) / 2.0,
    )
def angle_between_three_points(a, b, c):
    ax, ay = xy(a)
    bx, by = xy(b)
    cx, cy = xy(c)
    v1 = (ax - bx, ay - by)
    v2 = (cx - bx, cy - by)
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    len1 = math.hypot(*v1)
    len2 = math.hypot(*v2)
    cos_a = max(-1.0, min(1.0, dot / (len1 * len2 + 1e-9)))
    return math.degrees(math.acos(cos_a))

def spine_lean_angle(hip, shoulder):
    hx, hy = xy(hip)
    sx, sy = xy(shoulder)
    torso = (sx - hx, sy - hy)
    vertical = (0.0, -1.0)
    dot = torso[0] * vertical[0] + torso[1] * vertical[1]
    length = math.hypot(*torso)
    cos_a = max(-1.0, min(1.0, dot / (length + 1e-9)))
    return math.degrees(math.acos(cos_a))

def signed_elbow_position(elbow, shoulder, hip):
    ex, ey = xy(elbow)
    sx, sy = xy(shoulder)
    hx, hy = xy(hip)
    torso_dx = hx - sx
    torso_dy = hy - sy
    torso_len = math.hypot(torso_dx, torso_dy)
    if torso_len < 1e-9:
        return 0.0
    elbow_dx = ex - sx
    elbow_dy = ey - sy
    cross = torso_dx * elbow_dy - torso_dy * elbow_dx
    return cross / (torso_len * torso_len)

def classify_spine(spine_angle):
    if spine_angle <= SPINE_MAX_LEAN:
        return LEVEL_GOOD, "STRAIGHT", COLOR_GOOD, f"Spine straight ({spine_angle:.1f} deg)"
    return LEVEL_ERROR, "LEANING", COLOR_BAD, f"Spine leaning {spine_angle:.1f} deg"

def classify_drift_magnitude(abs_ratio):
    if abs_ratio <= ELBOW_CENTER_RATIO:
        return "centered"
    if abs_ratio <= ELBOW_MINOR_RATIO:
        return "minor"
    return "major"

def get_front_depth_direction(points, side):
    nose = points.get("nose")
    shoulder = points.get(f"{side}_shoulder")
    if nose is None or shoulder is None:
        return "unknown"
    return "front_closer" if nose[2] < shoulder[2] else "front_farther"

def classify_drift_direction_by_z(elbow, shoulder, hip, front_depth_direction):
    elbow_z = elbow[2]
    torso_z = (shoulder[2] + hip[2]) / 2.0
    dz = elbow_z - torso_z
    if abs(dz) <= Z_EPSILON:
        return "forward", dz
    elbow_closer = dz < 0
    if front_depth_direction == "front_closer":
        direction = "forward" if elbow_closer else "backward"
    elif front_depth_direction == "front_farther":
        direction = "backward" if elbow_closer else "forward"
    else:
        direction = "forward" if elbow_closer else "backward"
    return direction, dz

def determine_side_facing(points, side):
    nose = points.get("nose")
    shoulder = points.get(f"{side}_shoulder")
    if nose is None or shoulder is None:
        return "unknown"
    return "right" if nose[0] > shoulder[0] else "left"

def classify_drift_direction_by_signed_ratio(signed_ratio, facing):
    # Side-view correction:
    # If the person faces right, a negative signed_ratio means the elbow is in front.
    # If the person faces left, a positive signed_ratio means the elbow is in front.
    if facing == "right":
        return "forward" if signed_ratio < 0 else "backward"
    if facing == "left":
        return "forward" if signed_ratio > 0 else "backward"
    return "forward" if signed_ratio < 0 else "backward"

def classify_side_elbow(signed_ratio, elbow_angle, elbow, shoulder, hip, side_facing):
    abs_ratio = abs(signed_ratio)
    magnitude = classify_drift_magnitude(abs_ratio)
    direction = classify_drift_direction_by_signed_ratio(signed_ratio, side_facing)
    elbow_depth_offset = elbow[2] - ((shoulder[2] + hip[2]) / 2.0)
    is_down = elbow_angle >= ARM_DOWN_ANGLE
    is_up = elbow_angle <= ARM_UP_ANGLE
    phase = "DOWN" if is_down else ("UP" if is_up else "MID")
    if magnitude == "centered":
        if is_down:
            return LEVEL_INFO, "NEAR RIBCAGE", COLOR_INFO, "Arm down, elbow centered", elbow_depth_offset
        return LEVEL_GOOD, "NEAR RIBCAGE", COLOR_GOOD, "Elbow tight to ribcage", elbow_depth_offset
    if magnitude == "minor":
        status = "DRIFT FORWARD" if direction == "forward" else "DRIFT BACKWARD"
        return LEVEL_WARNING, status, COLOR_WARN, f"Elbow drifting {direction}", elbow_depth_offset
    status = "TOO FAR FORWARD" if direction == "forward" else "TOO FAR BACKWARD"
    return LEVEL_ERROR, status, COLOR_BAD, f"Elbow {direction} too far ({phase})", elbow_depth_offset

# ---------------------------------------------------------------------------
# Front-view elbow flare: stabilization helpers (new)
# ---------------------------------------------------------------------------
class FrontFormStabilizer:
    """
    Holds per-video running state that stabilizes the front-view flare
    calculation across frames:

    1. shoulder_width EMA: raw per-frame shoulder width is noisy (partial
       rotation, distance changes, landmark jitter). A small width acts as a
       tiny denominator and blows up flare_ratio for a normal few-pixel
       offset. We keep a smoothed "stable" width and fall back to it whenever
       the raw width looks unreliable (too small vs. frame size, or a big
       sudden drop vs. the stabilized value).

    2. flare_ratio EMA per side: even with a stabilized width, a single noisy
       frame can nudge the ratio near a threshold. Smoothing the ratio itself
       means a brief spike doesn't flip GOOD/WARNING/ERROR by itself.
    """

    def __init__(
        self,
        width_alpha=SHOULDER_WIDTH_SMOOTHING_ALPHA,
        flare_alpha=FLARE_SMOOTHING_ALPHA,
    ):
        self.width_alpha = width_alpha
        self.flare_alpha = flare_alpha
        self.stable_shoulder_width = None
        self.flare_ema = {"left": None, "right": None}

    def update_shoulder_width(self, raw_width):
        """Call once per processed frame (not once per side)."""
        if raw_width is None or raw_width <= 1e-6:
            return self.stable_shoulder_width
        if self.stable_shoulder_width is None:
            self.stable_shoulder_width = raw_width
        else:
            self.stable_shoulder_width = (
                self.width_alpha * raw_width
                + (1 - self.width_alpha) * self.stable_shoulder_width
            )
        return self.stable_shoulder_width

    def effective_width(self, raw_width, frame_width):
        """Return the width to actually use for this frame's flare calc."""
        stable = self.stable_shoulder_width
        if stable is None or stable <= 1e-6:
            return raw_width
        min_reliable = max(frame_width * MIN_RELIABLE_SHOULDER_WIDTH_RATIO, 1.0)
        if raw_width < min_reliable or raw_width < stable * MIN_RELIABLE_SHOULDER_WIDTH_DROP:
            return stable
        return raw_width

    def is_width_low_confidence(self, raw_width, frame_width):
        stable = self.stable_shoulder_width
        min_reliable = max(frame_width * MIN_RELIABLE_SHOULDER_WIDTH_RATIO, 1.0)
        if raw_width < min_reliable:
            return True
        if stable is not None and raw_width < stable * MIN_RELIABLE_SHOULDER_WIDTH_DROP:
            return True
        return False

    def smooth_flare(self, side, raw_ratio):
        prev = self.flare_ema.get(side)
        if prev is None:
            smoothed = raw_ratio
        else:
            smoothed = self.flare_alpha * raw_ratio + (1 - self.flare_alpha) * prev
        self.flare_ema[side] = smoothed
        return smoothed

    def reset(self):
        self.stable_shoulder_width = None
        self.flare_ema = {"left": None, "right": None}


def compute_front_flare_ratio(elbow, shoulder, shoulder_width, torso_center_x):
    """
    Front-view elbow flare using the body center line.

    Compare how far the elbow is from the body center compared with the
    shoulder. If the elbow is farther away from the body center than the
    shoulder, it is flaring outward.

        shoulder_from_center = abs(shoulder.x - torso_center_x)
        elbow_from_center    = abs(elbow.x - torso_center_x)
        flare_ratio = max(0, elbow_from_center - shoulder_from_center) / shoulder_width
    """
    if shoulder_width < 1e-9:
        return 0.0
    shoulder_from_center = abs(shoulder[0] - torso_center_x)
    elbow_from_center = abs(elbow[0] - torso_center_x)
    elbow_outward_distance = max(0.0, elbow_from_center - shoulder_from_center)
    return elbow_outward_distance / shoulder_width


def classify_flare_level(flare_ratio, low_confidence=False):
    """
    Thresholds:
      GOOD    <= FRONT_FLARE_GOOD_RATIO
      WARNING <= FRONT_FLARE_MINOR_RATIO
      ERROR   > FRONT_FLARE_MINOR_RATIO

    When the reading is low-confidence (small/unreliable shoulder width or
    low landmark visibility), an over-threshold reading is capped at WARNING
    instead of ERROR: we are not confident enough in a single noisy frame to
    invalidate a whole rep from it.
    """
    if flare_ratio <= FRONT_FLARE_GOOD_RATIO:
        return LEVEL_GOOD, "ELBOW CLOSE", COLOR_GOOD, "Elbow close to torso"

    if flare_ratio <= FRONT_FLARE_MINOR_RATIO:
        return LEVEL_WARNING, "SLIGHT FLARE", COLOR_WARN, "Keep elbow closer to torso"

    if low_confidence:
        return (
            LEVEL_WARNING,
            "POSSIBLE FLARE (LOW CONF)",
            COLOR_WARN,
            "Uncertain reading (adjust camera angle/distance)",
        )

    return LEVEL_ERROR, "ELBOW FLARED", COLOR_BAD, "Keep elbow close to torso"


def classify_front_elbow_flare(elbow, shoulder, shoulder_width, torso_center_x, low_confidence=False):
    """Backward-compatible single-call wrapper (no smoothing/stabilizer)."""
    if shoulder_width < 1e-9:
        return LEVEL_ERROR, "UNKNOWN", COLOR_BAD, "Could not validate elbow flare", 0.0
    flare_ratio = compute_front_flare_ratio(elbow, shoulder, shoulder_width, torso_center_x)
    level, status, color, tip = classify_flare_level(flare_ratio, low_confidence=low_confidence)
    return level, status, color, tip, flare_ratio

def detect_view(points):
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

    # Side-view protection:
    # In a true side view, the face/nose often moves outside the horizontal
    # shoulder range. This fixes cases where shoulder width looks wide enough
    # for front view, but the person is actually turned sideways.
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

    # IMPORTANT VIDEO FIX:
    # In a real side view, MediaPipe can still detect both left/right shoulders and hips.
    # That makes width_ratio and hip_width_ratio look like a front view.
    # So depth must be allowed to override width-based front detection.
    # FRONT_DEPTH_MAX_Z_DIFF was already defined, but the old detect_view() did not use it
    # inside strong_front. Because of that, side videos were locked/calculated as FRONT.
    side_depth_signal = avg_z_diff >= FRONT_DEPTH_MAX_Z_DIFF

    # Side view:
    # Shoulders/hips overlap, hips are too narrow, head is outside shoulder range,
    # or left/right body landmarks have clear depth separation.
    strong_side = (
        side_head_signal
        or width_ratio <= SIDE_VIEW_MAX_SHOULDER_WIDTH_RATIO
        or hip_width_ratio <= 0.25
        or side_depth_signal
    )

    # Front view:
    # Shoulders should be wide, hips should also have visible width,
    # the head should not be outside the shoulder range,
    # and left/right shoulders/hips should NOT have strong depth separation.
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

def get_body_points(image_bgr, model_path):
    height, width = image_bgr.shape[:2]
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
    )
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)
    if not result.pose_landmarks:
        return None
    landmarks_list = result.pose_landmarks[0]
    index_map = {
        "nose": NOSE,
        "left_shoulder": LEFT_SHOULDER,
        "left_elbow": LEFT_ELBOW,
        "left_wrist": LEFT_WRIST,
        "left_hip": LEFT_HIP,
        "right_shoulder": RIGHT_SHOULDER,
        "right_elbow": RIGHT_ELBOW,
        "right_wrist": RIGHT_WRIST,
        "right_hip": RIGHT_HIP,
    }
    points = {}
    for name, idx in index_map.items():
        lm = landmarks_list[idx]
        if lm.visibility > 0.5:
            points[name] = (lm.x * width, lm.y * height, lm.z, lm.visibility)
    return points


def landmark_visibility(points, name):
    p = points.get(name) if points else None
    if p is None:
        return 0.0
    if len(p) >= 4:
        return float(p[3])
    return 1.0


def side_visibility_score(points, side):
    names = [
        f"{side}_shoulder",
        f"{side}_elbow",
        f"{side}_wrist",
        f"{side}_hip",
    ]
    return sum(landmark_visibility(points, name) for name in names) / len(names)


def side_average_z(points, side):
    names = [
        f"{side}_shoulder",
        f"{side}_elbow",
        f"{side}_wrist",
        f"{side}_hip",
    ]
    zs = []
    for name in names:
        p = points.get(name) if points else None
        if p is not None:
            zs.append(p[2])
    if not zs:
        return None
    return sum(zs) / len(zs)


def side_landmark_count(points, side):
    names = [
        f"{side}_shoulder",
        f"{side}_elbow",
        f"{side}_wrist",
        f"{side}_hip",
    ]
    return sum(1 for name in names if points and points.get(name) is not None)


def side_selection_signal(points):
    """
    Return the best side-view primary arm using visibility first and z-depth second.

    This intentionally does NOT use elbow error level or form quality, because those
    are exercise-validation outcomes, not camera-facing-side signals.
    """
    if not points:
        return None, {
            "left_visibility": 0.0,
            "right_visibility": 0.0,
            "left_z": None,
            "right_z": None,
            "visibility_winner": None,
            "depth_winner": None,
            "score_left": 0.0,
            "score_right": 0.0,
        }

    left_visibility = side_visibility_score(points, "left")
    right_visibility = side_visibility_score(points, "right")
    left_z = side_average_z(points, "left")
    right_z = side_average_z(points, "right")

    visibility_winner = None
    visibility_delta = left_visibility - right_visibility
    if abs(visibility_delta) >= SIDE_ARM_VISIBILITY_LOCK_DELTA:
        visibility_winner = "left" if visibility_delta > 0 else "right"

    # MediaPipe z is generally smaller/more negative for landmarks closer to camera.
    depth_winner = None
    if left_z is not None and right_z is not None:
        if abs(left_z - right_z) >= SIDE_ARM_DEPTH_LOCK_DELTA:
            depth_winner = "left" if left_z < right_z else "right"

    score_left = SIDE_ARM_VISIBILITY_WEIGHT * left_visibility
    score_right = SIDE_ARM_VISIBILITY_WEIGHT * right_visibility

    if depth_winner == "left":
        score_left += SIDE_ARM_DEPTH_WEIGHT
    elif depth_winner == "right":
        score_right += SIDE_ARM_DEPTH_WEIGHT

    left_count = side_landmark_count(points, "left")
    right_count = side_landmark_count(points, "right")
    if left_count < 3:
        score_left *= 0.25
    if right_count < 3:
        score_right *= 0.25

    selected = None
    if visibility_winner and visibility_winner == depth_winner:
        selected = visibility_winner
    elif visibility_winner:
        selected = visibility_winner
    elif depth_winner:
        selected = depth_winner
    elif score_left > score_right:
        selected = "left"
    elif score_right > score_left:
        selected = "right"

    debug = {
        "left_visibility": left_visibility,
        "right_visibility": right_visibility,
        "left_z": left_z,
        "right_z": right_z,
        "visibility_winner": visibility_winner,
        "depth_winner": depth_winner,
        "score_left": score_left,
        "score_right": score_right,
        "left_count": left_count,
        "right_count": right_count,
    }
    return selected, debug


class StableSideArmTracker:
    """
    Locks the side-view primary arm using visibility/depth agreement across frames.
    It prevents one noisy frame or a partially visible opposite arm from changing
    which arm is tracked.
    """
    def __init__(self, lock_after=SIDE_ARM_LOCK_AFTER, switch_drop_frames=SIDE_ARM_SWITCH_DROP_FRAMES):
        self.lock_after = lock_after
        self.switch_drop_frames = switch_drop_frames
        self.locked_side = None
        self.candidate_side = None
        self.candidate_count = 0
        self.low_confidence_count = 0
        self.last_debug = {}

    def update(self, points):
        candidate, debug = side_selection_signal(points)
        self.last_debug = debug

        if candidate not in ["left", "right"]:
            return self.locked_side

        if self.locked_side is None:
            if candidate == self.candidate_side:
                self.candidate_count += 1
            else:
                self.candidate_side = candidate
                self.candidate_count = 1

            if self.candidate_count >= self.lock_after:
                self.locked_side = candidate

            return self.locked_side or candidate

        locked_visibility = debug.get(f"{self.locked_side}_visibility", 0.0)
        other_side = "right" if self.locked_side == "left" else "left"
        other_visibility = debug.get(f"{other_side}_visibility", 0.0)

        if candidate != self.locked_side and other_visibility > locked_visibility + SIDE_ARM_VISIBILITY_LOCK_DELTA:
            self.low_confidence_count += 1
        else:
            self.low_confidence_count = 0

        if self.low_confidence_count >= self.switch_drop_frames:
            self.locked_side = candidate
            self.candidate_side = candidate
            self.candidate_count = self.lock_after
            self.low_confidence_count = 0

        return self.locked_side


def filter_results_by_primary_side(results, primary_side):
    if primary_side not in ["left", "right"]:
        return results
    return [r for r in results if r is not None and r.get("side") == primary_side]


def check_side_view(points, side):
    needed = [f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist", f"{side}_hip"]
    if not all(k in points for k in needed):
        return None
    shoulder = points[f"{side}_shoulder"]
    elbow = points[f"{side}_elbow"]
    wrist = points[f"{side}_wrist"]
    hip = points[f"{side}_hip"]
    elbow_angle = angle_between_three_points(shoulder, elbow, wrist)
    spine_angle = spine_lean_angle(hip, shoulder)
    signed_ratio = signed_elbow_position(elbow, shoulder, hip)
    torso_length = math.hypot(shoulder[0] - hip[0], shoulder[1] - hip[1])
    side_facing = determine_side_facing(points, side)
    elbow_level, elbow_status, elbow_color, elbow_tip, elbow_depth_offset = classify_side_elbow(
        signed_ratio, elbow_angle, elbow, shoulder, hip, side_facing
    )
    spine_level, spine_status, spine_color, spine_tip = classify_spine(spine_angle)
    return {
        "view": "side",
        "side": side,
        "shoulder": shoulder,
        "elbow": elbow,
        "wrist": wrist,
        "hip": hip,
        "elbow_angle": elbow_angle,
        "spine_angle": spine_angle,
        "torso_length": torso_length,
        "signed_ratio": signed_ratio,
        "side_facing": side_facing,
        "elbow_depth_offset": elbow_depth_offset,
        "elbow_level": elbow_level,
        "elbow_status": elbow_status,
        "elbow_color": elbow_color,
        "elbow_tip": elbow_tip,
        "spine_level": spine_level,
        "spine_status": spine_status,
        "spine_color": spine_color,
        "spine_tip": spine_tip,
        "is_down": elbow_angle >= ARM_DOWN_ANGLE,
        "is_up": elbow_angle <= ARM_UP_ANGLE,
    }

def check_front_view(points, side, shoulder_width_override=None, low_confidence=False, flare_stabilizer=None):
    required = [
        "left_shoulder",
        "right_shoulder",
        "left_hip",
        "right_hip",
        f"{side}_shoulder",
        f"{side}_elbow",
        f"{side}_wrist",
        f"{side}_hip",
    ]
    if not all(k in points for k in required):
        return None
    shoulder = points[f"{side}_shoulder"]
    elbow = points[f"{side}_elbow"]
    wrist = points[f"{side}_wrist"]
    hip = points[f"{side}_hip"]
    left_shoulder = points["left_shoulder"]
    right_shoulder = points["right_shoulder"]
    left_hip = points["left_hip"]
    right_hip = points["right_hip"]
    shoulder_center = midpoint(left_shoulder, right_shoulder)
    hip_center = midpoint(left_hip, right_hip)
    raw_shoulder_width = abs(left_shoulder[0] - right_shoulder[0])
    shoulder_width = shoulder_width_override if shoulder_width_override else raw_shoulder_width
    elbow_angle = angle_between_three_points(shoulder, elbow, wrist)
    spine_angle = spine_lean_angle(hip_center, shoulder_center)
    torso_center_x = shoulder_center[0]

    shoulder_vis = landmark_visibility(points, f"{side}_shoulder")
    elbow_vis = landmark_visibility(points, f"{side}_elbow")
    side_low_confidence = (
        low_confidence
        or shoulder_vis < LOW_VISIBILITY_THRESHOLD
        or elbow_vis < LOW_VISIBILITY_THRESHOLD
    )

    raw_flare_ratio = compute_front_flare_ratio(elbow, shoulder, shoulder_width, torso_center_x)
    if flare_stabilizer is not None:
        flare_ratio = flare_stabilizer.smooth_flare(side, raw_flare_ratio)
    else:
        flare_ratio = raw_flare_ratio

    elbow_level, elbow_status, elbow_color, elbow_tip = classify_flare_level(
        flare_ratio, low_confidence=side_low_confidence
    )
    spine_level, spine_status, spine_color, spine_tip = classify_spine(spine_angle)
    return {
        "view": "front",
        "side": side,
        "shoulder": shoulder,
        "elbow": elbow,
        "wrist": wrist,
        "hip": hip,
        "elbow_angle": elbow_angle,
        "spine_angle": spine_angle,
        "shoulder_width": shoulder_width,
        "raw_shoulder_width": raw_shoulder_width,
        "flare_ratio": flare_ratio,
        "raw_flare_ratio": raw_flare_ratio,
        "low_confidence": side_low_confidence,
        "elbow_level": elbow_level,
        "elbow_status": elbow_status,
        "elbow_color": elbow_color,
        "elbow_tip": elbow_tip,
        "spine_level": spine_level,
        "spine_status": spine_status,
        "spine_color": spine_color,
        "spine_tip": spine_tip,
        "is_down": elbow_angle >= ARM_DOWN_ANGLE,
        "is_up": elbow_angle <= ARM_UP_ANGLE,
    }



def classify_front_arm_symmetry(left, right):
    """Validate left/right arm synchronization in front view.

    This is intentionally active only during the curl path, not at the fully
    down position. MediaPipe can give one arm a noisy angle near the bottom,
    and a single noisy frame should not turn a good rep into BAD.
    """
    if not left or not right:
        return LEVEL_GOOD, "SYMMETRY OK", COLOR_GOOD, "Both arms visible", 0.0, 0.0

    left_angle = left.get("elbow_angle", 180.0)
    right_angle = right.get("elbow_angle", 180.0)

    # Do not judge symmetry when both arms are fully down or outside the
    # meaningful curl path. This prevents false BAD reps at setup/bottom.
    both_down = left_angle >= REP_DOWN_ANGLE and right_angle >= REP_DOWN_ANGLE
    both_not_active = (
        left_angle > FRONT_SYMMETRY_MAX_ACTIVE_ANGLE
        and right_angle > FRONT_SYMMETRY_MAX_ACTIVE_ANGLE
    )
    if both_down or both_not_active:
        return LEVEL_GOOD, "SYMMETRY OK", COLOR_GOOD, "Symmetry ignored near down position", 0.0, 0.0

    # If one arm is fully up and the other is still low/mid, that is a real
    # synchronization problem. Otherwise use angle and wrist-height difference.
    angle_diff = abs(left_angle - right_angle)

    shoulder_width = max(left.get("shoulder_width", 0.0), right.get("shoulder_width", 0.0), 1e-9)
    wrist_y_diff_ratio = abs(left["wrist"][1] - right["wrist"][1]) / shoulder_width

    if (
        angle_diff > FRONT_SYMMETRY_ANGLE_MINOR_DEG
        or wrist_y_diff_ratio > FRONT_SYMMETRY_WRIST_MINOR_RATIO
    ):
        return (
            LEVEL_ERROR,
            "ASYMMETRIC CURL",
            COLOR_BAD,
            "Curl both arms together at the same height and speed",
            angle_diff,
            wrist_y_diff_ratio,
        )

    if (
        angle_diff > FRONT_SYMMETRY_ANGLE_GOOD_DEG
        or wrist_y_diff_ratio > FRONT_SYMMETRY_WRIST_GOOD_RATIO
    ):
        return (
            LEVEL_WARNING,
            "SLIGHT ASYMMETRY",
            COLOR_WARN,
            "Try to curl both arms together",
            angle_diff,
            wrist_y_diff_ratio,
        )

    return LEVEL_GOOD, "SYMMETRY OK", COLOR_GOOD, "Both arms synchronized", angle_diff, wrist_y_diff_ratio


def apply_front_symmetry(results):
    left = result_by_side(results, "left")
    right = result_by_side(results, "right")
    level, status, color, tip, angle_diff, wrist_ratio = classify_front_arm_symmetry(left, right)

    for r in results:
        if not r:
            continue
        r["symmetry_level"] = level
        r["symmetry_status"] = status
        r["symmetry_color"] = color
        r["symmetry_tip"] = tip
        r["symmetry_angle_diff"] = angle_diff
        r["symmetry_wrist_ratio"] = wrist_ratio

    return results


def level_rank(level):
    if level == LEVEL_ERROR:
        return 3
    if level == LEVEL_WARNING:
        return 2
    if level == LEVEL_INFO:
        return 1
    return 0


def level_color(level):
    if level == LEVEL_ERROR:
        return COLOR_BAD
    if level == LEVEL_WARNING:
        return COLOR_WARN
    if level == LEVEL_INFO:
        return COLOR_INFO
    return COLOR_GOOD


def level_text(level):
    if level == LEVEL_ERROR:
        return "ERROR"
    if level == LEVEL_WARNING:
        return "WARNING"
    if level == LEVEL_INFO:
        return "INFO"
    return "GOOD"


def fit_text_to_width(text, max_width, scale, thick):
    if text is None:
        return ""
    text = str(text)
    if max_width <= 0:
        return ""
    if cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] <= max_width:
        return text
    clipped = text
    while len(clipped) > 4:
        clipped = clipped[:-4] + "..."
        if cv2.getTextSize(clipped, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] <= max_width:
            return clipped
        clipped = clipped[:-3]
    return "..."


def wrap_text_to_width(text, max_width, scale, thick):
    """Wrap long UI text onto multiple lines instead of clipping it."""
    if text is None:
        return []

    text = str(text).strip()
    if not text:
        return []

    if max_width <= 0:
        return [text]

    words = text.split()
    lines = []
    current = ""

    for word in words:
        candidate = word if not current else current + " " + word
        candidate_w = cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]

        if candidate_w <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            # If a single token is too long, fall back to safe clipping for that token.
            if cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] > max_width:
                lines.append(fit_text_to_width(word, max_width, scale, thick))
                current = ""
            else:
                current = word

    if current:
        lines.append(current)

    return lines


def blend_box(image, x, y, w, h, alpha=0.65, border=True):
    img_h, img_w = image.shape[:2]
    x = int(max(0, min(x, img_w - 1)))
    y = int(max(0, min(y, img_h - 1)))
    w = int(max(1, min(w, img_w - x)))
    h = int(max(1, min(h, img_h - y)))
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (15, 15, 15), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    if border:
        cv2.rectangle(image, (x, y), (x + w, y + h), (95, 95, 95), 1, cv2.LINE_AA)


def put_text(image, text, org, scale, color, thick=2):
    x, y = org
    text = str(text)
    cv2.putText(
        image, text, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX,
        scale, COLOR_TEXT_SHADOW, thick + 1, cv2.LINE_AA
    )
    cv2.putText(
        image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
        scale, color, thick, cv2.LINE_AA
    )


def draw_title_pill(image, title, anchor="top_left"):
    img_h, img_w = image.shape[:2]
    S = max(img_h, img_w) / 1100.0
    scale = max(0.70, 0.95 * S)
    thick = max(2, int(3 * S))
    pad_x = int(22 * S)
    pad_y = int(17 * S)
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    w = tw + pad_x * 2
    h = th + pad_y * 2
    x = 15 if anchor == "top_left" else img_w - w - 15
    y = 15
    blend_box(image, x, y, w, h, alpha=0.72)
    put_text(image, title, (x + pad_x, y + pad_y + th), scale, COLOR_TEXT, thick)


def _text_width(text, scale, thick):
    return cv2.getTextSize(str(text), cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]


def draw_status_header(image, x, y, title, level, scale, thick, dot_r):
    color = level_color(level)
    put_text(image, title, (x, y), scale, COLOR_TEXT, thick)
    cv2.circle(image, (x + dot_r, y + int(34 * scale)), dot_r, color, -1, cv2.LINE_AA)
    put_text(image, level_text(level), (x + dot_r * 3, y + int(40 * scale)), scale, color, thick)


def draw_panel(image, title, level, lines, anchor="top_left", y_offset=80, width=None):
    """
    Detailed UI card like the reference image.
    Long body lines are wrapped instead of clipped, so MID-REP, STRAIGHT,
    and tips stay visible.
    """
    img_h, img_w = image.shape[:2]
    S = max(img_h, img_w) / 1100.0

    title_scale = max(0.45, 0.62 * S)
    body_scale = max(0.34, 0.46 * S)
    small_scale = max(0.30, 0.38 * S)
    thick = max(1, int(2 * S))
    pad = max(10, int(18 * S))
    line_h = max(23, int(30 * S))
    dot_r = max(6, int(8 * S))
    bottom_bar_h = max(70, int(95 * S))

    clean_lines = []
    for line in lines:
        if isinstance(line, (list, tuple)):
            clean_lines.append(" ".join(map(str, line)))
        elif line is not None:
            clean_lines.append(str(line))

    if width is None:
        max_w = _text_width(title, title_scale, thick)
        max_w = max(max_w, _text_width(level_text(level), title_scale, thick) + dot_r * 3)
        for ln in clean_lines:
            max_w = max(max_w, _text_width(ln, body_scale, thick))
        w = max_w + pad * 2
    else:
        w = int(width)

    # Keep cards wide enough to avoid unnecessary wrapping, but inside the image.
    w = max(w, int(img_w * 0.24))
    w = min(w, img_w - 10)
    max_text_w = max(10, w - pad * 2)

    wrapped_lines = []
    for ln in clean_lines:
        # Use smaller scale for technical/debug lines to keep them readable.
        scale_for_wrap = small_scale if ln.startswith("(") else body_scale
        parts = wrap_text_to_width(ln, max_text_w, scale_for_wrap, thick)
        for part in parts:
            wrapped_lines.append((part, scale_for_wrap))

    header_h = line_h * 2
    h = pad * 2 + header_h + line_h * len(wrapped_lines)

    if anchor == "top_right":
        x = img_w - w - 18
        y = y_offset
    elif anchor == "bottom_left":
        x = 18
        y = img_h - bottom_bar_h - h - 18
    elif anchor == "bottom_center":
        x = img_w // 2 - w // 2
        y = img_h - bottom_bar_h - h - 18
    elif anchor == "bottom_right":
        x = img_w - w - 18
        y = img_h - bottom_bar_h - h - 18
    else:
        x = 18
        y = y_offset

    if anchor == "bottom_center":
        y = max(int(img_h * 0.58), y)

    x = max(5, min(x, img_w - w - 5))
    y = max(5, min(y, img_h - bottom_bar_h - h - 5))

    blend_box(image, x, y, w, h, alpha=0.67)

    tx = x + pad
    ty = y + pad + int(18 * S)
    draw_status_header(image, tx, ty, title, level, title_scale, thick, dot_r)

    body_y = y + pad + header_h + int(10 * S)
    for i, (ln, sc) in enumerate(wrapped_lines):
        put_text(image, ln, (tx, body_y + i * line_h), sc, COLOR_TEXT, thick)

def draw_status_card(image, title, level, main_text, sub_text=None, anchor="top_left", y_offset=90):
    # Backward-compatible wrapper for any existing calls.
    lines = []
    if sub_text:
        lines = sub_text if isinstance(sub_text, list) else [sub_text]
    draw_panel(image, title, level, [main_text] + lines, anchor=anchor, y_offset=y_offset)


def draw_bottom_legend(image, tip):
    img_h, img_w = image.shape[:2]
    S = max(img_h, img_w) / 1100.0

    bar_h = max(70, int(95 * S))
    y = img_h - bar_h

    overlay = image.copy()
    cv2.rectangle(overlay, (0, y), (img_w, img_h), (12, 12, 12), -1)
    cv2.addWeighted(overlay, 0.80, image, 0.20, 0, image)

    scale = max(0.38, 0.50 * S)
    thick = max(1, int(2 * S))
    legend_y = y + int(bar_h * 0.42)
    tip_y = y + int(bar_h * 0.78)

    x = int(70 * S)
    for color, label in [(COLOR_GOOD, "GOOD"), (COLOR_WARN, "WARNING"), (COLOR_BAD, "ERROR")]:
        cv2.circle(image, (x, legend_y - int(7 * S)), max(7, int(9 * S)), color, -1, cv2.LINE_AA)
        put_text(image, label, (x + int(28 * S), legend_y), scale, COLOR_TEXT, thick)
        x += int(185 * S)

    prefix = "TIP:"
    tip_x = int(70 * S)
    put_text(image, prefix, (tip_x, tip_y), scale, COLOR_GOOD, thick)
    prefix_w = _text_width(prefix, scale, thick)
    text_x = tip_x + prefix_w + int(18 * S)
    max_width = img_w - text_x - int(25 * S)
    put_text(image, fit_text_to_width(tip, max_width, scale, thick), (text_x, tip_y), scale, COLOR_TEXT, thick)


def draw_pose_only(image, result):
    if result is None:
        return

    img_h, img_w = image.shape[:2]
    S = max(img_h, img_w) / 800.0
    line_thick = max(3, int(5 * S))
    torso_thick = max(2, int(3 * S))
    drop_thick = max(1, int(2 * S))
    joint_r = max(7, int(10 * S))
    elbow_r = max(10, int(15 * S))
    outline = max(2, int(3 * S))

    shoulder = tuple(map(int, xy(result["shoulder"])))
    elbow = tuple(map(int, xy(result["elbow"])))
    wrist = tuple(map(int, xy(result["wrist"])))
    hip = tuple(map(int, xy(result["hip"])))

    arm_color = (255, 190, 80)
    torso_color = (255, 255, 255)

    cv2.line(image, shoulder, hip, torso_color, torso_thick, cv2.LINE_AA)
    cv2.line(image, shoulder, elbow, arm_color, line_thick, cv2.LINE_AA)
    cv2.line(image, elbow, wrist, arm_color, line_thick, cv2.LINE_AA)

    if result["view"] == "side":
        sx, sy = xy(result["shoulder"])
        hx, hy = xy(result["hip"])
        ex, ey = xy(result["elbow"])
        ldx, ldy = hx - sx, hy - sy
        ll2 = ldx ** 2 + ldy ** 2
        if ll2 > 1e-9:
            t = ((ex - sx) * ldx + (ey - sy) * ldy) / ll2
            foot = (int(sx + t * ldx), int(sy + t * ldy))
            cv2.line(image, elbow, foot, COLOR_DROP, drop_thick, cv2.LINE_AA)

    for pt in (shoulder, wrist, hip):
        cv2.circle(image, pt, joint_r, COLOR_JOINT, -1, cv2.LINE_AA)
        cv2.circle(image, pt, joint_r, (20, 20, 20), outline, cv2.LINE_AA)

    cv2.circle(image, elbow, elbow_r, result["elbow_color"], -1, cv2.LINE_AA)
    cv2.circle(image, elbow, elbow_r, (20, 20, 20), outline, cv2.LINE_AA)


def draw_front_torso_guide(image, points):
    needed = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
    if not all(k in points for k in needed):
        return
    ls = tuple(map(int, xy(points["left_shoulder"])))
    rs = tuple(map(int, xy(points["right_shoulder"])))
    lh = tuple(map(int, xy(points["left_hip"])))
    rh = tuple(map(int, xy(points["right_hip"])))
    guide = (245, 245, 245)
    cv2.line(image, ls, rs, guide, 2, cv2.LINE_AA)
    cv2.line(image, rs, rh, guide, 2, cv2.LINE_AA)
    cv2.line(image, rh, lh, guide, 2, cv2.LINE_AA)
    cv2.line(image, lh, ls, guide, 2, cv2.LINE_AA)


def result_by_side(results, side):
    for r in results:
        if r is not None and r.get("side") == side:
            return r
    return None


def combined_level(*levels):
    return max(levels, key=level_rank)


def position_text(result):
    return "UP" if result["is_up"] else "DOWN" if result["is_down"] else "MID-REP"



def side_elbow_correction_tip(result):
    status = result.get("elbow_status", "")
    level = result.get("elbow_level", LEVEL_GOOD)

    if level not in [LEVEL_WARNING, LEVEL_ERROR]:
        return "Elbow close to torso"

    if "BACKWARD" in status:
        return "Bring elbow forward and keep it close to torso"

    if "FORWARD" in status:
        return "Move elbow backward and keep it close to torso"

    return result.get("elbow_tip", "Keep elbow close to torso")

def arm_detail_lines(result):
    if result.get("view") == "side":
        tip_text = side_elbow_correction_tip(result)
    else:
        tip_text = result["elbow_tip"]

    lines = [
        f"Arm   : {result['elbow_angle']:.1f} deg -> {position_text(result)}",
        f"Back  : {result['spine_angle']:.1f} deg -> {result['spine_status']}",
        f"Elbow : {result['elbow_status']} [{result['elbow_level']}]",
        f"Tip   : {tip_text}",
    ]
    if result.get("view") == "front":
        if "symmetry_level" in result:
            lines.append(
                f"Sym   : {result['symmetry_status']} [{result['symmetry_level']}] "
                f"angle diff {result['symmetry_angle_diff']:.1f} deg | wrist {result['symmetry_wrist_ratio']:.2f}"
            )
        conf_tag = " [low-conf]" if result.get("low_confidence") else ""
        lines.append(
            f"(flare ratio: {result['flare_ratio']:.2f} raw {result.get('raw_flare_ratio', result['flare_ratio']):.2f} | "
            f"shoulder width: {result['shoulder_width']:.0f}px{conf_tag})"
        )
    else:
        lines.append(f"(signed ratio: {result['signed_ratio']:+.2f} | torso: {result['torso_length']:.0f}px)")
    return lines




def front_error_lines(left, right):
    errors = []
    for label, r in [("LEFT", left), ("RIGHT", right)]:
        if not r:
            continue
        if r["spine_level"] in [LEVEL_WARNING, LEVEL_ERROR]:
            errors.append(f"{label}: {r['spine_tip']}")
        if r["elbow_level"] in [LEVEL_WARNING, LEVEL_ERROR]:
            errors.append(f"{label}: {r['elbow_tip']}")

    symmetry_source = left or right
    if symmetry_source and symmetry_source.get("symmetry_level") in [LEVEL_WARNING, LEVEL_ERROR]:
        errors.append(f"BOTH: {symmetry_source.get('symmetry_tip', 'Curl both arms together')}")

    return errors


def draw_side_interface(image, results):
    draw_title_pill(image, "SIDE VIEW", "top_left")
    active = [r for r in results if r is not None]
    if not active:
        draw_panel(image, "OVERALL", LEVEL_ERROR, ["No arm detected"], "top_left", 95)
        draw_bottom_legend(image, "Move into frame and keep your body visible.")
        return

    main = active[0]
    for r in active:
        if level_rank(r["elbow_level"]) > level_rank(main["elbow_level"]):
            main = r

    elbow_level = main["elbow_level"] if main["elbow_level"] != LEVEL_INFO else LEVEL_GOOD
    spine_level = main["spine_level"]

    draw_panel(image, f"{main['side'].upper()} ARM", elbow_level, arm_detail_lines(main), "top_left", 115, width=int(image.shape[1] * 0.38))
    spine_lines = [
        f"Spine [{spine_level}] : {main['spine_angle']:.1f} deg -> {main['spine_status']}",
        f"Tip           : {main['spine_tip']}",
    ]
    draw_panel(image, "SPINE", spine_level, spine_lines, "bottom_left", 95, width=int(image.shape[1] * 0.32))

    if elbow_level in [LEVEL_WARNING, LEVEL_ERROR]:
        tip = side_elbow_correction_tip(main) + "."
    elif spine_level == LEVEL_ERROR:
        tip = "Stand upright and avoid leaning during the curl."
    else:
        tip = "Keep elbow close to torso and avoid leaning."

    draw_bottom_legend(image, tip)


def first_front_issue(left, right):
    errors = front_error_lines(left, right)
    return errors[0] if errors else "Good form!"


def draw_front_interface(image, results, points):
    draw_title_pill(image, "FRONT VIEW", "top_left")
    draw_front_torso_guide(image, points)

    left = result_by_side(results, "left")
    right = result_by_side(results, "right")

    levels = []
    if left:
        levels.append(left["elbow_level"] if left["elbow_level"] != LEVEL_INFO else LEVEL_GOOD)
        levels.append(left["spine_level"])
        levels.append(left.get("symmetry_level", LEVEL_GOOD))
    if right:
        levels.append(right["elbow_level"] if right["elbow_level"] != LEVEL_INFO else LEVEL_GOOD)
        levels.append(right["spine_level"])
        levels.append(right.get("symmetry_level", LEVEL_GOOD))
    levels = levels or [LEVEL_ERROR]

    overall = combined_level(*levels)
    errors = front_error_lines(left, right)
    overall_lines = ["Good form!"] if overall == LEVEL_GOOD else errors[:4]
    draw_panel(image, "OVERALL", overall, overall_lines, "top_right", 45, width=int(image.shape[1] * 0.34))

    if left:
        lvl = left["elbow_level"] if left["elbow_level"] != LEVEL_INFO else LEVEL_GOOD
        draw_panel(image, "LEFT ARM", lvl, arm_detail_lines(left), "bottom_left", 75, width=int(image.shape[1] * 0.32))


    if right:
        lvl = right["elbow_level"] if right["elbow_level"] != LEVEL_INFO else LEVEL_GOOD
        draw_panel(image, "RIGHT ARM", lvl, arm_detail_lines(right), "bottom_right", 75, width=int(image.shape[1] * 0.32))

    if overall == LEVEL_GOOD:
        tip = "Keep elbows close to your torso and avoid leaning."
    elif errors:
        error_text = " ".join(errors).upper()
        if "LEFT" in error_text and "RIGHT" in error_text and "ELBOW" in error_text:
            tip = "Keep both elbows close to your torso."
        elif "LEFT" in error_text and "ELBOW" in error_text:
            tip = "Tuck your left elbow closer to your torso."
        elif "RIGHT" in error_text and "ELBOW" in error_text:
            tip = "Tuck your right elbow closer to your torso."
        elif "SPINE" in error_text or "LEAN" in error_text:
            tip = "Stand upright and avoid leaning during the curl."
        else:
            tip = "Fix the highlighted issue and keep your form controlled."
    else:
        tip = "Fix the highlighted issue and keep your form controlled."

    draw_bottom_legend(image, tip)
# =========================
# VIDEO MODE ADDITIONS
# =========================
# Rep counting rules:
# - The user must first stand properly in FRONT or SIDE view.
# - Counting starts only after the arm reaches the DOWN position.
# - A rep is counted on DOWN -> UP.
# - Strict mode: only a fully GOOD rep is valid.
# - A rep is BAD only if ERROR form is sustained for a meaningful duration
#   (CONTINUOUS_ERROR_BAD_MS) or makes up a meaningful share of the active
#   curl time (ERROR_RATIO_BAD) -- see CurlRepCounter below. This replaces
#   the old fixed-frame-count rule, which was effectively a single ~200ms
#   glitch at 15fps and scaled inconsistently with process_fps.

REP_DOWN_ANGLE = 150
REP_UP_ANGLE = 60
DEFAULT_PROCESS_FPS = 15
def get_body_points_for_video_frame(image_bgr, landmarker, timestamp_ms):
    height, width = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    if not result.pose_landmarks:
        return None

    landmarks_list = result.pose_landmarks[0]

    index_map = {
        "nose": NOSE,
        "left_shoulder": LEFT_SHOULDER,
        "left_elbow": LEFT_ELBOW,
        "left_wrist": LEFT_WRIST,
        "left_hip": LEFT_HIP,
        "right_shoulder": RIGHT_SHOULDER,
        "right_elbow": RIGHT_ELBOW,
        "right_wrist": RIGHT_WRIST,
        "right_hip": RIGHT_HIP,
    }

    points = {}
    for name, idx in index_map.items():
        lm = landmarks_list[idx]
        if lm.visibility > 0.5:
            points[name] = (lm.x * width, lm.y * height, lm.z, lm.visibility)

    return points

def analyze_points_for_frame(points, frame_width=None, front_stabilizer=None):
    if points is None:
        return "unknown", 0.0, []
    view, view_ratio = detect_view(points)
    results = []
    if view == "front":
        left_shoulder = points.get("left_shoulder")
        right_shoulder = points.get("right_shoulder")
        eff_width = None
        low_conf = True
        if left_shoulder is not None and right_shoulder is not None:
            raw_width = abs(left_shoulder[0] - right_shoulder[0])
            fw = frame_width if frame_width else raw_width / max(FRONT_VIEW_MIN_SHOULDER_WIDTH_RATIO, 1e-6)
            if front_stabilizer is not None:
                front_stabilizer.update_shoulder_width(raw_width)
                eff_width = front_stabilizer.effective_width(raw_width, fw)
                low_conf = front_stabilizer.is_width_low_confidence(raw_width, fw)
            else:
                eff_width = raw_width
                low_conf = False

        left_result = check_front_view(
            points, "left", shoulder_width_override=eff_width,
            low_confidence=low_conf, flare_stabilizer=front_stabilizer,
        )
        right_result = check_front_view(
            points, "right", shoulder_width_override=eff_width,
            low_confidence=low_conf, flare_stabilizer=front_stabilizer,
        )
        results = apply_front_symmetry([left_result, right_result])

    elif view == "side":
        left_result = check_side_view(points, "left")
        right_result = check_side_view(points, "right")
        primary_side, _ = side_selection_signal(points)
        results = filter_results_by_primary_side([left_result, right_result], primary_side)

    else:
        results = []

    return view, view_ratio, results


def result_overall_level(view, results):
    active = [r for r in results if r is not None]
    if not active:
        return LEVEL_ERROR

    levels = []

    if view == "front":
        for r in active:
            levels.append(r["elbow_level"] if r["elbow_level"] != LEVEL_INFO else LEVEL_GOOD)
            levels.append(r["spine_level"])
            levels.append(r.get("symmetry_level", LEVEL_GOOD))
    else:
        for r in active:
            levels.append(r["elbow_level"] if r["elbow_level"] != LEVEL_INFO else LEVEL_GOOD)
            levels.append(r["spine_level"])

    return combined_level(*(levels or [LEVEL_ERROR]))


def get_rep_angles(view, results):
    active = [r for r in results if r is not None]
    if not active:
        return []

    if view == "front":
        # For front view, count only when both visible arms complete DOWN -> UP.
        return [r["elbow_angle"] for r in active]

    # For side view, results have already been filtered by the stable primary-side
    # tracker, so do not switch arms here based on warning/error severity.
    return [active[0]["elbow_angle"]]



class StableViewTracker:
    """
    Locks the video to a stable FRONT or SIDE view after a few consistent frames.
    This prevents one misclassified frame from switching side-view videos into
    front-view landmark drawing/calculation.
    """
    def __init__(self, lock_after=8):
        self.lock_after = lock_after
        self.current_view = "unknown"
        self.candidate_view = "unknown"
        self.candidate_count = 0
        self.locked_view = None

    def update(self, detected_view):
        if detected_view not in ["front", "side"]:
            return self.locked_view or self.current_view or "unknown"

        if self.locked_view is not None:
            return self.locked_view

        if detected_view == self.candidate_view:
            self.candidate_count += 1
        else:
            self.candidate_view = detected_view
            self.candidate_count = 1

        if self.candidate_count >= self.lock_after:
            self.locked_view = detected_view
            self.current_view = detected_view

        return self.locked_view or detected_view

class CurlRepCounter:
    """
    Rep validity is decided by elapsed time, not a fixed frame count:

    - A rep is BAD if ERROR form is sustained continuously for at least
      CONTINUOUS_ERROR_BAD_MS milliseconds while the arm is active
      (not in the DOWN position).
    - A rep is also BAD if, once at least MIN_ACTIVE_MS_FOR_RATIO_CHECK ms of
      active curling time has passed, ERROR time makes up at least
      ERROR_RATIO_BAD of that active time.
    - WARNING never makes a rep bad by itself.
    - ERROR at the DOWN position is ignored (setup/bottom frames are noisy
      and shouldn't decide rep quality).

    This makes the judgment independent of process_fps (unlike counting a
    fixed number of frames) and tolerant of brief, isolated noisy frames.
    """
    def __init__(self):
        self.valid_reps = 0
        self.bad_reps = 0
        self.state = "WAITING_SETUP"
        self.started = False
        self.last_rep_quality = None
        self.rep_had_bad_form = False
        self.active_ms_in_rep = 0.0
        self.error_ms_in_rep = 0.0
        self.continuous_error_ms = 0.0
        self.max_continuous_error_ms = 0.0
        self.last_update_ts = None
        self.message = "Stand properly in front or side view, then start with arms down."

    def _is_error_form(self, view, results):
        """Only ERROR can make a rep bad. WARNING is still counted as valid."""
        overall = result_overall_level(view, results)
        return overall == LEVEL_ERROR

    def _update_error_persistence(self, view, results, is_down, delta_ms):
        """Time-based bad-form detection (see class docstring)."""
        current_error = self._is_error_form(view, results)

        if is_down:
            self.continuous_error_ms = 0.0
            return False

        self.active_ms_in_rep += delta_ms

        if current_error:
            self.continuous_error_ms += delta_ms
            self.error_ms_in_rep += delta_ms
        else:
            self.continuous_error_ms = 0.0

        self.max_continuous_error_ms = max(
            self.max_continuous_error_ms,
            self.continuous_error_ms,
        )

        bad_by_continuous = self.continuous_error_ms >= CONTINUOUS_ERROR_BAD_MS
        bad_by_ratio = (
            self.active_ms_in_rep >= MIN_ACTIVE_MS_FOR_RATIO_CHECK
            and (self.error_ms_in_rep / max(self.active_ms_in_rep, 1e-6)) >= ERROR_RATIO_BAD
        )

        return bad_by_continuous or bad_by_ratio

    def _reset_rep_quality(self):
        self.rep_had_bad_form = False
        self.active_ms_in_rep = 0.0
        self.error_ms_in_rep = 0.0
        self.continuous_error_ms = 0.0
        self.max_continuous_error_ms = 0.0

    def update(self, view, results, timestamp_ms=None):
        if self.last_update_ts is not None and timestamp_ms is not None:
            delta_ms = max(0.0, timestamp_ms - self.last_update_ts)
        else:
            delta_ms = 0.0
        if timestamp_ms is not None:
            self.last_update_ts = timestamp_ms

        active = [r for r in results if r is not None]

        if view not in ["front", "side"] or not active:
            self.state = "WAITING_SETUP"
            self.started = False
            self._reset_rep_quality()
            self.message = "Stand properly in front or side view and keep your body visible."
            return

        angles = get_rep_angles(view, results)
        if not angles:
            self.state = "WAITING_SETUP"
            self.started = False
            self._reset_rep_quality()
            self.message = "Keep your arm visible in the camera."
            return

        is_down = all(a >= REP_DOWN_ANGLE for a in angles)
        is_up = all(a <= REP_UP_ANGLE for a in angles)

        if not self.started:
            if is_down:
                self.started = True
                self.state = "DOWN_READY"
                self._reset_rep_quality()
                self.message = "Ready. Curl up to count your first rep."
            else:
                self.state = "WAITING_DOWN"
                self._reset_rep_quality()
                self.message = "Start from the down position before counting reps."
            return

        if self.state == "DOWN_READY":
            # Track bad form only if ERROR is sustained for a meaningful
            # duration or share of the rep. WARNING does not make the rep bad.
            persistent_error = self._update_error_persistence(view, results, is_down, delta_ms)
            self.rep_had_bad_form = self.rep_had_bad_form or persistent_error

            if is_up:
                if self.rep_had_bad_form:
                    self.bad_reps += 1
                    self.last_rep_quality = "BAD"
                    self.message = "Bad rep counted. ERROR form persisted during this rep."
                else:
                    self.valid_reps += 1
                    self.last_rep_quality = "VALID"
                    self.message = "Valid rep counted. Brief warnings/noisy frames were ignored."
                self.state = "UP_REACHED"
                self.continuous_error_ms = 0.0
            else:
                self.message = "Curl up."
            return

        if self.state == "UP_REACHED":
            if is_down:
                self.state = "DOWN_READY"
                self._reset_rep_quality()
                self.message = "Down position reached. Curl up for next rep."
            else:
                self.continuous_error_ms = 0.0
                self.message = "Lower the dumbbell back to the down position."
            return

def draw_video_rep_panel(image, counter):
    img_h, img_w = image.shape[:2]
    S = max(img_h, img_w) / 900.0
    scale = max(0.45, 0.58 * S)
    thick = max(1, int(2 * S))
    pad = int(14 * S)
    line_gap = int(28 * S)
    title = "VIDEO REP COUNT"
    active_ms = getattr(counter, "active_ms_in_rep", 0.0)
    error_ms = getattr(counter, "error_ms_in_rep", 0.0)
    error_ratio = (error_ms / active_ms) if active_ms > 1e-6 else 0.0
    lines = [
        f"Valid reps: {counter.valid_reps}",
        f"Bad reps: {counter.bad_reps}",
        f"State: {counter.state}",
        f"Bad seen: {getattr(counter, 'rep_had_bad_form', False)}",
        f"Error streak: {getattr(counter, 'max_continuous_error_ms', 0.0):.0f}ms",
        f"Error ratio: {error_ratio:.2f}",
    ]
    max_w = 0
    for t in [title] + lines:
        max_w = max(max_w, cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0])
    w = max_w + pad * 2
    h = pad * 2 + line_gap * (len(lines) + 1)
    x = max(10, img_w // 2 - w // 2)
    y = 15
    blend_box(image, x, y, w, h, alpha=0.72)
    put_text(image, title, (x + pad, y + pad + int(18 * S)), scale, COLOR_TEXT, thick)
    for i, line in enumerate(lines):
        put_text(
            image,
            line,
            (x + pad, y + pad + line_gap * (i + 2)),
            scale,
            COLOR_TEXT,
            thick,
        )
def draw_awareness_message(image, message):
    img_h, img_w = image.shape[:2]
    S = max(img_h, img_w) / 900.0
    scale = max(0.45, 0.58 * S)
    thick = max(1, int(2 * S))
    pad = int(16 * S)
    max_width = int(img_w * 0.65)
    lines = wrap_text_to_width(message, max_width, scale, thick)
    title = "AWARENESS"
    max_w = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]
    for line in lines:
        max_w = max(max_w, cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0])
    line_gap = int(30 * S)
    w = max_w + pad * 2
    h = pad * 2 + line_gap * (len(lines) + 1)
    x = img_w // 2 - w // 2
    y = int(img_h * 0.12)
    blend_box(image, x, y, w, h, alpha=0.78)
    put_text(image, title, (x + pad, y + pad + int(18 * S)), scale, COLOR_WARN, thick)
    for i, line in enumerate(lines):
        put_text(
            image,
            line,
            (x + pad, y + pad + line_gap * (i + 2)),
            scale,
            COLOR_TEXT,
            thick,
        )
def draw_video_feedback(image, view, results, points, counter):
    for result in results:
        draw_pose_only(image, result)
    if view == "front":
        draw_front_interface(image, results, points)
    elif view == "side":
        draw_side_interface(image, results)
    else:
        draw_title_pill(image, "SETUP", "top_left")
        draw_bottom_legend(image, "Stand properly in front or side view and keep your body visible.")
    draw_video_rep_panel(image, counter)
    if not counter.started or counter.state in ["WAITING_SETUP", "WAITING_DOWN"]:
        draw_awareness_message(image, counter.message)

def resolve_input_path(path):
    if os.path.exists(path):
        return path

    # Search in test_images directory
    alt_path = os.path.join(MUSCLE_BUILDING_TEST_IMAGES, path)
    if os.path.exists(alt_path):
        return alt_path
    alt_path_fn = os.path.join(MUSCLE_BUILDING_TEST_IMAGES, os.path.basename(path))
    if os.path.exists(alt_path_fn):
        return alt_path_fn
    # Search in test_videos directory
    alt_path = os.path.join(MUSCLE_BUILDING_TEST_VIDEOS, path)
    if os.path.exists(alt_path):
        return alt_path
    alt_path_fn = os.path.join(MUSCLE_BUILDING_TEST_VIDEOS, os.path.basename(path))
    if os.path.exists(alt_path_fn):
        return alt_path_fn
    return path

def main():
    if len(sys.argv) < 2:
        print("Usage: python bicep_curl_video_checker.py <video_path> [output_path] [process_fps]")
        print("Example: python bicep_curl_video_checker.py curl.mp4 curl_result.mp4 15")
        return

    video_path = resolve_input_path(sys.argv[1])

    if not os.path.exists(video_path):
        print(f"Could not find video: {video_path}")
        return

    output_path = None
    if len(sys.argv) >= 3:
        output_path = sys.argv[2]

    process_fps = DEFAULT_PROCESS_FPS
    if len(sys.argv) >= 4:
        try:
            process_fps = max(1, int(float(sys.argv[3])))
        except ValueError:
            process_fps = DEFAULT_PROCESS_FPS

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return

    input_fps = cap.get(cv2.CAP_PROP_FPS)
    if input_fps <= 1e-3:
        input_fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    process_every = max(1, int(round(input_fps / process_fps)))
    actual_process_fps = input_fps / process_every

    if output_path is None:
        stem = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(MUSCLE_BUILDING_PROCESSED_VIDEOS, f"{stem}_video_result.mp4")
    elif os.path.isdir(output_path):
        stem = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(output_path, f"{stem}_video_result.mp4")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, input_fps, (width, height))
    model_path = ensure_model_downloaded()
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
    )
    counter = CurlRepCounter()
    view_tracker = StableViewTracker(lock_after=8)
    side_arm_tracker = StableSideArmTracker(lock_after=SIDE_ARM_LOCK_AFTER)
    front_stabilizer = FrontFormStabilizer()
    last_points = None
    last_view = "unknown"
    last_results = []
    print(f"Input video        : {video_path}")
    print(f"Output video       : {output_path}")
    print(f"Input FPS          : {input_fps:.2f}")
    print(f"Process every      : {process_every} frame(s)")
    print(f"Analysis FPS       : {actual_process_fps:.2f}")
    print(f"Total frames       : {total_frames}")
    frame_index = 0
    with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp_ms = int((frame_index / input_fps) * 1000)
            if frame_index % process_every == 0:
                points = get_body_points_for_video_frame(frame, landmarker, timestamp_ms)
                # Detect raw view first, then lock the video to one stable view.
                # This fixes side-view videos being calculated/drawn as front view
                # because of occasional frame-level misclassification.
                detected_view, view_ratio = detect_view(points) if points is not None else ("unknown", 0.0)
                stable_view = view_tracker.update(detected_view)
                if stable_view == "front":
                    eff_width = None
                    low_conf = True
                    left_shoulder = points.get("left_shoulder") if points else None
                    right_shoulder = points.get("right_shoulder") if points else None
                    if left_shoulder is not None and right_shoulder is not None:
                        raw_width = abs(left_shoulder[0] - right_shoulder[0])
                        front_stabilizer.update_shoulder_width(raw_width)
                        eff_width = front_stabilizer.effective_width(raw_width, width)
                        low_conf = front_stabilizer.is_width_low_confidence(raw_width, width)
                    left_result = check_front_view(
                        points, "left", shoulder_width_override=eff_width,
                        low_confidence=low_conf, flare_stabilizer=front_stabilizer,
                    )
                    right_result = check_front_view(
                        points, "right", shoulder_width_override=eff_width,
                        low_confidence=low_conf, flare_stabilizer=front_stabilizer,
                    )
                    results = apply_front_symmetry([left_result, right_result])
                elif stable_view == "side":
                    left_result = check_side_view(points, "left")
                    right_result = check_side_view(points, "right")
                    primary_side = side_arm_tracker.update(points)
                    results = filter_results_by_primary_side(
                        [left_result, right_result],
                        primary_side,
                    )
                else:
                    view = "unknown"
                    results = []
                view = stable_view
                counter.update(view, results, timestamp_ms=timestamp_ms)
                last_points = points
                last_view = view
                last_results = results
            annotated = frame.copy()
            if last_points is not None:
                draw_video_feedback(
                    annotated,
                    last_view,
                    last_results,
                    last_points,
                    counter,
                )
            else:
                draw_title_pill(annotated, "SETUP", "top_left")
                draw_awareness_message(
                    annotated,
                    "Stand properly in front or side view and keep your body visible.",
                )
                draw_bottom_legend(
                    annotated,
                    "Stand properly in front or side view and start from arms down.",
                )
                draw_video_rep_panel(annotated, counter)
            writer.write(annotated)
            frame_index += 1
            if frame_index % 100 == 0:
                print(f"Processed {frame_index}/{total_frames if total_frames > 0 else '?'} frames")
    cap.release()
    writer.release()
    print("\nVideo processing complete.")
    print(f"Valid reps counted : {counter.valid_reps}")
    print(f"Bad reps detected  : {counter.bad_reps}")
    print(f"Saved video        : {output_path}")
if __name__ == "__main__":
    main()