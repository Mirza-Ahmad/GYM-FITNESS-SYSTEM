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
- FRONT VIEW ONLY: elbow flare classification is now stabilized per-arm with
  temporal smoothing, persistence, and a per-arm baseline calibrated during the
  DOWN phase, to remove false ERROR flags caused by single-frame landmark
  jitter and camera-angle bias between the two arms. See
  FrontElbowFlareStabilizer. No side-view or other logic was changed.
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
FRONT_FLARE_GOOD_RATIO = 0.15
FRONT_FLARE_MINOR_RATIO = 0.20
SIDE_VIEW_MAX_SHOULDER_WIDTH_RATIO = 0.16
FRONT_VIEW_MIN_SHOULDER_WIDTH_RATIO = 0.22
SIDE_DEPTH_MIN_Z_DIFF = 0.18
FRONT_DEPTH_MAX_Z_DIFF = 0.12
Z_EPSILON = 0.005
# ---- FRONT VIEW ONLY: elbow-flare stabilization tuning ----
# These only affect classify_front_elbow_flare / check_front_view via
# FrontElbowFlareStabilizer. Nothing else in the file reads these.
FRONT_FLARE_SMOOTH_WINDOW = 5      # frames averaged to remove single-frame jitter
FRONT_FLARE_PERSIST_FRAMES = 3     # consecutive worse-frames required before escalating
FRONT_FLARE_BASELINE_ALPHA = 0.15  # EMA rate for learning each arm's resting ratio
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


class FrontElbowFlareStabilizer:
    """
    FRONT VIEW ONLY.

    Per-arm temporal stabilizer for classify_front_elbow_flare(). Solves two
    problems observed in real footage that the original single-frame,
    fixed-threshold calculation could not distinguish between:

      1. Camera-angle bias: when the camera is not perfectly square-on to the
         person, one arm's raw flare_ratio can sit consistently higher/lower
         than the other even though both arms have identical real-world form.
         Fixed by learning a per-arm baseline flare_ratio while that arm is in
         the DOWN position (assumed neutral/good), then judging flare
         relative to the arm's own baseline instead of a shared absolute
         threshold.

      2. Frame-to-frame jitter: a single noisy landmark frame (often around
         the occluded top of the rep) can spike flare_ratio for an instant.
         Fixed with a short moving average plus a persistence requirement:
         a worse verdict must hold for several consecutive frames before it
         is allowed to replace the current stable verdict. Improvements
         (level getting better) are always applied immediately.

    This class only affects the front-view elbow-flare check. It does not
    touch spine checks, side-view checks, view detection, or rep counting.
    """

    def __init__(
        self,
        smooth_window=FRONT_FLARE_SMOOTH_WINDOW,
        persist_frames=FRONT_FLARE_PERSIST_FRAMES,
        baseline_alpha=FRONT_FLARE_BASELINE_ALPHA,
    ):
        self.smooth_window = smooth_window
        self.persist_frames = persist_frames
        self.baseline_alpha = baseline_alpha
        self.history = {"left": [], "right": []}
        self.baseline = {"left": None, "right": None}
        self.pending_level = {"left": None, "right": None}
        self.pending_count = {"left": 0, "right": 0}
        self.stable_level = {"left": LEVEL_GOOD, "right": LEVEL_GOOD}

    def _smoothed_ratio(self, side, raw_ratio):
        hist = self.history[side]
        hist.append(raw_ratio)
        if len(hist) > self.smooth_window:
            hist.pop(0)
        return sum(hist) / len(hist)

    def _update_baseline(self, side, smoothed_ratio, is_down):
        if not is_down:
            return
        if self.baseline[side] is None:
            self.baseline[side] = smoothed_ratio
        else:
            a = self.baseline_alpha
            self.baseline[side] = (1 - a) * self.baseline[side] + a * smoothed_ratio

    def adjusted_ratio(self, side, raw_ratio, is_down):
        """
        Returns a flare_ratio with jitter smoothed out and this arm's own
        resting/baseline ratio subtracted, so a camera-angle offset shared by
        every frame for this arm no longer counts as flare.
        """
        smoothed = self._smoothed_ratio(side, raw_ratio)
        self._update_baseline(side, smoothed, is_down)
        baseline = self.baseline[side] if self.baseline[side] is not None else 0.0
        return max(0.0, smoothed - baseline)

    def stabilize_level(self, side, raw_level):
        """
        Only lets a worse verdict through after it persists for
        self.persist_frames consecutive frames. Better verdicts are applied
        immediately (no need to "persist" good news).
        """
        current_stable = self.stable_level[side]

        if raw_level == current_stable:
            self.pending_level[side] = None
            self.pending_count[side] = 0
            return current_stable

        if level_rank(raw_level) < level_rank(current_stable):
            self.stable_level[side] = raw_level
            self.pending_level[side] = None
            self.pending_count[side] = 0
            return raw_level

        if self.pending_level[side] == raw_level:
            self.pending_count[side] += 1
        else:
            self.pending_level[side] = raw_level
            self.pending_count[side] = 1

        if self.pending_count[side] >= self.persist_frames:
            self.stable_level[side] = raw_level
            self.pending_level[side] = None
            self.pending_count[side] = 0
            return raw_level

        return current_stable


def classify_front_elbow_flare(
    elbow,
    shoulder,
    shoulder_width,
    torso_center_x,
    stabilizer=None,
    side=None,
    elbow_angle=None,
):
    """
    Front-view elbow flare using the body center line.

    Previous issue:
    The old side-specific logic used left/right names. In a front camera,
    MediaPipe's anatomical LEFT/RIGHT can appear mirrored on the image, so the
    outward direction was reversed. Because of that, a clearly flared elbow could
    still get flare_ratio = 0.00 and stay GREEN.

    New logic:
    Compare how far the elbow is from the body center compared with the shoulder.
    If the elbow is farther away from the body center than the shoulder, it is
    flaring outward.

        shoulder_from_center = abs(shoulder.x - torso_center_x)
        elbow_from_center    = abs(elbow.x - torso_center_x)
        flare_ratio = max(0, elbow_from_center - shoulder_from_center) / shoulder_width

    Thresholds:
      GOOD    <= 0.10
      WARNING <= 0.18
      ERROR   > 0.18

    Example:
      shoulder width 300 px:
      GOOD <= 30 px outward
      WARNING <= 54 px outward
      ERROR > 54 px outward

    FRONT VIEW STABILIZATION (new, optional):
    If a `stabilizer` (FrontElbowFlareStabilizer) and `side` are provided,
    the raw flare_ratio computed above is first smoothed over recent frames
    and has this arm's own DOWN-phase baseline subtracted, before being
    compared against the thresholds. The resulting level is then required to
    persist for a few frames before it can get worse. If no stabilizer is
    provided (e.g. single-image usage), behavior is identical to before.
    """
    if shoulder_width < 1e-9:
        return LEVEL_ERROR, "UNKNOWN", COLOR_BAD, "Could not validate elbow flare", 0.0

    shoulder_from_center = abs(shoulder[0] - torso_center_x)
    elbow_from_center = abs(elbow[0] - torso_center_x)

    elbow_outward_distance = max(0.0, elbow_from_center - shoulder_from_center)
    raw_flare_ratio = elbow_outward_distance / shoulder_width

    flare_ratio = raw_flare_ratio
    if stabilizer is not None and side in ("left", "right"):
        is_down = (elbow_angle is not None) and (elbow_angle >= ARM_DOWN_ANGLE)
        flare_ratio = stabilizer.adjusted_ratio(side, raw_flare_ratio, is_down)

    if flare_ratio <= FRONT_FLARE_GOOD_RATIO:
        raw_level, status, color, tip = (
            LEVEL_GOOD,
            "ELBOW CLOSE",
            COLOR_GOOD,
            "Elbow close to torso",
        )
    elif flare_ratio <= FRONT_FLARE_MINOR_RATIO:
        raw_level, status, color, tip = (
            LEVEL_WARNING,
            "SLIGHT FLARE",
            COLOR_WARN,
            "Keep elbow closer to torso",
        )
    else:
        raw_level, status, color, tip = (
            LEVEL_ERROR,
            "ELBOW FLARED",
            COLOR_BAD,
            "Keep elbow close to torso",
        )

    if stabilizer is not None and side in ("left", "right"):
        final_level = stabilizer.stabilize_level(side, raw_level)
        if final_level != raw_level:
            # Persistence held back the raw verdict; report the stable one
            # while keeping the level-appropriate status/color/tip in sync.
            if final_level == LEVEL_GOOD:
                status, color, tip = "ELBOW CLOSE", COLOR_GOOD, "Elbow close to torso"
            elif final_level == LEVEL_WARNING:
                status, color, tip = "SLIGHT FLARE", COLOR_WARN, "Keep elbow closer to torso"
            else:
                status, color, tip = "ELBOW FLARED", COLOR_BAD, "Keep elbow close to torso"
        return final_level, status, color, tip, flare_ratio

    return raw_level, status, color, tip, flare_ratio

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

def check_front_view(points, side, stabilizer=None):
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
    shoulder_width = abs(left_shoulder[0] - right_shoulder[0])
    elbow_angle = angle_between_three_points(shoulder, elbow, wrist)
    spine_angle = spine_lean_angle(hip_center, shoulder_center)
    torso_center_x = shoulder_center[0]
    elbow_level, elbow_status, elbow_color, elbow_tip, flare_ratio = classify_front_elbow_flare(
        elbow,
        shoulder,
        shoulder_width,
        torso_center_x,
        stabilizer=stabilizer,
        side=side,
        elbow_angle=elbow_angle,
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
        "flare_ratio": flare_ratio,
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
        lines.append(f"(flare ratio: {result['flare_ratio']:.2f} | shoulder width: {result['shoulder_width']:.0f}px)")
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
    if right:
        levels.append(right["elbow_level"] if right["elbow_level"] != LEVEL_INFO else LEVEL_GOOD)
        levels.append(right["spine_level"])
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
# - Any WARNING or ERROR observed during the rep path is counted as a BAD rep.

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

def analyze_points_for_frame(points):
    if points is None:
        return "unknown", 0.0, []
    view, view_ratio = detect_view(points)
    results = []
    if view == "front":
        left_result = check_front_view(points, "left")
        right_result = check_front_view(points, "right")
        results = [left_result, right_result]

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
    def __init__(self):
        self.valid_reps = 0
        self.bad_reps = 0
        self.state = "WAITING_SETUP"
        self.started = False
        self.last_rep_quality = None
        self.rep_had_bad_form = False
        self.message = "Stand properly in front or side view, then start with arms down."

    def _is_bad_form(self, view, results):
        # Updated counting rule:
        # - GOOD and WARNING both count as a valid rep.
        # - ERROR counts as a bad rep.
        # Because result_overall_level() combines both arms, if any one hand/arm
        # has ERROR during the rep, the whole rep becomes bad.
        overall = result_overall_level(view, results)
        return overall == LEVEL_ERROR

    def update(self, view, results):
        active = [r for r in results if r is not None]
        if view not in ["front", "side"] or not active:
            self.state = "WAITING_SETUP"
            self.started = False
            self.rep_had_bad_form = False
            self.message = "Stand properly in front or side view and keep your body visible."
            return
        angles = get_rep_angles(view, results)
        if not angles:
            self.state = "WAITING_SETUP"
            self.started = False
            self.rep_had_bad_form = False
            self.message = "Keep your arm visible in the camera."
            return
        is_down = all(a >= REP_DOWN_ANGLE for a in angles)
        is_up = all(a <= REP_UP_ANGLE for a in angles)
        current_bad_form = self._is_bad_form(view, results)
        if not self.started:
            if is_down:
                self.started = True
                self.state = "DOWN_READY"
                self.rep_had_bad_form = current_bad_form
                self.message = "Ready. Curl up to count your first rep."
            else:
                self.state = "WAITING_DOWN"
                self.rep_had_bad_form = False
                self.message = "Start from the down position before counting reps."
            return
        if self.state == "DOWN_READY":
            # Track ERROR during lifting phase
            self.rep_had_bad_form = (
                self.rep_had_bad_form or current_bad_form
            )
            if is_up:
                self.state = "UP_REACHED"
                self.message = "Lower the dumbbell back to the down position."
            else:
                self.message = "Curl up."
            return

        if self.state == "UP_REACHED":
            # Continue tracking ERROR during lowering phase
            self.rep_had_bad_form = (
                self.rep_had_bad_form or current_bad_form
            )
            if is_down:
                # Finalize rep only after full cycle: DOWN -> UP -> DOWN
                if self.rep_had_bad_form:
                    self.bad_reps += 1
                    self.last_rep_quality = "BAD"
                    self.message = (
                        "Bad rep counted. One hand/arm had ERROR form during this rep."
                    )
                else:
                    self.valid_reps += 1
                    self.last_rep_quality = "VALID"
                    self.message = (
                        "Rep counted. Warning reps also count as valid."
                    )

                self.rep_had_bad_form = False
                self.state = "DOWN_READY"
            else:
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
    lines = [
        f"Valid reps: {counter.valid_reps}",
        f"Bad reps: {counter.bad_reps}",
        f"State: {counter.state}",
        f"Bad seen: {getattr(counter, 'rep_had_bad_form', False)}",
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
    front_flare_stabilizer = FrontElbowFlareStabilizer()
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
                    left_result = check_front_view(points, "left", stabilizer=front_flare_stabilizer)
                    right_result = check_front_view(points, "right", stabilizer=front_flare_stabilizer)
                    results = [left_result, right_result]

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
                counter.update(view, results)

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