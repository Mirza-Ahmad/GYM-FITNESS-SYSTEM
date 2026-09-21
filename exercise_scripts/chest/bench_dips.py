"""
Side-view bench dip counter using MediaPipe PoseLandmarker.
Works on video files AND live webcam (both modes save a processed video).
v2 scoring: Valid vs Invalid from elbow depth plus forward-body checks.
- UNARMED -> TOP -> DOWN -> score on return to lockout
- Landmark integrity + dip-setup gates block scoring on bad/live non-dip poses
- Locked facing + lean-and-drift torso latch; global hip absolute (+ per-rep TOP on live)
- Insufficient depth when min elbow stays shallow (SHALLOW_ELBOW); near-miss depth is discarded (no RETRY)
- Commit gate (COMMIT_ELBOW): stand/sit/settle never scores; form latch only past SHALLOW_ELBOW
- Post-score lockout + cooldown + commit-depth leave before next DOWN (blocks settle ghosts)
- Strict return lockout; HUD clears when a new DOWN starts; skeleton only after dip setup
- Hip FAIL from drift or ahead; half-reps stay Insufficient (form does not override)
- Elbow angle is landmark-EMA + median + jump-capped (abs.py style) with TOP/DOWN hysteresis
- Forward-body faults: torso too far forward and hips too far from the bench
"""
import argparse
import math
import os
import statistics
import time
from collections import deque
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
# ── Path configuration ────────────────────────────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_ROOT = os.path.dirname(_THIS_DIR)
MODELS_DIR = os.path.join(_SCRIPTS_ROOT, "models")
MODEL_FILE = os.path.join(MODELS_DIR, "pose_landmarker_full.task")
CHEST_IMAGES_DIR = os.path.join(_SCRIPTS_ROOT, "images", "chest")
CHEST_TEST_IMAGES = os.path.join(CHEST_IMAGES_DIR, "test_images")
CHEST_PROCESSED_IMAGES = os.path.join(CHEST_IMAGES_DIR, "processed_images")
CHEST_VIDEOS_DIR = os.path.join(_SCRIPTS_ROOT, "videos", "chest")
CHEST_TEST_VIDEOS = os.path.join(CHEST_VIDEOS_DIR, "test_videos")
CHEST_PROCESSED_VIDEOS = os.path.join(
    CHEST_VIDEOS_DIR, "processed_videos"
)
def ensure_directories():
    for directory in [
        MODELS_DIR,
        CHEST_TEST_IMAGES,
        CHEST_PROCESSED_IMAGES,
        CHEST_TEST_VIDEOS,
        CHEST_PROCESSED_VIDEOS,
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
ELBOW_TOP = 155.0
ELBOW_LEAVE_TOP = 150.0
ELBOW_DEPTH = 106.0
# Above this without confirming depth = shallow Insufficient depth.
# chest2 last min ~114; near-miss full dips sit closer to ELBOW_DEPTH.
SHALLOW_ELBOW = 113.0
# Real dip must reach this before form latch or score (stand/sit stays higher).
# 140 lets chest3 (~132 min) commit; stand 155→140 is < MIN_ELBOW_RANGE.
COMMIT_ELBOW = 140.0
MIN_ELBOW_RANGE = 25.0
TOP_READY_FRAMES = 5
DEPTH_CONFIRM_FRAMES = 3
RETURN_CONFIRM_FRAMES = 3
MIN_REP_FRAMES = 10
# After Valid/Invalid, block TOP→DOWN briefly so settle cannot ghost-score.
POST_SCORE_COOLDOWN_FRAMES = 15
POSITION_STABLE_FRAMES = 6
POSITION_LOST_RESET_FRAMES = 8
# Reject wrist-on-elbow collapse (common on noisy live webcam poses).
FOREARM_MIN_RATIO = 0.35
# Reject wild floating elbows far from the shoulder-wrist chord.
ARM_MAX_LINE_DEV = 1.25
# Hold real dip setup (lockout + wrists behind hips) before arming.
SETUP_READY_FRAMES = 6
LANDMARK_SMOOTHING_ALPHA = 0.15
ANGLE_SMOOTHING_ALPHA = 0.20
MEDIAN_WINDOW_SIZE = 7
MAX_ANGLE_JUMP_PER_FRAME_DEG = 20.0
ANGLE_DISPLAY_STEP = 2.0
VISIBILITY_THRESHOLD = 0.50
SIDE_SWITCH_MARGIN = 0.25
SIDE_LOCK_MIN_SCORE = 1.80
BAD_FLASH_FRAMES = 5
TORSO_LEAN_WARN = 6.0
TORSO_LEAN_FAIL = 10.0
TORSO_DRIFT_WARN = 8.0
TORSO_DRIFT_FAIL = 12.0
HIP_DRIFT_WARN = 0.20
HIP_DRIFT_FAIL = 0.30
HIP_AHEAD_WARN = 0.20
HIP_AHEAD_FAIL = 0.35
# Absolute hip-to-wrist gap (normalized by torso length) at the TOP of a rep.
# Values above this threshold mean the user sat too far from the bench from
# the start — a positioning fault that hip_drift alone cannot catch because
# the drift from that already-wrong baseline stays small.
HIP_GAP_ABS_FAIL = 0.55
# hip_ahead only counts when the torso is not leaning backward (sit-back posture).
# A deeply negative torso_lean means shoulder is behind hip; hip_ahead in that
# pose is expected geometry, not a forward drift fault.
HIP_AHEAD_LEAN_GUARD = -5.0
FORM_WARN_CONFIRM_FRAMES = 3
FORM_FAIL_CONFIRM_FRAMES = 5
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
        for key in ("shoulder", "elbow", "wrist"):
            landmark_id = side[key]
            if landmark_id < len(landmarks):
                visibility = landmarks[landmark_id].visibility
                score += max(0.0, min(1.0, visibility))
        return score
    @staticmethod
    def distance_xy(point_a, point_b):
        return math.sqrt(
            (point_a.x - point_b.x) ** 2 + (point_a.y - point_b.y) ** 2
        )
# ── Math / gate helpers ───────────────────────────────────────────────────────
def ema_smooth_point(previous_point, new_point, alpha):
    if previous_point is None:
        return (float(new_point[0]), float(new_point[1]))
    return (
        alpha * new_point[0] + (1.0 - alpha) * previous_point[0],
        alpha * new_point[1] + (1.0 - alpha) * previous_point[1],
    )

def smooth_landmark_points(smoothed_state, raw_points, alpha):
    if smoothed_state is None:
        return {
            key: (float(value[0]), float(value[1]))
            for key, value in raw_points.items()
        }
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
    def __init__(self, window_size):
        self._window = deque(maxlen=window_size)
        self._window_size = window_size

    def update(self, value):
        self._window.append(value)
        return statistics.median(self._window)

    def reset(self):
        self._window.clear()

def angle_jump_too_large(previous, current, max_jump=MAX_ANGLE_JUMP_PER_FRAME_DEG):
    if previous is None or current is None:
        return False
    return abs(current - previous) > max_jump

def display_elbow_angle(angle_value):
    return round(angle_value / ANGLE_DISPLAY_STEP) * ANGLE_DISPLAY_STEP

def elbow_angle_from_xy(shoulder, elbow, wrist):
    ax, ay = shoulder
    bx, by = elbow
    cx, cy = wrist
    v1 = (ax - bx, ay - by)
    v2 = (cx - bx, cy - by)
    len1 = math.hypot(*v1)
    len2 = math.hypot(*v2)
    if len1 < 1.0 or len2 < 1.0:
        return None
    cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (len1 * len2)))
    return math.degrees(math.acos(cos_a))

def arm_landmarks_ok(shoulder, elbow, wrist):
    """
    True when shoulder/elbow/wrist form a plausible arm.
    Rejects wrist-on-elbow collapse and wild floating elbows.
    """
    if shoulder is None or elbow is None or wrist is None:
        return False
    upper = math.hypot(shoulder[0] - elbow[0], shoulder[1] - elbow[1])
    forearm = math.hypot(elbow[0] - wrist[0], elbow[1] - wrist[1])
    if upper < 1.0 or forearm < 1.0:
        return False
    if forearm < FOREARM_MIN_RATIO * upper:
        return False
    # Distance from elbow to the shoulder-wrist chord. Real bent arms stay
    # within ~upper-arm length of that chord; MediaPipe floaters do not.
    sx, sy = shoulder
    ex, ey = elbow
    wx, wy = wrist
    chord_x = wx - sx
    chord_y = wy - sy
    chord_len = math.hypot(chord_x, chord_y)
    if chord_len < 1.0:
        return False
    # Cross-product magnitude / chord length = perpendicular distance.
    dist = abs(chord_x * (sy - ey) - chord_y * (sx - ex)) / chord_len
    if dist > ARM_MAX_LINE_DEV * upper:
        return False
    return True

def dip_setup_ok(smoothed_body, elbow_angle, forward_sign):
    """
    True when the user is in a real dip start: arms at lockout and
    wrists planted behind the hips along the facing axis.
    """
    if smoothed_body is None or forward_sign is None or elbow_angle is None:
        return False
    if elbow_angle < ELBOW_TOP:
        return False
    return wrists_behind_hips(smoothed_body, forward_sign)

def wrists_behind_hips(smoothed_body, forward_sign):
    """True when hips are in front of planted wrists along the facing axis."""
    if smoothed_body is None or forward_sign is None:
        return False
    hip = smoothed_body.get("hip")
    wrist = smoothed_body.get("wrist")
    if hip is None or wrist is None:
        return False
    # Same sign as hip_gap_ratio: positive means hip is in front of wrist.
    return (hip[0] - wrist[0]) * forward_sign > 0.0

def side_arm_points(lm_list, side):
    points = {}
    for key in ("shoulder", "elbow", "wrist"):
        idx = side[key]
        if idx >= len(lm_list):
            return None
        _, x, y, _visibility = lm_list[idx]
        points[key] = (float(x), float(y))
    return points

def side_body_points(lm_list, side):
    points = {}
    required_keys = ("shoulder", "hip", "wrist")
    optional_leg_keys = ("knee", "ankle")
    for key in required_keys:
        idx = side[key]
        if idx >= len(lm_list):
            return None
        _, x, y, _visibility = lm_list[idx]
        points[key] = (float(x), float(y))
    for key in optional_leg_keys:
        idx = side[key]
        if idx >= len(lm_list):
            continue
        _, x, y, _visibility = lm_list[idx]
        points[key] = (float(x), float(y))
    if "knee" not in points and "ankle" not in points:
        return None
    return points

def forward_sign_from_leg(hip, knee=None, ankle=None):
    leg_point = knee if knee is not None else ankle
    if leg_point is None:
        return None
    return 1.0 if leg_point[0] >= hip[0] else -1.0

def torso_length_xy(shoulder, hip):
    return math.hypot(shoulder[0] - hip[0], shoulder[1] - hip[1])

def torso_lean_from_vertical(shoulder, hip, forward_sign):
    if forward_sign is None:
        return None
    dx = (shoulder[0] - hip[0]) * forward_sign
    dy = hip[1] - shoulder[1]
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return None
    return math.degrees(math.atan2(dx, dy))

def hip_gap_ratio(hip, wrist, torso_len, forward_sign):
    if torso_len is None or torso_len < 1.0 or forward_sign is None:
        return None
    return ((hip[0] - wrist[0]) * forward_sign) / torso_len

def hip_ahead_ratio(hip, shoulder, torso_len, forward_sign):
    if torso_len is None or torso_len < 1.0 or forward_sign is None:
        return None
    return ((hip[0] - shoulder[0]) * forward_sign) / torso_len

class ForwardBodySmoother:
    def __init__(self):
        self.landmark_state = None

    def reset(self):
        self.landmark_state = None

    def update(self, raw_points):
        self.landmark_state = smooth_landmark_points(
            self.landmark_state,
            raw_points,
            LANDMARK_SMOOTHING_ALPHA,
        )
        return self.landmark_state

def classify_signal_level(value, warn_threshold, fail_threshold, positive_only=False):
    if value is None:
        return None
    signal = value if positive_only else abs(value)
    if signal >= fail_threshold:
        return "FAIL"
    if signal >= warn_threshold:
        return "WARN"
    return "OK"

class ElbowAngleSmoother:
    def __init__(self):
        self.landmark_state = None
        self.median = RollingMedian(MEDIAN_WINDOW_SIZE)
        self.prev_accepted = None
        self.prev_ema = None

    def reset(self):
        self.landmark_state = None
        self.median.reset()
        self.prev_accepted = None
        self.prev_ema = None

    def update(self, raw_points):
        self.landmark_state = smooth_landmark_points(
            self.landmark_state,
            raw_points,
            LANDMARK_SMOOTHING_ALPHA,
        )
        angle = elbow_angle_from_xy(
            self.landmark_state["shoulder"],
            self.landmark_state["elbow"],
            self.landmark_state["wrist"],
        )
        if angle is None:
            return None
        # Soft jump-cap: step toward the new angle instead of freezing, so
        # live webcam landmark noise cannot permanently block depth descent.
        if self.prev_accepted is not None:
            delta = angle - self.prev_accepted
            if abs(delta) > MAX_ANGLE_JUMP_PER_FRAME_DEG:
                angle = self.prev_accepted + math.copysign(
                    MAX_ANGLE_JUMP_PER_FRAME_DEG, delta
                )
        self.prev_accepted = angle
        median_angle = self.median.update(angle)
        self.prev_ema = ema_smooth_angle(
            self.prev_ema, median_angle, ANGLE_SMOOTHING_ALPHA
        )
        return self.prev_ema

def check_position_gate(lm_list, side):
    missing = []
    for key in ("shoulder", "elbow", "wrist"):
        idx = side[key]
        visibility = lm_list[idx][3] if idx < len(lm_list) else 0.0
        if visibility <= VISIBILITY_THRESHOLD:
            missing.append(f'{side["name"].title()} {LANDMARK_LABELS[key]}')
    return len(missing) == 0, missing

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

def draw_position_gate_overlay(image, missing_parts, has_any_person):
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
    if has_any_person:
        instruction = "Turn side-on so your shoulder, elbow, and wrist are visible."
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

def draw_dip_skeleton(image, lm_list, side, color, smoothed_overrides=None):
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 800.0
    line_thickness = max(3, int(5 * S))
    joint_radius = max(6, int(9 * S))
    elbow_radius = max(9, int(13 * S))
    outline = max(1, int(2 * S))
    overrides = smoothed_overrides or {}
    points = {}
    for key in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        idx = side[key]
        if idx >= len(lm_list):
            points[key] = (0, 0, 0.0)
            continue
        _, x, y, visibility = lm_list[idx]
        # Prefer smoothed knee/ankle (and any override) to reduce live jitter.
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

def draw_angle_pill(image, elbow_point, angle_value, border_color):
    ex, ey, _ = elbow_point
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 800.0
    text = f"{angle_value:.0f} deg"
    scale = max(0.38, 0.48 * S)
    thick = max(1, int(2 * S))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad_x, pad_y = int(8 * S), int(5 * S)
    pill_w, pill_h = tw + pad_x * 2, th + pad_y * 2
    er = max(9, int(13 * S))
    px = int(ex - pill_w / 2)
    py = int(ey - er - pill_h - int(6 * S))
    px = max(2, min(px, iw - pill_w - 2))
    py = max(2, min(py, ih - pill_h - 2))
    overlay = image.copy()
    cv2.rectangle(overlay, (px, py), (px + pill_w, py + pill_h), (15, 15, 15), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.70, image, 0.30, 0, image)
    cv2.rectangle(image, (px, py), (px + pill_w, py + pill_h), border_color, 1, cv2.LINE_AA)
    put_text(image, text, (px + pad_x, py + pad_y + th), scale, COLOR_TEXT, thick)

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
    if last_rep_quality == "VALID":
        rep_parts.append(("   \u2713 Last Rep: GOOD", SKL_GREEN))
    elif last_rep_quality == "BAD":
        rep_parts.append(("   \u2717 Last Rep: BAD", SKL_RED))
    total_w = sum(_text_width(t, scale_mid, thick) for t, _ in rep_parts)
    rx = iw // 2 - total_w // 2
    for text, color in rep_parts:
        put_text(image, text, (rx, row2_y), scale_mid, color, thick)
        rx += _text_width(text, scale_mid, thick)
    if last_rep_quality == "BAD" and last_rep_detail:
        prefix = "WHY:"
        body = last_rep_detail
        body_color = COLOR_WARN
        prefix_color = SKL_RED
    else:
        prefix = "TIP:"
        body = tip_text
        body_color = COLOR_TEXT
        prefix_color = SKL_GREEN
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
    reached_depth,
    bad_flash_frames,
    has_form_warning=False,
    has_form_error=False,
):
    if bad_flash_frames > 0:
        return SKL_RED
    if has_form_error:
        return SKL_RED
    if phase == "DOWN" and reached_depth:
        return SKL_GREEN
    if phase == "DOWN" or has_form_warning:
        return SKL_YELLOW
    return SKL_BLUE
# ── Path / camera helpers ─────────────────────────────────────────────────────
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
    candidate = os.path.join(CHEST_TEST_VIDEOS, source)
    if os.path.exists(candidate):
        return candidate
    candidate = os.path.join(CHEST_TEST_VIDEOS, os.path.basename(source))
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
    attempts = []
    if os.name == "nt":
        attempts.extend([
            ("DirectShow", cv2.CAP_DSHOW),
            ("Media Foundation", cv2.CAP_MSMF),
        ])
    attempts.append(("Default", cv2.CAP_ANY))
    modes = [(1280, 720), (640, 480), (None, None)]
    best_fallback = None
    for backend_name, backend in attempts:
        for requested_width, requested_height in modes:
            cap = cv2.VideoCapture(camera_index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FPS, 30)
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
            "Check that the camera is connected and not used by another app."
        )
        return cap, frame, backend_name
    return None, None, None

# ── Scoring ───────────────────────────────────────────────────────────────────
def score_attempt(attempt):
    """
    Returns (quality, detail) or None if the motion is too small / discarded.
    quality is 'VALID' or 'BAD'.
    Insufficient depth when depth never confirmed and min elbow stays above
    SHALLOW_ELBOW (shallow / less-than-half). Near-full cycles that miss
    ELBOW_DEPTH but reach at or below SHALLOW_ELBOW are discarded (None).
    """
    start_elbow = attempt["rep_start_elbow"]
    min_elbow = attempt["rep_min_elbow"]
    if start_elbow is None or min_elbow is None:
        return None
    elbow_range = start_elbow - min_elbow
    if elbow_range < MIN_ELBOW_RANGE:
        return None
    # Session absolute hips always; per-rep TOP absolute on live only so
    # mid-session sit-out is caught without regressing file Valids (chest6).
    _base_gap = attempt.get("baseline_hip_gap")
    _global_gap = attempt.get("global_baseline_hip_gap")
    _hip_pos_broken = attempt["hip_gap_broken"] or (
        _global_gap is not None and _global_gap > HIP_GAP_ABS_FAIL
    )
    if attempt.get("enforce_per_rep_hip_abs") and (
        _base_gap is not None and _base_gap > HIP_GAP_ABS_FAIL
    ):
        _hip_pos_broken = True
    form_broken = attempt["torso_forward_broken"] or _hip_pos_broken
    issues = []
    if (
        not form_broken
        and not attempt["reached_depth"]
        and min_elbow > SHALLOW_ELBOW
    ):
        issues.append("Insufficient depth")
    if attempt["torso_forward_broken"]:
        issues.append("Torso too far forward")
    if _hip_pos_broken:
        issues.append("Hips too far from bench")
    if issues:
        return ("BAD", " + ".join(issues))
    # Near-miss full cycle: committed deep enough to pass SHALLOW but never
    # confirmed ELBOW_DEPTH — discard (no Valid/Invalid, no RETRY label).
    if not attempt["reached_depth"]:
        return None
    return ("VALID", "Good depth")

def reset_attempt_state():
    return {
        "rep_start_elbow": None,
        "rep_min_elbow": None,
        "reached_depth": False,
        "depth_confirm_frames": 0,
        "return_confirm_frames": 0,
        "rep_frame_count": 0,
        "torso_lean": None,
        "torso_drift": None,
        "baseline_torso_lean": None,
        "hip_gap": None,
        "hip_ahead": None,
        "hip_drift": None,
        "baseline_hip_gap": None,
        "global_baseline_hip_gap": None,
        "torso_warn_frames": 0,
        "torso_fail_frames": 0,
        "hip_gap_warn_frames": 0,
        "hip_gap_fail_frames": 0,
        "torso_forward_warning": False,
        "hip_gap_warning": False,
        "torso_forward_broken": False,
        "hip_gap_broken": False,
        "enforce_per_rep_hip_abs": False,
        "committed": False,
    }

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Side-view bench dip counter (video file or live webcam). "
        "v2 scores Valid/Invalid from depth plus forward-body checks."
    )
    parser.add_argument(
        "source_pos",
        nargs="?",
        default=None,
        help="Webcam index or video path.",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Webcam index or video path.",
    )
    args = parser.parse_args()
    source_arg = args.source_pos or args.source or "0"
    source = resolve_video_path(resolve_source(source_arg))
    is_webcam = isinstance(source, int)
    first_frame = None
    if is_webcam:
        cap, first_frame, camera_backend = open_webcam_robust(source)
        if cap is None or first_frame is None:
            print(
                f"Error: could not open webcam index {source}. "
                "Make sure the camera is connected and no other app is using it."
            )
            return
        frame_height, frame_width = first_frame.shape[:2]
        print(f"Using webcam backend: {camera_backend}")
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Error: could not open source '{source_arg}'.")
            return
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 1 or video_fps > 120:
        video_fps = 30.0
    if is_webcam:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(
            CHEST_PROCESSED_VIDEOS,
            f"webcam_{stamp}_processed.mp4",
        )
    else:
        stem = os.path.splitext(os.path.basename(source))[0]
        output_path = os.path.join(
            CHEST_PROCESSED_VIDEOS,
            f"{stem}_processed.mp4",
        )

    print(f"Saving processed video to: {output_path}")
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        video_fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        print(f"Error: could not create processed video: {output_path}")
        cap.release()
        return

    window_title = "Bench Dip Counter (Live)" if is_webcam else "Bench Dip Counter"
    detector = PoseDetector()
    angle_smoother = ElbowAngleSmoother()
    body_smoother = ForwardBodySmoother()
    valid_count = 0
    invalid_count = 0
    phase = "UNARMED"
    top_ready_frames = 0
    setup_ready_frames = 0
    # After a scored rep, must hold ELBOW_TOP before the next DOWN is allowed.
    top_descent_armed = False
    # After Valid/Invalid: cooldown + require commit-depth leave before next DOWN.
    post_score_cooldown = 0
    strict_next_descent = False
    posture_stable_frames = 0
    posture_lost_frames = 0
    integrity_lost_frames = 0
    attempt = reset_attempt_state()
    global_baseline_hip_gap = None
    locked_forward_sign = None  # frozen at arm; avoids knee jitter mid-rep
    # Track elbow state during UNARMED to catch reps performed before lockout.
    unarmed_peak_elbow = None   # highest elbow seen before a dip
    unarmed_min_elbow = None    # lowest elbow seen during dip
    unarmed_dip_started = False # True once elbow drops below ELBOW_LEAVE_TOP
    unarmed_dip_integrity = True  # False if arm geometry failed during pre-arm dip
    last_rep_quality = None
    last_rep_detail = ""
    bad_flash_frames = 0
    last_annotated_frame = None
    frame_index = 0
    previous_side_name = None

    def apply_score(scored):
        nonlocal valid_count, invalid_count, last_rep_quality, last_rep_detail
        nonlocal bad_flash_frames, post_score_cooldown, strict_next_descent
        if scored is None:
            return
        quality, detail = scored
        last_rep_quality = quality
        last_rep_detail = detail
        post_score_cooldown = POST_SCORE_COOLDOWN_FRAMES
        strict_next_descent = True
        if quality == "VALID":
            valid_count += 1
            bad_flash_frames = 0
        else:
            invalid_count += 1
            bad_flash_frames = BAD_FLASH_FRAMES

    def arm_at_top(
        elbow_angle,
        pre_arm_min_elbow=None,
        pre_arm_start_elbow=None,
        allow_pre_arm=True,
        allow_global_baseline=True,
        live_forward_sign=None,
        clear_prior_hud=True,
        require_fresh_lockout=True,
    ):
        nonlocal phase, top_ready_frames, setup_ready_frames, attempt
        nonlocal global_baseline_hip_gap, locked_forward_sign
        nonlocal unarmed_peak_elbow, unarmed_min_elbow, unarmed_dip_started
        nonlocal unarmed_dip_integrity
        nonlocal last_rep_quality, last_rep_detail, bad_flash_frames
        nonlocal top_descent_armed
        # Pre-arm only for a completed dip bottom — stand/sit elbow motion
        # before lockout must not become Insufficient depth.
        if (
            allow_pre_arm
            and pre_arm_min_elbow is not None
            and pre_arm_start_elbow is not None
        ):
            pre_range = pre_arm_start_elbow - pre_arm_min_elbow
            if (
                pre_range >= MIN_ELBOW_RANGE
                and pre_arm_min_elbow <= ELBOW_DEPTH
            ):
                pre_attempt = reset_attempt_state()
                pre_attempt["rep_start_elbow"] = pre_arm_start_elbow
                pre_attempt["rep_min_elbow"] = pre_arm_min_elbow
                pre_attempt["reached_depth"] = True
                pre_attempt["committed"] = True
                pre_attempt["enforce_per_rep_hip_abs"] = is_webcam
                apply_score(score_attempt(pre_attempt))
                # Keep the pre-arm score on HUD; still require fresh lockout.
                clear_prior_hud = False
        phase = "TOP"
        # After a scored/discarded rep, require a fresh ELBOW_TOP hold before
        # DOWN. First arm from UNARMED already held lockout — stay armed.
        top_ready_frames = 0
        top_descent_armed = not require_fresh_lockout
        setup_ready_frames = min(setup_ready_frames, SETUP_READY_FRAMES)
        if clear_prior_hud:
            last_rep_quality = None
            last_rep_detail = ""
            bad_flash_frames = 0
        if live_forward_sign is not None and locked_forward_sign is None:
            locked_forward_sign = live_forward_sign
        baseline_hip_gap = attempt.get("hip_gap")
        baseline_torso_lean = attempt.get("torso_lean")
        attempt = reset_attempt_state()
        attempt["rep_start_elbow"] = elbow_angle
        attempt["rep_min_elbow"] = elbow_angle
        if (
            allow_global_baseline
            and global_baseline_hip_gap is None
            and baseline_hip_gap is not None
        ):
            global_baseline_hip_gap = baseline_hip_gap
        attempt["baseline_hip_gap"] = baseline_hip_gap
        attempt["global_baseline_hip_gap"] = global_baseline_hip_gap
        attempt["enforce_per_rep_hip_abs"] = is_webcam
        attempt["hip_gap"] = baseline_hip_gap
        if baseline_hip_gap is not None:
            attempt["hip_drift"] = 0.0
        attempt["baseline_torso_lean"] = baseline_torso_lean
        attempt["torso_lean"] = baseline_torso_lean
        if baseline_torso_lean is not None:
            attempt["torso_drift"] = 0.0
        unarmed_peak_elbow = None
        unarmed_min_elbow = None
        unarmed_dip_started = False
        unarmed_dip_integrity = True
    try:
        while True:
            if first_frame is not None:
                frame = first_frame
                first_frame = None
            else:
                success, frame = cap.read()
                if not success or frame is None:
                    break
            if is_webcam:
                frame = cv2.flip(frame, 1)
            if frame.shape[1] != frame_width or frame.shape[0] != frame_height:
                frame = cv2.resize(frame, (frame_width, frame_height))
            image = frame.copy()
            if is_webcam:
                detector.find_pose(image, allow_side_switch=phase == "UNARMED")
            else:
                ts = int(frame_index * 1000.0 / video_fps)
                detector.find_pose(
                    image, ts, allow_side_switch=phase == "UNARMED"
                )
            frame_index += 1
            lm_list = detector.find_position(image)
            side = detector.selected_side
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
                    phase = "UNARMED"
                    top_ready_frames = 0
                    setup_ready_frames = 0
                    integrity_lost_frames = 0
                    locked_forward_sign = None
                    attempt = reset_attempt_state()
                    angle_smoother.reset()
                    body_smoother.reset()
                    previous_side_name = None
                    unarmed_peak_elbow = None
                    unarmed_min_elbow = None
                    unarmed_dip_started = False
                    unarmed_dip_integrity = True
                draw_position_gate_overlay(image, missing, has_person)
                draw_title_pill(image, "BENCH DIP")
                draw_bottom_status_bar(
                    image,
                    valid_count,
                    invalid_count,
                    "POSITION YOURSELF",
                    COLOR_WARN,
                    last_rep_quality,
                    last_rep_detail,
                    "Get side-on so shoulder, elbow, and wrist are visible.",
                )
                writer.write(image)
                last_annotated_frame = image.copy()
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            if previous_side_name is not None and side["name"] != previous_side_name:
                angle_smoother.reset()
                body_smoother.reset()
            previous_side_name = side["name"]

            raw_points = side_arm_points(lm_list, side)
            if raw_points is None:
                draw_position_gate_overlay(image, ["Elbow angle"], True)
                draw_title_pill(image, f"BENCH DIP \u2014 {side['name']} SIDE")
                draw_bottom_status_bar(
                    image,
                    valid_count,
                    invalid_count,
                    "POSITION YOURSELF",
                    COLOR_WARN,
                    last_rep_quality,
                    last_rep_detail,
                    "Keep your working arm fully in view.",
                )
                writer.write(image)
                last_annotated_frame = image.copy()
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            elbow_angle = angle_smoother.update(raw_points)
            if elbow_angle is None:
                draw_position_gate_overlay(image, ["Elbow angle"], True)
                draw_title_pill(image, f"BENCH DIP \u2014 {side['name']} SIDE")
                draw_bottom_status_bar(
                    image,
                    valid_count,
                    invalid_count,
                    "POSITION YOURSELF",
                    COLOR_WARN,
                    last_rep_quality,
                    last_rep_detail,
                    "Keep your working arm fully in view.",
                )
                writer.write(image)
                last_annotated_frame = image.copy()
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            smoothed_arm = angle_smoother.landmark_state
            arm_ok = (
                smoothed_arm is not None
                and arm_landmarks_ok(
                    smoothed_arm["shoulder"],
                    smoothed_arm["elbow"],
                    smoothed_arm["wrist"],
                )
            )
            body_points = side_body_points(lm_list, side)
            smoothed_body_points = (
                body_smoother.update(body_points)
                if body_points is not None
                else None
            )
            body_signal_ok = smoothed_body_points is not None
            live_forward_sign = None
            if body_signal_ok:
                live_forward_sign = forward_sign_from_leg(
                    smoothed_body_points["hip"],
                    smoothed_body_points.get("knee"),
                    smoothed_body_points.get("ankle"),
                )
            # Locked facing for TOP/DOWN; live sign only while UNARMED / setup.
            if phase in {"TOP", "DOWN"} and locked_forward_sign is not None:
                forward_sign = locked_forward_sign
            else:
                forward_sign = live_forward_sign
            if body_signal_ok and forward_sign is not None:
                torso_len = torso_length_xy(
                    smoothed_body_points["shoulder"],
                    smoothed_body_points["hip"],
                )
                attempt["torso_lean"] = torso_lean_from_vertical(
                    smoothed_body_points["shoulder"],
                    smoothed_body_points["hip"],
                    forward_sign,
                )
                attempt["hip_gap"] = hip_gap_ratio(
                    smoothed_body_points["hip"],
                    smoothed_body_points["wrist"],
                    torso_len,
                    forward_sign,
                )
                attempt["hip_ahead"] = hip_ahead_ratio(
                    smoothed_body_points["hip"],
                    smoothed_body_points["shoulder"],
                    torso_len,
                    forward_sign,
                )
                if (
                    attempt["baseline_hip_gap"] is None
                    and attempt["hip_gap"] is not None
                    and phase in {"TOP", "DOWN"}
                    and arm_ok
                ):
                    attempt["baseline_hip_gap"] = attempt["hip_gap"]
                if (
                    attempt["baseline_hip_gap"] is not None
                    and attempt["hip_gap"] is not None
                ):
                    attempt["hip_drift"] = (
                        attempt["hip_gap"] - attempt["baseline_hip_gap"]
                    )
                else:
                    attempt["hip_drift"] = None
                if (
                    attempt["baseline_torso_lean"] is None
                    and attempt["torso_lean"] is not None
                    and phase in {"TOP", "DOWN"}
                    and arm_ok
                ):
                    attempt["baseline_torso_lean"] = attempt["torso_lean"]
                if (
                    attempt["baseline_torso_lean"] is not None
                    and attempt["torso_lean"] is not None
                ):
                    attempt["torso_drift"] = (
                        attempt["torso_lean"] - attempt["baseline_torso_lean"]
                    )
                else:
                    attempt["torso_drift"] = None

            wrists_ok = wrists_behind_hips(smoothed_body_points, forward_sign)
            setup_ok = arm_ok and dip_setup_ok(
                smoothed_body_points, elbow_angle, forward_sign
            )

            if not arm_ok:
                integrity_lost_frames += 1
                if unarmed_dip_started:
                    unarmed_dip_integrity = False
                if (
                    phase == "DOWN"
                    and integrity_lost_frames >= POSITION_LOST_RESET_FRAMES
                ):
                    # Discard the attempt — do not score on bad arm geometry.
                    phase = "UNARMED"
                    top_ready_frames = 0
                    setup_ready_frames = 0
                    locked_forward_sign = None
                    attempt = reset_attempt_state()
                    unarmed_peak_elbow = None
                    unarmed_min_elbow = None
                    unarmed_dip_started = False
                    unarmed_dip_integrity = True
                live_label = "GET READY  →  Straighten arms at the top"
                live_color = COLOR_INFO
                tip_text = "Keep shoulder, elbow, and wrist clearly visible."
                if phase == "TOP":
                    live_label = "READY  →  Lower until elbows ~90°"
                    live_color = COLOR_GOOD
                elif phase == "DOWN":
                    live_label = "GO DEEPER"
                    live_color = COLOR_WARN
            else:
                integrity_lost_frames = 0
                # Same return lockout for live and files — easy live return
                # caused ghost Valid/Invalid from settle noise.
                at_arm_lockout = elbow_angle >= ELBOW_TOP
                at_return_lockout = elbow_angle >= ELBOW_TOP
                return_frames_needed = RETURN_CONFIRM_FRAMES
                left_top = elbow_angle < ELBOW_LEAVE_TOP

                if phase == "UNARMED":
                    # Pre-arm tracking only while hands are behind hips (real
                    # dip setup). Sitting/settle elbow motion must not count.
                    if wrists_ok and arm_ok:
                        if not unarmed_dip_started:
                            if (
                                unarmed_peak_elbow is None
                                or elbow_angle > unarmed_peak_elbow
                            ):
                                unarmed_peak_elbow = elbow_angle
                            if (
                                unarmed_peak_elbow is not None
                                and unarmed_peak_elbow - elbow_angle >= 10.0
                            ):
                                unarmed_dip_started = True
                                unarmed_min_elbow = elbow_angle
                        else:
                            if (
                                unarmed_min_elbow is None
                                or elbow_angle < unarmed_min_elbow
                            ):
                                unarmed_min_elbow = elbow_angle
                    else:
                        unarmed_peak_elbow = None
                        unarmed_min_elbow = None
                        unarmed_dip_started = False
                        unarmed_dip_integrity = True
                    if setup_ok:
                        setup_ready_frames += 1
                    else:
                        setup_ready_frames = 0
                    if at_arm_lockout:
                        top_ready_frames += 1
                    else:
                        top_ready_frames = 0
                    if (
                        top_ready_frames >= TOP_READY_FRAMES
                        and setup_ready_frames >= SETUP_READY_FRAMES
                    ):
                        _pre_min = (
                            unarmed_min_elbow if unarmed_dip_started else None
                        )
                        _pre_start = (
                            unarmed_peak_elbow if unarmed_dip_started else None
                        )
                        arm_at_top(
                            elbow_angle,
                            _pre_min,
                            _pre_start,
                            allow_pre_arm=unarmed_dip_integrity,
                            allow_global_baseline=True,
                            live_forward_sign=live_forward_sign,
                            require_fresh_lockout=False,
                        )
                elif phase == "TOP":
                    attempt["rep_min_elbow"] = min(
                        attempt["rep_min_elbow"]
                        if attempt["rep_min_elbow"] is not None
                        else elbow_angle,
                        elbow_angle,
                    )
                    if post_score_cooldown > 0:
                        post_score_cooldown -= 1
                    if at_arm_lockout:
                        top_ready_frames += 1
                        if top_ready_frames >= TOP_READY_FRAMES:
                            top_descent_armed = True
                    elif not top_descent_armed:
                        top_ready_frames = 0
                    # Settle bounce after a scored rep must not start DOWN
                    # until lockout was held (latched top_descent_armed).
                    # After a scored rep: also wait out cooldown and require
                    # elbow <= COMMIT (not just LEAVE_TOP) so micro-settle
                    # cannot open a ghost Insufficient cycle.
                    if strict_next_descent:
                        leave_for_down = elbow_angle <= COMMIT_ELBOW
                    else:
                        leave_for_down = left_top
                    if (
                        leave_for_down
                        and top_descent_armed
                        and post_score_cooldown == 0
                    ):
                        phase = "DOWN"
                        # Drop sticky WHY/flash so the previous rep cannot
                        # appear to affect this cycle.
                        last_rep_quality = None
                        last_rep_detail = ""
                        bad_flash_frames = 0
                        top_ready_frames = 0
                        top_descent_armed = False
                        strict_next_descent = False
                        attempt["return_confirm_frames"] = 0
                        attempt["depth_confirm_frames"] = 0
                        attempt["rep_frame_count"] = 1
                elif phase == "DOWN":
                    attempt["rep_frame_count"] += 1
                    attempt["rep_min_elbow"] = min(
                        attempt["rep_min_elbow"]
                        if attempt["rep_min_elbow"] is not None
                        else elbow_angle,
                        elbow_angle,
                    )
                    if (
                        attempt["rep_min_elbow"] is not None
                        and attempt["rep_min_elbow"] <= COMMIT_ELBOW
                    ):
                        attempt["committed"] = True
                    # Stand/sit: no form latch until committed. Half-reps
                    # (min above SHALLOW) stay Insufficient depth only —
                    # do not latch torso/hips until past half-rep depth.
                    if (
                        body_signal_ok
                        and attempt["committed"]
                        and attempt["rep_min_elbow"] is not None
                        and attempt["rep_min_elbow"] <= SHALLOW_ELBOW
                    ):
                        torso_lean_level = classify_signal_level(
                            attempt["torso_lean"],
                            TORSO_LEAN_WARN,
                            TORSO_LEAN_FAIL,
                            positive_only=True,
                        )
                        torso_drift_level = classify_signal_level(
                            attempt["torso_drift"],
                            TORSO_DRIFT_WARN,
                            TORSO_DRIFT_FAIL,
                            positive_only=True,
                        )
                        # torso_drift: suppress FAIL when still leaning backward.
                        _cur_lean = attempt.get("torso_lean")
                        if (
                            torso_drift_level == "FAIL"
                            and _cur_lean is not None
                            and _cur_lean < 0
                        ):
                            torso_drift_level = "WARN"
                        torso_level = None
                        if (
                            torso_lean_level == "FAIL"
                            or torso_drift_level == "FAIL"
                        ):
                            torso_level = "FAIL"
                        elif (
                            torso_lean_level == "WARN"
                            or torso_drift_level == "WARN"
                        ):
                            torso_level = "WARN"
                        elif (
                            torso_lean_level == "OK"
                            or torso_drift_level == "OK"
                        ):
                            torso_level = "OK"
                        hip_drift_level = classify_signal_level(
                            attempt["hip_drift"],
                            HIP_DRIFT_WARN,
                            HIP_DRIFT_FAIL,
                            positive_only=True,
                        )
                        _lean_val = attempt.get("torso_lean")
                        hip_ahead_level = classify_signal_level(
                            attempt["hip_ahead"],
                            HIP_AHEAD_WARN,
                            HIP_AHEAD_FAIL,
                            positive_only=True,
                        )
                        _lean_guarded = (
                            _lean_val is not None
                            and _lean_val < HIP_AHEAD_LEAN_GUARD
                        )
                        _effective_ahead = (
                            None if _lean_guarded else hip_ahead_level
                        )
                        hip_gap_level = None
                        if (
                            hip_drift_level == "FAIL"
                            or _effective_ahead == "FAIL"
                        ):
                            hip_gap_level = "FAIL"
                        elif (
                            hip_drift_level == "WARN"
                            or _effective_ahead == "WARN"
                        ):
                            hip_gap_level = "WARN"
                        elif (
                            hip_drift_level == "OK"
                            or _effective_ahead == "OK"
                        ):
                            hip_gap_level = "OK"
                        if torso_level in {"WARN", "FAIL"}:
                            attempt["torso_warn_frames"] += 1
                        else:
                            attempt["torso_warn_frames"] = 0
                        if hip_gap_level == "FAIL":
                            attempt["hip_gap_fail_frames"] += 1
                        elif hip_gap_level == "OK" or hip_gap_level is None:
                            attempt["hip_gap_fail_frames"] = 0
                        if hip_gap_level in {"WARN", "FAIL"}:
                            attempt["hip_gap_warn_frames"] += 1
                        else:
                            attempt["hip_gap_warn_frames"] = 0
                        attempt["torso_forward_warning"] = (
                            attempt["torso_warn_frames"]
                            >= FORM_WARN_CONFIRM_FRAMES
                        )
                        attempt["hip_gap_warning"] = (
                            attempt["hip_gap_warn_frames"]
                            >= FORM_WARN_CONFIRM_FRAMES
                        )
                        # Invalid torso: absolute lean FAIL and forward drift
                        # FAIL together (foreshortening alone should not latch).
                        # Hip latch stays independent — do not couple to hips.
                        if (
                            torso_lean_level == "FAIL"
                            and torso_drift_level == "FAIL"
                        ):
                            attempt["torso_fail_frames"] += 1
                        else:
                            attempt["torso_fail_frames"] = 0
                        if (
                            attempt["torso_fail_frames"]
                            >= FORM_FAIL_CONFIRM_FRAMES
                        ):
                            attempt["torso_forward_broken"] = True
                        if (
                            attempt["hip_gap_fail_frames"]
                            >= FORM_FAIL_CONFIRM_FRAMES
                        ):
                            attempt["hip_gap_broken"] = True
                    if elbow_angle <= ELBOW_DEPTH:
                        attempt["depth_confirm_frames"] += 1
                        if (
                            attempt["depth_confirm_frames"]
                            >= DEPTH_CONFIRM_FRAMES
                        ):
                            attempt["reached_depth"] = True
                    else:
                        attempt["depth_confirm_frames"] = 0
                    if at_return_lockout:
                        attempt["return_confirm_frames"] += 1
                    else:
                        attempt["return_confirm_frames"] = 0
                    if (
                        attempt["return_confirm_frames"] >= return_frames_needed
                        and attempt["rep_frame_count"] >= MIN_REP_FRAMES
                    ):
                        _global_gap = attempt.get("global_baseline_hip_gap")
                        _hip_abs = (
                            _global_gap is not None
                            and _global_gap > HIP_GAP_ABS_FAIL
                        )
                        # Walk-off: no score. Stand/sit: no score unless
                        # session hip absolute already fails (chest3).
                        if not wrists_ok or (
                            not attempt["committed"] and not _hip_abs
                        ):
                            top_ready_frames = min(
                                attempt["return_confirm_frames"],
                                TOP_READY_FRAMES,
                            )
                            arm_at_top(
                                elbow_angle,
                                allow_pre_arm=False,
                                allow_global_baseline=False,
                                live_forward_sign=live_forward_sign,
                            )
                        else:
                            apply_score(score_attempt(attempt))
                            top_ready_frames = min(
                                attempt["return_confirm_frames"],
                                TOP_READY_FRAMES,
                            )
                            arm_at_top(
                                elbow_angle,
                                allow_pre_arm=False,
                                allow_global_baseline=False,
                                live_forward_sign=live_forward_sign,
                                clear_prior_hud=False,
                            )

                if phase == "UNARMED":
                    live_label = "GET READY  →  Straighten arms at the top"
                    live_color = COLOR_INFO
                    if setup_ready_frames < SETUP_READY_FRAMES:
                        tip_text = (
                            "Hands on the bench behind you, "
                            "hips off, arms straight"
                        )
                    else:
                        tip_text = "Hold lockout so the counter can arm."
                elif phase == "TOP":
                    if not top_descent_armed:
                        live_label = "HOLD LOCKOUT  →  Then lower"
                        live_color = COLOR_GOOD
                        tip_text = "Hold lockout, then lower for the next rep."
                    else:
                        live_label = "READY  →  Lower until elbows ~90°"
                        live_color = COLOR_GOOD
                        tip_text = (
                            "Keep the dip vertical and close to the bench."
                        )
                elif attempt["reached_depth"]:
                    live_label = "GOOD DEPTH  →  Press up"
                    live_color = COLOR_GOOD
                    tip_text = "Return to lockout to finish the rep."
                else:
                    live_label = "GO DEEPER"
                    live_color = COLOR_WARN
                    tip_text = (
                        "Lower until your elbows reach about 90 degrees."
                    )

                if phase == "DOWN":
                    if (
                        attempt["torso_forward_broken"]
                        and attempt["hip_gap_broken"]
                    ):
                        live_label = "INVALID FORM"
                        live_color = COLOR_BAD
                        tip_text = (
                            "Keep your torso upright and your hips "
                            "close to the bench."
                        )
                    elif attempt["torso_forward_broken"]:
                        live_label = "TORSO TOO FORWARD"
                        live_color = COLOR_BAD
                        tip_text = "Keep your chest stacked over your hips."
                    elif attempt["hip_gap_broken"]:
                        live_label = "HIPS TOO FAR FORWARD"
                        live_color = COLOR_BAD
                        tip_text = (
                            "Lower straight down and stay close to the bench."
                        )
                    elif (
                        attempt["torso_forward_warning"]
                        and attempt["hip_gap_warning"]
                    ):
                        live_label = "STAY UPRIGHT AND CLOSE"
                        live_color = COLOR_WARN
                        tip_text = "Do not slide forward as you lower."
                    elif attempt["torso_forward_warning"]:
                        live_label = "STAY UPRIGHT"
                        live_color = COLOR_WARN
                        tip_text = "Do not pitch your chest toward your knees."
                    elif attempt["hip_gap_warning"]:
                        live_label = "STAY CLOSE TO BENCH"
                        live_color = COLOR_WARN
                        tip_text = "Keep your hips close to your planted hands."

            if bad_flash_frames > 0 and last_rep_quality == "BAD":
                live_label = "Invalid rep"
                live_color = COLOR_BAD
                tip_text = last_rep_detail or "Insufficient depth"
            skeleton_color = get_skeleton_color(
                phase,
                attempt["reached_depth"],
                bad_flash_frames,
                attempt["torso_forward_warning"] or attempt["hip_gap_warning"],
                attempt["torso_forward_broken"] or attempt["hip_gap_broken"],
            )
            if bad_flash_frames > 0:
                bad_flash_frames -= 1
            skeleton_points = draw_dip_skeleton(
                image,
                lm_list,
                side,
                skeleton_color,
                smoothed_overrides=(
                    {
                        k: smoothed_body_points[k]
                        for k in ("knee", "ankle")
                        if smoothed_body_points is not None
                        and smoothed_body_points.get(k) is not None
                    }
                    if smoothed_body_points is not None
                    else None
                ),
            )
            draw_angle_pill(
                image,
                skeleton_points["elbow"],
                display_elbow_angle(elbow_angle),
                skeleton_color,
            )
            draw_title_pill(image, f"BENCH DIP — {side['name']} SIDE")
            draw_bottom_status_bar(
                image,
                valid_count,
                invalid_count,
                live_label,
                live_color,
                last_rep_quality,
                last_rep_detail,
                tip_text,
            )
            writer.write(image)
            last_annotated_frame = image.copy()
            cv2.imshow(window_title, image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        # Score open DOWN if committed, or session hip absolute already fails
        # (chest3). Stand/sit after a good setup stays discarded.
        _eof_gap = attempt.get("global_baseline_hip_gap")
        _eof_hip_abs = (
            _eof_gap is not None and _eof_gap > HIP_GAP_ABS_FAIL
        )
        if phase == "DOWN" and (
            attempt.get("committed") or _eof_hip_abs
        ):
            scored = score_attempt(attempt)
            apply_score(scored)
            if (
                scored is not None
                and scored[0] in {"VALID", "BAD"}
                and last_annotated_frame is not None
            ):
                quality, detail = scored
                freeze_frame = last_annotated_frame.copy()
                label = "Valid rep" if quality == "VALID" else "Invalid rep"
                color = COLOR_GOOD if quality == "VALID" else COLOR_BAD
                draw_title_pill(freeze_frame, "BENCH DIP")
                draw_bottom_status_bar(
                    freeze_frame,
                    valid_count,
                    invalid_count,
                    label,
                    color,
                    last_rep_quality,
                    last_rep_detail,
                    detail,
                )
                freeze_frames = max(1, int(round(video_fps)))
                for _ in range(freeze_frames):
                    writer.write(freeze_frame)
    finally:
        cap.release()
        writer.release()
        detector.close()
        cv2.destroyAllWindows()
    print(f"Processed video saved to: {output_path}")
    print(f"Valid repetitions: {valid_count}")
    print(f"Invalid repetitions: {invalid_count}")
if __name__ == "__main__":
    main()