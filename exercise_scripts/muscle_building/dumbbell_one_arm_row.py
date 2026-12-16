"""
Side-view dumbbell one-arm row counter using MediaPipe PoseLandmarker.
Video files only (webcam deferred).
- UNARMED -> DOWN -> UP -> DOWN (score on return to hang)
- First-rep arming: remember hang samples during hinge-setup settle
  (POST_SETUP_HANG_FRAMES), not only after setup_ready. Leave-hang (or
  mid-pull catch-up once setup confirms) while UNARMED can enter UP so
  the first pull is not lost as GET READY (never scores alone).
- Primary metric: elbow angle (shoulder -> elbow -> wrist)
- Setup gate: torso pitch vs horizontal (shoulder-hip line)
- Skeleton: shoulder/elbow/wrist/hip only (no knee/ankle draw)
- Valid / Invalid: insufficient depth, incomplete extension, torso rocking
  (pitch range measured only during UP), plus optional rounded-back when
  CURVE_SCORING_ENABLED after calibration. Multiple faults on the same rep
  are combined with " + "; attempt state resets so faults never affect
  the next rep.
- Rounded back: absolute posterior silhouette curve_score vs shoulder-hip
  (working-arm mask cutout; fail-open on unknown). Logged always; scored
  only when CURVE_SCORING_ENABLED and CURVE_SCORE_THRESHOLD are set.
- Discard attempts with elbow ROM < MIN_ELBOW_RANGE (no Valid/Invalid).
- Video: analysis at DEFAULT_PROCESS_FPS (15) via frame skip; writer keeps
  input FPS. Angle smoothing: jump-cap -> rolling median -> EMA.
"""
import argparse
import math
import os
import statistics
import time
from collections import deque
import cv2
import mediapipe as mp
import numpy as np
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
}
# Elbow phase bands (shoulder -> elbow -> wrist).
ELBOW_HANG = 155.0
ELBOW_LEAVE_HANG = 145.0
ELBOW_DEPTH = 95.0
ELBOW_SHALLOW = 110.0
ELBOW_EXTENSION_MIN = 150.0
MIN_ELBOW_RANGE = 30.0
# Torso pitch vs horizontal (0° = flat / parallel to floor).
TORSO_PITCH_MIN = 0.0
TORSO_PITCH_MAX = 45.0
PITCH_SWING_MAX = 25.0
# Elbow over-pull: angle of upper arm (shoulder->elbow) above the back line (shoulder->hip).
# 25 deg sits in the measured gap: valid reps 13-17 deg vs high reps 28-49 deg.
ELBOW_OVERPULL_MAX_DEG = 25.0
OVERPULL_CONFIRM_FRAMES = 2
OVERPULL_COUNTS_AS_FAULT = True   # False = only log it, don't mark the rep BAD
# Lowering speed: time for elbow 95 -> 155 deg on the raw (median-3) angle.
# 300 ms sits in the measured gap: row4 drops 122-198 ms vs controlled 462-1143 ms.
LOWERING_TIME_MIN_MS = 300.0
LOWERING_MAX_GAP_FRAMES = 2.5
LOWERING_COUNTS_AS_FAULT = True   # False = only log it, don't mark the rep BAD
# Pull speed: time for elbow 155 -> 95 deg on the raw (median-3) angle.
# 300 ms sits in the measured gap: row4 pulls 228-277 ms vs controlled 365-782 ms.
PULL_TIME_MIN_MS = 300.0
PULL_COUNTS_AS_FAULT = True   # False = only log it, don't mark the rep BAD
# Rounded-back (silhouette curvature). Raw MediaPipe mask + working-arm cutout.
# Absolute curve_score EMA; None = unknown (never treat as flat or rounded).
# Scoring stays off until CURVE_SCORE_THRESHOLD is calibrated on labeled clips.
CURVE_MASK_THRESH = 0.5
CURVE_MIN_EDGE_POINTS = 8
CURVE_SCORE_EMA_ALPHA = 0.25
MIN_TORSO_LEN_PX = 20.0
CURVE_CONFIRM_FRAMES = 3
ARM_CUT_RADIUS_FRAC = 0.12
CURVE_SCORE_THRESHOLD = None
CURVE_SCORING_ENABLED = True
ROUNDED_COUNTS_AS_FAULT = True   # only applies when CURVE_SCORING_ENABLED
DEFAULT_PROCESS_FPS = 15
SETUP_CONFIRM_FRAMES = 6
SETUP_LOST_FRAMES = 8
DOWN_READY_FRAMES = 4
POST_SETUP_HANG_FRAMES = 2
DEPTH_CONFIRM_FRAMES = 2
RETURN_CONFIRM_FRAMES = 3
ROCK_CONFIRM_FRAMES = 2
HINGE_LOST_CONFIRM_FRAMES = 2
HINGE_COUNTS_AS_FAULT = True   # False = only log it
POST_SCORE_COOLDOWN_FRAMES = 10
POSITION_STABLE_FRAMES = 3
POSITION_LOST_RESET_FRAMES = 8
SIDE_LOCK_AFTER = 6
SIDE_SWITCH_DROP_FRAMES = 8
SIDE_VISIBILITY_LOCK_DELTA = 0.08
SIDE_DEPTH_LOCK_DELTA = 0.04
SIDE_VISIBILITY_WEIGHT = 0.75
SIDE_DEPTH_WEIGHT = 0.25
MEDIAN_WINDOW_SIZE = 3
ANGLE_SMOOTHING_ALPHA = 0.30
MAX_ANGLE_JUMP_PER_FRAME_DEG = 20.0
LANDMARK_HOLD_VISIBILITY = 0.50
VISIBILITY_THRESHOLD = 0.50
FOREARM_MIN_RATIO = 0.35
ARM_MAX_LINE_DEV = 1.25
BAD_FLASH_FRAMES = 5
VIDEO_STARTUP_DISPLAY_GRACE_FRAMES = 8
ROW_JOINT_KEYS = ("shoulder", "elbow", "wrist", "hip")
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
UI_PANEL = (55, 39, 27)
UI_PANEL_BORDER = (105, 125, 145)
UI_PANEL_TEXT = (245, 248, 250)
UI_PANEL_LABEL = (205, 216, 226)
UI_BOTTOM_PANEL = (35, 27, 20)
UI_BOTTOM_TEXT = (236, 241, 246)
UI_BOTTOM_MUTED = (190, 200, 210)
UI_BOTTOM_ALPHA = 0.56
UI_ANGLE_ALPHA = 0.68
# ── Pose detector ─────────────────────────────────────────────────────────────
class PoseDetector:
    def __init__(self, detection_confidence=0.7, tracking_confidence=0.7):
        self.results = None
        self.lm_list = []
        self._segmentation_mask = None
        self._last_timestamp_ms = 0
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
            output_segmentation_masks=True,
        )
        self.pose = vision.PoseLandmarker.create_from_options(options)

    def close(self):
        self.pose.close()

    def find_pose(self, image, timestamp_ms=None):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        if timestamp_ms is None:
            timestamp_ms = int(time.time() * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        self.results = self.pose.detect_for_video(mp_image, timestamp_ms)
        self._segmentation_mask = None
        if self.results and getattr(self.results, "segmentation_masks", None):
            masks = self.results.segmentation_masks
            if masks:
                mask_img = masks[0]
                mask_np = np.copy(mask_img.numpy_view())
                if mask_np.ndim == 3:
                    mask_np = mask_np[:, :, 0]
                self._segmentation_mask = mask_np.astype(np.float32)
        return image

    def get_segmentation_mask(self):
        """Raw soft person mask from MediaPipe, or None. Values in [0, 1]."""
        return self._segmentation_mask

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

# ── Math / smoothing ──────────────────────────────────────────────────────────
def ema_smooth_angle(previous_angle, new_angle, alpha):
    if previous_angle is None:
        return new_angle
    return alpha * new_angle + (1.0 - alpha) * previous_angle

class RollingMedian:
    def __init__(self, window_size):
        self._window = deque(maxlen=window_size)

    def update(self, value):
        self._window.append(value)
        return statistics.median(self._window)

    def reset(self):
        self._window.clear()

def angle_from_xy(a, b, c):
    """Angle (degrees) at vertex b formed by points a-b-c."""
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

def torso_pitch_from_xy(shoulder, hip):
    """
    Absolute torso pitch vs horizontal (degrees).
    0° ≈ parallel to floor; 90° ≈ upright.
    """
    dx = float(shoulder[0]) - float(hip[0])
    dy = float(shoulder[1]) - float(hip[1])
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return None
    return math.degrees(math.atan2(abs(dy), abs(dx)))

def elbow_above_back_deg(shoulder, elbow, hip):
    """
    Signed angle (deg) of the upper arm above the shoulder-hip line.
    0 = along the back, positive = elbow above the back. Works either facing.
    """
    tx, ty = hip[0] - shoulder[0], hip[1] - shoulder[1]
    ax, ay = elbow[0] - shoulder[0], elbow[1] - shoulder[1]
    if math.hypot(tx, ty) < 1.0 or math.hypot(ax, ay) < 1.0:
        return None
    up_sign = 1.0 if -tx > 0 else -1.0   # "up" = smaller image y
    cross = (tx * ay - ty * ax) * up_sign
    dot = tx * ax + ty * ay
    return math.degrees(math.atan2(cross, dot))

# ── Rounded-back (silhouette curvature + working-arm cutout) ───────────────────
def point_distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def point_in_mask(mask, xy, thresh=CURVE_MASK_THRESH):
    if mask is None:
        return False
    x, y = int(round(xy[0])), int(round(xy[1]))
    h, w = mask.shape[:2]
    if x < 0 or y < 0 or x >= w or y >= h:
        return False
    return float(mask[y, x]) >= thresh

def signed_cross_z(origin, tip_a, tip_b):
    ax, ay = tip_a[0] - origin[0], tip_a[1] - origin[1]
    bx, by = tip_b[0] - origin[0], tip_b[1] - origin[1]
    return ax * by - ay * bx

def posterior_side_sign(shoulder_xy, hip_xy, knee_xy):
    """
    Legs/knee lie on the anterior-ish side of the shoulder-hip chord in a
    side-view hinge; posterior silhouette is the opposite side.
    """
    cross = signed_cross_z(shoulder_xy, hip_xy, knee_xy)
    if abs(cross) < 1e-6:
        return 1.0
    return -1.0 if cross > 0.0 else 1.0

def point_to_segment_distance(point, a, b):
    ax, ay = a
    bx, by = b
    px, py = point
    abx, aby = bx - ax, by - ay
    ab_len2 = abx * abx + aby * aby
    if ab_len2 < 1e-6:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * abx + (py - ay) * aby) / ab_len2
    t = max(0.0, min(1.0, t))
    qx, qy = ax + t * abx, ay + t * aby
    return math.hypot(px - qx, py - qy)

def cut_working_arm_from_mask(mask, shoulder_xy, elbow_xy, wrist_xy, torso_len):
    """
    Zero the working-arm corridor so the rowing arm / dumbbell do not inflate
    the posterior back edge. Starts partway along shoulder->elbow so the
    shoulder landmark stays inside the mask for quality gates.
    """
    out = np.array(mask, dtype=np.float32, copy=True)
    h, w = out.shape[:2]
    radius = max(3, int(round(ARM_CUT_RADIUS_FRAC * torso_len)))
    arm_mask = np.zeros((h, w), dtype=np.uint8)
    sx, sy = float(shoulder_xy[0]), float(shoulder_xy[1])
    ex, ey = float(elbow_xy[0]), float(elbow_xy[1])
    # Leave the shoulder neighborhood intact for S/H mask checks and back edge.
    start_x = sx + 0.30 * (ex - sx)
    start_y = sy + 0.30 * (ey - sy)
    pts = np.array(
        [
            [int(round(start_x)), int(round(start_y))],
            [int(round(ex)), int(round(ey))],
            [int(round(wrist_xy[0])), int(round(wrist_xy[1]))],
        ],
        dtype=np.int32,
    )
    cv2.polylines(
        arm_mask,
        [pts],
        False,
        255,
        thickness=max(1, radius * 2),
        lineType=cv2.LINE_AA,
    )
    for px, py in pts:
        cv2.circle(arm_mask, (int(px), int(py)), radius, 255, -1, lineType=cv2.LINE_AA)
    out[arm_mask > 0] = 0.0
    return out


def extract_posterior_back_edge(mask, shoulder_xy, hip_xy, knee_xy):
    """
    Posterior silhouette points between shoulder and hip from the (arm-cut) mask.
    Returns list of (x, y) or None if quality gate fails.
    """
    if mask is None:
        return None
    if not point_in_mask(mask, shoulder_xy) or not point_in_mask(mask, hip_xy):
        return None
    torso_len = point_distance(shoulder_xy, hip_xy)
    if torso_len < MIN_TORSO_LEN_PX:
        return None
    binary = (mask >= CURVE_MASK_THRESH).astype(np.uint8) * 255
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if contour is None or len(contour) < CURVE_MIN_EDGE_POINTS:
        return None
    post_sign = posterior_side_sign(shoulder_xy, hip_xy, knee_xy)
    sx, sy = shoulder_xy
    hx, hy = hip_xy
    shx, shy = hx - sx, hy - sy
    band_pad = 0.08 * torso_len
    edge = []
    for pt in contour:
        px, py = float(pt[0][0]), float(pt[0][1])
        t = ((px - sx) * shx + (py - sy) * shy) / (torso_len * torso_len)
        if t < 0.08 or t > 0.92:
            continue
        cross = shx * (py - sy) - shy * (px - sx)
        signed = cross / torso_len
        if signed * post_sign <= 0.0:
            continue
        if abs(signed) > 0.55 * torso_len + band_pad:
            continue
        edge.append((px, py))
    if len(edge) < CURVE_MIN_EDGE_POINTS:
        return None
    return edge

def curve_score_from_edge(edge_pts, shoulder_xy, hip_xy):
    torso_len = point_distance(shoulder_xy, hip_xy)
    if torso_len < MIN_TORSO_LEN_PX or not edge_pts:
        return None
    max_dev = 0.0
    for pt in edge_pts:
        max_dev = max(max_dev, point_to_segment_distance(pt, shoulder_xy, hip_xy))
    return max_dev / torso_len

def compute_curve_score(mask, shoulder_xy, hip_xy, knee_xy, elbow_xy, wrist_xy):
    """
    Full gate + score with working-arm cutout.
    None means unknown (do not treat as flat or rounded).
    """
    if mask is None or knee_xy is None:
        return None
    if not point_in_mask(mask, shoulder_xy) or not point_in_mask(mask, hip_xy):
        return None
    torso_len = point_distance(shoulder_xy, hip_xy)
    if torso_len < MIN_TORSO_LEN_PX:
        return None
    cut_mask = cut_working_arm_from_mask(
        mask, shoulder_xy, elbow_xy, wrist_xy, torso_len
    )
    edge = extract_posterior_back_edge(cut_mask, shoulder_xy, hip_xy, knee_xy)
    if edge is None:
        return None
    return curve_score_from_edge(edge, shoulder_xy, hip_xy)

class SilhouetteCurveTracker:
    """EMA of absolute silhouette curve_score (not delta-vs-standing)."""

    def __init__(self):
        self.score_ema = None

    def reset(self):
        self.score_ema = None

    def update(self, curve_score):
        """Return EMA absolute score, or None if unknown."""
        if curve_score is None:
            return None
        self.score_ema = ema_smooth_angle(
            self.score_ema, float(curve_score), CURVE_SCORE_EMA_ALPHA
        )
        return self.score_ema

def landmark_xy(lm_list, landmark_id):
    """Return (x, y) for a landmark id, or None if missing / low visibility."""
    if lm_list is None or landmark_id >= len(lm_list):
        return None
    _, x, y, visibility = lm_list[landmark_id]
    if float(visibility) < VISIBILITY_THRESHOLD:
        return None
    return (float(x), float(y))

def display_angle(angle_value):
    if angle_value is None:
        return None
    return round(float(angle_value), 1)

def arm_geometry_ok(shoulder, elbow, wrist):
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

class AngleSmoother:
    """Jump-cap -> rolling median -> EMA on elbow and torso-pitch angles."""
    def __init__(self):
        self.landmark_state = None
        self.elbow_median = RollingMedian(MEDIAN_WINDOW_SIZE)
        self.pitch_median = RollingMedian(MEDIAN_WINDOW_SIZE)
        self.prev_elbow_accepted = None
        self.prev_pitch_accepted = None
        self.prev_elbow_ema = None
        self.prev_pitch_ema = None

    def reset(self):
        self.landmark_state = None
        self.elbow_median.reset()
        self.pitch_median.reset()
        self.prev_elbow_accepted = None
        self.prev_pitch_accepted = None
        self.prev_elbow_ema = None
        self.prev_pitch_ema = None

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
        for key in ROW_JOINT_KEYS:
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
        elbow_raw = angle_from_xy(
            held["shoulder"], held["elbow"], held["wrist"]
        )
        pitch_raw = torso_pitch_from_xy(held["shoulder"], held["hip"])
        if elbow_raw is None or pitch_raw is None:
            return None, None, held
        if not arm_geometry_ok(held["shoulder"], held["elbow"], held["wrist"]):
            return None, pitch_raw, held
        elbow_raw = self._cap_jump(self.prev_elbow_accepted, elbow_raw)
        pitch_raw = self._cap_jump(self.prev_pitch_accepted, pitch_raw)
        self.prev_elbow_accepted = elbow_raw
        self.prev_pitch_accepted = pitch_raw
        elbow_med = self.elbow_median.update(elbow_raw)
        pitch_med = self.pitch_median.update(pitch_raw)
        self.prev_elbow_ema = ema_smooth_angle(
            self.prev_elbow_ema, elbow_med, ANGLE_SMOOTHING_ALPHA
        )
        self.prev_pitch_ema = ema_smooth_angle(
            self.prev_pitch_ema, pitch_med, ANGLE_SMOOTHING_ALPHA
        )
        return self.prev_elbow_ema, self.prev_pitch_ema, held

class StableSideLocker:
    """Lock working side from visibility (+ depth tie-break); no mid-UP switch."""

    def __init__(self, lock_after=SIDE_LOCK_AFTER, switch_drop_frames=SIDE_SWITCH_DROP_FRAMES):
        self.lock_after = lock_after
        self.switch_drop_frames = switch_drop_frames
        self.locked_side = None
        self.candidate = None
        self.candidate_frames = 0
        self.drop_frames = 0

    def reset(self):
        self.locked_side = None
        self.candidate = None
        self.candidate_frames = 0
        self.drop_frames = 0

    def _side_signal(self, lm_list, side):
        keys = ("shoulder", "elbow", "wrist", "hip")
        vis_sum = 0.0
        z_sum = 0.0
        count = 0
        for key in keys:
            idx = side[key]
            if idx >= len(lm_list):
                continue
            _, _x, _y, visibility = lm_list[idx]
            vis_sum += max(0.0, min(1.0, float(visibility)))
            # Image landmarks have no reliable z here; depth uses visibility only.
            z_sum += 0.0
            count += 1
        if count == 0:
            return 0.0, 0.0
        return vis_sum / count, z_sum / count

    def update(self, lm_list, allow_switch=True):
        left_vis, left_z = self._side_signal(lm_list, LEFT_SIDE)
        right_vis, right_z = self._side_signal(lm_list, RIGHT_SIDE)
        score_left = SIDE_VISIBILITY_WEIGHT * left_vis
        score_right = SIDE_VISIBILITY_WEIGHT * right_vis
        if abs(left_vis - right_vis) < SIDE_VISIBILITY_LOCK_DELTA:
            if left_z + SIDE_DEPTH_LOCK_DELTA < right_z:
                score_left += SIDE_DEPTH_WEIGHT
            elif right_z + SIDE_DEPTH_LOCK_DELTA < left_z:
                score_right += SIDE_DEPTH_WEIGHT
        candidate = LEFT_SIDE if score_left >= score_right else RIGHT_SIDE

        if self.locked_side is None:
            if self.candidate is None or self.candidate["name"] != candidate["name"]:
                self.candidate = candidate
                self.candidate_frames = 1
            else:
                self.candidate_frames += 1
            if self.candidate_frames >= self.lock_after:
                self.locked_side = self.candidate
            return self.locked_side

        if not allow_switch:
            return self.locked_side

        locked_vis, _ = self._side_signal(lm_list, self.locked_side)
        other = RIGHT_SIDE if self.locked_side["name"] == "LEFT" else LEFT_SIDE
        other_vis, _ = self._side_signal(lm_list, other)
        if other_vis > locked_vis + SIDE_VISIBILITY_LOCK_DELTA:
            self.drop_frames += 1
            if self.drop_frames >= self.switch_drop_frames:
                self.locked_side = other
                self.drop_frames = 0
                self.candidate = other
                self.candidate_frames = 0
        else:
            self.drop_frames = 0
        return self.locked_side

# ── Attempt / scoring ─────────────────────────────────────────────────────────
def reset_attempt_state():
    return {
        "min_elbow": None,
        "max_elbow": None,
        "pitch_min": None,
        "pitch_max": None,
        "depth_confirm": 0,
        "reached_depth": False,
        "rock_confirm": 0,
        "rock_broken": False,
        "return_confirm": 0,
        "rep_frames": 0,
        "overpull_max": None,
        "overpull_confirm": 0,
        "overpulled": False,
        "lower_below_depth": False,
        "lower_start_t": None,
        "lowering_ms": None,
        "dropped": False,
        "pull_at_hang": False,
        "pull_start_t": None,
        "pull_ms": None,
        "jerked": False,
        "hinge_lost_confirm": 0,
        "hinge_lost": False,
        "curve_max": None,
        "rounded_back_confirm": 0,
        "rounded_back": False,
    }

def score_attempt(attempt):
    """
    Returns (quality, detail) or None if discarded (too-small ROM).
    quality is 'VALID' or 'BAD'.
    """
    min_elbow = attempt["min_elbow"]
    max_elbow = attempt["max_elbow"]
    if min_elbow is None or max_elbow is None:
        return None
    elbow_range = max_elbow - min_elbow
    if elbow_range < MIN_ELBOW_RANGE:
        return None
    faults = []
    # Valid depth requires confirmed latch (ELBOW_DEPTH x DEPTH_CONFIRM_FRAMES).
    # Any real attempt that never latches depth is Insufficient depth.
    if not attempt["reached_depth"]:
        faults.append("Insufficient depth")
    if max_elbow < ELBOW_EXTENSION_MIN:
        faults.append("Fully extend your arm")
    pitch_min = attempt["pitch_min"]
    pitch_max = attempt["pitch_max"]
    if pitch_min is not None and pitch_max is not None:
        pitch_range = pitch_max - pitch_min
        if pitch_range >= PITCH_SWING_MAX or attempt["rock_broken"]:
            faults.append("Keep your torso still")

    if OVERPULL_COUNTS_AS_FAULT and attempt["overpulled"]:
        faults.append("Elbow too high at the top")

    if LOWERING_COUNTS_AS_FAULT and attempt["dropped"]:
        faults.append("Lower the weight slowly")

    if PULL_COUNTS_AS_FAULT and attempt["jerked"]:
        faults.append("Pull the weight slowly")

    if HINGE_COUNTS_AS_FAULT and attempt["hinge_lost"]:
        faults.append("Stay hinged")

    if (
        CURVE_SCORING_ENABLED
        and ROUNDED_COUNTS_AS_FAULT
        and attempt["rounded_back"]
    ):
        faults.append("Rounded back -- keep your chest up and spine flat")

    # Calibration log: one line per scored rep.
    _p_range = (
        (pitch_max - pitch_min)
        if pitch_min is not None and pitch_max is not None
        else None
    )
    _op = attempt["overpull_max"]
    _lm = attempt["lowering_ms"]
    _pm = attempt["pull_ms"]
    _cm = attempt["curve_max"]
    print(
        f"[rep] min_elbow={min_elbow:.1f} max_elbow={max_elbow:.1f} "
        f"pitch_range={'--' if _p_range is None else f'{_p_range:.1f}'} "
        f"pitch_max={'--' if pitch_max is None else f'{pitch_max:.1f}'} "
        f"hinge_lost={attempt['hinge_lost']} "
        f"overpull_max_deg={'--' if _op is None else f'{_op:+.0f}'} "
        f"overpulled={attempt['overpulled']} "
        f"pull_ms={'--' if _pm is None else f'{_pm:.0f}'} "
        f"jerked={attempt['jerked']} "
        f"lowering_ms={'--' if _lm is None else f'{_lm:.0f}'} "
        f"dropped={attempt['dropped']} "
        f"curve_max={'--' if _cm is None else f'{_cm:.3f}'} "
        f"rounded_back={attempt['rounded_back']}"
    )

    if faults:
        return ("BAD", " + ".join(faults))
    return ("VALID", "Good depth")


def hinge_setup_ok(torso_pitch):
    if torso_pitch is None:
        return False
    return TORSO_PITCH_MIN <= torso_pitch <= TORSO_PITCH_MAX


def reset_pitch_tracking(attempt, torso_pitch=None):
    """Clear rock / hinge-loss metrics; optionally seed from the current UP-start pitch."""
    attempt["pitch_min"] = torso_pitch
    attempt["pitch_max"] = torso_pitch
    attempt["rock_confirm"] = 0
    attempt["rock_broken"] = False
    attempt["hinge_lost_confirm"] = 0
    attempt["hinge_lost"] = False

def update_attempt_metrics(attempt, elbow_angle, torso_pitch, track_pitch=False):
    """
    Update per-rep elbow metrics always.
    Torso pitch min/max / rock latch only when track_pitch=True (UP phase).
    """
    if elbow_angle is not None:
        if attempt["min_elbow"] is None or elbow_angle < attempt["min_elbow"]:
            attempt["min_elbow"] = elbow_angle
        if attempt["max_elbow"] is None or elbow_angle > attempt["max_elbow"]:
            attempt["max_elbow"] = elbow_angle
        if elbow_angle <= ELBOW_DEPTH:
            attempt["depth_confirm"] += 1
            if attempt["depth_confirm"] >= DEPTH_CONFIRM_FRAMES:
                attempt["reached_depth"] = True
        else:
            attempt["depth_confirm"] = 0
    if track_pitch and torso_pitch is not None:
        if attempt["pitch_min"] is None or torso_pitch < attempt["pitch_min"]:
            attempt["pitch_min"] = torso_pitch
        if attempt["pitch_max"] is None or torso_pitch > attempt["pitch_max"]:
            attempt["pitch_max"] = torso_pitch
        pitch_range = attempt["pitch_max"] - attempt["pitch_min"]
        if pitch_range >= PITCH_SWING_MAX:
            attempt["rock_confirm"] += 1
            if attempt["rock_confirm"] >= ROCK_CONFIRM_FRAMES:
                attempt["rock_broken"] = True
        else:
            attempt["rock_confirm"] = 0
        if torso_pitch > TORSO_PITCH_MAX:
            attempt["hinge_lost_confirm"] += 1
            if attempt["hinge_lost_confirm"] >= HINGE_LOST_CONFIRM_FRAMES:
                attempt["hinge_lost"] = True
        else:
            attempt["hinge_lost_confirm"] = 0
    attempt["rep_frames"] += 1

def update_overpull(attempt, angle):
    """Track the upper-arm angle above the back line during UP; latch after N frames."""
    if angle is None:
        return
    if attempt["overpull_max"] is None or angle > attempt["overpull_max"]:
        attempt["overpull_max"] = angle
    if angle >= ELBOW_OVERPULL_MAX_DEG:
        attempt["overpull_confirm"] += 1
        if attempt["overpull_confirm"] >= OVERPULL_CONFIRM_FRAMES:
            attempt["overpulled"] = True
    else:
        attempt["overpull_confirm"] = 0

def update_rounded(attempt, curve_ema):
    """
    Track absolute curve EMA during UP. Unknown (None) is fail-open.
    Latch rounded_back only when scoring is enabled and threshold is set.
    """
    if curve_ema is not None:
        if attempt["curve_max"] is None or curve_ema > attempt["curve_max"]:
            attempt["curve_max"] = float(curve_ema)
    if (
        not CURVE_SCORING_ENABLED
        or CURVE_SCORE_THRESHOLD is None
        or curve_ema is None
    ):
        return
    if curve_ema >= CURVE_SCORE_THRESHOLD:
        attempt["rounded_back_confirm"] += 1
        if attempt["rounded_back_confirm"] >= CURVE_CONFIRM_FRAMES:
            attempt["rounded_back"] = True
    else:
        attempt["rounded_back_confirm"] = 0

def crossing_time(t0, a0, t1, a1, level):
    """Time at which the angle passes `level` between two analyzed frames."""
    if a1 == a0:
        return t1
    return t0 + (level - a0) / (a1 - a0) * (t1 - t0)

def update_lowering(attempt, prev_t, prev_a, t, a, max_gap_ms):
    """Time the elbow 95 -> 155 lowering; latch dropped if faster than the limit."""
    if prev_t is None or prev_a is None or a is None or t - prev_t > max_gap_ms:
        attempt["lower_start_t"] = None
        return
    if a <= ELBOW_DEPTH:
        attempt["lower_below_depth"] = True
        attempt["lower_start_t"] = None
    elif attempt["lower_below_depth"] and prev_a <= ELBOW_DEPTH:
        attempt["lower_start_t"] = crossing_time(prev_t, prev_a, t, a, ELBOW_DEPTH)
        attempt["lower_below_depth"] = False
    if attempt["lower_start_t"] is not None and prev_a < ELBOW_HANG <= a:
        lowering_ms = (
            crossing_time(prev_t, prev_a, t, a, ELBOW_HANG) - attempt["lower_start_t"]
        )
        attempt["lowering_ms"] = lowering_ms
        attempt["lower_start_t"] = None
        if lowering_ms < LOWERING_TIME_MIN_MS:
            attempt["dropped"] = True

def update_pull(attempt, prev_t, prev_a, t, a, max_gap_ms):
    """Time the elbow 155 -> 95 pull; latch jerked if faster than the limit."""
    if prev_t is None or prev_a is None or a is None or t - prev_t > max_gap_ms:
        attempt["pull_start_t"] = None
        return
    if a >= ELBOW_HANG:
        attempt["pull_at_hang"] = True
        attempt["pull_start_t"] = None
    elif attempt["pull_at_hang"] and prev_a >= ELBOW_HANG:
        attempt["pull_start_t"] = crossing_time(prev_t, prev_a, t, a, ELBOW_HANG)
        attempt["pull_at_hang"] = False
    if attempt["pull_start_t"] is not None and prev_a > ELBOW_DEPTH >= a:
        pull_ms = (
            crossing_time(prev_t, prev_a, t, a, ELBOW_DEPTH) - attempt["pull_start_t"]
        )
        attempt["pull_ms"] = pull_ms
        attempt["pull_start_t"] = None
        if pull_ms < PULL_TIME_MIN_MS:
            attempt["jerked"] = True

# ── Landmark / gate helpers ───────────────────────────────────────────────────
def side_points_with_vis(lm_list, side):
    points = {}
    for key in ROW_JOINT_KEYS:
        idx = side[key]
        if idx >= len(lm_list):
            return None
        _, x, y, visibility = lm_list[idx]
        points[key] = (float(x), float(y), float(visibility))
    return points

def missing_joint_labels(lm_list, side):
    missing = []
    for key in ROW_JOINT_KEYS:
        idx = side[key]
        if idx >= len(lm_list) or lm_list[idx][3] < VISIBILITY_THRESHOLD:
            missing.append(LANDMARK_LABELS[key])
    return missing

def position_gate_ok(lm_list, side):
    if side is None or not lm_list:
        return False
    return len(missing_joint_labels(lm_list, side)) == 0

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


def draw_title_pill(image, title):
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 1100.0
    scale = max(0.81, 1.08 * S)
    thick = max(2, int(4 * S))
    px, py = int(27 * S), int(20 * S)
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    w = tw + px * 2
    h = th + py * 2
    x, y = 15, 15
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
        instruction = "Stand side-on with the working arm facing the camera."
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


def draw_hinge_gate_overlay(image):
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 900.0
    scale = max(0.72, 0.95 * S)
    thick = max(2, int(3 * S))
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (iw, ih), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.28, image, 0.72, 0, image)
    title = "HINGE FORWARD"
    tip = "Bend at the hips until your torso is closer to parallel."
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale * 1.15, thick + 1)
    put_text(image, title, (iw // 2 - tw // 2, int(ih * 0.22)), scale * 1.15, COLOR_WARN, thick + 1)
    (iw2, _), _ = cv2.getTextSize(tip, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    put_text(image, tip, (iw // 2 - iw2 // 2, int(ih * 0.22) + int(48 * S)), scale, COLOR_TEXT, thick)


def draw_row_skeleton(image, lm_list, side, color):
    """Draw row joints only (shoulder/elbow/wrist/hip). No knee/ankle."""
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 800.0
    line_thickness = max(4, int(7 * S))
    joint_radius = max(8, int(12 * S))
    elbow_radius = max(12, int(18 * S))
    outline = max(2, int(3 * S))
    points = {}
    for key in ROW_JOINT_KEYS:
        idx = side[key]
        if idx >= len(lm_list):
            points[key] = (0, 0, 0.0)
            continue
        _, x, y, visibility = lm_list[idx]
        points[key] = (int(round(x)), int(round(y)), visibility)
    connections = [
        ("shoulder", "elbow"),
        ("elbow", "wrist"),
        ("shoulder", "hip"),
    ]
    for a, b in connections:
        xa, ya, va = points[a]
        xb, yb, vb = points[b]
        if va > VISIBILITY_THRESHOLD and vb > VISIBILITY_THRESHOLD:
            cv2.line(image, (xa, ya), (xb, yb), color, line_thickness, cv2.LINE_AA)
    for key in ("shoulder", "wrist", "hip"):
        x, y, v = points[key]
        if v > VISIBILITY_THRESHOLD:
            cv2.circle(image, (x, y), joint_radius, color, -1, cv2.LINE_AA)
            cv2.circle(image, (x, y), joint_radius, (20, 20, 20), outline, cv2.LINE_AA)
    ex, ey, ev = points["elbow"]
    if ev > VISIBILITY_THRESHOLD:
        cv2.circle(image, (ex, ey), elbow_radius, color, -1, cv2.LINE_AA)
        cv2.circle(image, (ex, ey), elbow_radius, (20, 20, 20), outline, cv2.LINE_AA)


def ui_card_scale(image):
    _ih, iw = image.shape[:2]
    return max(0.50, min(1.50, float(iw) / 1920.0))


def draw_angle_card(image, x, y, label, value, accent):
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
        image, label, (x + strip_w + pad_x, y + int(round(20 * S))),
        label_scale, UI_PANEL_LABEL, label_thick,
    )
    value_str = "--" if value is None else f"{display_angle(value):.1f}"
    put_text(
        image, value_str, (x + strip_w + pad_x, y + int(round(46 * S))),
        value_scale, UI_PANEL_TEXT, value_thick,
    )


def draw_angle_panel(image, elbow_angle, torso_pitch):
    S = ui_card_scale(image)
    card_h = max(42, int(round(58 * S)))
    gap = max(6, int(round(9 * S)))
    card_w = max(132, int(round(270 * S)))
    margin = max(8, int(round(20 * S)))
    x = image.shape[1] - card_w - margin
    y = max(8, int(round(88 * S)))
    draw_angle_card(image, x, y, "Elbow Angle", elbow_angle, SKL_GREEN)
    draw_angle_card(image, x, y + card_h + gap, "Torso Pitch", torso_pitch, SKL_BLUE)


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
        rep_parts.append(("   Last Rep: GOOD", SKL_GREEN))
    elif last_rep_quality == "BAD":
        rep_parts.append(("   Last Rep: BAD", SKL_RED))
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


def skeleton_color(phase, reached_depth, bad_flash_frames):
    if bad_flash_frames > 0:
        return SKL_RED
    if phase in ("DOWN", "UNARMED"):
        return SKL_BLUE
    if reached_depth:
        return SKL_GREEN
    return SKL_YELLOW


def tip_for_state(phase, elbow_angle, torso_pitch, setup_ready, hinge_ok):
    if not setup_ready:
        return "Get into a hinged side-view row stance with the working arm visible."
    if not hinge_ok:
        return "Hinge forward until your torso is closer to parallel."
    if phase == "UP":
        if elbow_angle is not None and elbow_angle > ELBOW_SHALLOW:
            return "Pull your elbow back toward your hip."
        return "Lower under control until the arm hangs straight."
    if elbow_angle is not None and elbow_angle < ELBOW_HANG:
        return "Let the working arm hang fully before the next pull."
    return "Pull the dumbbell by driving the elbow toward your hip."


# ── Path helpers ──────────────────────────────────────────────────────────────
def resolve_video_path(source):
    if os.path.exists(source):
        return source
    candidate = os.path.join(MUSCLE_BUILDING_TEST_VIDEOS, source)
    if os.path.exists(candidate):
        return candidate
    candidate = os.path.join(MUSCLE_BUILDING_TEST_VIDEOS, os.path.basename(source))
    if os.path.exists(candidate):
        return candidate
    return source


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Dumbbell one-arm row counter - side view video only. "
            "Scores depth, arm extension, and torso rocking."
        )
    )
    parser.add_argument(
        "source",
        nargs="?",
        default=None,
        help=(
            "Video path or bare filename under "
            "videos/muscle_building/test_videos/."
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
        help=f"Video analysis FPS (default: {DEFAULT_PROCESS_FPS}).",
    )
    args = parser.parse_args()

    if args.source is None:
        print(
            "Usage: python exercise_scripts/muscle_building/dumbbell_one_arm_row.py "
            "<video> [output_path] [process_fps]"
        )
        print(
            "Bare filenames resolve from "
            "exercise_scripts/videos/muscle_building/test_videos/"
        )
        return
    source = resolve_video_path(args.source)
    if not os.path.exists(source):
        print(f"Error: could not open source '{args.source}'.")
        return
    process_fps = DEFAULT_PROCESS_FPS
    if args.process_fps is not None:
        try:
            process_fps = max(1, int(float(args.process_fps)))
        except ValueError:
            process_fps = DEFAULT_PROCESS_FPS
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
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        input_fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        print(f"Error: could not create processed video: {output_path}")
        cap.release()
        return

    detector = PoseDetector()
    visual_detector = PoseDetector() if process_every > 1 else None
    angle_smoother = AngleSmoother()
    curve_tracker = SilhouetteCurveTracker()
    timing_median = RollingMedian(MEDIAN_WINDOW_SIZE)
    overpull_median = RollingMedian(MEDIAN_WINDOW_SIZE)
    prev_timing_t = None
    prev_timing_a = None
    lowering_max_gap_ms = LOWERING_MAX_GAP_FRAMES * process_every * 1000.0 / input_fps
    side_locker = StableSideLocker()
    # Tracks leave-hang during UNARMED so first-rep seed can inherit pull_start_t.
    pending_pull = {
        "pull_at_hang": False,
        "pull_start_t": None,
        "pull_ms": None,
        "jerked": False,
    }

    valid_count = 0
    invalid_count = 0
    phase = "UNARMED"
    down_ready_frames = 0
    post_setup_hang_frames = 0
    setup_ready_frames = 0
    setup_lost_frames = 0
    setup_ready = False
    post_score_cooldown = 0
    posture_stable_frames = 0
    posture_lost_frames = 0
    attempt = reset_attempt_state()
    last_rep_quality = None
    last_rep_detail = ""
    bad_flash_frames = 0
    frame_index = 0
    user_quit = False

    last_elbow_angle = None
    last_torso_pitch = None
    last_side = None
    last_skeleton_color = SKL_BLUE
    last_lm_list = None
    last_skeleton_drawn = False
    last_live_label = "POSITION YOURSELF"
    last_live_color = COLOR_WARN
    last_tip = "Stand side-on with the working arm facing the camera."
    last_hinge_ok = False
    last_position_ok = False

    window_title = "Dumbbell One-Arm Row"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_index += 1
            analyze = ((frame_index - 1) % process_every) == 0
            annotated = frame.copy()
            startup_grace = frame_index <= VIDEO_STARTUP_DISPLAY_GRACE_FRAMES

            if analyze:
                timestamp_ms = int(round((frame_index - 1) * (1000.0 / input_fps)))
                detector.find_pose(annotated, timestamp_ms=timestamp_ms)
                lm_list = detector.find_position(annotated)
                has_person = bool(lm_list)

                allow_side_switch = phase != "UP"
                side = side_locker.update(lm_list, allow_switch=allow_side_switch)
                if side is None and lm_list:
                    # Prefer higher-visibility side before lock settles.
                    side = LEFT_SIDE

                position_ok = position_gate_ok(lm_list, side) if side else False
                if position_ok:
                    posture_stable_frames += 1
                    posture_lost_frames = 0
                else:
                    posture_lost_frames += 1
                    posture_stable_frames = 0
                    if posture_lost_frames >= POSITION_LOST_RESET_FRAMES:
                        if phase == "UP":
                            result = score_attempt(attempt)
                            if result is not None:
                                quality, detail = result
                                if quality == "VALID":
                                    valid_count += 1
                                    last_rep_quality = "VALID"
                                else:
                                    invalid_count += 1
                                    last_rep_quality = "BAD"
                                    bad_flash_frames = BAD_FLASH_FRAMES
                                last_rep_detail = detail
                            attempt = reset_attempt_state()
                            phase = "UNARMED"
                            down_ready_frames = 0
                            post_setup_hang_frames = 0
                            post_score_cooldown = POST_SCORE_COOLDOWN_FRAMES
                        angle_smoother.reset()
                        curve_tracker.reset()
                        timing_median.reset()
                        overpull_median.reset()
                        prev_timing_t = None
                        prev_timing_a = None

                elbow_angle = None
                torso_pitch = None
                timing_angle = None
                hinge_ok = False
                live_label = "POSITION YOURSELF"
                live_color = COLOR_WARN
                tip = "Stand side-on with the working arm facing the camera."
                sk_color = SKL_BLUE
                draw_skeleton = False
                _held = None
                curve_ema = None

                if (
                    position_ok
                    and side is not None
                    and posture_stable_frames >= POSITION_STABLE_FRAMES
                ):
                    raw_points = side_points_with_vis(lm_list, side)
                    if raw_points is not None:
                        elbow_angle, torso_pitch, _held = angle_smoother.update(
                            raw_points
                        )
                        timing_angle = angle_from_xy(
                            _held["shoulder"], _held["elbow"], _held["wrist"]
                        )
                        if timing_angle is not None:
                            timing_angle = timing_median.update(timing_angle)
                        # Silhouette curve: raw mask + held row joints + knee for side.
                        seg_mask = detector.get_segmentation_mask()
                        if seg_mask is not None and _held is not None:
                            mh, mw = seg_mask.shape[:2]
                            if (mh, mw) != (frame_height, frame_width):
                                seg_mask = cv2.resize(
                                    seg_mask,
                                    (frame_width, frame_height),
                                    interpolation=cv2.INTER_LINEAR,
                                )
                            knee_xy = landmark_xy(lm_list, side["knee"])
                            curve_score = compute_curve_score(
                                seg_mask,
                                _held["shoulder"],
                                _held["hip"],
                                knee_xy,
                                _held["elbow"],
                                _held["wrist"],
                            )
                            if curve_score is not None:
                                curve_ema = curve_tracker.update(curve_score)
                    hinge_ok = hinge_setup_ok(torso_pitch)

                    if hinge_ok:
                        setup_ready_frames += 1
                        setup_lost_frames = 0
                        if setup_ready_frames >= SETUP_CONFIRM_FRAMES:
                            setup_ready = True
                    else:
                        setup_lost_frames += 1
                        setup_ready_frames = 0
                        if setup_lost_frames >= SETUP_LOST_FRAMES and phase != "UP":
                            setup_ready = False
                            post_setup_hang_frames = 0

                    if bad_flash_frames > 0:
                        bad_flash_frames -= 1
                    if post_score_cooldown > 0:
                        post_score_cooldown -= 1

                    def seed_up_attempt():
                        nonlocal phase, attempt, last_rep_quality, last_rep_detail
                        nonlocal bad_flash_frames, post_setup_hang_frames
                        nonlocal down_ready_frames, pending_pull
                        phase = "UP"
                        post_setup_hang_frames = 0
                        down_ready_frames = 0
                        last_rep_quality = None
                        last_rep_detail = ""
                        bad_flash_frames = 0
                        attempt = reset_attempt_state()
                        attempt["max_elbow"] = elbow_angle
                        attempt["min_elbow"] = elbow_angle
                        reset_pitch_tracking(attempt, torso_pitch)
                        update_attempt_metrics(
                            attempt, elbow_angle, torso_pitch, track_pitch=True
                        )
                        # Inherit leave-hang timing captured while UNARMED.
                        attempt["pull_at_hang"] = pending_pull["pull_at_hang"]
                        attempt["pull_start_t"] = pending_pull["pull_start_t"]
                        attempt["pull_ms"] = pending_pull["pull_ms"]
                        attempt["jerked"] = pending_pull["jerked"]
                        pending_pull = {
                            "pull_at_hang": False,
                            "pull_start_t": None,
                            "pull_ms": None,
                            "jerked": False,
                        }
                        update_pull(
                            attempt,
                            prev_timing_t,
                            prev_timing_a,
                            timestamp_ms,
                            timing_angle,
                            lowering_max_gap_ms,
                        )
                    # Remember hang during hinge-setup settle (even before
                    # setup_ready), so the first pull is not lost.
                    if (
                        phase == "UNARMED"
                        and elbow_angle is not None
                        and elbow_angle >= ELBOW_HANG
                    ):
                        post_setup_hang_frames += 1
                    # First-rep / mid-pull catch-up: hang memory + leave-hang
                    # after setup is ready (arming never scores alone).
                    if (
                        phase == "UNARMED"
                        and elbow_angle is not None
                        and setup_ready
                        and post_score_cooldown == 0
                        and post_setup_hang_frames >= POST_SETUP_HANG_FRAMES
                        and elbow_angle <= ELBOW_LEAVE_HANG
                    ):
                        seed_up_attempt()
                    # Hinge is a setup gate only. Once DOWN/UP is active, keep
                    # scoring so brief pitch leave does not freeze the rep
                    # (rocking is caught by pitch_range instead).
                    armed = phase in ("DOWN", "UP")
                    if (not setup_ready or not hinge_ok) and not armed:
                        live_label = "HINGE FORWARD"
                        live_color = COLOR_WARN
                        tip = tip_for_state(
                            phase, elbow_angle, torso_pitch, setup_ready, hinge_ok
                        )
                        draw_skeleton = False
                    elif elbow_angle is None:
                        live_label = "TRACKING ARM"
                        live_color = COLOR_WARN
                        tip = "Keep the working shoulder, elbow, and wrist visible."
                        draw_skeleton = True
                        sk_color = SKL_BLUE
                    else:
                        draw_skeleton = True
                        # ── State machine ─────────────────────────────────────
                        at_hang = elbow_angle >= ELBOW_HANG
                        leave_hang = elbow_angle <= ELBOW_LEAVE_HANG

                        if phase == "UNARMED":
                            # Hang memory already updated above during settle.
                            # Capture 155° leave-hang before first-rep UP seed.
                            update_pull(
                                pending_pull,
                                prev_timing_t,
                                prev_timing_a,
                                timestamp_ms,
                                timing_angle,
                                lowering_max_gap_ms,
                            )
                            if at_hang and post_score_cooldown == 0:
                                down_ready_frames += 1
                                if down_ready_frames >= DOWN_READY_FRAMES:
                                    phase = "DOWN"
                                    down_ready_frames = 0
                                    post_setup_hang_frames = 0
                                    attempt = reset_attempt_state()
                                    if elbow_angle is not None:
                                        attempt["max_elbow"] = elbow_angle
                                        attempt["min_elbow"] = elbow_angle
                                live_label = "GET READY"
                                live_color = COLOR_INFO if at_hang else COLOR_WARN
                            else:
                                down_ready_frames = 0
                                live_label = "GET READY"
                                live_color = COLOR_INFO if at_hang else COLOR_WARN
                            tip = tip_for_state(
                                phase, elbow_angle, torso_pitch, True, True
                            )
                            sk_color = SKL_BLUE

                        elif phase == "DOWN":
                            update_attempt_metrics(
                                attempt, elbow_angle, torso_pitch, track_pitch=False
                            )
                            # Capture the 155° leave-hang crossing before UP starts.
                            update_pull(
                                attempt,
                                prev_timing_t,
                                prev_timing_a,
                                timestamp_ms,
                                timing_angle,
                                lowering_max_gap_ms,
                            )
                            if leave_hang and post_score_cooldown == 0:
                                phase = "UP"
                                post_setup_hang_frames = 0
                                reset_pitch_tracking(attempt, torso_pitch)
                                live_label = "PULLING"
                                live_color = COLOR_WARN
                            else:
                                live_label = "READY"
                                live_color = COLOR_GOOD
                            tip = tip_for_state(
                                phase, elbow_angle, torso_pitch, True, True
                            )
                            sk_color = skeleton_color(
                                phase, attempt["reached_depth"], bad_flash_frames
                            )

                        elif phase == "UP":
                            update_attempt_metrics(
                                attempt, elbow_angle, torso_pitch, track_pitch=True
                            )
                            # Fail-open: unknown curve_ema does not latch rounded.
                            update_rounded(attempt, curve_ema)
                            if min(
                                raw_points[k][2] for k in ("shoulder", "elbow", "hip")
                            ) >= VISIBILITY_THRESHOLD:
                                arm_deg = elbow_above_back_deg(
                                    raw_points["shoulder"][:2],
                                    raw_points["elbow"][:2],
                                    raw_points["hip"][:2],
                                )
                                if arm_deg is not None:
                                    update_overpull(
                                        attempt, overpull_median.update(arm_deg)
                                    )
                            update_pull(
                                attempt,
                                prev_timing_t,
                                prev_timing_a,
                                timestamp_ms,
                                timing_angle,
                                lowering_max_gap_ms,
                            )
                            update_lowering(
                                attempt,
                                prev_timing_t,
                                prev_timing_a,
                                timestamp_ms,
                                timing_angle,
                                lowering_max_gap_ms,
                            )
                            if at_hang:
                                attempt["return_confirm"] += 1
                            else:
                                attempt["return_confirm"] = 0
                            if attempt["return_confirm"] >= RETURN_CONFIRM_FRAMES:
                                result = score_attempt(attempt)
                                if result is not None:
                                    quality, detail = result
                                    if quality == "VALID":
                                        valid_count += 1
                                        last_rep_quality = "VALID"
                                        live_label = "VALID REP"
                                        live_color = COLOR_GOOD
                                    else:
                                        invalid_count += 1
                                        last_rep_quality = "BAD"
                                        bad_flash_frames = BAD_FLASH_FRAMES
                                        live_label = "INVALID REP"
                                        live_color = COLOR_BAD
                                    last_rep_detail = detail
                                else:
                                    live_label = "READY"
                                    live_color = COLOR_WARN
                                attempt = reset_attempt_state()
                                phase = "DOWN"
                                post_score_cooldown = POST_SCORE_COOLDOWN_FRAMES
                                if elbow_angle is not None:
                                    attempt["max_elbow"] = elbow_angle
                                    attempt["min_elbow"] = elbow_angle
                            else:
                                if attempt["reached_depth"]:
                                    live_label = "GOOD DEPTH  ->  Lower"
                                    live_color = COLOR_GOOD
                                else:
                                    live_label = "PULLING"
                                    live_color = COLOR_WARN
                            tip = tip_for_state(
                                phase, elbow_angle, torso_pitch, True, True
                            )
                            sk_color = skeleton_color(
                                phase, attempt["reached_depth"], bad_flash_frames
                            )
                prev_timing_t = timestamp_ms
                prev_timing_a = timing_angle
                last_elbow_angle = elbow_angle
                last_torso_pitch = torso_pitch
                last_side = side
                last_skeleton_color = sk_color
                last_lm_list = lm_list
                last_skeleton_drawn = draw_skeleton
                last_live_label = live_label
                last_live_color = live_color
                last_tip = tip
                last_hinge_ok = hinge_ok and setup_ready
                last_position_ok = (
                    position_ok
                    and side is not None
                    and posture_stable_frames >= POSITION_STABLE_FRAMES
                )
            else:
                # Render-only pass on skipped frames (current landmarks).
                if visual_detector is not None:
                    timestamp_ms = int(
                        round((frame_index - 1) * (1000.0 / input_fps))
                    )
                    visual_detector.find_pose(annotated, timestamp_ms=timestamp_ms)
                    last_lm_list = visual_detector.find_position(annotated)
            # ── Draw HUD ──────────────────────────────────────────────────────
            draw_title_pill(annotated, "ONE-ARM ROW - SIDE VIEW")
            if startup_grace:
                pass
            elif not last_position_ok:
                missing = []
                if last_side is not None and last_lm_list:
                    missing = missing_joint_labels(last_lm_list, last_side)
                elif last_lm_list:
                    missing = missing_joint_labels(last_lm_list, LEFT_SIDE)
                draw_position_gate_overlay(
                    annotated, missing, has_any_person=bool(last_lm_list)
                )
            else:
                if not last_hinge_ok and phase not in ("DOWN", "UP"):
                    draw_hinge_gate_overlay(annotated)
                if last_skeleton_drawn and last_side is not None and last_lm_list:
                    draw_row_skeleton(
                        annotated, last_lm_list, last_side, last_skeleton_color
                    )
                draw_angle_panel(annotated, last_elbow_angle, last_torso_pitch)
            draw_bottom_status_bar(
                annotated,
                valid_count,
                invalid_count,
                last_live_label,
                last_live_color,
                last_rep_quality,
                last_rep_detail,
                last_tip,
            )
            writer.write(annotated)
            cv2.imshow(window_title, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                user_quit = True
                break
        # Score in-progress UP on EOF / quit.
        if phase == "UP":
            result = score_attempt(attempt)
            if result is not None:
                quality, detail = result
                if quality == "VALID":
                    valid_count += 1
                    last_rep_quality = "VALID"
                else:
                    invalid_count += 1
                    last_rep_quality = "BAD"
                last_rep_detail = detail
                print(f"Final open rep   : {quality} ({detail})")
    finally:
        detector.close()
        if visual_detector is not None:
            visual_detector.close()
        writer.release()
        cap.release()
        cv2.destroyAllWindows()
    print(f"Valid repetitions : {valid_count}")
    print(f"Invalid repetitions: {invalid_count}")
    if last_rep_quality:
        print(f"Last rep         : {last_rep_quality} - {last_rep_detail}")
    print(f"Saved            : {output_path}")
    if user_quit:
        print("Stopped early by user.")
if __name__ == "__main__":
    main()