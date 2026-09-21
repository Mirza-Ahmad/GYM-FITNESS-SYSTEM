"""
Side-view Good Morning counter using MediaPipe PoseLandmarker.
Supports video files and live webcam (camera index 0 or 1).
- UNARMED -> TOP -> DOWN -> TOP (score on return to standing)
- Primary metric: hip angle (shoulder -> hip -> knee)
- Form gate: knee angle (hip -> knee -> ankle)
- Form gate: rounded-back check (silhouette back-contour curvature vs shoulder-hip)
- Valid / Invalid: insufficient depth + too much knee bend + rounded back
  (rounded latch only when CURVE_SCORING_ENABLED after offline calibration).
  Multiple faults on the same rep are combined with " + "; attempt state
  resets so faults never affect the next rep.
- Video: process every frame at input video FPS (frame-count confirms)
- Webcam: threaded capture, mirrored selfie view, 15 FPS analysis with
  time-based confirms equivalent to the video frame counts at 30 FPS
- Landmark XY stabilized: visibility hold -> rolling median -> EMA -> pixel jump-cap
- Shoulder lock: hip-anchored rigid torso, used ONLY as a short, bounded fallback
  when the real shoulder landmark is briefly occluded -- not as an ongoing
  substitute for the real detection.
CHANGELOG (shoulder-tracking fix):
  -1. LAG FIX (root cause of remaining drift): the shoulder is no longer
     run through the position-level median+EMA+jump-cap pipeline at all.
     That pipeline has an inherent multi-frame time-constant that was
     invisible on hip/knee/ankle (small pixel excursion, close to the
     hip's rotation axis) but produced large, clearly visible drift on the
     shoulder specifically, because it sits at the end of the longest
     lever arm from the hip and therefore has by far the largest per-frame
     pixel excursion during the hinge. Elbow/wrist were already drawn raw
     and tracked correctly for the same underlying reason. The shoulder is
     now drawn from the raw detection directly (with a visibility hold for
     brief real occlusion, same as before), and the EXISTING angle-level
     smoothing (hip_median + EMA) is what keeps the scored hip angle
     stable -- it no longer needs a lagged position to do that.
  0. RECONSTRUCTION-IS-A-FALLBACK FIX: _reconstruct_shoulder() now returns
     the real, visible MediaPipe shoulder landmark directly whenever
     visibility is adequate, and only substitutes the modeled hip-anchored
     point during genuine occlusion. Previously it reconstructed on nearly
     every frame regardless of visibility (it only skipped reconstruction
     while torso_dir_smooth was still None, which is only true for the
     first couple of frames ever) -- silently overriding good detections
     with a lagging, approximate model on every single rep.
  1. FEEDBACK LOOP FIX: the raw/filtered landmark state that feeds the
     jump-cap + EMA smoothing is now tracked completely separately from the
     reconstructed (synthetic) shoulder point used for angle calc/drawing.
     Previously the synthetic point was fed back in as "previous_accepted"
     for the next frame's raw smoothing, so an early reconstruction error
     could never self-correct and would drift further every frame.
  2. BOUNDED FALLBACK: the reconstructed shoulder is now only trusted for a
     capped number of consecutive low-visibility frames
     (MAX_SHOULDER_FALLBACK_FRAMES). Beyond that, hip_angle is reported as
     None, which the existing main-loop gate already handles by showing the
     "position yourself" overlay -- instead of silently scoring off a
     synthetic point indefinitely.
  3. CONTINUOUS RECALIBRATION: torso length now recalibrates continuously
     off a rolling window of confident, near-standing samples throughout the
     whole session (not just once, off the first 5 frames ever seen).
  4. RESOLUTION-AWARE / FASTER SHOULDER SMOOTHING: the pixel jump cap now
     scales with frame width, and the shoulder gets a faster EMA alpha than
     hip/knee/ankle since it is the fastest-moving hinge landmark.
  5. ARM OVERLAY REMOVED: elbow/wrist are unused by scoring and are not drawn.
     Skeleton overlay is hinge-only (shoulder-hip-knee-ankle).
  6. WEBCAM / LIVE MODE: open_webcam_robust + WebcamStream, mirrored frames,
     WEBCAM_PROCESS_FPS=15 analysis throttle, wall-clock MediaPipe timestamps,
     and millisecond confirm thresholds matched to the 30 FPS frame counts.
     Live window holds the last annotated overlay between analysis ticks
     (display-only; scoring / writer unchanged).
  7. SETUP DRAW GATE: skeleton and angle pills are shown only after standing
     side-view setup is confirmed (hip near standing). Soft-leave hides the
     skeleton again if the user sits/leaves setup while not mid-DOWN.
  8. ROUNDED-BACK DETECTION (silhouette curvature; absolute score at depth):
     MediaPipe pose segmentation mask (raw, no pre-seg filters) yields the
     person outline. Between locked-side shoulder and hip, the posterior
     silhouette edge is compared to the straight shoulder-hip chord.
     curve_score = max perpendicular deviation / torso length. During DOWN,
     once hip has reached HIP_DEPTH, the EMA of absolute curve_score is
     compared to CURVE_SCORE_THRESHOLD (not delta-vs-standing -- standing
     baseline hid chronic rounding). Bad/missing mask -> unknown. Latch
     only when CURVE_SCORING_ENABLED after calibrate_curve_threshold.py
     separates labeled flat vs rounded absolute scores.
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
    "hip": "Hip",
    "knee": "Knee",
    "ankle": "Ankle",
}
HIP_TOP = 155.0
HIP_LEAVE_TOP = 150.0
HIP_DEPTH = 120.0
MIN_HIP_RANGE = 15.0
KNEE_INVALID = 140.0
TOP_READY_FRAMES = 5
DEPTH_CONFIRM_FRAMES = 3
RETURN_CONFIRM_FRAMES = 3
KNEE_FAIL_CONFIRM_FRAMES = 5
MIN_REP_FRAMES = 10
POST_SCORE_COOLDOWN_FRAMES = 15
POSITION_STABLE_FRAMES = 6
POSITION_LOST_RESET_FRAMES = 8
# Live webcam analysis rate and confirm timings (ms ≈ frame_count / 30 * 1000).
WEBCAM_PROCESS_FPS = 15.0
TOP_READY_MS = 167
DEPTH_CONFIRM_MS = 100
RETURN_CONFIRM_MS = 100
KNEE_FAIL_CONFIRM_MS = 167
MIN_REP_MS = 333
POST_SCORE_COOLDOWN_MS = 500
POSITION_STABLE_MS = 200
POSITION_LOST_RESET_MS = 267
# Display-only standing setup gate (hide skeleton while sitting / not ready).
SETUP_MIN_HIP_DEG = HIP_LEAVE_TOP  # 150° — near-standing
SETUP_CONFIRM_FRAMES = 5
SETUP_LOST_FRAMES = 8
SETUP_CONFIRM_MS = 167
SETUP_LOST_MS = 267
LANDMARK_SMOOTHING_ALPHA = 0.08
# Landmarks that get the heavy position-smoothing pipeline (median + EMA +
# jump-cap). NOTHING is smoothed here anymore -- see note below.
# History: this used to hold ("hip", "knee", "ankle") while the shoulder
# was excluded. That created a NEW, more visible problem: connected joints
# with mismatched lag. The shoulder (raw, zero lag) and hip/knee (still
# lagged a few frames behind) are endpoints of the same drawn segments, so
# the skeleton visibly stretched/slipped between them every fast-motion
# frame -- the hip/knee lag was always there, it just wasn't noticeable
# while every joint lagged together by roughly the same amount.
# Elbow/wrist were raw from the start and tracked correctly the whole
# time, which is the tell: MediaPipe's raw detection is trustworthy enough
# here that NONE of these joints need position-level smoothing. Every
# joint is now raw (with a visibility hold for brief real occlusion), so
# the whole skeleton updates in lockstep with the real body. Score
# stability is handled entirely downstream, at the ANGLE level
# (hip_median/knee_median + EMA further below), which was already
# independent of this pipeline.
POSITION_SMOOTHED_KEYS = ()
# Jump-cap is kept only as an outlier/glitch guard against a genuine
# mis-detection teleporting a point across the frame -- NOT as a routine
# motion smoother. Sized generously so normal fast-hinge motion never
# triggers it (which is what caused the old lag).
GLITCH_JUMP_FRACTION = 0.08
ANGLE_SMOOTHING_ALPHA = 0.20
MEDIAN_WINDOW_SIZE = 7
LANDMARK_MEDIAN_WINDOW = 5
MAX_ANGLE_JUMP_PER_FRAME_DEG = 20.0
MAX_LANDMARK_JUMP_PX = 12.0
# Fraction of frame width used to scale the jump cap for high-resolution
# video (a fixed 12px cap is far too tight at 1920x1080 for a fast hinge).
MAX_LANDMARK_JUMP_FRACTION = 0.012
LANDMARK_HOLD_VISIBILITY = 0.50
TORSO_DIR_SMOOTHING_ALPHA = 0.35
# Minimum confident, near-standing samples required before the very first
# torso-length calibration is considered usable.
TORSO_LEN_CALIB_MIN_FRAMES = 5
# Rolling window of confident samples used for CONTINUOUS recalibration
# across the whole session (not just a one-shot calibration).
TORSO_LEN_CALIB_WINDOW = 40
MIN_TORSO_LEN_PX = 20.0
# If the real shoulder landmark stays low-visibility for longer than this
# many consecutive frames, stop trusting the reconstructed/fallback point
# for scoring purposes and report hip_angle as unavailable instead.
MAX_SHOULDER_FALLBACK_FRAMES = 10
ANGLE_DISPLAY_STEP = 2.0
VISIBILITY_THRESHOLD = 0.50
SIDE_SWITCH_MARGIN = 0.25
SIDE_LOCK_MIN_SCORE = 1.80
BAD_FLASH_FRAMES = 5
# ── Rounded-back detection (silhouette back-contour curvature) ───────────────
# Raw MediaPipe segmentation mask only (no CLAHE/denoise before segment, no
# GrabCut/bilateral rewrite of the mask for scoring). Threshold is used solely
# to extract a contour. Decision uses ABSOLUTE curve_score at depth (hip <=
# HIP_DEPTH), not delta-vs-standing. Set CURVE_SCORE_THRESHOLD via
# calibrate_curve_threshold.py, then flip CURVE_SCORING_ENABLED to True.
CURVE_MASK_THRESH = 0.5
CURVE_MIN_EDGE_POINTS = 8
CURVE_SCORE_EMA_ALPHA = 0.25
CURVE_SCORE_THRESHOLD = 0.3824  # from calibrate_curve_threshold.py (absolute at depth)
CURVE_SCORING_ENABLED = True
CURVE_CONFIRM_FRAMES = 5
CURVE_CONFIRM_MS = 167
HINGE_JOINT_KEYS = ("shoulder", "hip", "knee", "ankle")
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
        self._segmentation_mask = None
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
            output_segmentation_masks=True,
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
        self._segmentation_mask = None
        if self.results and getattr(self.results, "segmentation_masks", None):
            masks = self.results.segmentation_masks
            if masks:
                mask_img = masks[0]
                mask_np = np.copy(mask_img.numpy_view())
                if mask_np.ndim == 3:
                    mask_np = mask_np[:, :, 0]
                self._segmentation_mask = mask_np.astype(np.float32)
        if self.results and self.results.pose_landmarks:
            landmarks = self.results.pose_landmarks[0]
            if allow_side_switch or self.selected_side is None:
                self.selected_side = self.select_side(landmarks)
        elif allow_side_switch:
            self.selected_side = None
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
        for key in ("shoulder", "hip", "knee", "ankle"):
            landmark_id = side[key]
            if landmark_id < len(landmarks):
                visibility = landmarks[landmark_id].visibility
                score += max(0.0, min(1.0, visibility))
        return score
# ── Math / gate helpers ───────────────────────────────────────────────────────
def ema_smooth_point(previous_point, new_point, alpha):
    if previous_point is None:
        return (float(new_point[0]), float(new_point[1]))
    return (
        alpha * new_point[0] + (1.0 - alpha) * previous_point[0],
        alpha * new_point[1] + (1.0 - alpha) * previous_point[1],
    )
def clamp_landmark_jump(previous_point, new_point, max_jump_px=MAX_LANDMARK_JUMP_PX):
    """Soft-step toward new_point by at most max_jump_px."""
    if previous_point is None:
        return (float(new_point[0]), float(new_point[1]))
    dx = new_point[0] - previous_point[0]
    dy = new_point[1] - previous_point[1]
    dist = math.hypot(dx, dy)
    if dist <= max_jump_px or dist < 1e-6:
        return (float(new_point[0]), float(new_point[1]))
    scale = max_jump_px / dist
    return (
        previous_point[0] + dx * scale,
        previous_point[1] + dy * scale,
    )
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

class RollingMedianPoint:
    """Independent rolling medians for x and y."""
    def __init__(self, window_size):
        self._x = RollingMedian(window_size)
        self._y = RollingMedian(window_size)

    def update(self, point):
        return (
            float(self._x.update(point[0])),
            float(self._y.update(point[1])),
        )
    def reset(self):
        self._x.reset()
        self._y.reset()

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

def display_angle(angle_value):
    return round(angle_value / ANGLE_DISPLAY_STEP) * ANGLE_DISPLAY_STEP

def side_hinge_points(lm_list, side):
    """Return {joint: (x, y, visibility)} for hinge joints, or None if missing."""
    points = {}
    for key in HINGE_JOINT_KEYS:
        idx = side[key]
        if idx >= len(lm_list):
            return None
        _, x, y, visibility = lm_list[idx]
        points[key] = (float(x), float(y), float(visibility))
    return points

def normalize_xy(vector):
    length = math.hypot(vector[0], vector[1])
    if length < 1e-6:
        return None
    return (vector[0] / length, vector[1] / length)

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

def extract_posterior_back_edge(mask, shoulder_xy, hip_xy, knee_xy):
    """
    Posterior silhouette points between shoulder and hip from the raw mask.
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
        # Project onto SH; keep the open segment between S and H.
        t = ((px - sx) * shx + (py - sy) * shy) / (torso_len * torso_len)
        if t < 0.08 or t > 0.92:
            continue
        # Distance to infinite line for side test / band thickness.
        cross = shx * (py - sy) - shy * (px - sx)
        signed = cross / torso_len
        if signed * post_sign <= 0.0:
            continue
        # Discard points too far from the chord (arms / noise).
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

def compute_curve_score(mask, shoulder_xy, hip_xy, knee_xy):
    """Full gate + score. None means unknown (do not treat as flat)."""
    edge = extract_posterior_back_edge(mask, shoulder_xy, hip_xy, knee_xy)
    if edge is None:
        return None
    return curve_score_from_edge(edge, shoulder_xy, hip_xy)

class SilhouetteCurveTracker:
    """
    EMA of absolute silhouette curve_score (not delta-vs-standing).
    Scoring latch is gated by CURVE_SCORING_ENABLED and CURVE_SCORE_THRESHOLD.
    """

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

class HingeAngleSmoother:
    """
    Stabilize hinge landmarks then hip/knee angles.
    Landmark path: visibility hold -> XY median -> EMA -> pixel jump-cap.
    This path is computed and stored ENTIRELY from raw MediaPipe input
    (self._raw_filtered_state). It never reads back the reconstructed
    shoulder point, so a synthetic estimate can never contaminate the
    smoothing baseline for future raw frames.
    Shoulder fallback: when the real shoulder landmark is briefly
    low-visibility, reconstruct it from hip + calibrated torso length +
    smoothed direction, but only for a bounded number of consecutive
    frames (MAX_SHOULDER_FALLBACK_FRAMES). Beyond that, hip_angle is
    reported as None rather than continuing to trust a synthetic point
    indefinitely.
    Angle path: jump-cap -> median -> EMA.
    Rounded-back is handled separately by SilhouetteCurveTracker + mask.
    """
    def __init__(self, frame_width=None, frame_height=None):
        self.landmark_state = None
        # NEW: independent raw/filtered state used ONLY as the smoothing
        # baseline for future raw MediaPipe landmarks (fixes the feedback
        # loop where a synthetic shoulder point could poison itself).
        self._raw_filtered_state = None
        self.landmark_medians = {
            key: RollingMedianPoint(LANDMARK_MEDIAN_WINDOW)
            for key in HINGE_JOINT_KEYS
        }
        self.hip_median = RollingMedian(MEDIAN_WINDOW_SIZE)
        self.knee_median = RollingMedian(MEDIAN_WINDOW_SIZE)
        self.prev_hip_accepted = None
        self.prev_knee_accepted = None
        self.prev_hip_ema = None
        self.prev_knee_ema = None
        self.calibrated_torso_len = None
        self.torso_dir_smooth = None
        self.torso_len_smooth = None
        self.torso_len_samples = deque(maxlen=TORSO_LEN_CALIB_WINDOW)
        # NEW: counts consecutive frames the shoulder has been below the
        # visibility hold threshold, i.e. how long we've been relying on
        # held/reconstructed data instead of a fresh detection.
        self.shoulder_fallback_frames = 0
        # NEW: resolution-aware jump cap (a fixed 12px cap is too tight
        # for a fast hinge at 1080p+ resolution).
        if frame_width:
            self.max_landmark_jump_px = max(
                MAX_LANDMARK_JUMP_PX, frame_width * MAX_LANDMARK_JUMP_FRACTION
            )
        else:
            self.max_landmark_jump_px = MAX_LANDMARK_JUMP_PX

    def reset(self):
        self.landmark_state = None
        self._raw_filtered_state = None
        for median in self.landmark_medians.values():
            median.reset()
        self.hip_median.reset()
        self.knee_median.reset()
        self.prev_hip_accepted = None
        self.prev_knee_accepted = None
        self.prev_hip_ema = None
        self.prev_knee_ema = None
        self.calibrated_torso_len = None
        self.torso_dir_smooth = None
        self.torso_len_smooth = None
        self.torso_len_samples.clear()
        self.shoulder_fallback_frames = 0

    def _stabilize(self, angle, prev_accepted):
        if angle is None:
            return None, prev_accepted
        if prev_accepted is not None:
            delta = angle - prev_accepted
            if abs(delta) > MAX_ANGLE_JUMP_PER_FRAME_DEG:
                angle = prev_accepted + math.copysign(
                    MAX_ANGLE_JUMP_PER_FRAME_DEG, delta
                )
        return angle, angle

    def _stabilize_landmarks(self, raw_points_with_vis):
        """
        raw_points_with_vis: {key: (x, y, visibility)}
        Returns a NEW dict {key: (x, y)} built purely from raw MediaPipe
        input, smoothed against the previous RAW-filtered state (never
        against a reconstructed/synthetic point).
        """
        previous_state = self._raw_filtered_state or {}
        updated_state = {}
        for key in HINGE_JOINT_KEYS:
            x, y, visibility = raw_points_with_vis[key]
            prev_accepted = previous_state.get(key)
            if visibility < LANDMARK_HOLD_VISIBILITY and prev_accepted is not None:
                # Do not feed low-confidence junk into median/EMA, and hold
                # the last good point through brief real occlusion.
                updated_state[key] = prev_accepted
                continue
            if key not in POSITION_SMOOTHED_KEYS:
                # Shoulder (and any other excluded key): trust the raw
                # detection directly, same as elbow/wrist -- no median,
                # no EMA, no jump-cap lag.
                updated_state[key] = (float(x), float(y))
                continue
            median_point = self.landmark_medians[key].update((x, y))
            ema_point = ema_smooth_point(
                prev_accepted, median_point, LANDMARK_SMOOTHING_ALPHA
            )
            updated_state[key] = clamp_landmark_jump(
                prev_accepted, ema_point, self.max_landmark_jump_px
            )
        # Store this raw-filtered result as the baseline for NEXT frame's
        # smoothing. This dict is only ever built from raw detections /
        # held raw values -- reconstruction is applied on a COPY below,
        # after this baseline is already saved.
        self._raw_filtered_state = updated_state
        return dict(updated_state)

    def _update_torso_direction(self, hip, mp_shoulder, shoulder_visibility):
        if (
            shoulder_visibility >= LANDMARK_HOLD_VISIBILITY
            and hip is not None
            and mp_shoulder is not None
        ):
            raw_dir = normalize_xy(
                (mp_shoulder[0] - hip[0], mp_shoulder[1] - hip[1])
            )
        else:
            raw_dir = None
        if raw_dir is None:
            return self.torso_dir_smooth
        if self.torso_dir_smooth is None:
            self.torso_dir_smooth = raw_dir
            return self.torso_dir_smooth
        blended = (
            TORSO_DIR_SMOOTHING_ALPHA * raw_dir[0]
            + (1.0 - TORSO_DIR_SMOOTHING_ALPHA) * self.torso_dir_smooth[0],
            TORSO_DIR_SMOOTHING_ALPHA * raw_dir[1]
            + (1.0 - TORSO_DIR_SMOOTHING_ALPHA) * self.torso_dir_smooth[1],
        )
        normalized = normalize_xy(blended)
        if normalized is not None:
            self.torso_dir_smooth = normalized
        return self.torso_dir_smooth

    def _maybe_calibrate_torso_len(self, hip, mp_shoulder, shoulder_visibility):
        # CHANGED: continuous rolling recalibration instead of a one-shot
        # lock. Every confident, near-standing sample keeps refreshing a
        # rolling window (TORSO_LEN_CALIB_WINDOW), so the calibrated
        # length self-corrects across the whole session rather than being
        # frozen off the first 5 frames ever seen.
        if shoulder_visibility < LANDMARK_HOLD_VISIBILITY:
            return
        if hip is None or mp_shoulder is None:
            return
        length = point_distance(mp_shoulder, hip)
        if length < MIN_TORSO_LEN_PX:
            return
        self.torso_len_samples.append(length)
        if len(self.torso_len_samples) >= TORSO_LEN_CALIB_MIN_FRAMES:
            self.calibrated_torso_len = float(
                statistics.median(self.torso_len_samples)
            )

    def _reconstruct_shoulder(self, hip, mp_shoulder_filtered, shoulder_visibility):
        # CRITICAL FIX: trust the real detection whenever it is actually
        # visible. Reconstruction is a FALLBACK for genuine occlusion, not
        # a routine override -- a modeled hip-anchored point is always a
        # worse estimate than a real, visible landmark. Previously this
        # function reconstructed on almost every frame (it only bailed out
        # while torso_dir_smooth was still None, i.e. for the first couple
        # of frames ever), which is why the shoulder drifted on every rep
        # even though the raw MediaPipe detection was fine.
        if (
            shoulder_visibility >= LANDMARK_HOLD_VISIBILITY
            and mp_shoulder_filtered is not None
        ):
            # Keep the smoothed length/direction state warm for whenever a
            # real fallback is needed, but return the REAL point as-is.
            mp_len = point_distance(mp_shoulder_filtered, hip)
            if mp_len >= MIN_TORSO_LEN_PX:
                self.torso_len_smooth = (
                    mp_len
                    if self.torso_len_smooth is None
                    else (
                        TORSO_DIR_SMOOTHING_ALPHA * mp_len
                        + (1.0 - TORSO_DIR_SMOOTHING_ALPHA) * self.torso_len_smooth
                    )
                )
            return mp_shoulder_filtered
        # From here on: the real shoulder landmark is genuinely
        # low-visibility (occluded) -- only now do we fall back to a
        # modeled point.
        if self.torso_dir_smooth is None or hip is None:
            return mp_shoulder_filtered
        mp_len = self.torso_len_smooth
        if mp_len is None or mp_len < MIN_TORSO_LEN_PX:
            if self.calibrated_torso_len is None:
                return mp_shoulder_filtered
            mp_len = self.calibrated_torso_len
        if self.calibrated_torso_len is not None:
            mp_len = min(self.calibrated_torso_len, mp_len)
        length = max(MIN_TORSO_LEN_PX, mp_len)
        return (
            hip[0] + self.torso_dir_smooth[0] * length,
            hip[1] + self.torso_dir_smooth[1] * length,
        )

    def update(self, raw_points_with_vis, calibrate_torso=False):
        # 1) Pure raw-landmark smoothing (never touched by reconstruction).
        filtered = self._stabilize_landmarks(raw_points_with_vis)
        hip = filtered["hip"]
        mp_shoulder = filtered["shoulder"]
        shoulder_visibility = raw_points_with_vis["shoulder"][2]
        # 2) Track how long we've been without a confident real shoulder.
        if shoulder_visibility >= LANDMARK_HOLD_VISIBILITY:
            self.shoulder_fallback_frames = 0
        else:
            self.shoulder_fallback_frames += 1
        self._update_torso_direction(hip, mp_shoulder, shoulder_visibility)
        if calibrate_torso:
            self._maybe_calibrate_torso_len(hip, mp_shoulder, shoulder_visibility)
        # 3) Reconstruction is applied to a COPY used for angle calc/drawing
        # only -- self._raw_filtered_state (saved above) stays clean.
        filtered["shoulder"] = self._reconstruct_shoulder(
            hip, mp_shoulder, shoulder_visibility
        )
        self.landmark_state = filtered
        hip_raw = angle_from_xy(
            self.landmark_state["shoulder"],
            self.landmark_state["hip"],
            self.landmark_state["knee"],
        )
        knee_raw = angle_from_xy(
            self.landmark_state["hip"],
            self.landmark_state["knee"],
            self.landmark_state["ankle"],
        )
        hip_raw, self.prev_hip_accepted = self._stabilize(
            hip_raw, self.prev_hip_accepted
        )
        knee_raw, self.prev_knee_accepted = self._stabilize(
            knee_raw, self.prev_knee_accepted
        )
        hip_angle = None
        knee_angle = None
        if hip_raw is not None:
            median_hip = self.hip_median.update(hip_raw)
            self.prev_hip_ema = ema_smooth_angle(
                self.prev_hip_ema, median_hip, ANGLE_SMOOTHING_ALPHA
            )
            hip_angle = self.prev_hip_ema
        if knee_raw is not None:
            median_knee = self.knee_median.update(knee_raw)
            self.prev_knee_ema = ema_smooth_angle(
                self.prev_knee_ema, median_knee, ANGLE_SMOOTHING_ALPHA
            )
            knee_angle = self.prev_knee_ema
        # 4) Bounded fallback: if we've been reconstructing the shoulder
        # for too many consecutive frames, stop trusting it for scoring.
        # The main loop already treats hip_angle is None as "landmarks
        # unavailable" and shows the position-yourself overlay, so this
        # naturally degrades to that existing, honest behavior instead of
        # silently scoring off a synthetic point indefinitely.
        if self.shoulder_fallback_frames > MAX_SHOULDER_FALLBACK_FRAMES:
            hip_angle = None
        return hip_angle, knee_angle


def check_position_gate(lm_list, side):
    missing = []
    for key in ("shoulder", "hip", "knee", "ankle"):
        idx = side[key]
        visibility = lm_list[idx][3] if idx < len(lm_list) else 0.0
        if visibility <= VISIBILITY_THRESHOLD:
            missing.append(f'{side["name"].title()} {LANDMARK_LABELS[key]}')
    return len(missing) == 0, missing

def setup_pose_ok(hip_angle):
    """True when hip is near standing — used only for skeleton draw unlock."""
    return hip_angle is not None and hip_angle >= SETUP_MIN_HIP_DEG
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
        instruction = "Turn side-on so shoulder, hip, knee, and ankle are visible."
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

def draw_hinge_skeleton(image, lm_list, side, color, smoothed_overrides=None):
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 800.0
    line_thickness = max(3, int(5 * S))
    joint_radius = max(6, int(9 * S))
    hip_radius = max(9, int(13 * S))
    outline = max(1, int(2 * S))
    overrides = smoothed_overrides or {}
    points = {}
    for key in ("shoulder", "hip", "knee", "ankle"):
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
        ("shoulder", "hip"),
        ("hip", "knee"),
        ("knee", "ankle"),
    ]
    for a, b in connections:
        xa, ya, va = points[a]
        xb, yb, vb = points[b]
        if va > VISIBILITY_THRESHOLD and vb > VISIBILITY_THRESHOLD:
            cv2.line(image, (xa, ya), (xb, yb), color, line_thickness, cv2.LINE_AA)
    for key in ("shoulder", "knee", "ankle"):
        x, y, v = points[key]
        if v > VISIBILITY_THRESHOLD:
            cv2.circle(image, (x, y), joint_radius, color, -1, cv2.LINE_AA)
            cv2.circle(image, (x, y), joint_radius, (20, 20, 20), outline, cv2.LINE_AA)
    hx, hy, hv = points["hip"]
    if hv > VISIBILITY_THRESHOLD:
        cv2.circle(image, (hx, hy), hip_radius, color, -1, cv2.LINE_AA)
        cv2.circle(image, (hx, hy), hip_radius, (20, 20, 20), outline, cv2.LINE_AA)
    return points

def draw_angle_pill(image, joint_point, angle_value, border_color, label=None):
    jx, jy, _ = joint_point
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 800.0
    if label:
        text = f"{label} {angle_value:.0f}"
    else:
        text = f"{angle_value:.0f} deg"
    scale = max(0.38, 0.48 * S)
    thick = max(1, int(2 * S))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad_x, pad_y = int(8 * S), int(5 * S)
    pill_w, pill_h = tw + pad_x * 2, th + pad_y * 2
    er = max(9, int(13 * S))
    px = int(jx - pill_w / 2)
    py = int(jy - er - pill_h - int(6 * S))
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
    phase, reached_depth, bad_flash_frames, knee_broken=False, rounded_back=False
):
    if bad_flash_frames > 0:
        return SKL_RED
    # NEW: rounded_back is treated the same as knee_broken -- either form
    # fault flashes the skeleton red, independent of hinge depth/phase.
    if knee_broken or rounded_back:
        return SKL_RED
    if phase == "DOWN" and reached_depth:
        return SKL_GREEN
    if phase == "DOWN":
        return SKL_YELLOW
    return SKL_BLUE

# ── Path / camera helpers ─────────────────────────────────────────────────────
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

def confirm_add(is_webcam, current, dt_ms=0):
    """Advance a confirm accumulator by 1 frame (video) or dt_ms (webcam)."""
    if is_webcam:
        return current + max(0, int(dt_ms))
    return current + 1

def confirm_met(is_webcam, current, frames_threshold, ms_threshold):
    if is_webcam:
        return current >= ms_threshold
    return current >= frames_threshold

# ── Scoring ───────────────────────────────────────────────────────────────────
def score_attempt(attempt):
    """
    Returns (quality, detail) or None if the motion is too small / discarded.
    quality is 'VALID' or 'BAD'.
    Discard tiny ROM; then collect all faults on this attempt
    (knee bend, rounded back, insufficient depth) and join with ' + '.
    """
    start_hip = attempt["rep_start_hip"]
    min_hip = attempt["rep_min_hip"]
    if start_hip is None or min_hip is None:
        return None
    hip_range = start_hip - min_hip
    if hip_range < MIN_HIP_RANGE:
        return None
    faults = []
    if attempt["knee_broken"]:
        faults.append("Too much knee bend")
    if attempt["rounded_back"]:
        faults.append("Rounded back -- keep your chest up and spine flat")
    if not attempt["reached_depth"]:
        faults.append("Insufficient depth")
    if faults:
        return ("BAD", " + ".join(faults))
    return ("VALID", "Good hinge")

def reset_attempt_state():
    return {
        "rep_start_hip": None,
        "rep_min_hip": None,
        "rep_min_knee": None,
        "reached_depth": False,
        "depth_confirm_frames": 0,
        "return_confirm_frames": 0,
        "knee_fail_frames": 0,
        "knee_broken": False,
        "rep_frame_count": 0,
        # NEW: rounded-back tracking, mirrors knee_fail_frames/knee_broken.
        "rounded_back_confirm_frames": 0,
        "rounded_back": False,
    }
# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Side-view Good Morning counter (video file or live webcam). "
            "Scores Valid/Invalid from hip depth, knee bend, and rounded back."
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
    args = parser.parse_args()
    if args.source is None:
        print(
            "Usage: python exercise_scripts/muscle_building/good_morning.py "
            "<video|0|1>"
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
        video_fps = WEBCAM_PROCESS_FPS
        process_interval = 1.0 / WEBCAM_PROCESS_FPS
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(
            MUSCLE_BUILDING_PROCESSED_VIDEOS,
            f"webcam_{stamp}_processed.mp4",
        )
        print(f"Input              : webcam:{source}")
        print(f"Saving processed video to: {output_path}")
        print(f"Analysis FPS       : {video_fps:.2f}")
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
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if video_fps <= 1 or video_fps > 120:
            video_fps = 30.0
        process_interval = None
        stem = os.path.splitext(os.path.basename(source))[0]
        output_path = os.path.join(
            MUSCLE_BUILDING_PROCESSED_VIDEOS,
            f"{stem}_processed.mp4",
        )
        print(f"Input video        : {source}")
        print(f"Saving processed video to: {output_path}")
        print(f"Input FPS          : {video_fps:.2f}")

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        video_fps,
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
        "Good Morning Counter (Live)" if is_webcam else "Good Morning Counter"
    )
    detector = PoseDetector()
    angle_smoother = HingeAngleSmoother(frame_width, frame_height)
    curve_tracker = SilhouetteCurveTracker()
    valid_count = 0
    invalid_count = 0
    phase = "UNARMED"
    top_ready_frames = 0
    top_descent_armed = False
    post_score_cooldown = 0
    posture_stable_frames = 0
    posture_lost_frames = 0
    setup_confirm_frames = 0
    setup_lost_frames = 0
    setup_ok_held = False
    attempt = reset_attempt_state()
    last_rep_quality = None
    last_rep_detail = ""
    bad_flash_frames = 0
    last_annotated_frame = None
    frame_index = 0
    previous_side_name = None
    last_process_time = 0.0
    user_quit = False
    consecutive_grab_fails = 0

    def apply_score(scored):
        nonlocal valid_count, invalid_count, last_rep_quality, last_rep_detail
        nonlocal bad_flash_frames, post_score_cooldown
        if scored is None:
            return
        quality, detail = scored
        last_rep_quality = quality
        last_rep_detail = detail
        post_score_cooldown = (
            POST_SCORE_COOLDOWN_MS if is_webcam else POST_SCORE_COOLDOWN_FRAMES
        )
        if quality == "VALID":
            valid_count += 1
            bad_flash_frames = 0
        else:
            invalid_count += 1
            bad_flash_frames = BAD_FLASH_FRAMES

    def arm_at_top(hip_angle, clear_prior_hud=True, require_fresh_lockout=True):
        nonlocal phase, top_ready_frames, attempt
        nonlocal last_rep_quality, last_rep_detail, bad_flash_frames
        nonlocal top_descent_armed
        phase = "TOP"
        top_ready_frames = 0
        top_descent_armed = not require_fresh_lockout
        if clear_prior_hud:
            last_rep_quality = None
            last_rep_detail = ""
            bad_flash_frames = 0
        attempt = reset_attempt_state()
        attempt["rep_start_hip"] = hip_angle
        attempt["rep_min_hip"] = hip_angle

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
                    # Display-only: hold last annotated HUD between 15 FPS
                    # analysis ticks so live window does not blink blank.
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
                dt_ms = (
                    int(round((now - last_process_time) * 1000.0))
                    if last_process_time > 0.0
                    else int(round(1000.0 / WEBCAM_PROCESS_FPS))
                )
                last_process_time = now
            else:
                dt_ms = 0
            image = frame.copy()
            if is_webcam:
                ts = int(now * 1000.0)
                detector.find_pose(
                    image, ts, allow_side_switch=phase == "UNARMED"
                )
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
                posture_stable_frames = confirm_add(
                    is_webcam, posture_stable_frames, dt_ms
                )
                if is_webcam:
                    posture_stable_frames = min(
                        POSITION_STABLE_MS, posture_stable_frames
                    )
                else:
                    posture_stable_frames = min(
                        POSITION_STABLE_FRAMES, posture_stable_frames
                    )
            else:
                posture_stable_frames = 0
                posture_lost_frames = confirm_add(
                    is_webcam, posture_lost_frames, dt_ms
                )
            gate_ready = gate_ok and confirm_met(
                is_webcam,
                posture_stable_frames,
                POSITION_STABLE_FRAMES,
                POSITION_STABLE_MS,
            )

            if not gate_ready:
                if confirm_met(
                    is_webcam,
                    posture_lost_frames,
                    POSITION_LOST_RESET_FRAMES,
                    POSITION_LOST_RESET_MS,
                ):
                    phase = "UNARMED"
                    top_ready_frames = 0
                    top_descent_armed = False
                    attempt = reset_attempt_state()
                    angle_smoother.reset()
                    curve_tracker.reset()
                    previous_side_name = None
                    setup_confirm_frames = 0
                    setup_lost_frames = 0
                    setup_ok_held = False
                draw_position_gate_overlay(image, missing, has_person)
                draw_title_pill(image, "GOOD MORNING")
                draw_bottom_status_bar(
                    image,
                    valid_count,
                    invalid_count,
                    "POSITION YOURSELF",
                    COLOR_WARN,
                    last_rep_quality,
                    last_rep_detail,
                    "Get side-on so shoulder, hip, knee, and ankle are visible.",
                )
                writer.write(image)
                last_annotated_frame = image.copy()
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    user_quit = True
                    break
                continue

            if previous_side_name is not None and side["name"] != previous_side_name:
                angle_smoother.reset()
                curve_tracker.reset()
                setup_confirm_frames = 0
                setup_lost_frames = 0
                setup_ok_held = False
            previous_side_name = side["name"]
            raw_points = side_hinge_points(lm_list, side)
            if raw_points is None:
                draw_position_gate_overlay(
                    image, ["Hip / knee landmarks"], True
                )
                draw_title_pill(image, f"GOOD MORNING \u2014 {side['name']} SIDE")
                draw_bottom_status_bar(
                    image,
                    valid_count,
                    invalid_count,
                    "POSITION YOURSELF",
                    COLOR_WARN,
                    last_rep_quality,
                    last_rep_detail,
                    "Keep your side-view hinge joints fully in view.",
                )
                writer.write(image)
                last_annotated_frame = image.copy()
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    user_quit = True
                    break
                continue

            hip_angle, knee_angle = angle_smoother.update(
                raw_points,
                calibrate_torso=(phase == "TOP"),
            )
            # Silhouette curve: raw mask + raw/held shoulder (not reconstructed).
            curve_score = None
            curve_ema = None
            if (
                angle_smoother.shoulder_fallback_frames
                <= MAX_SHOULDER_FALLBACK_FRAMES
            ):
                seg_mask = detector.get_segmentation_mask()
                hinge = angle_smoother._raw_filtered_state or angle_smoother.landmark_state
                if hinge is not None and seg_mask is not None:
                    # Resize mask if MediaPipe returns a different resolution.
                    mh, mw = seg_mask.shape[:2]
                    if (mh, mw) != (frame_height, frame_width):
                        seg_mask = cv2.resize(
                            seg_mask,
                            (frame_width, frame_height),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    curve_score = compute_curve_score(
                        seg_mask,
                        hinge["shoulder"],
                        hinge["hip"],
                        hinge["knee"],
                    )
            if curve_score is not None:
                curve_ema = curve_tracker.update(curve_score)
            if hip_angle is None or knee_angle is None:
                draw_position_gate_overlay(image, ["Hip / knee angle"], True)
                draw_title_pill(image, f"GOOD MORNING \u2014 {side['name']} SIDE")
                draw_bottom_status_bar(
                    image,
                    valid_count,
                    invalid_count,
                    "POSITION YOURSELF",
                    COLOR_WARN,
                    last_rep_quality,
                    last_rep_detail,
                    "Keep your side-view hinge joints fully in view.",
                )
                writer.write(image)
                last_annotated_frame = image.copy()
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    user_quit = True
                    break
                continue
            at_top = hip_angle >= HIP_TOP
            left_top = hip_angle < HIP_LEAVE_TOP
            if phase == "UNARMED":
                if at_top:
                    top_ready_frames = confirm_add(
                        is_webcam, top_ready_frames, dt_ms
                    )
                else:
                    top_ready_frames = 0
                if confirm_met(
                    is_webcam,
                    top_ready_frames,
                    TOP_READY_FRAMES,
                    TOP_READY_MS,
                ):
                    arm_at_top(hip_angle, require_fresh_lockout=False)
            elif phase == "TOP":
                if attempt["rep_min_hip"] is None:
                    attempt["rep_min_hip"] = hip_angle
                else:
                    attempt["rep_min_hip"] = min(attempt["rep_min_hip"], hip_angle)
                if post_score_cooldown > 0:
                    if is_webcam:
                        post_score_cooldown = max(
                            0, post_score_cooldown - max(0, int(dt_ms))
                        )
                    else:
                        post_score_cooldown -= 1
                if at_top:
                    top_ready_frames = confirm_add(
                        is_webcam, top_ready_frames, dt_ms
                    )
                    if confirm_met(
                        is_webcam,
                        top_ready_frames,
                        TOP_READY_FRAMES,
                        TOP_READY_MS,
                    ):
                        top_descent_armed = True
                elif not top_descent_armed:
                    top_ready_frames = 0
                if (
                    left_top
                    and top_descent_armed
                    and post_score_cooldown == 0
                ):
                    phase = "DOWN"
                    last_rep_quality = None
                    last_rep_detail = ""
                    bad_flash_frames = 0
                    top_ready_frames = 0
                    top_descent_armed = False
                    attempt["rep_start_hip"] = (
                        attempt["rep_start_hip"]
                        if attempt["rep_start_hip"] is not None
                        else hip_angle
                    )
                    attempt["rep_min_hip"] = hip_angle
                    attempt["rep_min_knee"] = knee_angle
                    attempt["return_confirm_frames"] = 0
                    attempt["depth_confirm_frames"] = 0
                    attempt["knee_fail_frames"] = 0
                    attempt["knee_broken"] = False
                    attempt["reached_depth"] = False
                    attempt["rep_frame_count"] = (
                        int(dt_ms) if is_webcam else 1
                    )
                    # NEW: rounded-back tracking resets at the start of each
                    # DOWN phase, same as knee_broken above.
                    attempt["rounded_back_confirm_frames"] = 0
                    attempt["rounded_back"] = False
            elif phase == "DOWN":
                attempt["rep_frame_count"] = confirm_add(
                    is_webcam, attempt["rep_frame_count"], dt_ms
                )
                attempt["rep_min_hip"] = min(
                    attempt["rep_min_hip"]
                    if attempt["rep_min_hip"] is not None
                    else hip_angle,
                    hip_angle,
                )
                attempt["rep_min_knee"] = min(
                    attempt["rep_min_knee"]
                    if attempt["rep_min_knee"] is not None
                    else knee_angle,
                    knee_angle,
                )
                if hip_angle <= HIP_DEPTH:
                    attempt["depth_confirm_frames"] = confirm_add(
                        is_webcam, attempt["depth_confirm_frames"], dt_ms
                    )
                    if confirm_met(
                        is_webcam,
                        attempt["depth_confirm_frames"],
                        DEPTH_CONFIRM_FRAMES,
                        DEPTH_CONFIRM_MS,
                    ):
                        attempt["reached_depth"] = True
                else:
                    attempt["depth_confirm_frames"] = 0

                if knee_angle <= KNEE_INVALID:
                    attempt["knee_fail_frames"] = confirm_add(
                        is_webcam, attempt["knee_fail_frames"], dt_ms
                    )
                    if confirm_met(
                        is_webcam,
                        attempt["knee_fail_frames"],
                        KNEE_FAIL_CONFIRM_FRAMES,
                        KNEE_FAIL_CONFIRM_MS,
                    ):
                        attempt["knee_broken"] = True
                else:
                    attempt["knee_fail_frames"] = 0

                # Absolute curve_score at depth (hip <= HIP_DEPTH).
                # Unknown (None) leaves confirm alone. Latch only when enabled.
                if (
                    CURVE_SCORING_ENABLED
                    and CURVE_SCORE_THRESHOLD is not None
                    and curve_ema is not None
                    and hip_angle <= HIP_DEPTH
                ):
                    if curve_ema >= CURVE_SCORE_THRESHOLD:
                        attempt["rounded_back_confirm_frames"] = confirm_add(
                            is_webcam,
                            attempt["rounded_back_confirm_frames"],
                            dt_ms,
                        )
                        if confirm_met(
                            is_webcam,
                            attempt["rounded_back_confirm_frames"],
                            CURVE_CONFIRM_FRAMES,
                            CURVE_CONFIRM_MS,
                        ):
                            attempt["rounded_back"] = True
                    else:
                        attempt["rounded_back_confirm_frames"] = 0

                if at_top:
                    attempt["return_confirm_frames"] = confirm_add(
                        is_webcam, attempt["return_confirm_frames"], dt_ms
                    )
                else:
                    attempt["return_confirm_frames"] = 0

                if (
                    confirm_met(
                        is_webcam,
                        attempt["return_confirm_frames"],
                        RETURN_CONFIRM_FRAMES,
                        RETURN_CONFIRM_MS,
                    )
                    and confirm_met(
                        is_webcam,
                        attempt["rep_frame_count"],
                        MIN_REP_FRAMES,
                        MIN_REP_MS,
                    )
                ):
                    apply_score(score_attempt(attempt))
                    if is_webcam:
                        top_ready_frames = min(
                            attempt["return_confirm_frames"],
                            TOP_READY_MS,
                        )
                    else:
                        top_ready_frames = min(
                            attempt["return_confirm_frames"],
                            TOP_READY_FRAMES,
                        )
                    arm_at_top(
                        hip_angle,
                        clear_prior_hud=False,
                        require_fresh_lockout=True,
                    )

            if phase == "UNARMED":
                live_label = "GET READY  \u2192  Stand tall"
                live_color = COLOR_INFO
                tip_text = "Stand upright with soft knees so the counter can arm."
            elif phase == "TOP":
                if not top_descent_armed:
                    live_label = "HOLD STANDING  \u2192  Then hinge"
                    live_color = COLOR_GOOD
                    tip_text = "Hold standing tall, then hinge at the hips."
                else:
                    live_label = "READY  \u2192  Hinge hips back"
                    live_color = COLOR_GOOD
                    tip_text = "Push hips back and keep a soft knee bend."
            elif attempt["knee_broken"] or attempt["rounded_back"]:
                fault_labels = []
                tip_parts = []
                if attempt["knee_broken"]:
                    fault_labels.append("TOO MUCH KNEE BEND")
                    tip_parts.append(
                        "Keep knees soft — do not turn the hinge into a squat"
                    )
                if attempt["rounded_back"]:
                    fault_labels.append("ROUNDED BACK")
                    tip_parts.append(
                        "Keep your chest up and back flat through the hinge"
                    )
                live_label = " + ".join(fault_labels)
                live_color = COLOR_BAD
                tip_text = ". ".join(tip_parts) + "."
            elif attempt["reached_depth"]:
                live_label = "GOOD DEPTH  \u2192  Stand up"
                live_color = COLOR_GOOD
                tip_text = "Drive hips forward to return to standing."
            else:
                live_label = "HINGE DEEPER"
                live_color = COLOR_WARN
                tip_text = "Push hips back until you reach a solid hinge depth."

            if bad_flash_frames > 0 and last_rep_quality == "BAD":
                live_label = "Invalid rep"
                live_color = COLOR_BAD
                tip_text = last_rep_detail or "Insufficient depth"

            # Display-only setup gate: unlock skeleton after standing side-view
            # is held. Keep drawing through DOWN even when hip dips below setup.
            if phase == "DOWN":
                setup_lost_frames = 0
                if setup_ok_held or setup_pose_ok(hip_angle):
                    setup_ok_held = True
                    setup_confirm_frames = 0
            elif setup_pose_ok(hip_angle):
                setup_lost_frames = 0
                setup_confirm_frames = confirm_add(
                    is_webcam, setup_confirm_frames, dt_ms
                )
                if confirm_met(
                    is_webcam,
                    setup_confirm_frames,
                    SETUP_CONFIRM_FRAMES,
                    SETUP_CONFIRM_MS,
                ):
                    setup_ok_held = True
            else:
                setup_confirm_frames = 0
                if setup_ok_held:
                    setup_lost_frames = confirm_add(
                        is_webcam, setup_lost_frames, dt_ms
                    )
                    if confirm_met(
                        is_webcam,
                        setup_lost_frames,
                        SETUP_LOST_FRAMES,
                        SETUP_LOST_MS,
                    ):
                        setup_ok_held = False
                        setup_lost_frames = 0
                else:
                    setup_lost_frames = 0

            if not setup_ok_held:
                draw_position_gate_overlay(
                    image,
                    ["Stand tall side-on for Good Morning"],
                    True,
                )
                draw_title_pill(image, f"GOOD MORNING \u2014 {side['name']} SIDE")
                draw_bottom_status_bar(
                    image,
                    valid_count,
                    invalid_count,
                    "POSITION YOURSELF",
                    COLOR_WARN,
                    last_rep_quality,
                    last_rep_detail,
                    "Stand tall side-on for Good Morning.",
                )
                writer.write(image)
                last_annotated_frame = image.copy()
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    user_quit = True
                    break
                continue
            skeleton_color = get_skeleton_color(
                phase,
                attempt["reached_depth"],
                bad_flash_frames,
                attempt["knee_broken"],
                attempt["rounded_back"],
            )
            if bad_flash_frames > 0:
                bad_flash_frames -= 1

            smoothed = dict(angle_smoother.landmark_state or {})
            skeleton_points = draw_hinge_skeleton(
                image,
                lm_list,
                side,
                skeleton_color,
                smoothed_overrides=smoothed,
            )
            draw_angle_pill(
                image,
                skeleton_points["hip"],
                display_angle(hip_angle),
                skeleton_color,
                label="Hip",
            )
            draw_angle_pill(
                image,
                skeleton_points["knee"],
                display_angle(knee_angle),
                skeleton_color,
                label="Knee",
            )
            # Curve pill: absolute EMA score (x100). Informational;
            # Invalid latch is gated by CURVE_SCORING_ENABLED.
            if curve_ema is not None:
                curve_pill_color = (
                    COLOR_BAD if attempt["rounded_back"] else skeleton_color
                )
                draw_angle_pill(
                    image,
                    skeleton_points["shoulder"],
                    curve_ema * 100.0,
                    curve_pill_color,
                    label="Curve",
                )
            draw_title_pill(image, f"GOOD MORNING \u2014 {side['name']} SIDE")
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
                user_quit = True
                break
        if phase == "DOWN":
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
                draw_title_pill(freeze_frame, "GOOD MORNING")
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
        if webcam_stream is not None:
            webcam_stream.release()
        elif cap is not None:
            cap.release()
        writer.release()
        detector.close()
        cv2.destroyAllWindows()
    print(f"Processed video saved to: {output_path}")
    print(f"Valid repetitions: {valid_count}")
    print(f"Invalid repetitions: {invalid_count}")
    if user_quit:
        print("Stopped by user (q).")
if __name__ == "__main__":
    main()