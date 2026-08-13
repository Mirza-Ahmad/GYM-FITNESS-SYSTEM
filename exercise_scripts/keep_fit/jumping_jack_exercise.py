"""
Front-view jumping jack counter using MediaPipe PoseLandmarker.
Works on video files AND live webcam (both modes save a processed video).
- Arm elevation (hip -> shoulder -> wrist) on both sides
- Normalized ankle spread + per-leg outward from hip center
- CLOSED -> OPEN -> CLOSED state machine
- Valid / Invalid scoring; unilateral mismatch is warn-only (no count)
- Position gate, title pill, and bottom status bar (push-ups style UI)
"""
import argparse
import math
import os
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
KEEP_FIT_IMAGES_DIR = os.path.join(_SCRIPTS_ROOT, "images", "keep_fit")
KEEP_FIT_TEST_IMAGES = os.path.join(KEEP_FIT_IMAGES_DIR, "test_images")
KEEP_FIT_PROCESSED_IMAGES = os.path.join(KEEP_FIT_IMAGES_DIR, "processed_images")
KEEP_FIT_VIDEOS_DIR = os.path.join(_SCRIPTS_ROOT, "videos", "keep_fit")
KEEP_FIT_TEST_VIDEOS = os.path.join(KEEP_FIT_VIDEOS_DIR, "test_videos")
KEEP_FIT_PROCESSED_VIDEOS = os.path.join(
    KEEP_FIT_VIDEOS_DIR, "processed_videos"
)
def ensure_directories():
    for directory in [
        MODELS_DIR,
        KEEP_FIT_TEST_IMAGES,
        KEEP_FIT_PROCESSED_IMAGES,
        KEEP_FIT_TEST_VIDEOS,
        KEEP_FIT_PROCESSED_VIDEOS,
    ]:
        os.makedirs(directory, exist_ok=True)
ensure_directories()
# ── Landmarks ─────────────────────────────────────────────────────────────────
LM_LEFT_SHOULDER = 11
LM_RIGHT_SHOULDER = 12
LM_LEFT_ELBOW = 13
LM_RIGHT_ELBOW = 14
LM_LEFT_WRIST = 15
LM_RIGHT_WRIST = 16
LM_LEFT_HIP = 23
LM_RIGHT_HIP = 24
LM_LEFT_KNEE = 25
LM_RIGHT_KNEE = 26
LM_LEFT_ANKLE = 27
LM_RIGHT_ANKLE = 28
REQUIRED_LANDMARKS = {
    "Left Shoulder": LM_LEFT_SHOULDER,
    "Right Shoulder": LM_RIGHT_SHOULDER,
    "Left Wrist": LM_LEFT_WRIST,
    "Right Wrist": LM_RIGHT_WRIST,
    "Left Hip": LM_LEFT_HIP,
    "Right Hip": LM_RIGHT_HIP,
    "Left Ankle": LM_LEFT_ANKLE,
    "Right Ankle": LM_RIGHT_ANKLE,
}
# ── Thresholds ────────────────────────────────────────────────────────────────
ARM_CLOSED_MAX = 40.0
ARM_OPEN_MIN = 150.0
SPREAD_CLOSED_MAX = 1.30
SPREAD_OPEN_MIN = 1.90
# Partial attempt floor — ignore tiny noise when scoring Invalid
ARM_ATTEMPT_MIN = 100.0
SPREAD_ATTEMPT_MIN = 1.50
# Per-leg outward from hip center (ankle_x distance / hip_width)
LEG_OUT_OPEN_MIN = 0.75
LEG_OUT_ATTEMPT_MIN = 0.45
LEG_ASYM_MAX = 0.55
# Wide open with one weak side (same-frame peak) — e.g. jack7 ~1.35/1.12 @ spread 2.44
HIGH_SPREAD_MIN = 2.20
WEAK_SIDE_AT_HIGH_SPREAD = 1.15  # margin under jack1 weak side ~1.27; catches jack7 ~1.12
OPEN_CONFIRM_FRAMES = 3
CLOSED_CONFIRM_FRAMES = 3
VISIBILITY_THRESHOLD = 0.50
SMOOTHING_WINDOW = 3
BAD_FLASH_FRAMES = 5  # brief Invalid skeleton red on CLOSED (~0.17s @ 30fps)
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

    def find_pose(self, image, timestamp_ms=None):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        if timestamp_ms is None:
            timestamp_ms = int(time.time() * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        self.results = self.pose.detect_for_video(mp_image, timestamp_ms)
        return image

    def find_position(self, image):
        self.lm_list = []
        if self.results and self.results.pose_landmarks:
            height, width = image.shape[:2]
            for landmark_id, landmark in enumerate(self.results.pose_landmarks[0]):
                cx = int(landmark.x * width)
                cy = int(landmark.y * height)
                self.lm_list.append(
                    [landmark_id, cx, cy, landmark.visibility]
                )
        return self.lm_list
# ── Math helpers ──────────────────────────────────────────────────────────────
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

def lm_xy(lm_list, idx):
    if idx >= len(lm_list):
        return None
    _, x, y, visibility = lm_list[idx]
    if visibility < VISIBILITY_THRESHOLD:
        return None
    return (float(x), float(y))

def lm_visibility(lm_list, idx):
    if idx >= len(lm_list):
        return 0.0
    return float(lm_list[idx][3])

def check_position_gate(lm_list):
    if not lm_list:
        return False, ["Full body"], False
    missing = []
    for label, idx in REQUIRED_LANDMARKS.items():
        if lm_visibility(lm_list, idx) < VISIBILITY_THRESHOLD:
            missing.append(label)
    return len(missing) == 0, missing, True

def compute_jack_metrics(lm_list):
    """Return arm_l, arm_r, spread_ratio or None if any required point missing."""
    l_hip = lm_xy(lm_list, LM_LEFT_HIP)
    r_hip = lm_xy(lm_list, LM_RIGHT_HIP)
    l_shoulder = lm_xy(lm_list, LM_LEFT_SHOULDER)
    r_shoulder = lm_xy(lm_list, LM_RIGHT_SHOULDER)
    l_wrist = lm_xy(lm_list, LM_LEFT_WRIST)
    r_wrist = lm_xy(lm_list, LM_RIGHT_WRIST)
    l_ankle = lm_xy(lm_list, LM_LEFT_ANKLE)
    r_ankle = lm_xy(lm_list, LM_RIGHT_ANKLE)
    if None in (
        l_hip, r_hip, l_shoulder, r_shoulder, l_wrist, r_wrist, l_ankle, r_ankle
    ):
        return None
    arm_l = calculate_angle(l_hip, l_shoulder, l_wrist)
    arm_r = calculate_angle(r_hip, r_shoulder, r_wrist)
    if arm_l is None or arm_r is None:
        return None
    hip_width = abs(l_hip[0] - r_hip[0])
    if hip_width < 1e-6:
        return None
    ankle_dist = abs(l_ankle[0] - r_ankle[0])
    spread = ankle_dist / hip_width
    # View-agnostic lateral distance of each ankle from hip midpoint
    hip_mid_x = (l_hip[0] + r_hip[0]) / 2.0
    left_out = abs(l_ankle[0] - hip_mid_x) / hip_width
    right_out = abs(r_ankle[0] - hip_mid_x) / hip_width
    return {
        "arm_l": arm_l,
        "arm_r": arm_r,
        "spread": spread,
        "left_out": left_out,
        "right_out": right_out,
        "l_shoulder": l_shoulder,
        "r_shoulder": r_shoulder,
        "l_hip": l_hip,
        "r_hip": r_hip,
        "l_ankle": l_ankle,
        "r_ankle": r_ankle,
        "l_elbow": lm_xy(lm_list, LM_LEFT_ELBOW),
        "r_elbow": lm_xy(lm_list, LM_RIGHT_ELBOW),
        "l_wrist": l_wrist,
        "r_wrist": r_wrist,
        "l_knee": lm_xy(lm_list, LM_LEFT_KNEE),
        "r_knee": lm_xy(lm_list, LM_RIGHT_KNEE),
    }
def is_closed_pose(arm_l, arm_r, spread):
    return (
        arm_l < ARM_CLOSED_MAX
        and arm_r < ARM_CLOSED_MAX
        and spread < SPREAD_CLOSED_MAX
    )
def is_open_pose(arm_l, arm_r, spread):
    return (
        arm_l > ARM_OPEN_MIN
        and arm_r > ARM_OPEN_MIN
        and spread > SPREAD_OPEN_MIN
    )
def leg_asym_exceeds(left_out, right_out):
    """True if absolute left/right outward asymmetry is too large."""
    return abs(left_out - right_out) > LEG_ASYM_MAX

def high_rom_weak_side(peak_spread, peak_left_out, peak_right_out):
    """True when spread is wide but one side stays weak (same-frame outs)."""
    return (
        peak_spread >= HIGH_SPREAD_MIN
        and min(peak_left_out, peak_right_out) < WEAK_SIDE_AT_HIGH_SPREAD
    )


def peaks_are_valid(
    peak_arm_l, peak_arm_r, peak_spread, peak_left_out, peak_right_out
):
    if not (
        peak_arm_l >= ARM_OPEN_MIN
        and peak_arm_r >= ARM_OPEN_MIN
        and peak_spread >= SPREAD_OPEN_MIN
    ):
        return False
    if (
        peak_left_out < LEG_OUT_OPEN_MIN
        or peak_right_out < LEG_OUT_OPEN_MIN
    ):
        return False
    if high_rom_weak_side(peak_spread, peak_left_out, peak_right_out):
        return False
    if leg_asym_exceeds(peak_left_out, peak_right_out):
        return False
    return True

def peaks_are_attempt(
    peak_arm_l, peak_arm_r, peak_spread, peak_left_out, peak_right_out
):
    # Webcam sway: need arm+foot. Clear arms-overhead incomplete: count without feet.
    arm_moved = (
        peak_arm_l >= ARM_ATTEMPT_MIN or peak_arm_r >= ARM_ATTEMPT_MIN
    )
    both_arms_high = (
        peak_arm_l >= ARM_OPEN_MIN and peak_arm_r >= ARM_OPEN_MIN
    )
    foot_moved = (
        peak_spread >= SPREAD_ATTEMPT_MIN
        or peak_left_out >= LEG_OUT_ATTEMPT_MIN
        or peak_right_out >= LEG_OUT_ATTEMPT_MIN
    )
    return (arm_moved and foot_moved) or both_arms_high

def is_unilateral_warn_pose(arm_l, arm_r, spread, left_out, right_out):
    """
    One-arm-only with legs mostly still, or one-leg form fail with arms down.
    Live warn only — do not score Valid/Invalid.
    """
    arms_down = arm_l < ARM_ATTEMPT_MIN and arm_r < ARM_ATTEMPT_MIN
    one_arm_only = (arm_l >= ARM_ATTEMPT_MIN) != (arm_r >= ARM_ATTEMPT_MIN)
    # Soft legs-still: not a real two-foot open
    legs_mostly_still = spread < SPREAD_ATTEMPT_MIN and (
        left_out < LEG_OUT_OPEN_MIN or right_out < LEG_OUT_OPEN_MIN
    )
    # One-leg form fail with arms down
    one_leg_form = (
        (left_out < LEG_OUT_OPEN_MIN) != (right_out < LEG_OUT_OPEN_MIN)
        or leg_asym_exceeds(left_out, right_out)
    )
    return (one_arm_only and legs_mostly_still) or (arms_down and one_leg_form)


def is_strong_unilateral_warn_pose(arm_l, arm_r, spread, left_out, right_out):
    """
    Draw-only: clear one-arm-overhead / one-leg-out mismatch.
    Stricter than is_unilateral_warn_pose so valid jack ascent does not paint red.
    """
    one_arm_clear = (
        (arm_l >= ARM_OPEN_MIN and arm_r < ARM_CLOSED_MAX)
        or (arm_r >= ARM_OPEN_MIN and arm_l < ARM_CLOSED_MAX)
    )
    legs_still = (
        spread < SPREAD_ATTEMPT_MIN
        and left_out < LEG_OUT_ATTEMPT_MIN
        and right_out < LEG_OUT_ATTEMPT_MIN
    )
    arms_down = arm_l < ARM_ATTEMPT_MIN and arm_r < ARM_ATTEMPT_MIN
    one_leg_clear = (left_out >= LEG_OUT_OPEN_MIN) != (
        right_out >= LEG_OUT_OPEN_MIN
    )
    return (one_arm_clear and legs_still) or (arms_down and one_leg_clear)

def invalid_detail(
    peak_arm_l, peak_arm_r, peak_spread, peak_left_out, peak_right_out
):
    arms_ok = peak_arm_l >= ARM_OPEN_MIN and peak_arm_r >= ARM_OPEN_MIN
    legs_spread_ok = peak_spread >= SPREAD_OPEN_MIN
    left_ok = peak_left_out >= LEG_OUT_OPEN_MIN
    right_ok = peak_right_out >= LEG_OUT_OPEN_MIN
    reasons = []
    if not arms_ok:
        reasons.append("Arms not high enough")
    # One leg reason only — avoid stacking redundant foot messages
    if not legs_spread_ok:
        reasons.append("Feet not wide enough")
    elif (
        not left_ok
        or not right_ok
        or high_rom_weak_side(peak_spread, peak_left_out, peak_right_out)
    ):
        reasons.append("One leg not out")
    elif leg_asym_exceeds(peak_left_out, peak_right_out):
        reasons.append("Uneven feet")
    if not reasons:
        return "Incomplete jack"
    return " + ".join(reasons)

def score_attempt_from_peaks(
    peak_arm_l,
    peak_arm_r,
    peak_spread,
    peak_left_out,
    peak_right_out,
    open_seen,
):
    """
    Score an attempt from tracked peaks.
    Returns (quality, detail, live_label, live_color) or None if too small to count.
    """
    if peaks_are_valid(
        peak_arm_l, peak_arm_r, peak_spread, peak_left_out, peak_right_out
    ):
        return ("VALID", "Valid rep", "Valid rep", COLOR_GOOD)
    if is_unilateral_warn_pose(
        peak_arm_l, peak_arm_r, peak_spread, peak_left_out, peak_right_out
    ):
        return None
    if open_seen or peaks_are_attempt(
        peak_arm_l, peak_arm_r, peak_spread, peak_left_out, peak_right_out
    ):
        detail = invalid_detail(
            peak_arm_l, peak_arm_r, peak_spread, peak_left_out, peak_right_out
        )
        return ("BAD", detail, "Invalid rep", COLOR_BAD)
    return None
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

def draw_title_pill(image, title, anchor="top_left", border_color=None):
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
    if border_color is not None:
        cv2.rectangle(
            image, (x, y), (x + w, y + h), border_color, max(2, int(2 * S)), cv2.LINE_AA
        )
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
        instruction = "Face the camera so your full body is visible."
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

def draw_front_skeleton(image, metrics, color):
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 800.0
    line_thickness = max(3, int(5 * S))
    joint_radius = max(6, int(9 * S))
    outline = max(1, int(2 * S))

    def draw_seg(a, b):
        if a is None or b is None:
            return
        cv2.line(
            image,
            (int(a[0]), int(a[1])),
            (int(b[0]), int(b[1])),
            color,
            line_thickness,
            cv2.LINE_AA,
        )

    def draw_joint(p, radius=None):
        if p is None:
            return
        r = radius if radius is not None else joint_radius
        cv2.circle(image, (int(p[0]), int(p[1])), r, color, -1, cv2.LINE_AA)
        cv2.circle(image, (int(p[0]), int(p[1])), r, (20, 20, 20), outline, cv2.LINE_AA)
    # Torso + arms + legs
    draw_seg(metrics["l_shoulder"], metrics["r_shoulder"])
    draw_seg(metrics["l_hip"], metrics["r_hip"])
    draw_seg(metrics["l_shoulder"], metrics["l_hip"])
    draw_seg(metrics["r_shoulder"], metrics["r_hip"])
    draw_seg(metrics["l_shoulder"], metrics["l_elbow"])
    draw_seg(metrics["l_elbow"], metrics["l_wrist"])
    draw_seg(metrics["r_shoulder"], metrics["r_elbow"])
    draw_seg(metrics["r_elbow"], metrics["r_wrist"])
    draw_seg(metrics["l_hip"], metrics["l_knee"])
    draw_seg(metrics["l_knee"], metrics["l_ankle"])
    draw_seg(metrics["r_hip"], metrics["r_knee"])
    draw_seg(metrics["r_knee"], metrics["r_ankle"])
    for key in (
        "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
        "l_wrist", "r_wrist", "l_hip", "r_hip",
        "l_knee", "r_knee", "l_ankle", "r_ankle",
    ):
        draw_joint(metrics.get(key))

def draw_metric_pill(image, point, text, border_color):
    if point is None:
        return
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 800.0
    scale = max(0.38, 0.48 * S)
    thick = max(1, int(2 * S))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad_x, pad_y = int(8 * S), int(5 * S)
    pill_w, pill_h = tw + pad_x * 2, th + pad_y * 2
    px = int(point[0] - pill_w / 2)
    py = int(point[1] - pill_h - int(14 * S))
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
    # Full Invalid reason on tip row (avoids mid-row clip after "+")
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

def get_live_guidance(arm_l, arm_r, spread, left_out, right_out, stage, open_seen):
    if stage == "CLOSED" and not open_seen:
        return "Get ready — arms down, feet together", COLOR_INFO, "Face camera — full body in frame"
    if stage == "OPEN":
        return "Good — now return to start", COLOR_GOOD, "Keep going — full jacks"
    if (
        is_strong_unilateral_warn_pose(arm_l, arm_r, spread, left_out, right_out)
        and not peaks_are_valid(arm_l, arm_r, spread, left_out, right_out)
    ):
        return "Wrong position", COLOR_BAD, "Correct your pose"
    arms_high = arm_l > ARM_OPEN_MIN and arm_r > ARM_OPEN_MIN
    legs_wide = spread > SPREAD_OPEN_MIN
    legs_even = (
        left_out >= LEG_OUT_OPEN_MIN
        and right_out >= LEG_OUT_OPEN_MIN
        and not leg_asym_exceeds(left_out, right_out)
    )
    if arms_high and legs_wide and not legs_even:
        return "Jump both feet out evenly", COLOR_WARN, "Jump both feet out evenly"
    if arms_high and not legs_wide:
        return "Spread your feet wider", COLOR_WARN, "Jump feet out with the arms"
    if legs_wide and not arms_high:
        return "Raise both arms overhead", COLOR_WARN, "Arms and legs move together"
    return "Jump — arms up and feet out", COLOR_GOOD, "Keep going — full jacks"

def get_skeleton_color(stage, open_seen, last_rep_quality):
    if last_rep_quality == "BAD" and stage == "CLOSED":
        # Brief red after a bad rep while standing closed is handled by caller timing;
        # default closed = blue.
        pass
    if stage == "CLOSED" and not open_seen:
        return SKL_BLUE
    if stage == "OPEN":
        return SKL_GREEN
    return SKL_YELLOW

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
    candidate = os.path.join(KEEP_FIT_TEST_VIDEOS, source)
    if os.path.exists(candidate):
        return candidate
    candidate = os.path.join(KEEP_FIT_TEST_VIDEOS, os.path.basename(source))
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

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Front-view jumping jack counter (video file or live webcam)"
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
            KEEP_FIT_PROCESSED_VIDEOS,
            f"webcam_{stamp}_processed.mp4",
        )
    else:
        stem = os.path.splitext(os.path.basename(source))[0]
        output_path = os.path.join(
            KEEP_FIT_PROCESSED_VIDEOS,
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
    window_title = "Jumping Jack Counter (Live)" if is_webcam else "Jumping Jack Counter"
    detector = PoseDetector()
    arm_l_buf = deque(maxlen=SMOOTHING_WINDOW)
    arm_r_buf = deque(maxlen=SMOOTHING_WINDOW)
    spread_buf = deque(maxlen=SMOOTHING_WINDOW)
    left_out_buf = deque(maxlen=SMOOTHING_WINDOW)
    right_out_buf = deque(maxlen=SMOOTHING_WINDOW)
    valid_count = 0
    invalid_count = 0
    stage = "CLOSED"
    open_seen = False
    in_rep = False
    closed_confirm = 0
    open_confirm = 0
    peak_arm_l = 0.0
    peak_arm_r = 0.0
    peak_spread = 0.0
    peak_left_out = 0.0
    peak_right_out = 0.0
    last_rep_quality = None
    last_rep_detail = ""
    bad_flash_frames = 0
    scored_this_closed = False
    last_annotated_frame = None
    frame_index = 0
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
            # Keep writer size stable if webcam renegotiates resolution
            if frame.shape[1] != frame_width or frame.shape[0] != frame_height:
                frame = cv2.resize(frame, (frame_width, frame_height))
            image = frame.copy()
            if is_webcam:
                detector.find_pose(image)
            else:
                ts = int(frame_index * 1000.0 / video_fps)
                detector.find_pose(image, ts)
            frame_index += 1
            lm_list = detector.find_position(image)
            gate_ok, missing, has_person = check_position_gate(lm_list)
            live_label = "Get ready — arms down, feet together"
            live_color = COLOR_INFO
            tip_text = "Face camera — full body in frame"
            skeleton_color = SKL_BLUE
            if not gate_ok:
                draw_position_gate_overlay(image, missing, has_person)
                draw_title_pill(image, "JUMPING JACK")
                draw_bottom_status_bar(
                    image,
                    valid_count,
                    invalid_count,
                    "POSITION YOURSELF",
                    COLOR_WARN,
                    last_rep_quality,
                    last_rep_detail,
                    tip_text,
                )
                writer.write(image)
                last_annotated_frame = image.copy()
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            metrics = compute_jack_metrics(lm_list)
            if metrics is None:
                draw_position_gate_overlay(image, ["Key joints"], True)
                draw_title_pill(image, "JUMPING JACK")
                draw_bottom_status_bar(
                    image,
                    valid_count,
                    invalid_count,
                    "POSITION YOURSELF",
                    COLOR_WARN,
                    last_rep_quality,
                    last_rep_detail,
                    tip_text,
                )
                writer.write(image)
                last_annotated_frame = image.copy()
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            arm_l_buf.append(metrics["arm_l"])
            arm_r_buf.append(metrics["arm_r"])
            spread_buf.append(metrics["spread"])
            left_out_buf.append(metrics["left_out"])
            right_out_buf.append(metrics["right_out"])
            arm_l = float(np.median(arm_l_buf))
            arm_r = float(np.median(arm_r_buf))
            spread = float(np.median(spread_buf))
            left_out = float(np.median(left_out_buf))
            right_out = float(np.median(right_out_buf))
            closed_now = is_closed_pose(arm_l, arm_r, spread)
            open_now = is_open_pose(arm_l, arm_r, spread)
            if open_now:
                open_confirm += 1
                closed_confirm = 0
            elif closed_now:
                closed_confirm += 1
                open_confirm = 0
            else:
                open_confirm = 0
                closed_confirm = 0
            # Leave CLOSED -> start a rep attempt and track peaks
            if not closed_now:
                if stage == "CLOSED":
                    in_rep = True
                    scored_this_closed = False
                    # Do not carry previous Valid/Invalid flash color into the new rep
                    bad_flash_frames = 0
                    peak_arm_l = arm_l
                    peak_arm_r = arm_r
                    peak_spread = spread
                    peak_left_out = left_out
                    peak_right_out = right_out
                    stage = "MOVING"
                elif in_rep:
                    peak_arm_l = max(peak_arm_l, arm_l)
                    peak_arm_r = max(peak_arm_r, arm_r)
                    # Same-frame leg snapshot at peak spread (avoid phantom Uneven feet)
                    if spread >= peak_spread:
                        peak_spread = spread
                        peak_left_out = left_out
                        peak_right_out = right_out

            if open_confirm >= OPEN_CONFIRM_FRAMES:
                stage = "OPEN"
                open_seen = True
                in_rep = True
                if in_rep:
                    peak_arm_l = max(peak_arm_l, arm_l)
                    peak_arm_r = max(peak_arm_r, arm_r)
                    if spread >= peak_spread:
                        peak_spread = spread
                        peak_left_out = left_out
                        peak_right_out = right_out
            elif (
                closed_confirm >= CLOSED_CONFIRM_FRAMES
                and in_rep
                and not scored_this_closed
            ):
                scored = score_attempt_from_peaks(
                    peak_arm_l,
                    peak_arm_r,
                    peak_spread,
                    peak_left_out,
                    peak_right_out,
                    open_seen,
                )
                if scored is not None:
                    quality, detail, label, color = scored
                    if quality == "VALID":
                        valid_count += 1
                        bad_flash_frames = 0
                    else:
                        invalid_count += 1
                        bad_flash_frames = BAD_FLASH_FRAMES
                    last_rep_quality = quality
                    last_rep_detail = detail
                    live_label = label
                    live_color = color
                scored_this_closed = True
                in_rep = False
                open_seen = False
                peak_arm_l = 0.0
                peak_arm_r = 0.0
                peak_spread = 0.0
                peak_left_out = 0.0
                peak_right_out = 0.0
                stage = "CLOSED"
            elif closed_confirm >= CLOSED_CONFIRM_FRAMES and not in_rep:
                stage = "CLOSED"
            # Live guidance (unless we just flashed a score message)
            live_valid_open = peaks_are_valid(
                arm_l, arm_r, spread, left_out, right_out
            )
            strong_warn = (
                is_strong_unilateral_warn_pose(
                    arm_l, arm_r, spread, left_out, right_out
                )
                and not live_valid_open
            )
            in_flash = bad_flash_frames > 0
            if not in_flash:
                live_label, live_color, tip_text = get_live_guidance(
                    arm_l, arm_r, spread, left_out, right_out, stage, open_seen
                )
            else:
                tip_text = "Keep going — full jacks"

            if last_rep_quality == "BAD" and in_flash and stage == "CLOSED":
                skeleton_color = SKL_RED
            elif stage == "CLOSED":
                skeleton_color = SKL_BLUE
            elif strong_warn:
                skeleton_color = SKL_RED
            else:
                skeleton_color = get_skeleton_color(stage, open_seen, last_rep_quality)

            if bad_flash_frames > 0:
                bad_flash_frames -= 1

            draw_front_skeleton(image, metrics, skeleton_color)
            draw_metric_pill(
                image, metrics["l_shoulder"], f"L {arm_l:.0f}", skeleton_color
            )
            draw_metric_pill(
                image, metrics["r_shoulder"], f"R {arm_r:.0f}", skeleton_color
            )
            hip_mid = (
                (metrics["l_hip"][0] + metrics["r_hip"][0]) / 2.0,
                (metrics["l_hip"][1] + metrics["r_hip"][1]) / 2.0,
            )
            draw_metric_pill(
                image, hip_mid, f"Spread {spread:.2f}", skeleton_color
            )
            title_border = (
                COLOR_BAD if (strong_warn and stage != "CLOSED") else None
            )
            draw_title_pill(image, "JUMPING JACK", border_color=title_border)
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
        # EOF / quit flush: score an open attempt that never returned to CLOSED
        if in_rep and not scored_this_closed:
            scored = score_attempt_from_peaks(
                peak_arm_l,
                peak_arm_r,
                peak_spread,
                peak_left_out,
                peak_right_out,
                open_seen,
            )
            if scored is not None:
                quality, detail, label, color = scored
                if quality == "VALID":
                    valid_count += 1
                else:
                    invalid_count += 1
                last_rep_quality = quality
                last_rep_detail = detail
                if last_annotated_frame is not None:
                    freeze_frame = last_annotated_frame.copy()
                    draw_title_pill(freeze_frame, "JUMPING JACK")
                    draw_bottom_status_bar(
                        freeze_frame,
                        valid_count,
                        invalid_count,
                        label,
                        color,
                        last_rep_quality,
                        last_rep_detail,
                        "Keep going — full jacks",
                    )
                    freeze_frames = max(1, int(round(video_fps)))
                    for _ in range(freeze_frames):
                        writer.write(freeze_frame)
                scored_this_closed = True
                in_rep = False
                open_seen = False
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