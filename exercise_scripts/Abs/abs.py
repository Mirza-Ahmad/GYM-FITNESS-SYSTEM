"""
Side-view crunch counter using MediaPipe PoseLandmarker.
"""
import os
import time
import sys
from collections import deque
import statistics
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
# =========================================================
# PATH CONFIGURATION (relative to this file, push_ups style)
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
def resolve_video_path(source):
    if os.path.exists(source):
        return source
    candidate = os.path.join(ABS_TEST_VIDEOS, source)
    if os.path.exists(candidate):
        return candidate
    candidate = os.path.join(ABS_TEST_VIDEOS, os.path.basename(source))
    if os.path.exists(candidate):
        return candidate
    return source
# =========================================================
# SETTINGS
# =========================================================
AUTO_SELECT_SIDE = True
MANUAL_SIDE = "LEFT"
VISIBILITY_THRESHOLD = 0.50
PRESENCE_THRESHOLD = 0.50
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
KNEE_ANGLE_MIN = 40.0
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
    def __init__(self, refinement_frame_budget: int):
        self.refinement_frame_budget = max(1, refinement_frame_budget)
        self.baseline_down_angle = None
        self.baseline_locked = False
        self.frames_seen_while_down = 0
        self.target_rom = None
        self.completed_rep_count = 0

    @property
    def has_baseline(self):
        return self.baseline_down_angle is not None

    def observe_down_frame(self, hip_angle, is_over_extended_this_frame):
        if is_over_extended_this_frame:
            return

        if self.baseline_down_angle is None:
            self.baseline_down_angle = hip_angle
            self.frames_seen_while_down = 1
            return

        if not self.baseline_locked:
            self.frames_seen_while_down += 1
            if hip_angle > self.baseline_down_angle:
                self.baseline_down_angle = hip_angle
            if self.frames_seen_while_down >= self.refinement_frame_budget:
                self.baseline_locked = True
        else:
            if hip_angle > self.baseline_down_angle:
                self.baseline_down_angle += BASELINE_SLOW_ADAPT_ALPHA * (
                    hip_angle - self.baseline_down_angle
                )

    def lock_baseline_after_first_rep(self):
        self.baseline_locked = True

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
):
    """Apply evaluate_rep_depth + form flags. Returns updated counts and last-rep fields."""
    quality, detail, counts_as_attempt = evaluate_rep_depth(achieved_rom, hip_calibration)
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
        invalid_count += 1
        last_rep_quality = "TOO_SHALLOW"
        last_rep_detail = detail + detail_suffix
    else:
        valid_count += 1
        last_rep_quality = quality
        last_rep_detail = detail + detail_suffix
        if update_target:
            hip_calibration.update_target_rom(achieved_rom)
    return valid_count, invalid_count, last_rep_quality, last_rep_detail, quality, counts_as_attempt


def evaluate_rep_depth(achieved_rom, calibration: HipCalibration):
    if achieved_rom < MIN_VALID_ROM_DEG:
        return "NOISE", "Movement too small to register as a rep", False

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


def get_visibility(landmark):
    return float(getattr(landmark, "visibility", 0.0))


def get_presence(landmark):
    return float(getattr(landmark, "presence", 0.0))


def is_landmark_reliable(landmark):
    return (
        get_visibility(landmark) >= VISIBILITY_THRESHOLD
        and get_presence(landmark) >= PRESENCE_THRESHOLD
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


def select_best_side(landmarks, image_width, image_height):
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
    print(f"Left-side reliability score:  {left_score:.3f}")
    print(f"Right-side reliability score: {right_score:.3f}")
    return LEFT_SIDE if left_score >= right_score else RIGHT_SIDE


def side_landmarks_reliable(landmarks, side):
    for key in ("shoulder", "hip", "knee", "ankle"):
        if not is_landmark_reliable(landmarks[side[key]]):
            return False
    return True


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


def draw_position_gate_overlay(image, missing_parts):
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
    instruction = "Turn side-on to the camera so your whole body is visible."
    (iw2, _), _ = cv2.getTextSize(instruction, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    put_text(image, instruction, (iw // 2 - iw2 // 2, ty + line_height), scale, COLOR_TEXT, thick)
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
    if not reasons:
        return "Keep a controlled, steady curl through your abs."
    for reason in reasons:
        for key, tip in tips.items():
            if key in reason:
                return tip
    return "Keep a controlled, steady curl through your abs."


def get_crunch_skeleton_color(current_invalid, is_warning, stage):
    if current_invalid:
        return SKL_RED
    if is_warning:
        return SKL_YELLOW
    if stage == "down":
        return SKL_BLUE
    return SKL_GREEN


def main():
    model_path = MODEL_FILE
    video_arg = sys.argv[1] if len(sys.argv) > 1 else "abs3.mp4"
    video_path = resolve_video_path(video_arg)
    if len(sys.argv) > 2:
        output_path = sys.argv[2]
    else:
        stem = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(ABS_PROCESSED_VIDEOS, f"{stem}_processed.mp4")

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Pose model was not found:\n{model_path}")
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Input video was not found:\n{video_path}")

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video:\n{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height),
    )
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
    valid_count = 0
    invalid_count = 0
    last_rep_quality = None
    last_rep_detail = ""

    refinement_frame_budget = max(1, int(round(BASELINE_REFINEMENT_SECONDS * fps)))
    hip_calibration = HipCalibration(refinement_frame_budget)

    stage_vote_window = deque(maxlen=STAGE_CONFIRM_WINDOW_FRAMES)

    frames_since_track_acquired = 0
    frames_in_current_stage = 0
    min_stage_dwell_frames = max(1, int(round(MIN_STAGE_DWELL_SECONDS * fps)))

    effective_down_return_tolerance = min(
        DOWN_RETURN_TOLERANCE,
        max(1.0, MIN_VALID_ROM_DEG - MIN_HYSTERESIS_GAP_DEG),
    )

    smoothed_landmarks = None
    smoothed_hip_angle = None
    smoothed_knee_angle = None
    hip_median = RollingMedian(MEDIAN_WINDOW_SIZE)
    knee_median = RollingMedian(MEDIAN_WINDOW_SIZE)

    last_seen_hip_angle = None

    last_raw_frame_for_freeze = None
    last_render_state = None

    # ── Sub-threshold dip tracking (does NOT touch stage/reached_up/
    # rep_broken or anything the real rep state machine uses). This only
    # exists to catch movements that dip below baseline and return WITHOUT
    # ever crossing MIN_VALID_ROM_DEG -- i.e. dips the real state machine
    # never treats as a rep attempt at all. If bad knee form is seen during
    # such a dip, it is reported as its own invalid attempt.
    dip_active = False
    dip_min_hip_angle = None
    dip_saw_knee_invalid = False
    # ── Rise episode tracking (mirror of dip): hip opens above baseline
    # while stage stays down. Count as invalid only when a meaningful rise
    # (span >= MIN_VALID_ROM_DEG) with bad knees settles near baseline
    # without entering a curl. UP clears rise without counting; EOF does not
    # count rise (avoids late blue-frame ticks while resting open).
    rise_active = False
    rise_max_hip_angle = None
    rise_saw_knee_invalid = False
    rise_settle_frames = 0
    # After a rise ends, do not start another until hip drops clearly
    # below baseline — prevents double-counting one sustained open posture.
    rise_rearm = True
    prev_knee_invalid = None

    frame_index = 0
    with vision.PoseLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_index += 1
            timestamp_ms = int((frame_index / fps) * 1000)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame = np.ascontiguousarray(rgb_frame)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            result = detector.detect_for_video(mp_image, timestamp_ms)

            if not result.pose_landmarks:
                smoothed_landmarks = None
                smoothed_hip_angle = None
                smoothed_knee_angle = None
                hip_median.reset()
                knee_median.reset()
                stage_vote_window.clear()
                frames_since_track_acquired = 0
                dip_active = False
                dip_min_hip_angle = None
                dip_saw_knee_invalid = False
                rise_active = False
                rise_max_hip_angle = None
                rise_saw_knee_invalid = False
                rise_settle_frames = 0
                rise_rearm = True
                draw_position_gate_overlay(frame, [])
                writer.write(frame)
                cv2.imshow("Crunch Counter", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            landmarks = result.pose_landmarks[0]

            if locked_side is None:
                locked_side = select_best_side(landmarks, frame_width, frame_height)
                print(f"Side locked to: {locked_side['name']}")
            side = locked_side

            if not side_landmarks_reliable(landmarks, side):
                smoothed_landmarks = None
                smoothed_hip_angle = None
                smoothed_knee_angle = None
                hip_median.reset()
                knee_median.reset()
                stage_vote_window.clear()
                frames_since_track_acquired = 0
                dip_active = False
                dip_min_hip_angle = None
                dip_saw_knee_invalid = False
                rise_active = False
                rise_max_hip_angle = None
                rise_saw_knee_invalid = False
                rise_settle_frames = 0
                rise_rearm = True
                missing = [
                    key.capitalize()
                    for key in ("shoulder", "hip", "knee", "ankle")
                    if not is_landmark_reliable(landmarks[side[key]])
                ]
                draw_position_gate_overlay(frame, missing)
                writer.write(frame)
                cv2.imshow("Crunch Counter", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            shoulder_px = landmark_to_pixel_array(landmarks[side["shoulder"]], frame_width, frame_height)
            hip_px = landmark_to_pixel_array(landmarks[side["hip"]], frame_width, frame_height)
            knee_px = landmark_to_pixel_array(landmarks[side["knee"]], frame_width, frame_height)
            ankle_px = landmark_to_pixel_array(landmarks[side["ankle"]], frame_width, frame_height)

            raw_points = {"shoulder": shoulder_px, "hip": hip_px, "knee": knee_px, "ankle": ankle_px}
            smoothed_landmarks = smooth_landmark_points(smoothed_landmarks, raw_points, LANDMARK_SMOOTHING_ALPHA)
            shoulder_px_smooth = smoothed_landmarks["shoulder"]
            hip_px_smooth = smoothed_landmarks["hip"]
            knee_px_smooth = smoothed_landmarks["knee"]
            ankle_px_smooth = smoothed_landmarks["ankle"]

            hip_angle = calculate_angle(shoulder_px_smooth, hip_px_smooth, knee_px_smooth)
            knee_angle = calculate_angle(hip_px_smooth, knee_px_smooth, ankle_px_smooth)
            if hip_angle is None or knee_angle is None:
                writer.write(frame)
                cv2.imshow("Crunch Counter", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            smoothed_hip_angle = ema_smooth_angle(smoothed_hip_angle, hip_angle, ANGLE_SMOOTHING_ALPHA)
            smoothed_knee_angle = ema_smooth_angle(smoothed_knee_angle, knee_angle, ANGLE_SMOOTHING_ALPHA)
            hip_angle = smoothed_hip_angle
            knee_angle = smoothed_knee_angle

            hip_angle = hip_median.update(hip_angle)
            knee_angle = knee_median.update(knee_angle)

            last_seen_hip_angle = hip_angle

            frames_since_track_acquired += 1

            display_hip_angle = round(hip_angle / ANGLE_DISPLAY_STEP) * ANGLE_DISPLAY_STEP
            display_knee_angle = round(knee_angle / ANGLE_DISPLAY_STEP) * ANGLE_DISPLAY_STEP

            if not hip_calibration.has_baseline:
                hip_calibration.baseline_down_angle = hip_angle
                hip_calibration.frames_seen_while_down = 1

            baseline_down_angle = hip_calibration.baseline_down_angle

            knee_message, knee_invalid = classify_knee_position(knee_angle)

            if knee_invalid != prev_knee_invalid:
                print(
                    f"[KNEE FLIP] t={frame_index/fps:.1f}s knee_invalid={knee_invalid} "
                    f"knee_angle={knee_angle:.1f} hip_angle={hip_angle:.1f} "
                    f"stage={stage} baseline={baseline_down_angle:.1f}"
                )
                prev_knee_invalid = knee_invalid

            hip_state, torso_message, torso_invalid = classify_hip_frame(hip_angle, baseline_down_angle)

            torso_invalid_effective = torso_invalid and not knee_invalid

            current_frame_invalid = torso_invalid_effective or knee_invalid

            if torso_invalid_effective and torso_message not in rep_error_reasons:
                rep_broken = True
                rep_error_reasons.append(torso_message)
            if knee_invalid and knee_message not in rep_error_reasons:
                rep_broken = True
                rep_error_reasons.append(knee_message)

            if stage == "down":
                hip_calibration.observe_down_frame(hip_angle, torso_invalid or knee_invalid)
                baseline_down_angle = hip_calibration.baseline_down_angle

                # ── SUB-THRESHOLD DIP CHECK ──────────────────────────────
                dip_depth = baseline_down_angle - hip_angle
                if not dip_active and not rise_active and dip_depth >= MIN_ATTEMPT_DIP_DEG:
                    dip_active = True
                    dip_min_hip_angle = hip_angle
                    dip_saw_knee_invalid = knee_invalid
                    print(
                        f"[DIP START] hip={hip_angle:.1f} baseline={baseline_down_angle:.1f} "
                        f"depth={dip_depth:.1f} knee_invalid_now={knee_invalid}"
                    )
                elif dip_active:
                    dip_min_hip_angle = min(dip_min_hip_angle, hip_angle)
                    dip_saw_knee_invalid = dip_saw_knee_invalid or knee_invalid
                    returned_to_baseline = hip_angle >= (
                        baseline_down_angle - effective_down_return_tolerance
                    )
                    if returned_to_baseline:
                        dip_rom = baseline_down_angle - dip_min_hip_angle
                        fired = dip_rom < MIN_VALID_ROM_DEG and dip_saw_knee_invalid
                        print(
                            f"[DIP END] hip_now={hip_angle:.1f} min_hip={dip_min_hip_angle:.1f} "
                            f"dip_rom={dip_rom:.1f} knee_invalid_seen={dip_saw_knee_invalid} "
                            f"-> {'FLAGGED INVALID' if fired else 'NOT flagged (rom>=8 or knee ok)'}"
                        )
                        if fired:
                            invalid_count += 1
                            last_rep_quality = "BAD"
                            last_rep_detail = (
                                "Knees too straight - bend your knees more "
                                f"(movement only ~{dip_rom:.1f} deg - too small to "
                                "register as a full rep, but bad knee form was seen)"
                            )
                        dip_active = False
                        dip_min_hip_angle = None
                        dip_saw_knee_invalid = False

                # ── RISE EPISODE CHECK (mirror of dip) ───────────────────
                # Ends only after settling near baseline for dwell frames.
                # Crossing baseline while descending into a curl must NOT
                # end the rise — UP clears it without counting.
                rise_amount = hip_angle - baseline_down_angle
                if not rise_active:
                    if hip_angle <= (baseline_down_angle - MIN_ATTEMPT_DIP_DEG):
                        rise_rearm = True
                if (
                    not rise_active
                    and not dip_active
                    and rise_rearm
                    and rise_amount >= MIN_ATTEMPT_DIP_DEG
                ):
                    rise_active = True
                    rise_rearm = False
                    rise_max_hip_angle = hip_angle
                    rise_saw_knee_invalid = knee_invalid
                    rise_settle_frames = 0
                    print(
                        f"[RISE START] hip={hip_angle:.1f} baseline={baseline_down_angle:.1f} "
                        f"rise={rise_amount:.1f} knee_invalid_now={knee_invalid}"
                    )
                elif rise_active:
                    rise_max_hip_angle = max(rise_max_hip_angle, hip_angle)
                    rise_saw_knee_invalid = rise_saw_knee_invalid or knee_invalid
                    in_up_approach = hip_angle <= (
                        baseline_down_angle - MIN_VALID_ROM_DEG
                    )
                    near_baseline = abs(hip_angle - baseline_down_angle) <= (
                        effective_down_return_tolerance
                    )
                    if in_up_approach:
                        rise_settle_frames = 0
                    elif near_baseline:
                        rise_settle_frames += 1
                    else:
                        rise_settle_frames = 0

                    if rise_settle_frames >= min_stage_dwell_frames:
                        rise_span = rise_max_hip_angle - baseline_down_angle
                        fired = (
                            rise_saw_knee_invalid
                            and rise_span >= MIN_VALID_ROM_DEG
                        )
                        print(
                            f"[RISE END] hip_now={hip_angle:.1f} max_hip={rise_max_hip_angle:.1f} "
                            f"rise_span={rise_span:.1f} knee_invalid_seen={rise_saw_knee_invalid} "
                            f"settle={rise_settle_frames} "
                            f"-> {'FLAGGED INVALID' if fired else 'NOT flagged (span<8 or knee ok)'}"
                        )
                        if fired:
                            invalid_count += 1
                            last_rep_quality = "BAD"
                            last_rep_detail = (
                                "Knees too straight - bend your knees more "
                                f"(hip opened ~{rise_span:.1f} deg above rest with bad knee form)"
                            )
                        rise_active = False
                        rise_max_hip_angle = None
                        rise_saw_knee_invalid = False
                        rise_settle_frames = 0
                        # Stay disarmed until hip drops below baseline.
                        rise_rearm = False

            transitions_ready = (
                frames_since_track_acquired >= MIN_FRAMES_BEFORE_TRANSITIONS
                and hip_median.is_ready
                and frames_in_current_stage >= min_stage_dwell_frames
            )

            if transitions_ready:
                if stage == "down":
                    raw_next = "up" if hip_angle <= (baseline_down_angle - MIN_VALID_ROM_DEG) else None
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
                elif not up_has_recovered:
                    if hip_angle < min_hip_angle_this_rep:
                        min_hip_angle_this_rep = hip_angle
                        up_recover_peak = hip_angle
                    else:
                        up_recover_peak = max(up_recover_peak, hip_angle)
                        if (up_recover_peak - min_hip_angle_this_rep) >= MIN_VALID_ROM_DEG:
                            # Ascent confirms valley end. Score immediately only when
                            # form is broken (earlier invalid). Form-OK keeps min so
                            # full DOWN still sees true ROM (abs6-safe).
                            if rep_broken:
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
                                    update_target=False,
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
                                rep_broken = False
                                rep_error_reasons = []
                            else:
                                print(
                                    f"[mid-UP ascent hold] rom="
                                    f"{baseline_down_angle - min_hip_angle_this_rep:.1f} "
                                    f"min_hip={min_hip_angle_this_rep:.1f} form_ok — DOWN/EOF will score"
                                )
                            up_has_recovered = True
                            up_recover_peak = max(up_recover_peak, hip_angle)
                else:
                    up_recover_peak = max(up_recover_peak, hip_angle)
                    if hip_angle <= (up_recover_peak - MIN_VALID_ROM_DEG):
                        # Redip starts a new valley; prior form-OK min is abandoned
                        # for mid-UP (DOWN only sees this new valley if no further split).
                        min_hip_angle_this_rep = hip_angle
                        up_recover_peak = hip_angle
                        up_has_recovered = False
                        up_scored_valley = False
                        rep_broken = False
                        rep_error_reasons = []
                        if torso_invalid_effective and torso_message not in rep_error_reasons:
                            rep_broken = True
                            rep_error_reasons.append(torso_message)
                        if knee_invalid and knee_message not in rep_error_reasons:
                            rep_broken = True
                            rep_error_reasons.append(knee_message)

            target_stage = "up" if stage == "down" else "down"

            if transitions_ready:
                stage_vote_window.append(1 if raw_next == target_stage else 0)
            else:
                stage_vote_window.clear()

            if transitions_ready and sum(stage_vote_window) >= STAGE_CONFIRM_FRAMES:
                if target_stage == "up":
                    # Clear open rise without counting — curl quality is
                    # decided solely by REAL REP + rep_broken.
                    stage = "up"
                    reached_up = True
                    min_hip_angle_this_rep = hip_angle
                    up_recover_peak = hip_angle
                    up_has_recovered = False
                    up_scored_valley = False
                    frames_in_current_stage = 0
                    dip_active = False
                    dip_min_hip_angle = None
                    dip_saw_knee_invalid = False
                    rise_active = False
                    rise_max_hip_angle = None
                    rise_saw_knee_invalid = False
                    rise_settle_frames = 0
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
                    frames_in_current_stage = 0
                stage_vote_window.clear()

            frames_in_current_stage += 1

            shallow_while_up = False
            if stage == "up" and hip_calibration.target_rom is not None and min_hip_angle_this_rep is not None:
                current_rom = baseline_down_angle - min_hip_angle_this_rep
                shallow_while_up = current_rom < hip_calibration.target_rom * PARTIAL_REP_RATIO

            warning = shallow_while_up or is_knee_warning(knee_angle)

            pristine_frame_for_freeze = frame.copy()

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

            writer.write(frame)
            cv2.imshow("Crunch Counter", frame)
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
    if dip_active and dip_min_hip_angle is not None:
        dip_rom = hip_calibration.baseline_down_angle - dip_min_hip_angle
        fired = dip_rom < MIN_VALID_ROM_DEG and dip_saw_knee_invalid
        print(
            f"[DIP EOF FLUSH] min_hip={dip_min_hip_angle:.1f} "
            f"dip_rom={dip_rom:.1f} knee_invalid_seen={dip_saw_knee_invalid} -> "
            f"{'FLAGGED INVALID' if fired else 'NOT flagged (rom>=8 or knee ok)'}"
        )
        if fired:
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
    if rise_active and rise_max_hip_angle is not None:
        rise_span = rise_max_hip_angle - hip_calibration.baseline_down_angle
        print(
            f"[RISE EOF] max_hip={rise_max_hip_angle:.1f} "
            f"rise_span={rise_span:.1f} knee_invalid_seen={rise_saw_knee_invalid} -> "
            f"NOT counted (EOF rise flush disabled)"
        )

    # ── MAIN REP END-OF-STREAM FLUSH ─────────────────────────────────────
    # Always flush a reached_up attempt: entering UP already required
    # >= MIN_VALID_ROM_DEG from baseline. Recovery-fraction gating was
    # discarding real end-of-video curls (e.g. abs3).
    if reached_up and min_hip_angle_this_rep is not None and last_seen_hip_angle is not None:
        baseline_down_angle = hip_calibration.baseline_down_angle
        recovered_amount = last_seen_hip_angle - min_hip_angle_this_rep
        recovery_threshold = EOF_FLUSH_MIN_RECOVERY_FRACTION * (
            baseline_down_angle - min_hip_angle_this_rep
        )
        if up_scored_valley:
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
            writer.write(freeze)

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print(
        f"End-of-video state: stage={stage}, reached_up={reached_up}, "
        f"min_hip_angle_this_rep={min_hip_angle_this_rep}, "
        f"last_seen_hip_angle={last_seen_hip_angle}, "
        f"baseline={hip_calibration.baseline_down_angle:.1f}, "
        f"return_threshold={hip_calibration.baseline_down_angle - effective_down_return_tolerance:.1f}"
    )
    print(f"Processed video saved to: {output_path}")
    print(f"Valid repetitions: {valid_count}")
    print(f"Invalid repetitions: {invalid_count}")
    if hip_calibration.has_baseline:
        print(f"Final baseline (down) hip angle: {hip_calibration.baseline_down_angle:.1f} deg")
        if hip_calibration.target_rom is not None:
            print(f"Calibrated target ROM: {hip_calibration.target_rom:.1f} deg")
    print(f"=== INPUT VIDEO:  {video_path}")
    print(f"=== OUTPUT VIDEO: {output_path}")
if __name__ == "__main__":
    main()