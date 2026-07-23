"""
Side-view push-up counter using MediaPipe PoseLandmarker.
Works on video files AND live webcam (both modes save a processed video).
- Automatic visible-side selection
- Elbow-angle repetition counting
- Hip-angle validation
- Hip sagging/piking detection
- Invalid-form persistence
- First-repetition invalid evidence preservation
- Hand-placement checks (top wrist-to-shoulder, planted-wrist movement)
- Video/webcam input and processed-video output
Added UI (bicep_curl_webcam.py style) — presentation layer only, no
detection math changed:
- Position gate: no skeleton is drawn until shoulder, elbow, wrist, hip,
knee, and ankle are all visible for the selected side. Otherwise a
darkened "position yourself" overlay is shown with the missing joints.
- Knee is now included in the drawn skeleton (hip-knee-ankle), matching
the landmark set already defined in LEFT_SIDE / RIGHT_SIDE.
- Dynamic skeleton color: blue (ready / not yet active), green (good
form), yellow (a purely cosmetic "approaching threshold" warning band
that never changes rep validity or counts), red (sustained invalid
form) — mirrors bicep_curl_webcam.py's blue/green/yellow/red states.
- Top-left title pill and a 3-row bottom status bar (live state / valid
& invalid counts + last-rep result / tip) replace the old fixed panel
and all the loose debug text that used to float on the raw frame.
- Webcam frames are mirrored for a natural selfie-view; video files are
left in their original orientation.
""" 
import argparse
import math
import os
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
PUSH_UPS_IMAGES_DIR = os.path.join(_SCRIPTS_ROOT, "images", "push_ups")
PUSH_UPS_TEST_IMAGES = os.path.join(PUSH_UPS_IMAGES_DIR, "test_images")
PUSH_UPS_PROCESSED_IMAGES = os.path.join(PUSH_UPS_IMAGES_DIR, "processed_images")
PUSH_UPS_VIDEOS_DIR = os.path.join(_SCRIPTS_ROOT, "videos", "push_ups")
PUSH_UPS_TEST_VIDEOS = os.path.join(PUSH_UPS_VIDEOS_DIR, "test_videos")
PUSH_UPS_PROCESSED_VIDEOS = os.path.join(
    PUSH_UPS_VIDEOS_DIR, "processed_videos"
)
def ensure_directories():
    for directory in [
        MODELS_DIR,
        PUSH_UPS_TEST_IMAGES,
        PUSH_UPS_PROCESSED_IMAGES,
        PUSH_UPS_TEST_VIDEOS,
        PUSH_UPS_PROCESSED_VIDEOS,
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
SMOOTHING_WINDOW = 3
# Rep phase thresholds
ELBOW_ARM_THRESHOLD = 158
ELBOW_DOWN_THRESHOLD = 125
ELBOW_RETURN_THRESHOLD = 155
# Body-line validation
HIP_ANGLE_MIN = 160
HIP_ANGLE_MAX = 180
# Hip-deviation hysteresis for active repetitions. The error starts only
# after crossing ENTER and clears only after returning below EXIT. This avoids
# red/green flicker when the landmark estimate sits close to one threshold.
HIP_INVALID_ENTER_THRESHOLD = 0.060
HIP_INVALID_EXIT_THRESHOLD = 0.045
# Before descent begins, only a clearly severe and sustained body-line error
# may invalidate the repetition. Small top-position landmark shifts are ignored.
TOP_HIP_SEVERE_THRESHOLD = 0.095
TOP_HIP_ANGLE_MIN = 150
TOP_HIP_ANGLE_MAX = 185
TOP_BODY_INVALID_MIN_FRAMES = 5
# Normal hip validation begins after genuine downward movement has started.
HIP_ACTIVE_START_ANGLE = 150
# Kept as the cosmetic warning reference only.
HIP_INVALID_THRESHOLD = HIP_INVALID_ENTER_THRESHOLD
# Invalid form persistence
INVALID_FORM_MIN_FRAMES = 5
# A confirmed hip error is latched for the remainder of the repetition.
# Brief valid/noisy landmark frames reduce evidence gradually instead of
# erasing all accumulated hip evidence immediately.
HIP_VALID_TOLERANCE_FRAMES = 2
# Preserve invalid evidence before the repetition becomes armed.
PRE_ARM_HISTORY_FRAMES = 8
POSITION_STABLE_FRAMES = 6
POSITION_LOST_RESET_FRAMES = 8
TOP_READY_MIN_FRAMES = 5
BOTTOM_CONFIRM_FRAMES = 3
RETURN_CONFIRM_FRAMES = 3
MIN_REP_FRAMES = 10
MIN_ELBOW_RANGE = 25.0
BODY_HORIZONTAL_RATIO_MIN = 0.62
WRIST_SHOULDER_HORIZONTAL_MAX = 0.95
WRIST_ABOVE_SHOULDER_TOLERANCE = 0.35
# Hand-placement persistence.
# A hand error must remain for this many frames before invalidating the rep.
HAND_INVALID_MIN_FRAMES = 5
# Top-position wrist-to-shoulder thresholds, normalized by torso length.
# Small forward/backward differences are accepted.
# A slightly negative wrist offset is normal in this camera angle, so the
# backward limit is intentionally less strict to avoid false invalid reps.
TOP_HAND_FORWARD_MAX = 0.40
TOP_HAND_BACKWARD_MAX = -0.30
# During an active repetition, validate hand placement by tracking the planted
# wrist relative to its stable top-position location. This avoids treating
# normal elbow travel or hip piking as hand movement. Displacement is normalized
# by the top-position shoulder-to-hip torso length.
PLANTED_WRIST_FORWARD_MAX = 0.20
PLANTED_WRIST_BACKWARD_MAX = -0.20
PLANTED_WRIST_BASELINE_WINDOW = 6
PLANTED_WRIST_BASELINE_MIN_FRAMES = 4
# Hand placement at the top is checked only while the arm is nearly extended.
TOP_HAND_CHECK_MIN_ANGLE = 155
# Forearm placement is checked only inside the true bottom portion of a rep.
# The previous <=130-degree condition also covered much of descent/ascent and
# could treat normal forearm rotation as incorrect hand placement.
MOVING_HAND_CHECK_MIN_ANGLE = 65
MOVING_HAND_CHECK_MAX_ANGLE = 105
# Webcam-only hip evidence score. Strong agreement (angle + deviation) adds
# two points; a single noisy metric adds one. Video-file logic is unchanged.
HIP_WEBCAM_INVALID_CONFIRM_SCORE = 8
VISIBILITY_THRESHOLD = 0.50
SIDE_SWITCH_MARGIN = 0.10
SIDE_LOCK_MIN_SCORE = 2.60
# ── Cosmetic "approaching threshold" warning band ──────────────────────────
# These ratios are used ONLY to color the skeleton yellow when a metric is
# getting close to (but has not crossed) its existing invalid threshold.
# They never feed into hip_deviation_invalid / hand_invalid
# decisions, into rep_broken, or into valid_count / invalid_count.
HIP_WARNING_RATIO = 0.70
TOP_HAND_WARNING_RATIO = 0.75
PLANTED_WRIST_WARNING_RATIO = 0.75
# ── Colors (BGR) ─────────────────────────────────────────────────────────────
COLOR_GOOD = (60, 200, 60)
COLOR_WARN = (30, 180, 220)
COLOR_BAD = (60, 60, 220)
COLOR_INFO = (220, 220, 220)
COLOR_TEXT = (255, 255, 255)
COLOR_TEXT_SHADOW = (0, 0, 0)
# Skeleton state colors — identical values to bicep_curl_webcam.py
SKL_BLUE = (255, 140, 30)     # ready / not active
SKL_GREEN = (40, 210, 60)     # good form
SKL_YELLOW = (0, 215, 255)    # warning (cosmetic only)
SKL_RED = (40, 40, 220)       # sustained invalid form
LANDMARK_LABELS = {
    "shoulder": "Shoulder",
    "elbow": "Elbow",
    "wrist": "Wrist",
    "hip": "Hip",
    "knee": "Knee",
    "ankle": "Ankle",
}
# ── Pose detector ─────────────────────────────────────────────────────────────
class PoseDetector:
    def __init__(
        self,
        detection_confidence=0.7,
        tracking_confidence=0.7,
    ):
        self.results = None
        self.lm_list = []
        self._last_timestamp_ms = 0
        self.selected_side = None
        if not os.path.exists(MODEL_FILE):
            raise FileNotFoundError(
                f"Pose model file not found: {MODEL_FILE}"
            )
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

    def find_pose(self, image):
        """
        Runs pose detection and updates self.results / self.selected_side.
        Drawing is handled entirely outside this method now, so the skeleton
        can be colored according to the current form/gate state instead of
        always being drawn the instant a side is selected.
        """
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=image_rgb,
        )
        timestamp_ms = int(time.time() * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        self.results = self.pose.detect_for_video(
            mp_image,
            timestamp_ms,
        )
        if self.results and self.results.pose_landmarks:
            landmarks = self.results.pose_landmarks[0]
            self.selected_side = self.select_side(landmarks)
        else:
            self.selected_side = None
        return image

    def find_position(self, image):
        self.lm_list = []
        if self.results and self.results.pose_landmarks:
            height, width = image.shape[:2]
            for landmark_id, landmark in enumerate(
                self.results.pose_landmarks[0]
            ):
                cx = int(landmark.x * width)
                cy = int(landmark.y * height)
                self.lm_list.append(
                    [
                        landmark_id,
                        cx,
                        cy,
                        landmark.visibility,
                    ]
                )
        return self.lm_list

    def find_angle(self, image, p1, p2, p3, draw=True):
        x1, y1 = self.lm_list[p1][1:3]
        x2, y2 = self.lm_list[p2][1:3]
        x3, y3 = self.lm_list[p3][1:3]
        angle = math.degrees(
            math.atan2(y3 - y2, x3 - x2)
            - math.atan2(y1 - y2, x1 - x2)
        )
        if angle < 0:
            angle += 360
        if angle > 180:
            angle = 360 - angle
        if draw:
            cv2.line(
                image,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                3,
            )
            cv2.line(
                image,
                (x3, y3),
                (x2, y2),
                (255, 255, 255),
                3,
            )

            for point in [(x1, y1), (x2, y2), (x3, y3)]:
                cv2.circle(
                    image,
                    point,
                    8,
                    (0, 0, 255),
                    cv2.FILLED,
                )
            cv2.putText(
                image,
                str(int(angle)),
                (x2 - 40, y2 + 40),
                cv2.FONT_HERSHEY_PLAIN,
                2,
                (0, 0, 255),
                2,
            )
        return angle

    def find_hip_deviation(
        self,
        shoulder_id,
        hip_id,
        ankle_id,
    ):
        sx, sy = self.lm_list[shoulder_id][1:3]
        hx, hy = self.lm_list[hip_id][1:3]
        ax, ay = self.lm_list[ankle_id][1:3]

        body_x = ax - sx
        body_y = ay - sy
        hip_x = hx - sx
        hip_y = hy - sy
        body_length_squared = (
            body_x * body_x + body_y * body_y
        )
        if body_length_squared < 1e-6:
            return 0.0
        cross_product = body_x * hip_y - body_y * hip_x
        return cross_product / body_length_squared

    def select_side(self, landmarks):
        left_score = self.side_quality_score(
            landmarks,
            LEFT_SIDE,
        )
        right_score = self.side_quality_score(
            landmarks,
            RIGHT_SIDE,
        )
        if self.selected_side is not None:
            current_score = self.side_quality_score(
                landmarks,
                self.selected_side,
            )
            other_side = (
                RIGHT_SIDE
                if self.selected_side["name"] == "LEFT"
                else LEFT_SIDE
            )
            other_score = self.side_quality_score(
                landmarks,
                other_side,
            )

            if (
                other_score > current_score + SIDE_SWITCH_MARGIN
                and other_score >= SIDE_LOCK_MIN_SCORE
            ):
                return other_side
            if current_score >= SIDE_LOCK_MIN_SCORE:
                return self.selected_side
        if (
            left_score >= right_score
            and left_score >= SIDE_LOCK_MIN_SCORE
        ):
            return LEFT_SIDE

        if (
            right_score > left_score
            and right_score >= SIDE_LOCK_MIN_SCORE
        ):
            return RIGHT_SIDE

        return (
            LEFT_SIDE
            if left_score >= right_score
            else RIGHT_SIDE
        )
    def side_quality_score(self, landmarks, side):
        landmark_ids = [
            side["shoulder"],
            side["elbow"],
            side["wrist"],
            side["hip"],
            side["ankle"],
        ]
        score = 0.0
        for landmark_id in landmark_ids:
            if landmark_id < len(landmarks):
                visibility = landmarks[landmark_id].visibility
                score += max(0.0, min(1.0, visibility))
        shoulder = landmarks[side["shoulder"]]
        elbow = landmarks[side["elbow"]]
        wrist = landmarks[side["wrist"]]
        hip = landmarks[side["hip"]]
        ankle = landmarks[side["ankle"]]
        arm_length = (
            self.distance_xy(shoulder, elbow)
            + self.distance_xy(elbow, wrist)
        )
        body_length = (
            self.distance_xy(shoulder, hip)
            + self.distance_xy(hip, ankle)
        )
        if arm_length > 0.08:
            score += 0.5
        if body_length > 0.25:
            score += 0.5
        return score
    @staticmethod
    def distance_xy(point_a, point_b):
        return math.sqrt(
            (point_a.x - point_b.x) ** 2
            + (point_a.y - point_b.y) ** 2
        )
# ── Helpers (unchanged detection math) ──────────────────────────────────────
def get_smoothed(buffer, new_value):
    buffer.append(new_value)
    return sum(buffer) / len(buffer)

def point_distance(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)

def get_forward_sign(shoulder_x, ankle_x):
    """
    Returns the image-x direction that represents 'forward' for the person.

    If the feet are to the right of the shoulder, the head/front direction
    is toward the left. If the feet are to the left, forward is toward right.
    """
    return -1.0 if ankle_x >= shoulder_x else 1.0

def classify_hip_position(
    hip_deviation,
    shoulder_x,
    ankle_x,
):
    corrected_deviation = (
        hip_deviation
        if ankle_x >= shoulder_x
        else -hip_deviation
    )
    if abs(corrected_deviation) < HIP_INVALID_THRESHOLD:
        return "Good Form", False
    if corrected_deviation < 0:
        return "Hips Piking", True
    return "Hips Sagging", True

def classify_top_hand_position(
    shoulder_x,
    shoulder_y,
    wrist_x,
    wrist_y,
    hip_x,
    hip_y,
    ankle_x,
):
    """
    Checks hand placement at the upper/start position.
    Positive normalized offset means the wrist is forward of the shoulder.
    Negative normalized offset means the wrist is behind the shoulder.
    """
    torso_length = point_distance(
        shoulder_x,
        shoulder_y,
        hip_x,
        hip_y,
    )

    if torso_length < 1.0:
        return "Good Form", False, 0.0

    forward_sign = get_forward_sign(
        shoulder_x,
        ankle_x,
    )
    forward_offset = (
        (wrist_x - shoulder_x) * forward_sign
    ) / torso_length
    if forward_offset > TOP_HAND_FORWARD_MAX:
        return "Hands Too Forward", True, forward_offset
    if forward_offset < TOP_HAND_BACKWARD_MAX:
        return "Hands Too Backward", True, forward_offset
    return "Good Form", False, forward_offset

def classify_planted_hand_movement(
    wrist_x,
    wrist_y,
    baseline_wrist_x,
    baseline_wrist_y,
    baseline_torso_length,
    baseline_forward_sign,
):
    """
    Checks whether the planted wrist actually moved from its stable top
    position. Elbow movement is intentionally excluded because normal elbow
    travel and hip piking can change forearm tilt without moving the hand.
    """
    if baseline_torso_length < 1.0:
        return "Good Form", False, 0.0

    forward_displacement = (
        (wrist_x - baseline_wrist_x) * baseline_forward_sign
    ) / baseline_torso_length

    if forward_displacement > PLANTED_WRIST_FORWARD_MAX:
        return "Hands Too Forward", True, forward_displacement

    if forward_displacement < PLANTED_WRIST_BACKWARD_MAX:
        return "Hands Too Backward", True, forward_displacement

    return "Good Form", False, forward_displacement


def check_pushup_position_gate(lm_list, side):
    """
    Returns (gate_ok, missing_labels).

    Requires shoulder, elbow, wrist, hip, knee, and ankle of the selected
    side to all be visible above VISIBILITY_THRESHOLD. This only gates
    whether the skeleton/analysis is drawn — it does not change select_side,
    side_quality_score, or any rep-counting logic.
    """
    missing = []
    for key in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        idx = side[key]
        visibility = lm_list[idx][3] if idx < len(lm_list) else 0.0
        if visibility <= VISIBILITY_THRESHOLD:
            missing.append(f'{side["name"].title()} {LANDMARK_LABELS[key]}')
    return len(missing) == 0, missing

def check_pushup_posture_gate(lm_list, side):
    """Confirm an approximately horizontal side-view push-up posture."""
    shoulder = side["shoulder"]
    wrist = side["wrist"]
    hip = side["hip"]
    ankle = side["ankle"]
    sx, sy = lm_list[shoulder][1:3]
    wx, wy = lm_list[wrist][1:3]
    hx, hy = lm_list[hip][1:3]
    ax, ay = lm_list[ankle][1:3]
    body_length = math.hypot(ax - sx, ay - sy)
    torso_length = math.hypot(hx - sx, hy - sy)
    if body_length < 1.0 or torso_length < 1.0:
        return False, "Body not fully visible"
    if abs(ax - sx) / body_length < BODY_HORIZONTAL_RATIO_MIN:
        return False, "Move into a horizontal push-up position"
    if abs(wx - sx) / torso_length > WRIST_SHOULDER_HORIZONTAL_MAX:
        return False, "Place your hands closer under your shoulders"
    if wy < sy - torso_length * WRIST_ABOVE_SHOULDER_TOLERANCE:
        return False, "Place your hands on the floor"
    return True, ""


def get_pushup_tip(status_text, gate_ok):
    if not gate_ok:
        return "Get side-on to the camera so your whole body is visible."
    tips = {
        "Hips Sagging": "Engage your core to stop your hips from dropping.",
        "Hips Piking": "Lower your hips for a straight line from shoulders to ankles.",
        "Hands Too Forward": "Move your hands back, closer under your shoulders.",
        "Hands Too Backward": "Move your hands forward, closer under your shoulders.",
    }
    return tips.get(status_text, "Keep a straight line from shoulders to ankles.")


def get_pushup_skeleton_color(
    form_armed,
    current_form_invalid,
    is_warning,
    last_rep_quality,
    last_rep_time,
    direction,
    elbow_angle,
):
    """
    Blue  - waiting at the fully extended start position
    Green - repetition is moving with no confirmed invalid form
    Red   - confirmed invalid form

    The warning and last-repetition arguments are intentionally retained so
    the rest of the UI and detection code remain unchanged. They no longer
    override the current skeleton state.
    """
    if current_form_invalid:
        return SKL_RED

    at_start_position = (
        not form_armed
        or (direction == 0 and elbow_angle >= ELBOW_ARM_THRESHOLD)
    )
    if at_start_position:
        return SKL_BLUE

    return SKL_GREEN


# ── UI drawing helpers (bicep_curl_webcam.py style) ─────────────────────────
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

def wrap_text_to_width(text, max_width, scale, thick):
    if not text:
        return []
    text = str(text).strip()
    if max_width <= 0:
        return [text]
    words = text.split()
    lines = []
    cur = ""
    for word in words:
        cand = word if not cur else cur + " " + word
        if cv2.getTextSize(cand, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] <= max_width:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            if cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] > max_width:
                lines.append(fit_text_to_width(word, max_width, scale, thick))
                cur = ""
            else:
                cur = word
    if cur:
        lines.append(cur)
    return lines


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
    return w, h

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
        instruction = "Turn side-on to the camera so your whole body is visible."
    else:
        instruction = "Step into the frame so the camera can see you."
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
    pulse = int(abs(math.sin(time.time() * 2.5)) * 3) + 1
    cv2.rectangle(image, (pulse, pulse), (iw - pulse, ih - pulse), COLOR_WARN, pulse + 1, cv2.LINE_AA)

def draw_pushup_skeleton(image, lm_list, side, color):
    """
    Draws shoulder-elbow-wrist and shoulder-hip-knee-ankle, colored by the
    current form state. Knee is included (it previously was not drawn).
    """
    ih, iw = image.shape[:2]
    S = max(ih, iw) / 800.0
    line_thickness = max(3, int(5 * S))
    joint_radius = max(6, int(9 * S))
    elbow_radius = max(9, int(13 * S))
    outline = max(1, int(2 * S))
    points = {}
    for key in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        idx = side[key]
        _, x, y, visibility = lm_list[idx]
        points[key] = (x, y, visibility)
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

    # ── Row 1: live state ───────────────────────────────────────────────────
    (lw, _), _ = cv2.getTextSize(live_label, cv2.FONT_HERSHEY_SIMPLEX, scale_big, thick + 1)
    put_text(image, live_label, (iw // 2 - lw // 2, row1_y), scale_big, live_color, thick + 1)

    # ── Row 2: counters + last-rep result ───────────────────────────────────
    rep_parts = [
        (f"Valid: {valid_count}", SKL_GREEN),
        ("  |", COLOR_INFO),
        (f"  Invalid: {invalid_count}", SKL_RED),
    ]
    if last_rep_quality == "VALID":
        rep_parts.append(("   \u2713 Last Rep: GOOD", SKL_GREEN))
        if last_rep_detail:
            clipped = fit_text_to_width(
                f" \u2014 {last_rep_detail}", max(10, iw // 2 - int(200 * S)), scale_mid, thick,
            )
            rep_parts.append((clipped, COLOR_INFO))
    elif last_rep_quality == "BAD":
        rep_parts.append(("   \u2717 Last Rep: BAD", SKL_RED))
        if last_rep_detail:
            clipped = fit_text_to_width(
                f" \u2014 {last_rep_detail}", max(10, iw // 2 - int(200 * S)), scale_mid, thick,
            )
            rep_parts.append((clipped, COLOR_WARN))

    total_w = sum(_text_width(t, scale_mid, thick) for t, _ in rep_parts)
    rx = iw // 2 - total_w // 2
    for text, color in rep_parts:
        put_text(image, text, (rx, row2_y), scale_mid, color, thick)
        rx += _text_width(text, scale_mid, thick)
    # ── Row 3: tip ───────────────────────────────────────────────────────────
    prefix = "TIP:"
    prefix_w = _text_width(prefix, scale_small, thick)
    max_tip_w = iw - prefix_w - int(80 * S)
    tip_str = fit_text_to_width(tip_text, max_tip_w, scale_small, thick)
    total_tip_w = prefix_w + int(10 * S) + _text_width(tip_str, scale_small, thick)
    tx = iw // 2 - total_tip_w // 2
    put_text(image, prefix, (tx, row3_y), scale_small, SKL_GREEN, thick)
    put_text(image, tip_str, (tx + prefix_w + int(10 * S), row3_y), scale_small, COLOR_TEXT, thick)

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

    candidate = os.path.join(
        PUSH_UPS_TEST_VIDEOS,
        source,
    )
    if os.path.exists(candidate):
        return candidate

    candidate = os.path.join(
        PUSH_UPS_TEST_VIDEOS,
        os.path.basename(source),
    )
    if os.path.exists(candidate):
        return candidate
    return source

# ── Camera opening helpers ───────────────────────────────────────────────────
def _read_stable_camera_frame(cap, warmup_frames=12):
    """Read several frames so DroidCam has time to initialize its stream."""
    last_frame = None
    for _ in range(warmup_frames):
        success, frame = cap.read()
        if success and frame is not None and frame.size > 0:
            last_frame = frame
    return last_frame


def open_webcam_robust(camera_index):
    """
    Open a physical/virtual webcam without changing exercise-detection logic.

    DroidCam on Windows may produce black frames with one OpenCV backend or
    with an unsupported HD pixel format. Try common Windows backends and
    resolutions, then return the first stream that provides a usable frame.
    """
    attempts = []

    if os.name == "nt":
        attempts.extend([
            ("DirectShow", cv2.CAP_DSHOW),
            ("Media Foundation", cv2.CAP_MSMF),
        ])

    # CAP_ANY lets OpenCV select the platform default and works cross-platform.
    attempts.append(("Default", cv2.CAP_ANY))

    # Try HD first, then DroidCam's commonly supported VGA format, and lastly
    # leave the resolution untouched so the driver can choose its native mode.
    modes = [
        (1280, 720),
        (640, 480),
        (None, None),
    ]

    best_fallback = None

    for backend_name, backend in attempts:
        for requested_width, requested_height in modes:
            cap = cv2.VideoCapture(camera_index, backend)
            if not cap.isOpened():
                cap.release()
                continue

            # MJPG is commonly required by DroidCam for stable HD streaming.
            cap.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*"MJPG"),
            )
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

            # Keep the first valid stream as a fallback. Prefer a stream that
            # is not nearly black, because some DroidCam backend combinations
            # report successful reads while returning blank frames.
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
            "Check that DroidCam is connected and not being used by another app."
        )
        return cap, frame, backend_name

    return None, None, None


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Side-view push-up counter (video file or live webcam)"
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
    source = resolve_source(source_arg)
    source = resolve_video_path(source)
    is_webcam = isinstance(source, int)
    first_frame = None

    if is_webcam:
        cap, first_frame, camera_backend = open_webcam_robust(source)
        if cap is None or first_frame is None:
            print(
                f"Error: could not open webcam index {source}. "
                "Make sure DroidCam is connected and no other app is using it."
            )
            return

        # Use the real frame dimensions returned by DroidCam instead of relying
        # on requested capture properties, which may be silently rejected.
        frame_height, frame_width = first_frame.shape[:2]
        print(f"Using webcam backend: {camera_backend}")
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(
                f"Error: could not open source '{source_arg}'."
            )
            return

        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 1 or video_fps > 120:
        video_fps = 30.0

    if is_webcam:
        output_path = os.path.join(
            PUSH_UPS_PROCESSED_VIDEOS,
            "webcam_processed.mp4",
        )
    else:
        stem = os.path.splitext(
            os.path.basename(source)
        )[0]
        output_path = os.path.join(
            PUSH_UPS_PROCESSED_VIDEOS,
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

    window_title = "Push-Up Counter (Live)" if is_webcam else "Push-Up Counter"
    detector = PoseDetector()
    elbow_buffer = deque(maxlen=SMOOTHING_WINDOW)
    hip_buffer = deque(maxlen=SMOOTHING_WINDOW)
    hip_deviation_buffer = deque(
        maxlen=SMOOTHING_WINDOW
    )
    # These measurements represent different geometry and must not be mixed.
    top_hand_measure_buffer = deque(
        maxlen=SMOOTHING_WINDOW
    )
    planted_wrist_measure_buffer = deque(
        maxlen=SMOOTHING_WINDOW
    )
    top_wrist_x_buffer = deque(maxlen=PLANTED_WRIST_BASELINE_WINDOW)
    top_wrist_y_buffer = deque(maxlen=PLANTED_WRIST_BASELINE_WINDOW)
    top_wrist_torso_buffer = deque(maxlen=PLANTED_WRIST_BASELINE_WINDOW)
    top_wrist_forward_sign_buffer = deque(maxlen=PLANTED_WRIST_BASELINE_WINDOW)
    # Stores recent complete-form invalid results before rep arming.
    pre_arm_form_history = deque(
        maxlen=PRE_ARM_HISTORY_FRAMES
    )
    valid_count = 0
    invalid_count = 0
    direction = 0
    form_armed = False
    rep_broken = False
    invalid_form_frames = 0
    body_invalid_frames = 0
    hip_valid_frames = 0
    hip_error_confirmed = False
    hip_error_message = ""
    pending_hip_error_message = ""
    top_body_invalid_frames = 0
    hip_deviation_error_active = False
    hip_validation_active = False
    hand_forward_frames = 0
    hand_backward_frames = 0
    planted_wrist_baseline_x = 0.0
    planted_wrist_baseline_y = 0.0
    planted_wrist_baseline_torso = 0.0
    planted_wrist_forward_sign = 1.0
    planted_wrist_baseline_ready = False
    rep_error_reasons = []
    posture_stable_frames = 0
    posture_lost_frames = 0
    top_ready_frames = 0
    bottom_confirm_frames = 0
    return_confirm_frames = 0
    rep_frame_count = 0
    rep_start_elbow_angle = None
    rep_min_elbow_angle = 180.0
    rep_error_reason = ""

    previous_side_name = None
    previous_hand_check_phase = "NONE"

    # Display-only state (does not affect counting logic).
    last_rep_quality = None
    last_rep_detail = ""
    last_rep_time = 0.0

    try:
        while True:
            # Process the validated DroidCam frame first; subsequent iterations
            # continue reading normally. This avoids dropping the first good frame.
            if first_frame is not None:
                image = first_frame
                first_frame = None
                success = True
            else:
                success, image = cap.read()

            if not success or image is None or image.size == 0:
                print("Warning: failed to read a valid frame from the source.")
                break

            if is_webcam:
                image = cv2.flip(image, 1)

            # Some virtual-camera drivers can renegotiate resolution while
            # running. Keep writer input consistent without changing detection.
            if image.shape[1] != frame_width or image.shape[0] != frame_height:
                image = cv2.resize(image, (frame_width, frame_height))

            detector.find_pose(image)
            landmarks = detector.find_position(image)

            visibility_ok = False
            posture_raw_ok = False
            gate_ok = False
            missing_parts = []
            posture_reason = ""
            status_text = "No Person Detected"
            is_warning = False
            current_form_invalid = False

            if landmarks and detector.selected_side is not None:
                side = detector.selected_side
                visibility_ok, missing_parts = check_pushup_position_gate(
                    landmarks, side
                )
                if visibility_ok:
                    posture_raw_ok, posture_reason = check_pushup_posture_gate(
                        landmarks, side
                    )

            if visibility_ok and posture_raw_ok:
                posture_lost_frames = 0
                posture_stable_frames = min(
                    POSITION_STABLE_FRAMES, posture_stable_frames + 1
                )
            else:
                posture_stable_frames = 0
                posture_lost_frames += 1

            gate_ok = (
                visibility_ok and posture_raw_ok
                and posture_stable_frames >= POSITION_STABLE_FRAMES
            )

            if not gate_ok:
                if posture_lost_frames >= POSITION_LOST_RESET_FRAMES:
                    form_armed = False
                    direction = 0
                    rep_broken = False
                    invalid_form_frames = 0
                    body_invalid_frames = 0
                    hip_valid_frames = 0
                    hip_error_confirmed = False
                    hip_error_message = ""
                    pending_hip_error_message = ""
                    top_body_invalid_frames = 0
                    hip_deviation_error_active = False
                    hip_validation_active = False
                    hand_forward_frames = 0
                    hand_backward_frames = 0
                    planted_wrist_baseline_x = 0.0
                    planted_wrist_baseline_y = 0.0
                    planted_wrist_baseline_torso = 0.0
                    planted_wrist_forward_sign = 1.0
                    planted_wrist_baseline_ready = False
                    planted_wrist_measure_buffer.clear()
                    top_wrist_x_buffer.clear()
                    top_wrist_y_buffer.clear()
                    top_wrist_torso_buffer.clear()
                    top_wrist_forward_sign_buffer.clear()
                    rep_error_reasons.clear()
                    top_ready_frames = 0
                    bottom_confirm_frames = 0
                    return_confirm_frames = 0
                    rep_frame_count = 0
                    rep_start_elbow_angle = None
                    rep_min_elbow_angle = 180.0
                    rep_error_reason = ""
                    pre_arm_form_history.clear()
                has_any_person = bool(landmarks)
                display_missing = list(missing_parts)
                if visibility_ok and not posture_raw_ok:
                    display_missing = [posture_reason or "Push-up posture"]
                draw_position_gate_overlay(image, display_missing, has_any_person)
                live_label = "GET READY  →  Move into a side-view push-up position"
                live_color = COLOR_INFO
                tip_text = posture_reason or get_pushup_tip(status_text, gate_ok=False)
                draw_bottom_status_bar(
                    image, valid_count, invalid_count, live_label, live_color,
                    last_rep_quality, last_rep_detail, tip_text,
                )
                writer.write(image)
                cv2.imshow(window_title, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            side = detector.selected_side

            shoulder = side["shoulder"]
            elbow = side["elbow"]
            wrist = side["wrist"]
            hip = side["hip"]
            ankle = side["ankle"]

            current_side_name = side["name"]

            if (
                previous_side_name is not None
                and current_side_name
                != previous_side_name
            ):
                elbow_buffer.clear()
                hip_buffer.clear()
                hip_deviation_buffer.clear()
                top_hand_measure_buffer.clear()
                planted_wrist_measure_buffer.clear()
                top_wrist_x_buffer.clear()
                top_wrist_y_buffer.clear()
                top_wrist_torso_buffer.clear()
                top_wrist_forward_sign_buffer.clear()
                pre_arm_form_history.clear()
                form_armed = False
                direction = 0
                rep_broken = False
                invalid_form_frames = 0
                body_invalid_frames = 0
                hip_valid_frames = 0
                hip_error_confirmed = False
                hip_error_message = ""
                pending_hip_error_message = ""
                top_body_invalid_frames = 0
                hip_deviation_error_active = False
                hip_validation_active = False
                hand_forward_frames = 0
                hand_backward_frames = 0
                planted_wrist_baseline_x = 0.0
                planted_wrist_baseline_y = 0.0
                planted_wrist_baseline_torso = 0.0
                planted_wrist_forward_sign = 1.0
                planted_wrist_baseline_ready = False
                rep_error_reasons.clear()
                top_ready_frames = 0
                bottom_confirm_frames = 0
                return_confirm_frames = 0
                rep_frame_count = 0
                rep_start_elbow_angle = None
                rep_min_elbow_angle = 180.0
                rep_error_reason = ""
                previous_hand_check_phase = "NONE"

            previous_side_name = current_side_name

            raw_elbow_angle = detector.find_angle(
                image,
                shoulder,
                elbow,
                wrist,
                draw=False,
            )
            raw_hip_angle = detector.find_angle(
                image,
                shoulder,
                hip,
                ankle,
                draw=False,
            )
            raw_hip_deviation = (
                detector.find_hip_deviation(
                    shoulder,
                    hip,
                    ankle,
                )
            )
            elbow_angle = get_smoothed(
                elbow_buffer,
                raw_elbow_angle,
            )
            hip_angle = get_smoothed(
                hip_buffer,
                raw_hip_angle,
            )
            hip_deviation = get_smoothed(
                hip_deviation_buffer,
                raw_hip_deviation,
            )
            shoulder_x = landmarks[shoulder][1]
            shoulder_y = landmarks[shoulder][2]
            elbow_x = landmarks[elbow][1]
            elbow_y = landmarks[elbow][2]
            wrist_x = landmarks[wrist][1]
            wrist_y = landmarks[wrist][2]
            hip_x = landmarks[hip][1]
            hip_y = landmarks[hip][2]
            ankle_x = landmarks[ankle][1]
            corrected_deviation = (
                hip_deviation if ankle_x >= shoulder_x else -hip_deviation
            )
            absolute_hip_deviation = abs(corrected_deviation)

            # Stateful hysteresis for active-repetition hip deviation.
            if hip_deviation_error_active:
                if absolute_hip_deviation <= HIP_INVALID_EXIT_THRESHOLD:
                    hip_deviation_error_active = False
            elif absolute_hip_deviation >= HIP_INVALID_ENTER_THRESHOLD:
                hip_deviation_error_active = True

            if hip_deviation_error_active:
                body_status = (
                    "Hips Piking"
                    if corrected_deviation < 0
                    else "Hips Sagging"
                )
            else:
                body_status = "Good Form"

            hip_warning = (
                not hip_deviation_error_active
                and absolute_hip_deviation
                >= HIP_INVALID_ENTER_THRESHOLD * HIP_WARNING_RATIO
            )

            hip_angle_invalid = not (
                HIP_ANGLE_MIN <= hip_angle <= HIP_ANGLE_MAX
            )
            normal_body_invalid_now = (
                hip_deviation_error_active or hip_angle_invalid
            )

            # At the top, accept normal perspective and landmark variation.
            # Only a severe body-line error can enter pre-arm evidence.
            top_body_invalid_now = (
                absolute_hip_deviation >= TOP_HIP_SEVERE_THRESHOLD
                or not (TOP_HIP_ANGLE_MIN <= hip_angle <= TOP_HIP_ANGLE_MAX)
            )

            # A completed rep is accepted at ELBOW_RETURN_THRESHOLD, so the
            # same threshold must define readiness for the next rep. This removes
            # the 155-158 degree dead zone that could miss quick consecutive reps.
            at_top = elbow_angle >= ELBOW_RETURN_THRESHOLD
            if not form_armed and at_top and top_body_invalid_now:
                top_body_invalid_frames += 1
            elif not form_armed:
                top_body_invalid_frames = 0

            sustained_top_body_invalid = (
                top_body_invalid_frames >= TOP_BODY_INVALID_MIN_FRAMES
            )

            # Do not apply the normal hip threshold while the person is merely
            # holding/settling at the top. Activate it once descent is clear.
            if (
                form_armed
                and not hip_validation_active
                and elbow_angle <= HIP_ACTIVE_START_ANGLE
            ):
                hip_validation_active = True
                body_invalid_frames = 0
                hip_valid_frames = 0

            if form_armed and hip_validation_active:
                if normal_body_invalid_now:
                    # Preserve the original saved-video behavior. Webcam input
                    # uses weighted evidence so one noisy hip metric cannot
                    # immediately create a false piking/sagging error.
                    if is_webcam:
                        strong_hip_invalid = (
                            hip_deviation_error_active and hip_angle_invalid
                        )
                        body_invalid_frames += 2 if strong_hip_invalid else 1
                    else:
                        body_invalid_frames += 1
                    hip_valid_frames = 0

                    # Preserve the direction of the body-line error while
                    # evidence is accumulating. The confirmation frame can
                    # occasionally fall inside the hysteresis exit band, so
                    # using only body_status at confirmation could incorrectly
                    # save "Good Form" and lose the hip-piking message.
                    # Name piking/sagging only when the deviation itself has
                    # crossed the invalid threshold. A hip-angle-only error must
                    # not be labelled from a tiny, harmless deviation sign.
                    if hip_deviation_error_active:
                        if corrected_deviation < 0:
                            pending_hip_error_message = "Hips Piking"
                        else:
                            pending_hip_error_message = "Hips Sagging"
                    elif hip_angle_invalid:
                        pending_hip_error_message = "Body Line Misaligned"
                else:
                    # Brief valid landmark frames must not erase the evidence
                    # immediately. Evidence decays gradually, but a confirmed
                    # error remains latched until the repetition finishes.
                    hip_valid_frames += 1
                    if hip_valid_frames >= HIP_VALID_TOLERANCE_FRAMES:
                        body_invalid_frames = max(0, body_invalid_frames - 1)
                        hip_valid_frames = 0

                hip_confirmation_threshold = (
                    HIP_WEBCAM_INVALID_CONFIRM_SCORE
                    if is_webcam
                    else INVALID_FORM_MIN_FRAMES
                )
                if (
                    not hip_error_confirmed
                    and body_invalid_frames >= hip_confirmation_threshold
                ):
                    hip_error_confirmed = True
                    hip_error_message = (
                        pending_hip_error_message
                        or body_status
                        or "Body Line Misaligned"
                    )
            else:
                body_invalid_frames = 0
                hip_valid_frames = 0
                if not form_armed:
                    pending_hip_error_message = ""

            # Once confirmed, preserve the hip error until this repetition is
            # completed or the complete repetition state is reset.
            sustained_body_invalid = (
                form_armed
                and hip_validation_active
                and hip_error_confirmed
            )

            # ── Top-position hand placement validation ────────────────────
            # MediaPipe Pose exposes the wrist joint, not the palm's fixed floor
            # contact point. During descent, normal wrist flexion and landmark
            # drift can move wrist_x even when the hand has not slid. Therefore,
            # only the stable, nearly extended top position is allowed to
            # invalidate a repetition for Hands Too Forward/Backward.
            if elbow_angle >= TOP_HAND_CHECK_MIN_ANGLE:
                (
                    hand_status,
                    hand_invalid,
                    raw_hand_measure,
                ) = classify_top_hand_position(
                    shoulder_x,
                    shoulder_y,
                    wrist_x,
                    wrist_y,
                    hip_x,
                    hip_y,
                    ankle_x,
                )
                hand_check_phase = "TOP"
            else:
                hand_status = "Good Form"
                hand_invalid = False
                raw_hand_measure = 0.0
                hand_check_phase = "NONE"

            # Clear evidence when leaving or entering the top-position check.
            if hand_check_phase != previous_hand_check_phase:
                hand_forward_frames = 0
                hand_backward_frames = 0
                top_hand_measure_buffer.clear()
                planted_wrist_measure_buffer.clear()
            previous_hand_check_phase = hand_check_phase

            hand_warning = False
            if hand_check_phase == "TOP":
                hand_measure = get_smoothed(
                    top_hand_measure_buffer,
                    raw_hand_measure,
                )
                if hand_measure > TOP_HAND_FORWARD_MAX:
                    hand_status = "Hands Too Forward"
                    hand_invalid = True
                elif hand_measure < TOP_HAND_BACKWARD_MAX:
                    hand_status = "Hands Too Backward"
                    hand_invalid = True
                else:
                    hand_status = "Good Form"
                    hand_invalid = False
                    hand_warning = (
                        hand_measure > TOP_HAND_FORWARD_MAX * TOP_HAND_WARNING_RATIO
                        or hand_measure < TOP_HAND_BACKWARD_MAX * TOP_HAND_WARNING_RATIO
                    )
            else:
                hand_measure = 0.0
                hand_status = "Good Form"
                hand_invalid = False
            # Require consecutive invalid frames in the same phase.
            # Valid or unchecked frames immediately clear old hand evidence.
            if hand_status == "Hands Too Forward":
                hand_forward_frames += 1
                hand_backward_frames = 0
            elif hand_status == "Hands Too Backward":
                hand_backward_frames += 1
                hand_forward_frames = 0
            else:
                hand_forward_frames = 0
                hand_backward_frames = 0

            sustained_hand_invalid = (
                hand_check_phase == "TOP"
                and (
                    hand_forward_frames >= HAND_INVALID_MIN_FRAMES
                    or hand_backward_frames >= HAND_INVALID_MIN_FRAMES
                )
            )

            # Top-position body validation is used only before arming.
            # Once a repetition is armed, its confirmed pre-arm result has
            # already been transferred to rep_broken. Do not let the old top
            # state leak into the early descent before active hip validation.
            if not form_armed:
                phase_body_invalid = sustained_top_body_invalid
            elif hip_validation_active:
                phase_body_invalid = sustained_body_invalid
            else:
                phase_body_invalid = False
            current_form_invalid = (
                phase_body_invalid
                or sustained_hand_invalid
            )
            is_warning = (
                (not current_form_invalid)
                and (hip_warning or hand_warning)
            )
            # Build the live message from every independently confirmed error.
            live_error_reasons = []
            if hand_forward_frames >= HAND_INVALID_MIN_FRAMES:
                live_error_reasons.append("Hands Too Forward")
            elif hand_backward_frames >= HAND_INVALID_MIN_FRAMES:
                live_error_reasons.append("Hands Too Backward")
            if hip_error_confirmed and hip_error_message:
                live_error_reasons.append(hip_error_message)
            elif not form_armed and sustained_top_body_invalid:
                live_error_reasons.append(body_status)

            # Remove duplicates while preserving the intended UI order.
            live_error_reasons = list(dict.fromkeys(live_error_reasons))
            if live_error_reasons:
                status_text = " + ".join(live_error_reasons)
            else:
                status_text = body_status

            # Collect a stable wrist baseline while the person holds the fully
            # extended top position. This is frozen when the repetition arms.
            if not form_armed and at_top:
                current_torso_length = point_distance(
                    shoulder_x, shoulder_y, hip_x, hip_y
                )
                if current_torso_length >= 1.0:
                    top_wrist_x_buffer.append(float(wrist_x))
                    top_wrist_y_buffer.append(float(wrist_y))
                    top_wrist_torso_buffer.append(current_torso_length)
                    top_wrist_forward_sign_buffer.append(
                        get_forward_sign(shoulder_x, ankle_x)
                    )
            elif not form_armed:
                top_wrist_x_buffer.clear()
                top_wrist_y_buffer.clear()
                top_wrist_torso_buffer.clear()
                top_wrist_forward_sign_buffer.clear()

            # Collect only confirmed start-position errors. Normal active hip
            # invalidity is deliberately excluded from pre-arm history because
            # it already has its own persistence and is noisy at full extension.
            if not form_armed:
                if at_top:
                    top_ready_frames += 1
                    pre_arm_invalid = (
                        sustained_top_body_invalid
                        or sustained_hand_invalid
                    )
                    pre_arm_form_history.append(pre_arm_invalid)
                else:
                    top_ready_frames = 0
                    top_body_invalid_frames = 0
                    pre_arm_form_history.clear()

            if not form_armed and at_top and top_ready_frames >= TOP_READY_MIN_FRAMES:
                form_armed = True
                direction = 0
                rep_frame_count = 0
                rep_start_elbow_angle = elbow_angle
                rep_min_elbow_angle = elbow_angle
                bottom_confirm_frames = 0
                return_confirm_frames = 0
                planted_wrist_baseline_ready = (
                    len(top_wrist_x_buffer) >= PLANTED_WRIST_BASELINE_MIN_FRAMES
                    and len(top_wrist_y_buffer) >= PLANTED_WRIST_BASELINE_MIN_FRAMES
                    and len(top_wrist_torso_buffer) >= PLANTED_WRIST_BASELINE_MIN_FRAMES
                    and len(top_wrist_forward_sign_buffer)
                    >= PLANTED_WRIST_BASELINE_MIN_FRAMES
                )
                if planted_wrist_baseline_ready:
                    planted_wrist_baseline_x = (
                        sum(top_wrist_x_buffer) / len(top_wrist_x_buffer)
                    )
                    planted_wrist_baseline_y = (
                        sum(top_wrist_y_buffer) / len(top_wrist_y_buffer)
                    )
                    planted_wrist_baseline_torso = (
                        sum(top_wrist_torso_buffer) / len(top_wrist_torso_buffer)
                    )
                    planted_wrist_forward_sign = (
                        1.0
                        if sum(top_wrist_forward_sign_buffer) >= 0
                        else -1.0
                    )
                else:
                    planted_wrist_baseline_x = float(wrist_x)
                    planted_wrist_baseline_y = float(wrist_y)
                    planted_wrist_baseline_torso = point_distance(
                        shoulder_x, shoulder_y, hip_x, hip_y
                    )
                    planted_wrist_forward_sign = get_forward_sign(
                        shoulder_x, ankle_x
                    )
                    planted_wrist_baseline_ready = (
                        planted_wrist_baseline_torso >= 1.0
                    )
                planted_wrist_measure_buffer.clear()
                previous_invalid_frames = sum(pre_arm_form_history)
                rep_error_reasons.clear()
                rep_broken = previous_invalid_frames >= INVALID_FORM_MIN_FRAMES
                if rep_broken:
                    if sustained_hand_invalid:
                        rep_error_reason = hand_status
                    elif sustained_top_body_invalid:
                        if absolute_hip_deviation >= TOP_HIP_SEVERE_THRESHOLD:
                            rep_error_reason = body_status
                        else:
                            rep_error_reason = "Body Line Misaligned"
                    else:
                        rep_error_reason = "Form error at start"
                    rep_error_reasons.append(rep_error_reason)
                invalid_form_frames = 0

                # Start active-repetition hip validation from a clean state.
                # Top-position hip measurements have already been evaluated
                # through pre_arm_form_history and must not remain latched.
                top_body_invalid_frames = 0
                hip_deviation_error_active = False
                hip_validation_active = False
                body_invalid_frames = 0
                hip_valid_frames = 0
                hip_error_confirmed = False
                hip_error_message = ""
                pending_hip_error_message = ""
                hip_deviation_buffer.clear()
                pre_arm_form_history.clear()

            if form_armed:
                rep_frame_count += 1
                rep_min_elbow_angle = min(rep_min_elbow_angle, elbow_angle)
                if current_form_invalid:
                    invalid_form_frames += 1
                else:
                    invalid_form_frames = 0
                if invalid_form_frames >= INVALID_FORM_MIN_FRAMES:
                    rep_broken = True

                # Record every independently confirmed hip and hand-placement error.
                if sustained_body_invalid:
                    body_reason = hip_error_message or body_status or "Body Line Misaligned"
                    if body_reason not in rep_error_reasons:
                        rep_error_reasons.append(body_reason)
                    rep_broken = True

                if sustained_hand_invalid:
                    hand_reason = hand_status or "Hand Placement Error"
                    if hand_reason not in rep_error_reasons:
                        rep_error_reasons.append(hand_reason)
                    rep_broken = True

                if rep_error_reasons:
                    ordered_reasons = []
                    for preferred in (
                        "Hands Too Forward",
                        "Hands Too Backward",
                        "Hips Piking",
                        "Hips Sagging",
                        "Body Line Misaligned",
                        "Form error at start",
                    ):
                        if preferred in rep_error_reasons:
                            ordered_reasons.append(preferred)
                    for reason in rep_error_reasons:
                        if reason not in ordered_reasons:
                            ordered_reasons.append(reason)
                    rep_error_reason = " + ".join(ordered_reasons)

                if direction == 0:
                    if elbow_angle <= ELBOW_DOWN_THRESHOLD:
                        bottom_confirm_frames += 1
                    else:
                        bottom_confirm_frames = 0
                    elbow_range = (
                        rep_start_elbow_angle - rep_min_elbow_angle
                        if rep_start_elbow_angle is not None else 0.0
                    )
                    if bottom_confirm_frames >= BOTTOM_CONFIRM_FRAMES and elbow_range >= MIN_ELBOW_RANGE:
                        direction = 1
                        return_confirm_frames = 0
                else:
                    if elbow_angle >= ELBOW_RETURN_THRESHOLD:
                        return_confirm_frames += 1
                    else:
                        return_confirm_frames = 0
                    if return_confirm_frames >= RETURN_CONFIRM_FRAMES and rep_frame_count >= MIN_REP_FRAMES:
                        if rep_broken:
                            invalid_count += 1
                            last_rep_quality = "BAD"
                            last_rep_detail = rep_error_reason or "Form error detected"
                        else:
                            valid_count += 1
                            last_rep_quality = "VALID"
                            last_rep_detail = "Straight body line, good hand placement."
                        last_rep_time = time.time()

                        # The confirmed return frames also represent the start of
                        # the next repetition. Preserve only this readiness evidence;
                        # never preserve form-error evidence from the completed rep.
                        confirmed_top_frames = min(
                            return_confirm_frames,
                            TOP_READY_MIN_FRAMES,
                        )

                        direction = 0
                        form_armed = False
                        rep_broken = False
                        invalid_form_frames = 0

                        # Clear every hip-error latch, counter and message so no
                        # piking/sagging result can leak into the next repetition.
                        body_invalid_frames = 0
                        hip_valid_frames = 0
                        hip_error_confirmed = False
                        hip_error_message = ""
                        pending_hip_error_message = ""
                        top_body_invalid_frames = 0
                        hip_deviation_error_active = False
                        hip_validation_active = False

                        # Clear every hand-placement latch and baseline.
                        hand_forward_frames = 0
                        hand_backward_frames = 0
                        planted_wrist_baseline_x = 0.0
                        planted_wrist_baseline_y = 0.0
                        planted_wrist_baseline_torso = 0.0
                        planted_wrist_forward_sign = 1.0
                        planted_wrist_baseline_ready = False

                        # Clear all completed-repetition error reasons and phase state.
                        rep_error_reasons.clear()
                        bottom_confirm_frames = 0
                        return_confirm_frames = 0
                        rep_frame_count = 0
                        rep_start_elbow_angle = None
                        rep_min_elbow_angle = 180.0
                        rep_error_reason = ""
                        pre_arm_form_history.clear()

                        # Geometry smoothing belongs to one repetition only. Old
                        # elbow/hip samples must not influence the next repetition.
                        elbow_buffer.clear()
                        hip_buffer.clear()
                        hip_deviation_buffer.clear()
                        top_hand_measure_buffer.clear()
                        planted_wrist_measure_buffer.clear()
                        top_wrist_x_buffer.clear()
                        top_wrist_y_buffer.clear()
                        top_wrist_torso_buffer.clear()
                        top_wrist_forward_sign_buffer.clear()
                        previous_hand_check_phase = "NONE"
                        # Restore only next-repetition top readiness.
                        top_ready_frames = confirmed_top_frames
            # ── Draw skeleton (colored by current state) ────────────────────
            skeleton_color = get_pushup_skeleton_color(
                form_armed,
                current_form_invalid,
                is_warning,
                last_rep_quality,
                last_rep_time,
                direction,
                elbow_angle,
            )
            skeleton_points = draw_pushup_skeleton(
                image, landmarks, side, skeleton_color
            )
            draw_angle_pill(
                image, skeleton_points["elbow"], elbow_angle, skeleton_color
            )
            draw_title_pill(image, f"PUSH-UP \u2014 {side['name']} SIDE", "top_left")
            # ── Live state message for the bottom bar ───────────────────────
            if not form_armed:
                if direction == 0 and elbow_angle >= ELBOW_RETURN_THRESHOLD:
                    live_label = "READY  \u2192  Lower into your push-up"
                    live_color = COLOR_GOOD
                else:
                    live_label = "GET READY  \u2192  Extend your arms to start"
                    live_color = COLOR_INFO
            elif current_form_invalid:
                live_label = "FIX FORM  \u2192  " + status_text
                live_color = COLOR_BAD
            elif is_warning:
                live_label = "CHECK FORM  \u2192  Slight issue"
                live_color = COLOR_WARN
            elif direction == 0:
                live_label = "GOOD  \u2192  Lower down"
                live_color = COLOR_GOOD
            else:
                live_label = "GOOD  \u2192  Push back up"
                live_color = COLOR_GOOD

            tip_text = get_pushup_tip(status_text, gate_ok=True)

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
            cv2.imshow(window_title, image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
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