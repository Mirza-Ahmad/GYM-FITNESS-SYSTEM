"""
Side-view push-up counter using MediaPipe PoseLandmarker.
Preserved functionality:
- Automatic visible-side selection
- Elbow-angle repetition counting
- Hip-angle validation
- Hip sagging/piking detection
- Invalid-form persistence
- First-repetition invalid evidence preservation
- Video/webcam input and processed-video output
Added hand-placement functionality:
- At the top: checks wrist position relative to the shoulder
- Near the bottom: checks forearm tilt
- Top and bottom measurements use separate smoothing buffers
- Hand persistence resets whenever the checking phase changes
- Hand errors require consecutive invalid frames
- Slight hand/forearm tilt remains valid
- Only two hand-error messages are used:
    1. Hands Too Forward
    2. Hands Too Backward
Added elbow-flare validation:
- Runs only near the bottom position (70°-100° elbow angle)
- Combines a 2D upper-arm/torso angle with normalized elbow depth
- Uses independent smoothing and persistence
- Does not change existing rep, hip, hand, or side-selection logic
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
HIP_ANGLE_MIN = 155
HIP_ANGLE_MAX = 180
HIP_INVALID_THRESHOLD = 0.060
# Invalid form persistence
INVALID_FORM_MIN_FRAMES = 5
# Preserve invalid evidence before the repetition becomes armed.
PRE_ARM_HISTORY_FRAMES = 8
# Hand-placement persistence.
# A hand error must remain for this many frames before invalidating the rep.
HAND_INVALID_MIN_FRAMES = 5
# Top-position wrist-to-shoulder thresholds, normalized by torso length.
# Small forward/backward differences are accepted.
# A slightly negative wrist offset is normal in this camera angle, so the
# backward limit is intentionally less strict to avoid false invalid reps.
TOP_HAND_FORWARD_MAX = 0.40
TOP_HAND_BACKWARD_MAX = -0.30
# Moving/bottom forearm tilt threshold.
# The value is horizontal elbow-wrist displacement divided by forearm length.
# 0.48 is approximately 29 degrees from vertical, so moderate natural tilt is accepted.
FOREARM_HORIZONTAL_RATIO_MAX = 0.48
# Hand placement at the top is checked only while the arm is nearly extended.
TOP_HAND_CHECK_MIN_ANGLE = 155
# Forearm placement is checked only near the bottom of the repetition.
MOVING_HAND_CHECK_MAX_ANGLE = 130
# Elbow-flare validation. This is evaluated only at the bottom so it does not
# interfere with normal arm movement during the top, descent, or ascent.
FLARE_BOTTOM_ELBOW_MIN = 70
FLARE_BOTTOM_ELBOW_MAX = 100
ELBOW_FLARE_2D_MIN = 25.0
ELBOW_FLARE_DEPTH_MIN = 0.12
ELBOW_FLARE_MIN_FRAMES = 5
FLARE_SMOOTHING_WINDOW = 3
VISIBILITY_THRESHOLD = 0.50
SIDE_SWITCH_MARGIN = 0.10
SIDE_LOCK_MIN_SCORE = 2.60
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

    def find_pose(self, image, draw=True):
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
            if draw and self.selected_side is not None:
                self.draw_selected_side(
                    image,
                    landmarks,
                    self.selected_side,
                )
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

    def draw_selected_side(self, image, landmarks, side):
        height, width = image.shape[:2]

        connections = [
            (side["shoulder"], side["elbow"]),
            (side["elbow"], side["wrist"]),
            (side["shoulder"], side["hip"]),
            (side["hip"], side["ankle"]),
        ]

        for point_1, point_2 in connections:
            landmark_1 = landmarks[point_1]
            landmark_2 = landmarks[point_2]

            if (
                landmark_1.visibility > VISIBILITY_THRESHOLD
                and landmark_2.visibility > VISIBILITY_THRESHOLD
            ):
                x1 = int(landmark_1.x * width)
                y1 = int(landmark_1.y * height)
                x2 = int(landmark_2.x * width)
                y2 = int(landmark_2.y * height)

                cv2.line(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (255, 190, 80),
                    3,
                    cv2.LINE_AA,
                )

        selected_ids = [
            side["shoulder"],
            side["elbow"],
            side["wrist"],
            side["hip"],
            side["ankle"],
        ]

        for landmark_id in selected_ids:
            landmark = landmarks[landmark_id]

            if landmark.visibility > VISIBILITY_THRESHOLD:
                cx = int(landmark.x * width)
                cy = int(landmark.y * height)

                cv2.circle(
                    image,
                    (cx, cy),
                    5,
                    (255, 255, 255),
                    -1,
                    cv2.LINE_AA,
                )
                cv2.circle(
                    image,
                    (cx, cy),
                    5,
                    (20, 20, 20),
                    1,
                    cv2.LINE_AA,
                )

        cv2.putText(
            image,
            f'Side: {side["name"]}',
            (10, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 190, 80),
            2,
        )


# ── Helpers ───────────────────────────────────────────────────────────────────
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


def classify_moving_hand_position(
    elbow_x,
    elbow_y,
    wrist_x,
    wrist_y,
    shoulder_x,
    ankle_x,
):
    """
    Checks clear forearm tilt during the repetition.

    A slight tilt is accepted. Only a large horizontal elbow-wrist offset
    produces an invalid hand-placement result.
    """
    forearm_length = point_distance(
        elbow_x,
        elbow_y,
        wrist_x,
        wrist_y,
    )

    if forearm_length < 1.0:
        return "Good Form", False, 0.0

    forward_sign = get_forward_sign(
        shoulder_x,
        ankle_x,
    )

    wrist_forward_of_elbow = (
        (wrist_x - elbow_x) * forward_sign
    ) / forearm_length

    if wrist_forward_of_elbow > FOREARM_HORIZONTAL_RATIO_MAX:
        return (
            "Hands Too Forward",
            True,
            wrist_forward_of_elbow,
        )

    if wrist_forward_of_elbow < -FOREARM_HORIZONTAL_RATIO_MAX:
        return (
            "Hands Too Backward",
            True,
            wrist_forward_of_elbow,
        )

    return "Good Form", False, wrist_forward_of_elbow


def calculate_angle_from_points(ax, ay, bx, by, cx, cy):
    """Returns the smaller 2D angle ABC in degrees."""
    vector_1_x = ax - bx
    vector_1_y = ay - by
    vector_2_x = cx - bx
    vector_2_y = cy - by

    length_1 = math.hypot(vector_1_x, vector_1_y)
    length_2 = math.hypot(vector_2_x, vector_2_y)

    if length_1 < 1e-6 or length_2 < 1e-6:
        return 0.0

    cosine_value = (
        vector_1_x * vector_2_x
        + vector_1_y * vector_2_y
    ) / (length_1 * length_2)

    cosine_value = max(-1.0, min(1.0, cosine_value))
    return math.degrees(math.acos(cosine_value))


def get_elbow_flare_metrics(
    detector,
    shoulder_id,
    elbow_id,
    hip_id,
):
    """
    Returns:
        flare_2d_angle:
            The 2D angle between shoulder->elbow and shoulder->hip.

        normalized_depth:
            The elbow's depth displacement from the shoulder, normalized by
            shoulder-to-hip torso length.

        landmarks_reliable:
            True only when shoulder, elbow, and hip have adequate visibility.

    MediaPipe z is an estimated relative depth, so it is used together with
    the 2D angle rather than as a standalone invalid condition.
    """
    if (
        detector.results is None
        or not detector.results.pose_landmarks
    ):
        return 0.0, 0.0, False

    pose_landmarks = detector.results.pose_landmarks[0]

    shoulder_lm = pose_landmarks[shoulder_id]
    elbow_lm = pose_landmarks[elbow_id]
    hip_lm = pose_landmarks[hip_id]

    landmarks_reliable = (
        shoulder_lm.visibility >= VISIBILITY_THRESHOLD
        and elbow_lm.visibility >= VISIBILITY_THRESHOLD
        and hip_lm.visibility >= VISIBILITY_THRESHOLD
    )

    flare_2d_angle = calculate_angle_from_points(
        elbow_lm.x,
        elbow_lm.y,
        shoulder_lm.x,
        shoulder_lm.y,
        hip_lm.x,
        hip_lm.y,
    )

    torso_length = math.hypot(
        hip_lm.x - shoulder_lm.x,
        hip_lm.y - shoulder_lm.y,
    )

    if torso_length < 1e-6:
        return flare_2d_angle, 0.0, False

    normalized_depth = abs(
        elbow_lm.z - shoulder_lm.z
    ) / torso_length

    return (
        flare_2d_angle,
        normalized_depth,
        landmarks_reliable,
    )


def draw_message_panel(
    image,
    valid_count,
    invalid_count,
    status_text,
    status_color,
):
    cv2.rectangle(
        image,
        (0, 0),
        (340, 120),
        (30, 30, 30),
        cv2.FILLED,
    )
    cv2.putText(
        image,
        f"Valid Reps: {valid_count}",
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    cv2.putText(
        image,
        f"Invalid Reps: {invalid_count}",
        (10, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2,
    )

    cv2.putText(
        image,
        f"Status: {status_text}",
        (10, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        status_color,
        2,
    )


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


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Side-view push-up counter"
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

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(
            f"Error: could not open source '{source_arg}'."
        )
        return

    frame_width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )
    frame_height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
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
    bottom_hand_measure_buffer = deque(
        maxlen=SMOOTHING_WINDOW
    )

    # Dedicated flare buffers keep depth/angle noise isolated from all
    # existing body and hand validation.
    flare_angle_buffer = deque(
        maxlen=FLARE_SMOOTHING_WINDOW
    )
    flare_depth_buffer = deque(
        maxlen=FLARE_SMOOTHING_WINDOW
    )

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
    hand_forward_frames = 0
    hand_backward_frames = 0
    elbow_flare_frames = 0

    previous_side_name = None
    previous_hand_check_phase = "NONE"
    previous_time = 0.0

    try:
        while True:
            success, image = cap.read()

            if not success:
                break

            image = detector.find_pose(image)
            landmarks = detector.find_position(image)

            status_text = "No person detected"
            status_color = (0, 165, 255)

            if (
                landmarks
                and detector.selected_side is not None
            ):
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
                    bottom_hand_measure_buffer.clear()
                    flare_angle_buffer.clear()
                    flare_depth_buffer.clear()
                    pre_arm_form_history.clear()

                    form_armed = False
                    direction = 0
                    rep_broken = False

                    invalid_form_frames = 0
                    hand_forward_frames = 0
                    hand_backward_frames = 0
                    elbow_flare_frames = 0
                    previous_hand_check_phase = "NONE"

                previous_side_name = current_side_name

                raw_elbow_angle = detector.find_angle(
                    image,
                    shoulder,
                    elbow,
                    wrist,
                )
                raw_hip_angle = detector.find_angle(
                    image,
                    shoulder,
                    hip,
                    ankle,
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

                (
                    body_status,
                    hip_deviation_invalid,
                ) = classify_hip_position(
                    hip_deviation,
                    shoulder_x,
                    ankle_x,
                )

                hip_angle_invalid = not (
                    HIP_ANGLE_MIN
                    <= hip_angle
                    <= HIP_ANGLE_MAX
                )

                body_invalid = (
                    hip_deviation_invalid
                    or hip_angle_invalid
                )

                # ── Phase-based hand placement ────────────────────────────────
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
                elif elbow_angle <= MOVING_HAND_CHECK_MAX_ANGLE:
                    (
                        hand_status,
                        hand_invalid,
                        raw_hand_measure,
                    ) = classify_moving_hand_position(
                        elbow_x,
                        elbow_y,
                        wrist_x,
                        wrist_y,
                        shoulder_x,
                        ankle_x,
                    )
                    hand_check_phase = "BOTTOM"
                else:
                    hand_status = "Good Form"
                    hand_invalid = False
                    raw_hand_measure = 0.0
                    hand_check_phase = "NONE"

                # Reset hand evidence when changing between TOP, BOTTOM,
                # and unchecked phases. TOP and BOTTOM use different geometry.
                if hand_check_phase != previous_hand_check_phase:
                    hand_forward_frames = 0
                    hand_backward_frames = 0

                    if hand_check_phase == "TOP":
                        bottom_hand_measure_buffer.clear()
                    elif hand_check_phase == "BOTTOM":
                        top_hand_measure_buffer.clear()
                    else:
                        top_hand_measure_buffer.clear()
                        bottom_hand_measure_buffer.clear()

                previous_hand_check_phase = hand_check_phase

                # Smooth only measurements from the same phase.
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

                elif hand_check_phase == "BOTTOM":
                    hand_measure = get_smoothed(
                        bottom_hand_measure_buffer,
                        raw_hand_measure,
                    )

                    if hand_measure > FOREARM_HORIZONTAL_RATIO_MAX:
                        hand_status = "Hands Too Forward"
                        hand_invalid = True
                    elif hand_measure < -FOREARM_HORIZONTAL_RATIO_MAX:
                        hand_status = "Hands Too Backward"
                        hand_invalid = True
                    else:
                        hand_status = "Good Form"
                        hand_invalid = False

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
                    hand_check_phase in ("TOP", "BOTTOM")
                    and (
                        hand_forward_frames >= HAND_INVALID_MIN_FRAMES
                        or hand_backward_frames >= HAND_INVALID_MIN_FRAMES
                    )
                )

                # ── Bottom-only elbow-flare validation ───────────────────────
                flare_check_active = (
                    FLARE_BOTTOM_ELBOW_MIN
                    <= elbow_angle
                    <= FLARE_BOTTOM_ELBOW_MAX
                )

                if flare_check_active:
                    (
                        raw_flare_angle,
                        raw_flare_depth,
                        flare_landmarks_reliable,
                    ) = get_elbow_flare_metrics(
                        detector,
                        shoulder,
                        elbow,
                        hip,
                    )

                    if flare_landmarks_reliable:
                        flare_angle = get_smoothed(
                            flare_angle_buffer,
                            raw_flare_angle,
                        )
                        flare_depth = get_smoothed(
                            flare_depth_buffer,
                            raw_flare_depth,
                        )

                        current_flare_invalid = (
                            flare_angle >= ELBOW_FLARE_2D_MIN
                            and flare_depth >= ELBOW_FLARE_DEPTH_MIN
                        )

                        if current_flare_invalid:
                            elbow_flare_frames += 1
                        else:
                            elbow_flare_frames = 0
                    else:
                        flare_angle = 0.0
                        flare_depth = 0.0
                        elbow_flare_frames = 0
                else:
                    flare_angle = 0.0
                    flare_depth = 0.0
                    elbow_flare_frames = 0
                    flare_angle_buffer.clear()
                    flare_depth_buffer.clear()

                sustained_flare_invalid = (
                    elbow_flare_frames
                    >= ELBOW_FLARE_MIN_FRAMES
                )

                current_form_invalid = (
                    body_invalid
                    or sustained_hand_invalid
                    or sustained_flare_invalid
                )
                # Keep the existing body message unless a sustained hand error
                # exists. Hand messages are limited to the requested two.
                if hand_forward_frames >= HAND_INVALID_MIN_FRAMES:
                    status_text = "Hands Too Forward"
                elif hand_backward_frames >= HAND_INVALID_MIN_FRAMES:
                    status_text = "Hands Too Backward"
                elif sustained_flare_invalid:
                    status_text = "Elbows Flaring"
                else:
                    status_text = body_status

                status_color = (
                    (0, 0, 255)
                    if current_form_invalid
                    else (0, 255, 0)
                )

                # Preserve invalid evidence before the first rep arms.
                if not form_armed:
                    pre_arm_form_history.append(
                        current_form_invalid
                    )

                # Arm the repetition at the upper position.
                if (
                    not form_armed
                    and elbow_angle
                    >= ELBOW_ARM_THRESHOLD
                ):
                    form_armed = True
                    direction = 0

                    previous_invalid_frames = sum(
                        pre_arm_form_history
                    )

                    rep_broken = (
                        previous_invalid_frames
                        >= INVALID_FORM_MIN_FRAMES
                    )

                    invalid_form_frames = (
                        previous_invalid_frames
                        if current_form_invalid
                        else 0
                    )

                    pre_arm_form_history.clear()

                if form_armed:
                    if current_form_invalid:
                        invalid_form_frames += 1
                    else:
                        invalid_form_frames = 0

                    if (
                        invalid_form_frames
                        >= INVALID_FORM_MIN_FRAMES
                    ):
                        rep_broken = True

                    # A sustained hand error directly belongs to this rep.
                    if sustained_hand_invalid:
                        rep_broken = True

                    # Flare is independent and only becomes invalid after
                    # bottom-position persistence has been satisfied.
                    if sustained_flare_invalid:
                        rep_broken = True

                    # Top to bottom.
                    if (
                        direction == 0
                        and elbow_angle
                        <= ELBOW_DOWN_THRESHOLD
                    ):
                        direction = 1

                    # Bottom to top completes one repetition.
                    elif (
                        direction == 1
                        and elbow_angle
                        >= ELBOW_RETURN_THRESHOLD
                    ):
                        if rep_broken:
                            invalid_count += 1
                        else:
                            valid_count += 1

                        direction = 0
                        form_armed = False
                        rep_broken = False

                        invalid_form_frames = 0
                        hand_forward_frames = 0
                        hand_backward_frames = 0
                        elbow_flare_frames = 0

                        pre_arm_form_history.clear()
                        top_hand_measure_buffer.clear()
                        bottom_hand_measure_buffer.clear()
                        flare_angle_buffer.clear()
                        flare_depth_buffer.clear()
                        previous_hand_check_phase = "NONE"

                cv2.putText(
                    image,
                    (
                        f"Elbow: {elbow_angle:.1f}  "
                        f"Hip: {hip_angle:.1f}  "
                        f"Dev: {hip_deviation:.3f}"
                    ),
                    (10, 175),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    image,
                    (
                        f"Hand: {hand_measure:.3f}  "
                        f"Phase: {hand_check_phase}"
                    ),
                    (10, 205),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )

                cv2.putText(
                    image,
                    (
                        f"Flare angle: {flare_angle:.1f}  "
                        f"Depth: {flare_depth:.3f}  "
                        f"Flare frames: {elbow_flare_frames}"
                    ),
                    (10, 235),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )

                cv2.putText(
                    image,
                    (
                        f"Armed: {form_armed}  "
                        f"Broken: {rep_broken}  "
                        f"Bad frames: {invalid_form_frames}"
                    ),
                    (10, 265),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )

            current_time = time.time()
            fps = (
                1 / (current_time - previous_time)
                if previous_time
                else 0
            )
            previous_time = current_time

            cv2.putText(
                image,
                f"FPS: {int(fps)}",
                (500, 30),
                cv2.FONT_HERSHEY_PLAIN,
                2,
                (255, 0, 0),
                2,
            )

            draw_message_panel(
                image,
                valid_count,
                invalid_count,
                status_text,
                status_color,
            )
            writer.write(image)
            cv2.imshow("Push-Up Counter", image)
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