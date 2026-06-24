"""
bicep_curl_checker.py
Main fix:
- Elbow distance from ribcage still uses signed_ratio / abs_ratio.
- Forward/backward message now uses MediaPipe z-depth.
- Camera-facing left/right logic is removed.
"""
import sys
import math
import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_ROOT = os.path.dirname(_THIS_DIR)
MODELS_DIR = os.path.join(_SCRIPTS_ROOT, "models")
MODEL_FILE = os.path.join(MODELS_DIR, "pose_landmarker_full.task")
MUSCLE_BUILDING_IMAGES_DIR = os.path.join(_SCRIPTS_ROOT, "images", "muscle_building")
MUSCLE_BUILDING_TEST_IMAGES = os.path.join(MUSCLE_BUILDING_IMAGES_DIR, "test_images")
MUSCLE_BUILDING_PROCESSED_IMAGES = os.path.join(MUSCLE_BUILDING_IMAGES_DIR, "processed_images")
def ensure_directories():
    for d in [MODELS_DIR, MUSCLE_BUILDING_TEST_IMAGES, MUSCLE_BUILDING_PROCESSED_IMAGES]:
        os.makedirs(d, exist_ok=True)
ensure_directories()
ARM_DOWN_ANGLE = 160
ARM_UP_ANGLE = 30
SPINE_MAX_LEAN = 12
ELBOW_CENTER_RATIO = 0.12
ELBOW_MINOR_RATIO = 0.25
Z_EPSILON = 0.005
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
COLOR_BONE = (180, 180, 180)
COLOR_TORSO = (200, 130, 60)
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

def classify_drift_magnitude(abs_ratio):
    if abs_ratio <= ELBOW_CENTER_RATIO:
        return "centered"
    elif abs_ratio <= ELBOW_MINOR_RATIO:
        return "minor"
    else:
        return "major"

def get_front_depth_direction(points, side):
    """
    Returns:
    - 'front_closer' if nose is closer to camera than shoulder
    - 'front_farther' if nose is farther from camera than shoulder

    MediaPipe rule:
    more negative z = closer to camera
    """
    nose = points.get("nose")
    shoulder = points.get(f"{side}_shoulder")

    if nose is None or shoulder is None:
        return "unknown"

    nose_z = nose[2]
    shoulder_z = shoulder[2]

    if nose_z < shoulder_z:
        return "front_closer"
    else:
        return "front_farther"

def classify_drift_direction_by_z(elbow, shoulder, hip, front_depth_direction):
    """
    Uses z-depth instead of camera-facing left/right.
    More negative z = closer to camera.
    """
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

def classify_elbow(signed_ratio, elbow_angle, elbow, shoulder, hip, front_depth_direction):
    abs_ratio = abs(signed_ratio)
    magnitude = classify_drift_magnitude(abs_ratio)
    direction, elbow_depth_offset = classify_drift_direction_by_z(
        elbow, shoulder, hip, front_depth_direction
    )
    is_down = elbow_angle >= ARM_DOWN_ANGLE
    is_up = elbow_angle <= ARM_UP_ANGLE
    phase = "DOWN" if is_down else ("UP" if is_up else "MID")
    if magnitude == "centered":
        if is_down:
            return (
                LEVEL_INFO,
                "NEAR RIBCAGE",
                COLOR_INFO,
                "Arm down, elbow centered - good resting position",
                elbow_depth_offset,
            )
        else:
            return (
                LEVEL_GOOD,
                "NEAR RIBCAGE",
                COLOR_GOOD,
                "Elbow tight to ribcage - perfect",
                elbow_depth_offset,
            )

    if magnitude == "minor":
        status = "DRIFT FORWARD" if direction == "forward" else "DRIFT BACKWARD"
        return (
            LEVEL_WARNING,
            status,
            COLOR_WARN,
            f"Elbow drifting {direction} slightly - tuck in",
            elbow_depth_offset,
        )

    status = "TOO FAR FORWARD" if direction == "forward" else "TOO FAR BACKWARD"
    return (
        LEVEL_ERROR,
        status,
        COLOR_BAD,
        f"Elbow {direction} too far ({phase}) - fix form",
        elbow_depth_offset,
    )

def classify_spine(spine_angle):
    if spine_angle <= SPINE_MAX_LEAN:
        return (
            LEVEL_GOOD,
            "STRAIGHT",
            COLOR_GOOD,
            f"Spine straight ({spine_angle:.1f} deg)",
        )
    else:
        return (
            LEVEL_ERROR,
            "LEANING",
            COLOR_BAD,
            f"Spine leaning {spine_angle:.1f} deg - stand upright",
        )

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
            points[name] = (
                lm.x * width,
                lm.y * height,
                lm.z,
            )
    return points

def check_one_side(points, side):
    needed = [
        f"{side}_shoulder",
        f"{side}_elbow",
        f"{side}_wrist",
        f"{side}_hip",
    ]
    if not all(k in points for k in needed):
        return None
    shoulder = points[f"{side}_shoulder"]
    elbow = points[f"{side}_elbow"]
    wrist = points[f"{side}_wrist"]
    hip = points[f"{side}_hip"]

    elbow_angle = angle_between_three_points(shoulder, elbow, wrist)
    spine_angle = spine_lean_angle(hip, shoulder)
    signed_ratio = signed_elbow_position(elbow, shoulder, hip)

    torso_length = math.hypot(
        shoulder[0] - hip[0],
        shoulder[1] - hip[1],
    )

    front_depth_direction = get_front_depth_direction(points, side)

    elbow_level, elbow_status, elbow_color, elbow_tip, elbow_depth_offset = classify_elbow(
        signed_ratio,
        elbow_angle,
        elbow,
        shoulder,
        hip,
        front_depth_direction,
    )

    spine_level, spine_status, spine_color, spine_tip = classify_spine(spine_angle)

    return {
        "side": side,
        "shoulder": shoulder,
        "elbow": elbow,
        "wrist": wrist,
        "hip": hip,

        "elbow_angle": elbow_angle,
        "spine_angle": spine_angle,
        "torso_length": torso_length,
        "signed_ratio": signed_ratio,
        "front_depth_direction": front_depth_direction,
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

def draw_result(image, result):
    if result is None:
        return

    img_h, img_w = image.shape[:2]
    S = max(img_h, img_w) / 600.0

    line_thick = max(2, int(4 * S))
    torso_thick = max(2, int(3 * S))
    drop_thick = max(1, int(2 * S))
    joint_r = max(6, int(12 * S))
    elbow_r = max(8, int(18 * S))
    outline_thick = max(1, int(2 * S))
    font_scale = max(0.45, 0.65 * S)
    font_thick = max(1, int(2 * S))
    line_height = max(22, int(34 * S))
    pad = max(6, int(10 * S))

    shoulder = tuple(map(int, xy(result["shoulder"])))
    elbow = tuple(map(int, xy(result["elbow"])))
    wrist = tuple(map(int, xy(result["wrist"])))
    hip = tuple(map(int, xy(result["hip"])))

    cv2.line(image, shoulder, hip, COLOR_TORSO, torso_thick, cv2.LINE_AA)
    cv2.line(image, shoulder, elbow, COLOR_BONE, line_thick, cv2.LINE_AA)
    cv2.line(image, elbow, wrist, COLOR_BONE, line_thick, cv2.LINE_AA)

    sx, sy = xy(result["shoulder"])
    hx, hy = xy(result["hip"])
    ex, ey = xy(result["elbow"])

    ldx, ldy = hx - sx, hy - sy
    ll2 = ldx ** 2 + ldy ** 2

    if ll2 > 1e-9:
        t = ((ex - sx) * ldx + (ey - sy) * ldy) / ll2
        foot = (int(sx + t * ldx), int(sy + t * ldy))
        cv2.line(image, elbow, foot, COLOR_DROP, drop_thick, cv2.LINE_AA)

    elbow_color = result["elbow_color"]

    for pt in (shoulder, hip, wrist):
        cv2.circle(image, pt, joint_r, COLOR_JOINT, -1, cv2.LINE_AA)
        cv2.circle(image, pt, joint_r, (30, 30, 30), outline_thick, cv2.LINE_AA)

    cv2.circle(image, elbow, elbow_r, elbow_color, -1, cv2.LINE_AA)
    cv2.circle(image, elbow, elbow_r, (30, 30, 30), outline_thick, cv2.LINE_AA)

    position = "UP" if result["is_up"] else ("DOWN" if result["is_down"] else "MID")

    lines_and_colors = [
        (
            f"{result['side'].upper()} ARM  |  "
            f"{result['elbow_angle']:.0f} deg  [{position}]",
            COLOR_TEXT,
        ),
        (
            f"Spine [{result['spine_level']}]: {result['spine_angle']:.1f} deg "
            f"-> {result['spine_status']}",
            result["spine_color"],
        ),
        (
            f"Elbow [{result['elbow_level']}]: {result['elbow_status']}",
            result["elbow_color"],
        ),
        (
            f"  {result['elbow_tip']}",
            COLOR_TEXT,
        ),
    ]

    max_w = 0

    for text, _ in lines_and_colors:
        (tw, _), _ = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            font_thick,
        )
        max_w = max(max_w, tw)

    box_w = max_w + pad * 2
    box_h = line_height * len(lines_and_colors) + pad * 2

    text_x = elbow[0] + elbow_r + 10

    if text_x + box_w > img_w - 5:
        text_x = elbow[0] - elbow_r - 10 - box_w

    text_x = max(5, min(text_x, img_w - box_w - pad - 5))

    text_y = elbow[1] - box_h // 2
    text_y = max(5, min(text_y, img_h - box_h - 5))

    overlay = image.copy()

    cv2.rectangle(
        overlay,
        (text_x - pad, text_y - pad),
        (text_x + box_w, text_y + box_h),
        (20, 20, 20),
        -1,
    )

    cv2.addWeighted(overlay, 0.68, image, 0.32, 0, image)

    for i, (text, color) in enumerate(lines_and_colors):
        y = text_y + i * line_height + line_height - pad

        cv2.putText(
            image,
            text,
            (text_x + 1, y + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            COLOR_TEXT_SHADOW,
            font_thick + 1,
            cv2.LINE_AA,
        )

        cv2.putText(
            image,
            text,
            (text_x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            font_thick,
            cv2.LINE_AA,
        )

def main():
    if len(sys.argv) < 2:
        print("Usage: python bicep_curl_checker.py <image_path> [output_path]")
        return

    image_path = sys.argv[1]

    if not os.path.exists(image_path):
        alt_path = os.path.join(MUSCLE_BUILDING_TEST_IMAGES, image_path)

        if os.path.exists(alt_path):
            image_path = alt_path
        else:
            alt_path_fn = os.path.join(
                MUSCLE_BUILDING_TEST_IMAGES,
                os.path.basename(image_path),
            )

            if os.path.exists(alt_path_fn):
                image_path = alt_path_fn

    image = cv2.imread(image_path)

    if image is None:
        print(f"Could not open image: {image_path}")
        return

    model_path = ensure_model_downloaded()
    points = get_body_points(image, model_path)

    if points is None:
        print("No person detected in this image.")
        return

    left_result = check_one_side(points, "left")
    right_result = check_one_side(points, "right")

    for result in (left_result, right_result):
        if result is None:
            continue

        position = (
            "UP"
            if result["is_up"]
            else "DOWN"
            if result["is_down"]
            else "MID-REP"
        )

        print(f"\n{'=' * 50}")
        print(f"  {result['side'].upper()} SIDE")
        print(f"{'=' * 50}")
        print(f"  Arm position   : {result['elbow_angle']:.1f} deg  -> {position}")
        print(
            f"  Spine [{result['spine_level']}]  : "
            f"{result['spine_angle']:.1f} deg  -> {result['spine_status']}"
        )
        print(f"  Elbow [{result['elbow_level']}] : {result['elbow_status']}")
        print(f"  Tip            : {result['elbow_tip']}")
        print(
            f"  (signed ratio  : {result['signed_ratio']:+.3f}  |  "
            f"torso length: {result['torso_length']:.0f} px  |  "
            f"z offset: {result['elbow_depth_offset']:+.4f})"
        )
    draw_result(image, left_result)
    draw_result(image, right_result)
    output_path = None
    if len(sys.argv) >= 3:
        output_path = sys.argv[2]
        if os.path.isdir(output_path):
            stem = os.path.splitext(os.path.basename(image_path))[0]
            output_path = os.path.join(output_path, f"{stem}_result.jpg")
    if output_path is None:
        stem = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(
            MUSCLE_BUILDING_PROCESSED_IMAGES,
            f"{stem}_result.jpg",
        )
    cv2.imwrite(output_path, image)
    print(f"\nSaved annotated image -> {output_path}")
if __name__ == "__main__":
    main()