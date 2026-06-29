"""
bicep_curl_checker.py
Supports side + front bicep curl form checking.
Updates:
- Side view and front view validation preserved.
- UI cards show the actual warning/error message when an issue occurs.
- Bottom tip is kept on its own line and clipped safely if needed.
- Front symmetry card is kept lower to reduce landmark overlap.
- Elbow drift direction now determined by signed ratio + facing direction
  (determine_side_facing / classify_drift_direction_by_signed_ratio)
  instead of raw z-depth, for more reliable side-view results.
- View detection (detect_view) improved: uses nose-outside-shoulder signal
  and hip-width ratio in addition to shoulder-width and z-depth heuristics.
- Front elbow flare thresholds relaxed: GOOD <= 0.30, MINOR <= 0.45.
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
def ensure_directories():
    for d in [MODELS_DIR, MUSCLE_BUILDING_TEST_IMAGES, MUSCLE_BUILDING_PROCESSED_IMAGES]:
        os.makedirs(d, exist_ok=True)
ensure_directories()
ARM_DOWN_ANGLE = 160
ARM_UP_ANGLE = 30
SPINE_MAX_LEAN = 12
ELBOW_CENTER_RATIO = 0.12
ELBOW_MINOR_RATIO = 0.25
FRONT_FLARE_GOOD_RATIO = 0.30
FRONT_FLARE_MINOR_RATIO = 0.45
SYMMETRY_GOOD_DIFF = 10
SYMMETRY_MINOR_DIFF = 20
SIDE_VIEW_MAX_SHOULDER_WIDTH_RATIO = 0.16
FRONT_VIEW_MIN_SHOULDER_WIDTH_RATIO = 0.22
SIDE_DEPTH_MIN_Z_DIFF = 0.18
FRONT_DEPTH_MAX_Z_DIFF = 0.12
Z_EPSILON = 0.005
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

def classify_front_elbow_flare(elbow, shoulder, shoulder_width):
    if shoulder_width < 1e-9:
        return LEVEL_ERROR, "UNKNOWN", COLOR_BAD, "Could not validate elbow flare", 0.0
    elbow_outward_distance = abs(elbow[0] - shoulder[0])
    flare_ratio = elbow_outward_distance / shoulder_width
    if flare_ratio <= FRONT_FLARE_GOOD_RATIO:
        return (
            LEVEL_GOOD,
            "ELBOW CLOSE",
            COLOR_GOOD,
            "Elbow close to torso",
            flare_ratio,
        )
    if flare_ratio <= FRONT_FLARE_MINOR_RATIO:
        return (
            LEVEL_WARNING,
            "SLIGHT FLARE",
            COLOR_WARN,
            "Keep elbow closer to torso",
            flare_ratio,
        )

    return (
        LEVEL_ERROR,
        "ELBOW FLARED",
        COLOR_BAD,
        "Keep elbow close to torso",
        flare_ratio,
    )
def classify_symmetry(left_angle, right_angle):
    diff = abs(left_angle - right_angle)
    if diff <= SYMMETRY_GOOD_DIFF:
        return LEVEL_GOOD, "BALANCED", COLOR_GOOD, "Both arms balanced", diff
    if diff <= SYMMETRY_MINOR_DIFF:
        return LEVEL_WARNING, "SLIGHT UNEVEN", COLOR_WARN, "Arms slightly uneven", diff
    return LEVEL_ERROR, "UNEVEN", COLOR_BAD, "Move both arms together", diff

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

    # Front view:
    # Shoulders should be wide, hips should also have visible width,
    # and the head should not be outside the shoulder range.
    strong_front = (
        width_ratio >= FRONT_VIEW_MIN_SHOULDER_WIDTH_RATIO
        and hip_width_ratio >= 0.35
        and not side_head_signal
    )

    # Side view:
    # Shoulders/hips overlap, hips are too narrow, head is outside shoulder range,
    # or depth difference is high while front-view evidence is weak.
    strong_side = (
        side_head_signal
        or width_ratio <= SIDE_VIEW_MAX_SHOULDER_WIDTH_RATIO
        or hip_width_ratio <= 0.25
        or (avg_z_diff >= SIDE_DEPTH_MIN_Z_DIFF and not strong_front)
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
            points[name] = (lm.x * width, lm.y * height, lm.z)
    return points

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

def check_front_view(points, side):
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
    elbow_level, elbow_status, elbow_color, elbow_tip, flare_ratio = classify_front_elbow_flare(
        elbow, shoulder, shoulder_width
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

def check_front_symmetry(points):
    required = [
        "left_shoulder",
        "left_elbow",
        "left_wrist",
        "right_shoulder",
        "right_elbow",
        "right_wrist",
    ]
    if not all(k in points for k in required):
        return None
    left_angle = angle_between_three_points(
        points["left_shoulder"], points["left_elbow"], points["left_wrist"]
    )
    right_angle = angle_between_three_points(
        points["right_shoulder"], points["right_elbow"], points["right_wrist"]
    )
    level, status, color, tip, diff = classify_symmetry(left_angle, right_angle)
    return {
        "level": level,
        "status": status,
        "color": color,
        "tip": tip,
        "diff": diff,
        "left_angle": left_angle,
        "right_angle": right_angle,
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

def blend_box(image, x, y, w, h, alpha=0.65, radius=0):
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (18, 18, 18), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    cv2.rectangle(image, (x, y), (x + w, y + h), (90, 90, 90), 1, cv2.LINE_AA)

def put_text(image, text, org, scale, color, thick=2):
    x, y = org
    cv2.putText(
        image,
        text,
        (x + 1, y + 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        COLOR_TEXT_SHADOW,
        thick + 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thick,
        cv2.LINE_AA,
    )

def draw_title_pill(image, title, anchor="top_left"):
    img_h, img_w = image.shape[:2]
    S = max(img_h, img_w) / 900.0
    scale = max(0.65, 0.8 * S)
    thick = max(2, int(2 * S))
    pad_x = int(18 * S)
    pad_y = int(14 * S)
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    w = tw + pad_x * 2
    h = th + pad_y * 2
    x = 15 if anchor == "top_left" else img_w - w - 15
    y = 15
    blend_box(image, x, y, w, h, alpha=0.72)
    put_text(image, title, (x + pad_x, y + pad_y + th), scale, COLOR_TEXT, thick)

def draw_status_card(image, title, level, main_text, sub_text=None, anchor="top_left", y_offset=90):
    img_h, img_w = image.shape[:2]
    S = max(img_h, img_w) / 900.0
    title_scale = max(0.45, 0.58 * S)
    status_scale = max(0.45, 0.58 * S)
    sub_scale = max(0.36, 0.44 * S)
    thick = max(1, int(2 * S))
    pad = int(16 * S)
    line_gap = int(30 * S)
    dot_r = max(6, int(8 * S))
    sub_lines = sub_text if isinstance(sub_text, list) else ([sub_text] if sub_text else [])
    lines = [title, main_text] + sub_lines
    max_w = 0
    for i, t in enumerate(lines):
        sc = title_scale if i == 0 else status_scale if i == 1 else sub_scale
        max_w = max(max_w, cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, sc, thick)[0][0])
    w = max_w + pad * 2 + int(35 * S)
    h = pad * 2 + line_gap * len(lines)
    bottom_bar_h = int(95 * S)
    if anchor == "top_right":
        x = img_w - w - 20
        y = y_offset
    elif anchor == "bottom_left":
        x = 20
        y = img_h - bottom_bar_h - h - 20
    elif anchor == "bottom_center":
        x = img_w // 2 - w // 2
        y = img_h - bottom_bar_h - h - 20
        y = max(int(img_h * 0.68), y)
    elif anchor == "bottom_right":
        x = img_w - w - 20
        y = img_h - bottom_bar_h - h - 20
    else:
        x = 20
        y = y_offset
    y = max(5, min(y, img_h - bottom_bar_h - h - 5))
    x = max(5, min(x, img_w - w - 5))
    blend_box(image, x, y, w, h, alpha=0.66)
    color = level_color(level)
    put_text(
        image,
        title,
        (x + pad, y + pad + int(18 * S)),
        title_scale,
        COLOR_TEXT,
        thick,
    )
    cy = y + pad + line_gap + int(5 * S)
    cv2.circle(
        image,
        (x + pad + dot_r, cy - int(8 * S)),
        dot_r,
        color,
        -1,
        cv2.LINE_AA,
    )
    put_text(
        image,
        main_text,
        (x + pad + int(28 * S), cy),
        status_scale,
        color,
        thick,
    )
    max_text_width = w - pad * 2
    for j, st in enumerate(sub_lines):
        fitted = fit_text_to_width(st, max_text_width, sub_scale, thick)
        put_text(
            image,
            fitted,
            (x + pad, y + pad + line_gap * (j + 3) - int(8 * S)),
            sub_scale,
            COLOR_TEXT,
            thick,
        )
def draw_bottom_legend(image, tip):
    img_h, img_w = image.shape[:2]
    S = max(img_h, img_w) / 900.0
    bar_h = int(95 * S)
    y = img_h - bar_h
    overlay = image.copy()
    cv2.rectangle(overlay, (0, y), (img_w, img_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.78, image, 0.22, 0, image)
    scale = max(0.36, 0.45 * S)
    thick = max(1, int(2 * S))
    legend_y = y + int(35 * S)
    tip_y = y + int(70 * S)
    x = int(65 * S)
    items = [
        (COLOR_GOOD, "GOOD"),
        (COLOR_WARN, "WARNING"),
        (COLOR_BAD, "ERROR"),
    ]
    for color, label in items:
        cv2.circle(
            image,
            (x, legend_y - int(6 * S)),
            max(6, int(8 * S)),
            color,
            -1,
            cv2.LINE_AA,
        )
        put_text(
            image,
            label,
            (x + int(24 * S), legend_y),
            scale,
            COLOR_TEXT,
            thick,
        )
        x += int(165 * S)
    prefix = "TIP:"
    tip_x = int(65 * S)
    put_text(image, prefix, (tip_x, tip_y), scale, COLOR_GOOD, thick)
    prefix_w = cv2.getTextSize(prefix, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]
    text_x = tip_x + prefix_w + int(16 * S)
    max_width = img_w - text_x - int(25 * S)
    clipped_tip = fit_text_to_width(tip, max_width, scale, thick)
    put_text(image, clipped_tip, (text_x, tip_y), scale, COLOR_TEXT, thick)

def draw_pose_only(image, result):
    if result is None:
        return
    img_h, img_w = image.shape[:2]
    S = max(img_h, img_w) / 600.0
    line_thick = max(2, int(4 * S))
    torso_thick = max(2, int(3 * S))
    drop_thick = max(1, int(2 * S))
    joint_r = max(5, int(9 * S))
    elbow_r = max(7, int(13 * S))
    outline = max(1, int(2 * S))
    shoulder = tuple(map(int, xy(result["shoulder"])))
    elbow = tuple(map(int, xy(result["elbow"])))
    wrist = tuple(map(int, xy(result["wrist"])))
    hip = tuple(map(int, xy(result["hip"])))
    cv2.line(image, shoulder, hip, COLOR_TORSO, torso_thick, cv2.LINE_AA)
    cv2.line(image, shoulder, elbow, COLOR_BONE, line_thick, cv2.LINE_AA)
    cv2.line(image, elbow, wrist, COLOR_BONE, line_thick, cv2.LINE_AA)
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
        cv2.circle(image, pt, joint_r, (25, 25, 25), outline, cv2.LINE_AA)
    cv2.circle(image, elbow, elbow_r, result["elbow_color"], -1, cv2.LINE_AA)
    cv2.circle(image, elbow, elbow_r, (25, 25, 25), outline, cv2.LINE_AA)

def draw_front_torso_guide(image, points):
    needed = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
    if not all(k in points for k in needed):
        return
    ls = tuple(map(int, xy(points["left_shoulder"])))
    rs = tuple(map(int, xy(points["right_shoulder"])))
    lh = tuple(map(int, xy(points["left_hip"])))
    rh = tuple(map(int, xy(points["right_hip"])))
    guide = (235, 235, 235)
    cv2.line(image, ls, rs, guide, 1, cv2.LINE_AA)
    cv2.line(image, rs, rh, guide, 1, cv2.LINE_AA)
    cv2.line(image, rh, lh, guide, 1, cv2.LINE_AA)
    cv2.line(image, lh, ls, guide, 1, cv2.LINE_AA)

def result_by_side(results, side):
    for r in results:
        if r is not None and r.get("side") == side:
            return r
    return None

def combined_level(*levels):
    return max(levels, key=level_rank)

def draw_side_interface(image, results):
    draw_title_pill(image, "SIDE VIEW", "top_left")
    active = [r for r in results if r is not None]
    if not active:
        draw_status_card(image, "OVERALL", LEVEL_ERROR, "ERROR", "No arm detected", "top_left", 95)
        draw_bottom_legend(image, "Move into frame and keep your body visible.")
        return
    main = active[0]
    for r in active:
        if level_rank(r["elbow_level"]) > level_rank(main["elbow_level"]):
            main = r
    elbow_level = main["elbow_level"] if main["elbow_level"] != LEVEL_INFO else LEVEL_GOOD
    elbow_main = level_text(elbow_level)
    elbow_sub = "Elbow close to torso" if elbow_level == LEVEL_GOOD else main["elbow_tip"]
    spine_level = main["spine_level"]
    spine_main = level_text(spine_level)
    spine_sub = f"{main['spine_angle']:.1f} deg" if spine_level == LEVEL_GOOD else main["spine_tip"]
    draw_status_card(image, f"{main['side'].upper()} ARM", elbow_level, elbow_main, elbow_sub, "top_left", 115)
    draw_status_card(image, "SPINE", spine_level, spine_main, spine_sub, "bottom_left", 95)
    # Bottom tip should be an instruction/correction, not a repeat of the error text.
    # Example: if the error says "Elbow backward too far", the tip says
    # "Bring elbow forward and keep it close to torso."
    if elbow_level in [LEVEL_WARNING, LEVEL_ERROR]:
        status = main.get("elbow_status", "")
        if "BACKWARD" in status:
            tip = "Bring elbow forward and keep it close to torso."
        elif "FORWARD" in status:
            tip = "Move elbow backward and keep it close to torso."
        elif "FLARED" in status or "FLARE" in status:
            tip = "Keep elbow close to your torso."
        else:
            tip = "Keep elbow close to torso."
    elif spine_level == LEVEL_ERROR:
        tip = "Stand upright and avoid leaning during the curl."
    else:
        tip = "Keep elbow close to torso and avoid leaning."

    draw_bottom_legend(image, tip)

def first_front_issue(left, right, symmetry):
    messages = []
    if left and left["spine_level"] == LEVEL_ERROR:
        messages.append(f"LEFT: {left['spine_tip']}")
    if right and right["spine_level"] == LEVEL_ERROR:
        messages.append(f"RIGHT: {right['spine_tip']}")
    if left and left["elbow_level"] in [LEVEL_WARNING, LEVEL_ERROR]:
        messages.append(f"LEFT: {left['elbow_tip']}")
    if right and right["elbow_level"] in [LEVEL_WARNING, LEVEL_ERROR]:
        messages.append(f"RIGHT: {right['elbow_tip']}")
    if symmetry and symmetry["level"] in [LEVEL_WARNING, LEVEL_ERROR]:
        messages.append(symmetry["tip"])
    return messages[0] if messages else "Good form!"

def draw_front_interface(image, results, symmetry, points):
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
    if symmetry:
        levels.append(symmetry["level"])
    levels = levels or [LEVEL_ERROR]
    overall = combined_level(*levels)
    overall_text = level_text(overall)
    overall_sub = "Good form!" if overall == LEVEL_GOOD else first_front_issue(left, right, symmetry)
    draw_status_card(image, "OVERALL", overall, overall_text, overall_sub, "top_right", 45)
    if left:
        lvl = left["elbow_level"] if left["elbow_level"] != LEVEL_INFO else LEVEL_GOOD
        txt = level_text(lvl)
        sub = "Elbow close to torso" if lvl == LEVEL_GOOD else left["elbow_tip"]
        draw_status_card(image, "LEFT ARM", lvl, txt, sub, "bottom_left", 75)
    if symmetry:
        lvl = symmetry["level"]
        txt = level_text(lvl)
        sub = f"{symmetry['diff']:.1f} deg difference" if lvl == LEVEL_GOOD else symmetry["tip"]
        draw_status_card(image, "SYMMETRY", lvl, txt, sub, "bottom_center", 75)
    if right:
        lvl = right["elbow_level"] if right["elbow_level"] != LEVEL_INFO else LEVEL_GOOD
        txt = level_text(lvl)
        sub = "Elbow close to torso" if lvl == LEVEL_GOOD else right["elbow_tip"]
        draw_status_card(image, "RIGHT ARM", lvl, txt, sub, "bottom_right", 75)
    if overall == LEVEL_GOOD:
        tip = "Keep elbows close to your torso and move both arms evenly."
    elif symmetry is not None and symmetry["level"] in [LEVEL_WARNING, LEVEL_ERROR]:
        # Symmetry issue means the arms are not moving together,
        # so the correction should not mention elbow position.
        tip = "Move both arms together at the same speed."
    else:
        issue = overall_sub.upper()
        if "LEFT" in issue and ("FLARE" in issue or "ELBOW" in issue):
            tip = "Tuck your left elbow closer to your torso."
        elif "RIGHT" in issue and ("FLARE" in issue or "ELBOW" in issue):
            tip = "Tuck your right elbow closer to your torso."
        elif "BOTH" in issue or "ELBOW" in issue or "FLARE" in issue:
            tip = "Keep both elbows close to your torso."
        elif "SPINE" in issue or "LEAN" in issue:
            tip = "Stand upright and avoid leaning during the curl."
        else:
            tip = "Fix the highlighted issue and keep your form controlled."
    draw_bottom_legend(image, tip)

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
            alt_path_fn = os.path.join(MUSCLE_BUILDING_TEST_IMAGES, os.path.basename(image_path))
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
    view, view_ratio = detect_view(points)
    print(f"\nDetected view: {view.upper()} | shoulder-width ratio: {view_ratio:.3f}")
    results = []
    symmetry = None
    if view == "front":
        left_result = check_front_view(points, "left")
        right_result = check_front_view(points, "right")
        symmetry = check_front_symmetry(points)
        results = [left_result, right_result]
    elif view == "side":
        left_result = check_side_view(points, "left")
        right_result = check_side_view(points, "right")
        results = [left_result, right_result]
    else:
        print("Three-quarter view detected. Using side-view validations.")
        left_result = check_side_view(points, "left")
        right_result = check_side_view(points, "right")
        results = [left_result, right_result]
        view = "side"
    for result in results:
        if result is None:
            continue
        position = "UP" if result["is_up"] else "DOWN" if result["is_down"] else "MID-REP"
        print(f"\n{'=' * 50}")
        print(f"  {result['side'].upper()} ARM - {result['view'].upper()} VIEW")
        print(f"{'=' * 50}")
        print(f"  Arm position   : {result['elbow_angle']:.1f} deg -> {position}")
        print(f"  Spine [{result['spine_level']}] : {result['spine_angle']:.1f} deg -> {result['spine_status']}")
        print(f"  Elbow [{result['elbow_level']}] : {result['elbow_status']}")
        print(f"  Tip            : {result['elbow_tip']}")
        if result["view"] == "side":
            print(
                f"  (signed ratio: {result['signed_ratio']:+.3f} | "
                f"torso length: {result['torso_length']:.0f}px | "
                f"z offset: {result['elbow_depth_offset']:+.4f})"
            )
        if result["view"] == "front":
            print(
                f"  (flare ratio: {result['flare_ratio']:.3f} | "
                f"shoulder width: {result['shoulder_width']:.0f}px)"
            )
    if symmetry is not None:
        print(f"\n{'=' * 50}")
        print("  FRONT VIEW SYMMETRY")
        print(f"{'=' * 50}")
        print(f"  Symmetry [{symmetry['level']}]: {symmetry['status']}")
        print(f"  Left angle  : {symmetry['left_angle']:.1f} deg")
        print(f"  Right angle : {symmetry['right_angle']:.1f} deg")
        print(f"  Difference  : {symmetry['diff']:.1f} deg")
        print(f"  Tip         : {symmetry['tip']}")
    for result in results:
        draw_pose_only(image, result)
    if view == "front":
        draw_front_interface(image, results, symmetry, points)
    else:
        draw_side_interface(image, results)
    output_path = None
    if len(sys.argv) >= 3:
        output_path = sys.argv[2]
        if os.path.isdir(output_path):
            stem = os.path.splitext(os.path.basename(image_path))[0]
            output_path = os.path.join(output_path, f"{stem}_result.jpg")
    if output_path is None:
        stem = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(MUSCLE_BUILDING_PROCESSED_IMAGES, f"{stem}_result.jpg")
    cv2.imwrite(output_path, image)
    print(f"\nSaved annotated image -> {output_path}")
if __name__ == "__main__":
    main()