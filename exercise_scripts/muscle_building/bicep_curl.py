"""
bicep_curl_checker.py  (using pose_landmarker_full.task)

v2 CHANGES vs. previous version:
  1. FIXED the facing-direction bug: classification no longer infers
     "which way the person faces" from `hip_x - shoulder_x` (that value
     is dominated by SPINE LEAN, not facing, and can silently flip
     forward/backward labels as lean changes). Facing is now determined
     ONCE from shoulder x-ordering (see determine_facing()), which is
     stable across a rep.
  2. NEW elbow state table, exactly as specified:
        ARM DOWN + elbow far forward    -> ERROR
        ARM DOWN + elbow far backward   -> ERROR
        ARM DOWN + elbow minor forward  -> WARNING (forward)
        ARM DOWN + elbow minor backward -> WARNING (backward)
        ARM DOWN + elbow centered       -> INFO  (good resting position)
        ARM UP   + elbow far forward    -> ERROR
        ARM UP   + elbow far backward   -> ERROR
        ARM UP   + elbow minor forward  -> WARNING (forward)
        ARM UP   + elbow minor backward -> WARNING (backward)
        ARM UP   + elbow centered       -> GOOD
  3. Spine check is fully independent of elbow logic: spine angle over
     threshold -> ERROR regardless of elbow state, and is shown as a
     separate line.
  4. elbow_distance is NORMALIZED (ratio of torso length) — resolution-
     independent, unchanged from before.
  5. draw_result shows clear separate ERROR/WARNING/GOOD/INFO messages
     for elbow and spine.
CALIBRATION NOTE (read this before trusting forward/backward labels):
  classify_drift_direction() maps signed_ratio's sign to "forward" or
  "backward" based on `facing`. That sign mapping depends on your
  camera's coordinate convention and must be verified against at least
  one real frame where the elbow is visibly forward or backward. It was
  verified against the example image used during development (right arm,
  side-view, elbow visibly pulled back -> facing="left" gave the correct
  "backward" label). If your camera setup or filming side differs,
  re-verify by printing signed_ratio on a known frame before trusting
  the labels.

HOW TO RUN:
    pip install mediapipe opencv-python numpy
    python3 bicep_curl_checker.py your_photo.jpg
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
# ── Path Configuration ────────────────────────────────────────────────────────
_THIS_DIR     = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_ROOT = os.path.dirname(_THIS_DIR)
MODELS_DIR = os.path.join(_SCRIPTS_ROOT, "models")
MODEL_FILE = os.path.join(MODELS_DIR, "pose_landmarker_full.task")
MUSCLE_BUILDING_IMAGES_DIR       = os.path.join(_SCRIPTS_ROOT, "images", "muscle_building")
MUSCLE_BUILDING_TEST_IMAGES      = os.path.join(MUSCLE_BUILDING_IMAGES_DIR, "test_images")
MUSCLE_BUILDING_PROCESSED_IMAGES = os.path.join(MUSCLE_BUILDING_IMAGES_DIR, "processed_images")
MUSCLE_BUILDING_VIDEOS_DIR       = os.path.join(_SCRIPTS_ROOT, "videos", "muscle_building")
MUSCLE_BUILDING_TEST_VIDEOS      = os.path.join(MUSCLE_BUILDING_VIDEOS_DIR, "test_videos")
MUSCLE_BUILDING_PROCESSED_VIDEOS = os.path.join(MUSCLE_BUILDING_VIDEOS_DIR, "processed_videos")
def ensure_directories():
    for d in [MODELS_DIR, MUSCLE_BUILDING_TEST_IMAGES, MUSCLE_BUILDING_PROCESSED_IMAGES,
              MUSCLE_BUILDING_TEST_VIDEOS, MUSCLE_BUILDING_PROCESSED_VIDEOS]:
        os.makedirs(d, exist_ok=True)
ensure_directories()
# ----------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------
ARM_DOWN_ANGLE  = 160   # elbow angle >= this  -> arm is "DOWN" (start position)
ARM_UP_ANGLE    = 30    # elbow angle <= this  -> arm is "UP"   (curled)
SPINE_MAX_LEAN  = 12    # degrees before spine is flagged as leaning (ERROR)
# Elbow-to-torso thresholds, expressed as a RATIO of torso length so they
# work identically on any image resolution.
ELBOW_CENTER_RATIO = 0.12   # |ratio| <= this  -> centered / good
ELBOW_MINOR_RATIO  = 0.25   # this < |ratio| <= MINOR -> minor drift (WARNING)
# |ratio| > ELBOW_MINOR_RATIO                  -> major drift (ERROR)
# Landmark indices (pose_landmarker_full)
LEFT_SHOULDER,  RIGHT_SHOULDER  = 11, 12
LEFT_ELBOW,     RIGHT_ELBOW     = 13, 14
LEFT_WRIST,     RIGHT_WRIST     = 15, 16
LEFT_HIP,       RIGHT_HIP       = 23, 24
# ── Visual style ──────────────────────────────────────────────────────
COLOR_BONE          = (180, 180, 180)
COLOR_TORSO         = (200, 130,  60)
COLOR_DROP          = (220, 220, 220)
COLOR_JOINT         = (255, 255, 255)
COLOR_GOOD          = ( 60, 200,  60)   # green  – good form
COLOR_INFO          = (220, 220, 220)   # light gray – neutral info
COLOR_WARN          = ( 30, 180, 220)   # yellow – warning
COLOR_BAD           = ( 60,  60, 220)   # red    – error
COLOR_TEXT          = (255, 255, 255)
COLOR_TEXT_SHADOW   = (  0,   0,   0)
# Status severity levels
LEVEL_GOOD    = "GOOD"
LEVEL_INFO    = "INFO"
LEVEL_WARNING = "WARNING"
LEVEL_ERROR   = "ERROR"
# Model download
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "pose_landmarker/pose_landmarker_full/float16/latest/"
              "pose_landmarker_full.task")
def ensure_model_downloaded():
    if not os.path.exists(MODEL_FILE):
        print(f"Downloading pose model to {MODEL_FILE} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        print("Download complete.")
    return MODEL_FILE
# ----------------------------------------------------------------------
# MATH HELPERS
# ----------------------------------------------------------------------
def angle_between_three_points(a, b, c):
    """
    Angle AT point B formed by the rays B->A and B->C.
    For the elbow: a=shoulder, b=elbow, c=wrist.
      arm straight (down) -> ~180 deg
      arm fully curled    -> ~30-50 deg
    """
    ax, ay = a;  bx, by = b;  cx, cy = c
    v1 = (ax - bx, ay - by)
    v2 = (cx - bx, cy - by)
    dot   = v1[0]*v2[0] + v1[1]*v2[1]
    len1  = math.hypot(*v1)
    len2  = math.hypot(*v2)
    cos_a = max(-1.0, min(1.0, dot / (len1 * len2 + 1e-9)))
    return math.degrees(math.acos(cos_a))


def spine_lean_angle(hip, shoulder):
    """
    Angle between the torso vector and the vertical axis.
    Returns 0 deg when the spine is perfectly vertical; larger when leaning.
    Image-coordinate note: Y increases DOWNWARD in pixel space.
    The torso vector = shoulder - hip points UPWARD (negative Y).
    The vertical reference for "straight up" is therefore (0, -1).
    """
    hx, hy = hip;  sx, sy = shoulder
    torso = (sx - hx, sy - hy)          # points upward in pixel space
    vertical = (0.0, -1.0)              # "straight up" in pixel coords
    dot    = torso[0]*vertical[0] + torso[1]*vertical[1]
    length = math.hypot(*torso)
    cos_a  = max(-1.0, min(1.0, dot / (length + 1e-9)))
    return math.degrees(math.acos(cos_a))


def signed_elbow_position(elbow, shoulder, hip):
    """
    Returns a SIGNED, NORMALIZED ratio describing where the elbow sits
    relative to the shoulder->hip torso line, using the 2-D cross
    product of:
        A = hip - shoulder      (torso direction)
        B = elbow - shoulder    (shoulder -> elbow)

    cross = Ax*By - Ay*Bx, divided by torso_length^2 to normalize.

    IMPORTANT: the SIGN of this value is just a rotational convention
    (which side of the torso line the elbow is on in image space). It
    does NOT by itself mean "forward" or "backward" — that mapping
    must be assigned externally based on which way the body is facing
    (see determine_facing() / classify_drift_direction() below). Do
    NOT infer facing from hip-shoulder x-delta; that drifts with spine
    lean and will flip the mapping incorrectly.
    """
    ex, ey = elbow
    sx, sy = shoulder
    hx, hy = hip

    torso_dx = hx - sx
    torso_dy = hy - sy
    torso_len = math.hypot(torso_dx, torso_dy)
    if torso_len < 1e-9:
        return 0.0

    elbow_dx = ex - sx
    elbow_dy = ey - sy

    cross = torso_dx * elbow_dy - torso_dy * elbow_dx
    signed_ratio = cross / (torso_len * torso_len)
    return signed_ratio


# ----------------------------------------------------------------------
# FACING DETERMINATION  (fixes the old torso_dx-based bug)
# ----------------------------------------------------------------------
def determine_facing(points, side, camera_side_hint=None):
    """
    Decide which way the body is facing using a STABLE signal —
    shoulder x-ordering — rather than hip-shoulder drift (which
    changes with spine lean and previously caused incorrect
    forward/backward flips).

    Priority:
      1. If both shoulders are visible, use their x-ordering. This
         works for front-on or back-on shots and is not affected by
         spine lean.
      2. If only one side's landmarks are visible (a true side-view
         shot, as in a side-angle gym photo), shoulder ordering alone
         can't disambiguate. In that case, pass `camera_side_hint`
         explicitly ("left" or "right" = which side of the body faces
         the camera) based on how the video/photo was filmed. This is
         a one-time setup fact about the shot, not something to infer
         per-frame.
      3. If no hint is given and only one shoulder is visible, default
         to "right" but treat forward/backward labels as unverified
         until checked against a real frame (see module docstring).

    Returns "left" or "right".
    """
    if camera_side_hint in ("left", "right"):
        return camera_side_hint

    ls = points.get("left_shoulder")
    rs = points.get("right_shoulder")

    if ls is not None and rs is not None:
        facing_right = ls[0] < rs[0]
        return "right" if facing_right else "left"

    # Side-view fallback — unverified default, documented rather than guessed.
    return "right"


def classify_drift_magnitude(abs_ratio):
    """Pure magnitude bucket, independent of direction."""
    if abs_ratio <= ELBOW_CENTER_RATIO:
        return "centered"
    elif abs_ratio <= ELBOW_MINOR_RATIO:
        return "minor"
    else:
        return "major"


def classify_drift_direction(signed_ratio, facing):
    """
    Maps the sign of signed_ratio to a stable "forward"/"backward"
    label given a fixed facing direction.

    CALIBRATION: this mapping was verified against a real side-view
    frame (right arm, facing="left", visibly-backward elbow ->
    signed_ratio = +0.302 -> correctly labeled "backward"). If you
    change which side of the body is filmed, re-verify this mapping
    on one known frame before trusting it.
    """
    if facing == "right":
        return "forward" if signed_ratio > 0 else "backward"
    else:
        return "forward" if signed_ratio < 0 else "backward"


# ----------------------------------------------------------------------
# CLASSIFICATION — full state table
# ----------------------------------------------------------------------
def classify_elbow(signed_ratio, elbow_angle, facing):
    """
    Implements:
      ARM DOWN + elbow far forward    -> ERROR
      ARM DOWN + elbow far backward   -> ERROR
      ARM DOWN + elbow minor forward  -> WARNING (forward)
      ARM DOWN + elbow minor backward -> WARNING (backward)
      ARM DOWN + elbow centered       -> INFO  (good resting position)
      ARM UP   + elbow far forward    -> ERROR
      ARM UP   + elbow far backward   -> ERROR
      ARM UP   + elbow minor forward  -> WARNING (forward)
      ARM UP   + elbow minor backward -> WARNING (backward)
      ARM UP   + elbow centered       -> GOOD

    Returns (level, status_text, color_bgr, detail_text)
    """
    abs_ratio = abs(signed_ratio)
    magnitude = classify_drift_magnitude(abs_ratio)
    direction = classify_drift_direction(signed_ratio, facing)

    is_down = elbow_angle >= ARM_DOWN_ANGLE
    is_up   = elbow_angle <= ARM_UP_ANGLE
    phase   = "DOWN" if is_down else ("UP" if is_up else "MID")

    if magnitude == "centered":
        if is_down:
            return (LEVEL_INFO, "NEAR RIBCAGE", COLOR_INFO,
                     "Arm down, elbow centered - good resting position")
        else:
            return (LEVEL_GOOD, "NEAR RIBCAGE", COLOR_GOOD,
                     "Elbow tight to ribcage - perfect")

    if magnitude == "minor":
        status = "DRIFT FORWARD" if direction == "forward" else "DRIFT BACKWARD"
        return (LEVEL_WARNING, status, COLOR_WARN,
                 f"Elbow drifting {direction} slightly - tuck in")

    # major drift
    status = "TOO FAR FORWARD" if direction == "forward" else "TOO FAR BACKWARD"
    return (LEVEL_ERROR, status, COLOR_BAD,
             f"Elbow {direction} too far ({phase}) - fix form")


def classify_spine(spine_angle):
    """
    Spine check, fully independent of elbow logic.
    Returns (level, status_text, color_bgr, detail_text)
    """
    if spine_angle <= SPINE_MAX_LEAN:
        return (LEVEL_GOOD, "STRAIGHT", COLOR_GOOD,
                f"Spine straight ({spine_angle:.1f} deg)")
    else:
        return (LEVEL_ERROR, "LEANING", COLOR_BAD,
                f"Spine leaning {spine_angle:.1f} deg - stand upright")


# ----------------------------------------------------------------------
# POSE DETECTION
# ----------------------------------------------------------------------
def get_body_points(image_bgr, model_path):
    height, width = image_bgr.shape[:2]
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
    )
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.pose_landmarks:
        return None

    landmarks_list = result.pose_landmarks[0]
    index_map = {
        "left_shoulder":  LEFT_SHOULDER,
        "left_elbow":     LEFT_ELBOW,
        "left_wrist":     LEFT_WRIST,
        "left_hip":       LEFT_HIP,
        "right_shoulder": RIGHT_SHOULDER,
        "right_elbow":    RIGHT_ELBOW,
        "right_wrist":    RIGHT_WRIST,
        "right_hip":      RIGHT_HIP,
    }
    points = {}
    for name, idx in index_map.items():
        lm = landmarks_list[idx]
        if lm.visibility > 0.5:
            points[name] = (lm.x * width, lm.y * height)
    return points


# ----------------------------------------------------------------------
# ANALYSE ONE SIDE
# ----------------------------------------------------------------------
def check_one_side(points, side, camera_side_hint=None):
    needed = [f"{side}_shoulder", f"{side}_elbow",
              f"{side}_wrist",    f"{side}_hip"]
    if not all(k in points for k in needed):
        return None

    shoulder = points[f"{side}_shoulder"]
    elbow    = points[f"{side}_elbow"]
    wrist    = points[f"{side}_wrist"]
    hip      = points[f"{side}_hip"]

    # 1. Elbow angle (arm curl progress)
    elbow_angle = angle_between_three_points(shoulder, elbow, wrist)

    # 2. Spine lean
    spine_angle = spine_lean_angle(hip, shoulder)

    # 3. Normalized signed elbow position
    signed_ratio = signed_elbow_position(elbow, shoulder, hip)

    # 4. Torso length (for reference / display)
    torso_length = math.hypot(shoulder[0] - hip[0],
                               shoulder[1] - hip[1])

    # 5. Facing direction — determined once from a stable signal,
    #    NOT from hip-shoulder drift.
    facing = determine_facing(points, side, camera_side_hint=camera_side_hint)

    # 6. Classify elbow per the full state table
    elbow_level, elbow_status, elbow_color, elbow_tip = classify_elbow(
        signed_ratio, elbow_angle, facing)

    # 7. Classify spine, independently
    spine_level, spine_status, spine_color, spine_tip = classify_spine(spine_angle)

    return {
        "side":           side,
        "shoulder":       shoulder,
        "elbow":          elbow,
        "wrist":          wrist,
        "hip":            hip,
        "elbow_angle":    elbow_angle,
        "spine_angle":    spine_angle,
        "torso_length":   torso_length,
        "signed_ratio":   signed_ratio,
        "facing":         facing,
        "elbow_level":    elbow_level,    # GOOD / INFO / WARNING / ERROR
        "elbow_status":   elbow_status,   # "NEAR RIBCAGE" / "DRIFT FORWARD" / ...
        "elbow_color":    elbow_color,
        "elbow_tip":      elbow_tip,
        "spine_level":    spine_level,
        "spine_status":   spine_status,
        "spine_color":    spine_color,
        "spine_tip":      spine_tip,
        "is_down":        elbow_angle >= ARM_DOWN_ANGLE,
        "is_up":          elbow_angle <= ARM_UP_ANGLE,
    }


# ----------------------------------------------------------------------
# DRAW
# ----------------------------------------------------------------------
def draw_result(image, result):
    if result is None:
        return

    img_h, img_w = image.shape[:2]
    S = max(img_h, img_w) / 600.0

    line_thick    = max(2, int(4  * S))
    torso_thick   = max(2, int(3  * S))
    drop_thick    = max(1, int(2  * S))
    joint_r       = max(6, int(12 * S))
    elbow_r       = max(8, int(18 * S))
    outline_thick = max(1, int(2  * S))
    font_scale    = max(0.45, 0.65 * S)
    font_thick    = max(1, int(2  * S))
    line_height   = max(22, int(34 * S))
    pad           = max(6,  int(10 * S))

    shoulder = tuple(map(int, result["shoulder"]))
    elbow    = tuple(map(int, result["elbow"]))
    wrist    = tuple(map(int, result["wrist"]))
    hip      = tuple(map(int, result["hip"]))

    # -- Skeleton ---------------------------------------------------------
    cv2.line(image, shoulder, hip,   COLOR_TORSO, torso_thick, cv2.LINE_AA)
    cv2.line(image, shoulder, elbow, COLOR_BONE,  line_thick,  cv2.LINE_AA)
    cv2.line(image, elbow,    wrist, COLOR_BONE,  line_thick,  cv2.LINE_AA)

    # -- Perpendicular drop line from elbow to torso ----------------------
    sx, sy = result["shoulder"]
    hx, hy = result["hip"]
    ex, ey = result["elbow"]
    ldx, ldy = hx - sx, hy - sy
    ll2 = ldx**2 + ldy**2
    if ll2 > 1e-9:
        t    = ((ex - sx)*ldx + (ey - sy)*ldy) / ll2
        foot = (int(sx + t*ldx), int(sy + t*ldy))
        cv2.line(image, elbow, foot, COLOR_DROP, drop_thick, cv2.LINE_AA)

    # -- Joints -------------------------------------------------------------
    elbow_color = result["elbow_color"]
    for pt in (shoulder, hip, wrist):
        cv2.circle(image, pt, joint_r, COLOR_JOINT,  -1, cv2.LINE_AA)
        cv2.circle(image, pt, joint_r, (30, 30, 30), outline_thick, cv2.LINE_AA)
    cv2.circle(image, elbow, elbow_r, elbow_color,  -1, cv2.LINE_AA)
    cv2.circle(image, elbow, elbow_r, (30, 30, 30), outline_thick, cv2.LINE_AA)

    # -- Text panel -----------------------------------------------------------
    position = "UP" if result["is_up"] else ("DOWN" if result["is_down"] else "MID")

    lines_and_colors = [
        (f"{result['side'].upper()} ARM  |  "
         f"{result['elbow_angle']:.0f} deg  [{position}]",     COLOR_TEXT),
        (f"Spine [{result['spine_level']}]: {result['spine_angle']:.1f} deg "
         f"-> {result['spine_status']}",                       result["spine_color"]),
        (f"Elbow [{result['elbow_level']}]: {result['elbow_status']}", result["elbow_color"]),
        (f"  {result['elbow_tip']}",                            COLOR_TEXT),
    ]
    max_w = 0
    for text, _ in lines_and_colors:
        (tw, _), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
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
    cv2.rectangle(overlay,
                  (text_x - pad, text_y - pad),
                  (text_x + box_w, text_y + box_h),
                  (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.68, image, 0.32, 0, image)

    for i, (text, color) in enumerate(lines_and_colors):
        y = text_y + i * line_height + line_height - pad
        cv2.putText(image, text, (text_x + 1, y + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    COLOR_TEXT_SHADOW, font_thick + 1, cv2.LINE_AA)
        cv2.putText(image, text, (text_x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    color, font_thick, cv2.LINE_AA)


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python bicep_curl_checker.py <image_path> [output_path] [camera_side_hint: left|right]")
        return

    image_path = sys.argv[1]

    # Optional 3rd arg: explicit camera-side hint for side-view shots
    # ("left" or "right" = which side of the body faces the camera).
    # This avoids guessing facing from an unreliable signal.
    camera_side_hint = None
    if len(sys.argv) >= 4 and sys.argv[3] in ("left", "right"):
        camera_side_hint = sys.argv[3]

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
    points     = get_body_points(image, model_path)
    if points is None:
        print("No person detected in this image.")
        return

    left_result  = check_one_side(points, "left",  camera_side_hint=camera_side_hint)
    right_result = check_one_side(points, "right", camera_side_hint=camera_side_hint)

    for result in (left_result, right_result):
        if result is None:
            continue
        position = ("UP"  if result["is_up"]   else
                    "DOWN" if result["is_down"] else "MID-REP")
        print(f"\n{'='*50}")
        print(f"  {result['side'].upper()} SIDE  (facing: {result['facing']})")
        print(f"{'='*50}")
        print(f"  Arm position   : {result['elbow_angle']:.1f} deg  -> {position}")
        print(f"  Spine [{result['spine_level']}]  : {result['spine_angle']:.1f} deg  -> {result['spine_status']}")
        print(f"  Elbow [{result['elbow_level']}] : {result['elbow_status']}")
        print(f"  Tip            : {result['elbow_tip']}")
        print(f"  (signed ratio  : {result['signed_ratio']:+.3f}  |  "
              f"torso length: {result['torso_length']:.0f} px)")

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
        output_path = os.path.join(MUSCLE_BUILDING_PROCESSED_IMAGES, f"{stem}_result.jpg")

    cv2.imwrite(output_path, image)
    print(f"\nSaved annotated image -> {output_path}")

if __name__ == "__main__":
    main()