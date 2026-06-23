import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import sys
import time
import threading
from PIL import Image
# ── Path Configuration ────────────────────────────────────────────────────────
_THIS_DIR     = os.path.dirname(os.path.abspath(__file__))      # weight_loss/
_SCRIPTS_ROOT = os.path.dirname(_THIS_DIR)                      # exercise_scripts/
# Shared model file location
MODELS_DIR = os.path.join(_SCRIPTS_ROOT, "models")
MODEL_FILE = os.path.join(MODELS_DIR, "pose_landmarker_full.task")
# Images root
WEIGHT_LOSS_IMAGES_DIR       = os.path.join(_SCRIPTS_ROOT, "images", "weight_loss")
WEIGHT_LOSS_TEST_IMAGES      = os.path.join(WEIGHT_LOSS_IMAGES_DIR, "test_images")
WEIGHT_LOSS_PROCESSED_IMAGES = os.path.join(WEIGHT_LOSS_IMAGES_DIR, "processed_images")
# Videos root
WEIGHT_LOSS_VIDEOS_DIR       = os.path.join(_SCRIPTS_ROOT, "videos", "weight_loss")
WEIGHT_LOSS_TEST_VIDEOS      = os.path.join(WEIGHT_LOSS_VIDEOS_DIR, "test_videos")
WEIGHT_LOSS_PROCESSED_VIDEOS = os.path.join(WEIGHT_LOSS_VIDEOS_DIR, "processed_videos")
# Helper to ensure directories exist
def ensure_directories():
    for d in [MODELS_DIR, WEIGHT_LOSS_TEST_IMAGES, WEIGHT_LOSS_PROCESSED_IMAGES, WEIGHT_LOSS_TEST_VIDEOS, WEIGHT_LOSS_PROCESSED_VIDEOS]:
        os.makedirs(d, exist_ok=True)
ensure_directories()
# ──────────────────────────────────────────────────────────────────────────────
# Landmark index constants  (MediaPipe 33-point skeleton)
# ──────────────────────────────────────────────────────────────────────────────
L_SHOULDER = 11 ;  R_SHOULDER = 12
L_HIP      = 23 ;  R_HIP      = 24
L_KNEE     = 25 ;  R_KNEE     = 26
L_ANKLE    = 27 ;  R_ANKLE    = 28
L_HEEL     = 29 ;  R_HEEL     = 30
L_FOOT_IDX = 31 ;  R_FOOT_IDX = 32
# ──────────────────────────────────────────────────────────────────────────────
# Tuning constants
# ──────────────────────────────────────────────────────────────────────────────
MIN_VIS = 0.50               # min visibility to trust a landmark for drawing
HEEL_RISE_THRESHOLD = 0.05   # ratio — fallback threshold when no baseline exists.
                              # Measures normalized heel-below-ankle drop.
                              # Flat foot: ~0.10-0.30; lifted heel: drops toward 0 or negative.
TORSO_LEAN_THRESHOLD = 55.0  # degrees — torso forward lean relative to vertical above this = chest dropped
# If the normalised horizontal distance between both hips < this value,
# the person is facing the camera too directly and we warn about the angle.
FRONTAL_HIP_THRESHOLD = 0.10
# If the normalised horizontal gap between left and right knee < this value,
# the person is in a side profile and we should NOT draw the secondary side.
SIDE_PROFILE_KNEE_THRESHOLD = 0.05
# ── Heel-lift relative threshold ─────────────────────────────────────────────
# The heel_rise_signal is documented as "dorsiflexion-independent," but in
# practice it still drifts somewhat as the knee bends deeper, because the
# heel-to-ankle vector direction changes with real ankle dorsiflexion even
# when the heel stays glued to the floor. A single flat 18% threshold was
# tuned for shallow/standing frames and was too tight for deep squats: a
# real flat-footed squat at ~83° knee flexion can show an 18-22% drop from
# standing baseline purely from dorsiflexion, which used to get misread as
# a heel lift. HEEL_DROP_FRACTION_AT_KNEE defines the allowed fractional
# drop from baseline as a function of knee angle (degrees -> fraction),
# interpolated linearly between the listed knee angles. Values come from
# the user's observed flat-footed squat data (knee ~83°, drop ~20-24%);
# adjust the (knee_angle, fraction) pairs below if your camera/calibration
# produces different ratios.
HEEL_DROP_FRACTION_AT_KNEE = [
    (170.0, 0.18),   # near full standing — small allowed drop (catches genuine heel pop on the way down)
    (140.0, 0.20),   # early descent
    (110.0, 0.24),   # parallel-ish
    (90.0,  0.30),   # near parallel/below — dorsiflexion increases, allow more drop
    (70.0,  0.36),   # deep squat — heaviest dorsiflexion, most tolerance needed
]
HEEL_DROP_MIN_ABS = 0.018   # absolute floor so a baseline near 0 doesn't allow an unlimited drop
# Minimum evidence required inside the rep's bottom window before the rep is
# actually failed for heels. This replaces blindly trusting any 3-consecutive
# -frame streak that happened anywhere in the rep (which could be a brief
# noisy patch during the descent/ascent, far from the true bottom).
HEEL_REP_FAIL_MIN_FRAMES = 3
HEEL_REP_FAIL_MIN_FRACTION = 0.25   # OR at least this fraction of bottom-window frames
# Side colors  (BGR)
PRIMARY_COLOR   = (0, 220, 255)   # Bright yellow — primary (analysed) side
SECONDARY_COLOR = (180, 130, 70)  # Muted blue   — secondary (reference) side
STARTING_COLOR  = (255, 191, 0)   # Vibrant light blue — starting/ready/shallow state
JOINT_FILL      = (255, 255, 255) # White dot fill
JOINT_BORDER    = (0, 0, 0)       # Black dot border
# ──────────────────────────────────────────────────────────────────────────────
# Math helpers  — work on 2D (x,y) or 3D (x,y,z) numpy arrays
# ──────────────────────────────────────────────────────────────────────────────
def angle_at_vertex(a, b, c):
    """Angle (degrees) at vertex b formed by rays b→a and b→c."""
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

def angle_from_vertical_3d(top, bottom):
    """
    Angle (degrees) of the line top→bottom relative to the vertical axis.
    In MediaPipe world coords Y points DOWN, so vertical = [0, 1, 0].
    0° = perfectly vertical (upright), 90° = horizontal.
    """
    vec = np.array(bottom) - np.array(top)
    vertical = np.array([0, 1, 0])
    cos = np.dot(vec, vertical) / (np.linalg.norm(vec) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

def heel_rise_signal(w_heel, w_ankle, w_hip, w_knee):
    """
    Computes a heel-lift signal that is INDEPENDENT of ankle dorsiflexion and squat depth.
    In MediaPipe world coords, Y axis points DOWN (positive = lower).
    When the heel is flat on the floor:
      - heel_y is large (heel is far below the ankle)
      - ankle_y < heel_y (ankle is above the heel)
    When the heel is lifted off the floor:
      - heel_y DECREASES (heel rises toward ankle level)
      - (heel_y - ankle_y) shrinks toward 0 or goes negative

    This ratio is normalized by the 3D calf length (knee-to-ankle distance) so it is
    body-size independent, camera-zoom independent, and constant throughout the squat depth.

    Returns a positive float:
      - Normal value (~0.10–0.25): heel is flat on the ground (normal)
      - Small/negative value (<0.05): heel is genuinely lifting off floor

    NOTE: the return value is the normalized heel-below-ankle distance.
    When the heel RISES the signal DECREASES. The tracker uses the
    CHANGE from standing baseline (baseline − current) to detect lifts.
    """
    calf_length_3d = np.linalg.norm(np.array(w_knee) - np.array(w_ankle))
    if calf_length_3d < 1e-4:
        return 0.0  # Degenerate; can't normalize
    # How far is the heel BELOW the ankle in world Y (positive = heel lower = good)
    heel_below_ankle = np.array(w_heel)[1] - np.array(w_ankle)[1]
    # Normalize by calf length so different body sizes give comparable numbers
    ratio = heel_below_ankle / (calf_length_3d + 1e-9)
    return float(ratio)

def heel_flatness_signal(w_heel, w_toe, w_knee, w_ankle):
    """
    NEW: Secondary, dorsiflexion-independent heel-contact signal.
    Compares the heel and toe Y-position directly (both should sit roughly in the
    same horizontal plane when the foot is flat on the ground), instead of relying
    solely on the heel-to-ankle relationship, which shifts naturally as the ankle
    dorsiflexes during a squat.

    Returns a small non-negative float:
      - Small value (~0.0–0.15): heel and toe are roughly level -> foot likely flat
      - Larger value: heel and toe diverge in height -> foot likely angled/lifted
    """
    calf_length_3d = np.linalg.norm(np.array(w_knee) - np.array(w_ankle))
    if calf_length_3d < 1e-4:
        return 0.0
    heel_toe_y_gap = abs(np.array(w_heel)[1] - np.array(w_toe)[1])
    flatness = heel_toe_y_gap / (calf_length_3d + 1e-9)
    return float(flatness)

def heel_drop_threshold_for_knee(baseline, knee_angle):
    """
    Returns the absolute heel-signal drop (baseline - current) that should be
    treated as a genuine heel lift at a given knee angle, instead of a single
    flat fraction of baseline. Deeper knee flexion naturally produces a larger
    drop in heel_rise_signal purely from ankle dorsiflexion, even with a fully
    flat foot, so the allowed fraction increases as the knee bends further.
    The fraction is linearly interpolated from HEEL_DROP_FRACTION_AT_KNEE
    (sorted by descending knee angle) and floored by HEEL_DROP_MIN_ABS.
    """
    pts = HEEL_DROP_FRACTION_AT_KNEE  # [(knee_angle_desc, fraction), ...]
    ka = max(0.0, min(180.0, knee_angle))
    if ka >= pts[0][0]:
        frac = pts[0][1]
    elif ka <= pts[-1][0]:
        frac = pts[-1][1]
    else:
        frac = pts[-1][1]
        for i in range(len(pts) - 1):
            k_hi, f_hi = pts[i]
            k_lo, f_lo = pts[i + 1]
            if k_lo <= ka <= k_hi:
                t = (ka - k_lo) / (k_hi - k_lo + 1e-9)
                frac = f_lo + t * (f_hi - f_lo)
                break
    return max(HEEL_DROP_MIN_ABS, abs(baseline) * frac)
# ──────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ──────────────────────────────────────────────────────────────────────────────
def px(lm, w, h):
    """Convert a normalised image landmark to integer pixel coords."""
    return (int(lm.x * w), int(lm.y * h))

def get_side_pixels(lms, w, h, side_indices, check_crossover=False, is_facing_right=True):
    """
    Get pixel coordinates for one side, applying toe crossover correction if needed.
    """
    pts = {}
    for name, idx in side_indices.items():
        if lms[idx].visibility >= MIN_VIS:
            pts[name] = px(lms[idx], w, h)
    if check_crossover and "knee" in pts and "ankle" in pts and "heel" in pts and "foot_idx" in pts:
        knee = np.array(pts["knee"])
        ank = np.array(pts["ankle"])
        hel = np.array(pts["heel"])
        toe = np.array(pts["foot_idx"])
        dist_ka = np.linalg.norm(knee - ank)
        dist_ah = np.linalg.norm(ank - hel)
        dist_ht = np.linalg.norm(hel - toe)
        dir_fwd_x = 1.0 if is_facing_right else -1.0
        wrong_direction = (toe[0] - hel[0]) * dir_fwd_x < 0
        too_long = dist_ah > 0 and dist_ht > 2.8 * dist_ah
        if wrong_direction or too_long:
            # Place corrected toe at the tip of the SAME shoe.
            # Use the ankle-to-heel vector to determine the direction of the shoe sole.
            # The heel-to-toe vector is rotated relative to the ankle-to-heel vector
            # by approximately 120 degrees.
            target_len = 0.451 * dist_ka
            v_ah = hel - ank
            theta_ah = np.arctan2(v_ah[1], v_ah[0])
            # Rotate CW if facing right, CCW if facing left
            angle_diff = np.radians(120.0)
            if is_facing_right:
                theta_ht = theta_ah - angle_diff
            else:
                theta_ht = theta_ah + angle_diff
            dx_new = target_len * np.cos(theta_ht)
            dy_new = target_len * np.sin(theta_ht)
            adjusted_toe = hel + np.array([dx_new, dy_new])
            pts["foot_idx"] = (int(adjusted_toe[0]), int(adjusted_toe[1]))
    return pts

def is_fully_in_frame(img_lms, pri_indices):
    """
    Checks if all primary joints are within the normalized frame bounds [0.0, 1.0].
    If any joint is cut off at the edge of the frame, returns False.
    """
    for name, idx in pri_indices.items():
        lm = img_lms[idx]
        if not (0.0 <= lm.x <= 1.0 and 0.0 <= lm.y <= 1.0):
            return False
    return True

def draw_side_skeleton(image, pts, color, thickness=4, joint_radius=8, draw_foot=True):
    """
    Draw shoulder→hip→knee→ankle (and optionally ankle→heel→toe) using pre-computed points.
    """
    # Draw lines
    chain = ["shoulder", "hip", "knee", "ankle"]
    for i in range(len(chain) - 1):
        if chain[i] in pts and chain[i+1] in pts:
            cv2.line(image, pts[chain[i]], pts[chain[i+1]], color, thickness)
    if "ankle" in pts and "foot_idx" in pts:
        cv2.line(image, pts["ankle"], pts["foot_idx"], color, max(2, thickness - 1))
    # Draw foot chain
    if draw_foot:
        foot_chain = ["ankle", "heel", "foot_idx"]
        for i in range(len(foot_chain) - 1):
            if foot_chain[i] in pts and foot_chain[i+1] in pts:
                cv2.line(image, pts[foot_chain[i]], pts[foot_chain[i+1]],
                         color, max(2, thickness - 1))
    # Draw joints
    for name, pt in pts.items():
        # Draw a black background disk for high contrast
        cv2.circle(image, pt, joint_radius, (0, 0, 0), -1)
        # Draw the white border circle (2px thickness)
        cv2.circle(image, pt, joint_radius, (255, 255, 255), 2)
        # Draw the inner filled dot using the skeleton color
        cv2.circle(image, pt, max(2, joint_radius - 4), color, -1)
# ──────────────────────────────────────────────────────────────────────────────
# Main analysis function
# ──────────────────────────────────────────────────────────────────────────────
def analyze_squat_image(image_path,
                        model_path=None,
                        output_path=None):
    # Default model: shared models/ folder resolved by paths_config
    if model_path is None:
        model_path = MODEL_FILE
    # Resolve input path: check relative to CWD first, then check inside weight_loss test images folder
    if not os.path.exists(image_path):
        # 1. Try directly joining inside WEIGHT_LOSS_TEST_IMAGES
        alt_path = os.path.join(WEIGHT_LOSS_TEST_IMAGES, image_path)
        if os.path.exists(alt_path):
            image_path = alt_path
        else:
            # 2. Try just the filename inside WEIGHT_LOSS_TEST_IMAGES
            alt_path_fn = os.path.join(WEIGHT_LOSS_TEST_IMAGES, os.path.basename(image_path))
            if os.path.exists(alt_path_fn):
                image_path = alt_path_fn
    # Default output: processed_images/weight_loss/ with _result suffix
    if output_path is None:
        stem = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(WEIGHT_LOSS_PROCESSED_IMAGES, f"{stem}_result.jpg")
    elif os.path.isdir(output_path):
        stem = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(output_path, f"{stem}_result.jpg")
    if not os.path.exists(image_path):
        print(f"Error: Image file not found at {image_path}")
        return
    if not os.path.exists(model_path):
        print(f"Error: Pose Landmarker model not found at {model_path}")
        return
    # Load image via Pillow (supports AVIF, WEBP, etc.)
    try:
        pil_image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Error: Could not load image: {e}")
        return
    rgb_image = np.array(pil_image)
    image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    h, w, _ = image.shape
    # Upscale small images to a minimum high-resolution target (e.g. max dim 1024px)
    # using bicubic interpolation. This ensures annotations are clear and readable.
    TARGET_DIM = 1024
    if max(w, h) < TARGET_DIM:
        scale = TARGET_DIM / max(w, h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        rgb_image = cv2.resize(rgb_image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        h, w = new_h, new_w
        print(f"Upscaled small input image {int(w/scale)}x{int(h/scale)} -> {w}x{h} for high-quality drawing.")
    print(f"Loaded: {w}x{h}  '{image_path}'")
    # Configure and run MediaPipe Pose Landmarker (Tasks API)
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False
    )
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        result = landmarker.detect(mp_image)
        if not result.pose_landmarks:
            print("No human posture detected in the image.")
            return
        # ── Two landmark sets ────────────────────────────────────────────
        img_lms   = result.pose_landmarks[0]       # normalised 2D  → drawing
        world_lms = result.pose_world_landmarks[0]  # metric 3D      → maths
        # ── Side selection via world Z-depth at the knee ─────────────────
        # In MediaPipe world coords, Z is negative toward the camera.
        # The knee with the more negative Z is physically closer.
        l_knee_z = world_lms[L_KNEE].z
        r_knee_z = world_lms[R_KNEE].z
        primary_is_left = l_knee_z < r_knee_z
        primary_label = "LEFT" if primary_is_left else "RIGHT"
        print(f"Primary side: {primary_label}  "
              f"(L_knee.z={l_knee_z:.3f}  R_knee.z={r_knee_z:.3f})")
        # ── Frontal camera warning ───────────────────────────────────────
        # Use 3D world landmarks to compute scale-invariant frontal view detection
        wl_hip = np.array([world_lms[L_HIP].x, world_lms[L_HIP].y, world_lms[L_HIP].z])
        wr_hip = np.array([world_lms[R_HIP].x, world_lms[R_HIP].y, world_lms[R_HIP].z])
        world_hip_width = np.linalg.norm(wl_hip - wr_hip)
        world_hip_dx = abs(world_lms[L_HIP].x - world_lms[R_HIP].x)
        cos_angle = world_hip_dx / (world_hip_width + 1e-9)
        # ── Detect side profile (both sides overlap in 2D) ───────────────
        knee_dx = abs(img_lms[L_KNEE].x - img_lms[R_KNEE].x)
        both_sides_visible = knee_dx >= SIDE_PROFILE_KNEE_THRESHOLD
        frontal_warning = both_sides_visible and cos_angle > 0.85
        if both_sides_visible:
            print(f"Both sides visible (knee gap={knee_dx:.3f})")
        else:
            print(f"Side profile detected (knee gap={knee_dx:.3f}) — secondary side hidden")
        # ── Define side index maps ───────────────────────────────────────
        left_indices = {
            "shoulder": L_SHOULDER, "hip": L_HIP, "knee": L_KNEE,
            "ankle": L_ANKLE, "heel": L_HEEL, "foot_idx": L_FOOT_IDX
        }
        right_indices = {
            "shoulder": R_SHOULDER, "hip": R_HIP, "knee": R_KNEE,
            "ankle": R_ANKLE, "heel": R_HEEL, "foot_idx": R_FOOT_IDX
        }
        if primary_is_left:
            pri_indices, sec_indices = left_indices, right_indices
        else:
            pri_indices, sec_indices = right_indices, left_indices
        # Add this after primary/secondary indices are set
        pri_knee_x = img_lms[pri_indices["knee"]].x
        pri_ankle_x = img_lms[pri_indices["ankle"]].x
        is_facing_right = pri_knee_x > pri_ankle_x
        # ── Pre-compute pixel coordinates with correction ────────────────
        pri_pts = get_side_pixels(img_lms, w, h, pri_indices,
                                  check_crossover=True,
                                  is_facing_right=is_facing_right)
        if both_sides_visible:
            sec_pts = get_side_pixels(img_lms, w, h, sec_indices,
                                      check_crossover=False,
                                      is_facing_right=not is_facing_right)
        else:
            sec_pts = {}
        # Detect if the foot is pointing directly at the camera (direct frontal view)
        is_frontal_foot = frontal_warning
        def w3(idx):
            lm = world_lms[idx]
            return [lm.x, lm.y, lm.z]
        w_shoulder = w3(pri_indices["shoulder"])
        w_hip      = w3(pri_indices["hip"])
        w_knee     = w3(pri_indices["knee"])
        w_ankle    = w3(pri_indices["ankle"])
        w_heel     = w3(pri_indices["heel"])
        w_toe      = w3(pri_indices["foot_idx"])
        # ── Compute angles and heel-rise signal ──────────────────────────
        knee_angle  = angle_at_vertex(w_hip, w_knee, w_ankle)
        torso_angle = angle_from_vertical_3d(w_shoulder, w_hip)
        shin_angle  = angle_from_vertical_3d(w_knee, w_ankle)
        # Heel-rise signal: normalized (heel_y - ankle_y) / hip-knee-dist
        # In MediaPipe world coords (Y=down): flat heel → large positive; lifted heel → smaller/negative.
        pitch = heel_rise_signal(w_heel, w_ankle, w_hip, w_knee)
        pitch_threshold = HEEL_RISE_THRESHOLD
        print(f"--- World-space Squat Metrics ({primary_label} side) ---")
        print(f"  Knee  angle  : {knee_angle:.1f}°")
        print(f"  Torso angle  : {torso_angle:.1f}°")
        print(f"  Shin  angle  : {shin_angle:.1f}°")
        print(f"  Heel signal  : {pitch:.4f}  (threshold {pitch_threshold:.4f})")
        # ── Also compute angles for SECONDARY side (for info) ────────────
        w_shoulder2 = w3(sec_indices["shoulder"])
        w_hip2      = w3(sec_indices["hip"])
        w_knee2     = w3(sec_indices["knee"])
        w_ankle2    = w3(sec_indices["ankle"])
        w_heel2     = w3(sec_indices["heel"])
        w_toe2      = w3(sec_indices["foot_idx"])
        knee_angle2  = angle_at_vertex(w_hip2, w_knee2, w_ankle2)
        torso_angle2 = angle_from_vertical_3d(w_shoulder2, w_hip2)
        # Heel-rise signal for secondary side (info only)
        pitch2 = heel_rise_signal(w_heel2, w_ankle2, w_hip2, w_knee2)
        sec_label = "RIGHT" if primary_is_left else "LEFT"
        print(f"--- World-space Squat Metrics ({sec_label} side) ---")
        print(f"  Knee  angle  : {knee_angle2:.1f}°")
        print(f"  Torso angle  : {torso_angle2:.1f}°")
        print(f"  Heel signal  : {pitch2:.4f}")
        # ── Evaluate squat form (using PRIMARY side) ─────────────────────
        errors = []
        verdict = "Correct Form"
        depth_status = "Unknown"
        heel_status = "Flat (Good)"
        torso_status = "Upright (Good)"
        # 1. Depth check
        if knee_angle > 160:
            depth_status = "Standing"
        elif knee_angle > 120:
            depth_status = "Shallow Bend"
            errors.append("Bend knees more and lower your hips!")
        elif knee_angle > 100.5:
            depth_status = "Almost Parallel"
            errors.append("Almost there - go a bit deeper!")
        elif 80 <= knee_angle <= 100.5:
            depth_status = "Parallel Depth (Good)"
        else:
            depth_status = "Deep Squat (Good)"
        # 2. Torso lean check (only when squatting)
        if knee_angle < 140:
            torso_thresh = 70.0 if both_sides_visible else TORSO_LEAN_THRESHOLD
            if torso_angle > torso_thresh:
                if not is_frontal_foot:
                    torso_status = "Leaning (Bad)"
                    errors.append("Chest dropping. Keep torso more upright!")
        # 3. Heel lift check via heel-rise signal
        # Signal drops when heel rises: flat heel → large positive; lifted → small or negative.
        # NOTE: a single still image has no standing baseline to compare against, so this
        # uses the same fallback absolute threshold as the tracker's uncalibrated path.
        # This is inherently less reliable than the video/webcam baseline-relative check —
        # for accurate heel detection, prefer video/webcam mode where a standing baseline
        # can be captured first.
        if not is_frontal_foot:
            if pitch < pitch_threshold:
                heel_status = "Raised (Bad)"
                errors.append("Heels off the ground! Keep feet flat.")
        warnings = []
        # 4. Frontal angle warning
        if frontal_warning:
            warnings.append("Stand at a side angle for accurate analysis.")
        # Overall verdict
        if errors:
            verdict = "Form Corrections Needed"
        # ── Determine line color based on form ───────────────────────────
        if errors:
            pri_color = (0, 0, 255)   # Red = corrections needed
        elif depth_status == "Deep Squat (Good)":
            pri_color = (0, 255, 0)   # Green = perfect deep squat
        elif depth_status == "Parallel Depth (Good)":
            pri_color = (0, 255, 255) # Yellow = parallel squat
        else:
            pri_color = STARTING_COLOR # Light Blue = standing/shallow
        sec_color = SECONDARY_COLOR   # Always muted for reference side
        # ── DRAW: Secondary side first (behind) — only if both visible ────
        if both_sides_visible and not frontal_warning and not is_frontal_foot:
            draw_side_skeleton(image, sec_pts, sec_color, thickness=3, joint_radius=6, draw_foot=True)
        # ── DRAW: Primary side (always drawn, on top) ────────────────────
        draw_side_skeleton(image, pri_pts, pri_color, thickness=6, joint_radius=8, draw_foot=True)
        # ── Feedback panel (top-left) ────────────────────────────────────
        all_msgs = errors + warnings
        panel_lines = 6 + len(all_msgs)
        if both_sides_visible:
            panel_lines += 2   # extra lines for secondary info + legend
        box_h = 34 * panel_lines + 10
        overlay = image.copy()
        cv2.rectangle(overlay, (10, 10), (520, box_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.65, image, 0.35, 0, image)
        y = 38
        line_h = 34
        font = cv2.FONT_HERSHEY_SIMPLEX
        label_col = (200, 200, 200)
        # Verdict
        v_col = (60, 230, 60) if not errors else (60, 60, 240)
        cv2.putText(image, f"Verdict : {verdict}", (18, y), font, 0.75, v_col, 2)
        y += line_h
        # Depth
        d_col = (60, 230, 60) if "Good" in depth_status else (0, 165, 255)
        cv2.putText(image, f"Depth   : {depth_status}", (18, y), font, 0.65, d_col, 2)
        y += line_h
        # Heels
        h_col = (60, 230, 60) if heel_status == "Flat (Good)" else (0, 60, 220)
        cv2.putText(image, f"Heels   : {heel_status}", (18, y), font, 0.65, h_col, 2)
        y += line_h
        # Torso status (primary)
        t_col = (60, 230, 60) if torso_status == "Upright (Good)" else (0, 60, 220)
        cv2.putText(image, f"Torso   : {torso_status} ({torso_angle:.0f} deg)", (18, y), font, 0.65, t_col, 2)
        y += line_h
        # Shin angle (primary)
        cv2.putText(image, f"Shin    : {shin_angle:.0f} deg ({primary_label})",
                    (18, y), font, 0.65, label_col, 2)
        y += line_h
        # Side info
        if both_sides_visible:
            cv2.putText(image, f"Primary : {primary_label}  |  Secondary : {sec_label}",
                        (18, y), font, 0.55, (180, 180, 180), 1)
            y += line_h
            # Legend
            cv2.circle(image, (24, y - 5), 6, pri_color, -1)
            cv2.putText(image, "= Analysed side", (38, y), font, 0.50, pri_color, 1)
            cv2.circle(image, (220, y - 5), 6, sec_color, -1)
            cv2.putText(image, "= Reference side", (234, y), font, 0.50, sec_color, 1)
            y += line_h
        else:
            cv2.putText(image, f"Side    : {primary_label} (side profile)",
                        (18, y), font, 0.55, (180, 180, 180), 1)
            y += line_h
        # Error and warning messages
        for msg in all_msgs:
            cv2.putText(image, f"  * {msg}", (18, y), font, 0.58, (0, 165, 255), 2)
            y += 30
        # ── Save output ──────────────────────────────────────────────────
        cv2.imwrite(output_path, image)
        print(f"Saved -> '{output_path}'")
# ──────────────────────────────────────────────────────────────────────────────
# Video / Live Webcam analysis and rep counter helper classes
# ──────────────────────────────────────────────────────────────────────────────
class WebcamStream:
    """
    Threaded non-blocking webcam frame reader to eliminate OpenCV frame buffering lag
    and ensure zero-latency real-time video processing.
    """
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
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
            return self.grabbed, (self.frame.copy() if self.frame is not None else None), self.frame_id

    def release(self):
        self.started = False
        if hasattr(self, 'thread') and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.stream.release()

class SquatTracker:
    """
    Squat repetition counting state machine using knee angles and hysteresis thresholds.
    Categorizes each rep as Perfect, Parallel, or Incorrect based on median depth,
    torso lean, and heel lift computed over the bottom phase of the movement.
    """
    def __init__(self):
        self.total_reps = 0
        self.perfect_reps = 0
        self.parallel_reps = 0
        self.incorrect_reps = 0
        self.state = "standing"  # "standing" or "squatting"
        self.min_knee_angle = 180.0
        self.rep_pitches = []
        self.rep_torso_angles = []
        self.rep_knee_angles = []
        self.rep_pitch_thresholds = []
        self.rep_frame_errors = []   # accumulates per-frame error strings during the rep
        self.last_rep_type = None  # "perfect", "parallel", or "incorrect"
        self.last_rep_errors = []
        self.last_rep_time = 0.0
        # Standing pitch tracking to support relative checks for front/diagonal views
        self.standing_pitches = []
        self.standing_pitch_baseline = None
        self.is_calibrated = False
        self.stable_standing_frames = 0
        self.squat_streak = 0
        self.stand_streak = 0
        self.is_webcam = True
        # ── NEW: baseline lock + heel-violation debounce state ───────────
        self.baseline_locked = False
        self.heel_violation_streak = 0

    def reset(self, is_webcam=True):
        """Resets the state machine and tracking buffers on tracking loss."""
        self.state = "standing"
        self.min_knee_angle = 180.0
        self.rep_pitches = []
        self.rep_torso_angles = []
        self.rep_knee_angles = []
        self.rep_pitch_thresholds = []
        self.rep_frame_errors = []
        self.is_calibrated = not is_webcam
        self.stable_standing_frames = 0
        self.squat_streak = 0
        self.stand_streak = 0
        self.is_webcam = is_webcam
        # ── NEW: reset baseline lock + heel debounce on tracking loss ────
        self.baseline_locked = False
        self.heel_violation_streak = 0
        self.standing_pitches = []
        self.standing_pitch_baseline = None

    def update(self, knee_angle, torso_angle, pitch, pitch_threshold, both_sides_visible=False, is_frontal_foot=False, is_tracking_stable=True):
        if not is_tracking_stable:
            self.stable_standing_frames = 0
            return []
        if not self.is_calibrated:
            # Require knee angle to be straight to calibrate standing baseline
            if knee_angle > 155.0:
                self.stable_standing_frames += 1
                if self.stable_standing_frames >= 10:
                    self.is_calibrated = True
                    self.standing_pitches = [pitch]
                    self.standing_pitch_baseline = pitch
            else:
                self.stable_standing_frames = 0
            return []
        # ── UPDATED: baseline is now calibrated ONCE and then frozen.
        # Previously this rolling-median update ran for the entire session,
        # which let the "standing" reference value drift over time (absorbing
        # noise/jitter) and made the heel-lift check unreliable hours/minutes
        # into a set. Now it only accumulates samples until locked, then stops.
        if knee_angle >= 155 and not self.baseline_locked:
            self.standing_pitches.append(pitch)
            if len(self.standing_pitches) > 30:
                self.standing_pitches.pop(0)
            self.standing_pitch_baseline = np.median(self.standing_pitches)
            if len(self.standing_pitches) >= 15:
                self.baseline_locked = True
        # Determine error flags for the current frame (real-time display feedback).
        frame_errors = []
        # ── HEEL CHECK: runs every frame, regardless of squat depth.
        # This ensures the skeleton turns red immediately when heels are lifted
        # even while the user is standing fully upright between reps.
        # ── UPDATED (v3): the previous flat 18% threshold was tuned for
        # shallow knee angles and was too tight for deep squats. A genuinely
        # flat-footed squat at ~83° knee flexion naturally shows an ~18-24%
        # drop in heel_rise_signal from standing baseline purely from ankle
        # dorsiflexion — the v2 fix removed the "floor" bug but kept a single
        # flat fraction, which still misfired at depth. The threshold is now
        # depth-aware (heel_drop_threshold_for_knee): it widens as the knee
        # bends further, matching how real dorsiflexion actually behaves,
        # so a flat heel at depth no longer trips the check while a genuine
        # lift (heel coming off the floor, which produces a much larger drop
        # than dorsiflexion alone) still does.
        heel_flagged_this_frame = False
        if not is_frontal_foot:
            if self.standing_pitch_baseline is not None:
                heel_drop = self.standing_pitch_baseline - pitch
                heel_change_threshold = heel_drop_threshold_for_knee(self.standing_pitch_baseline, knee_angle)
                if heel_drop > heel_change_threshold:
                    heel_flagged_this_frame = True
            else:
                if pitch < pitch_threshold:
                    heel_flagged_this_frame = True
        if heel_flagged_this_frame:
            self.heel_violation_streak += 1
            if self.heel_violation_streak >= 3:
                frame_errors.append("Heels lifted off the ground!")
        else:
            self.heel_violation_streak = 0
        # ── TORSO & DEPTH CHECKS: only relevant when the user is bending (knee < 155°).
        if knee_angle < 155:
            # Torso lean check: use a wider 70-degree threshold when both sides are visible (diagonal/frontal views)
            torso_thresh = 70.0 if both_sides_visible else TORSO_LEAN_THRESHOLD
            if torso_angle > torso_thresh:
                if not is_frontal_foot:
                    frame_errors.append("Chest dropped - keep torso upright!")
            # Real-time shallow squat check: if user starts ascending and peak depth was shallow
            if self.state == "squatting":
                if knee_angle > self.min_knee_angle + 5.0:
                    if self.min_knee_angle > 101.5:
                        frame_errors.append("Too shallow - squat deeper!")
        # State machine transitions
        # Use 3-frame debounce for live webcam to filter noise, 1-frame (immediate) for pre-recorded files
        debounce_squat = 3 if self.is_webcam else 1
        debounce_stand = 3 if self.is_webcam else 1
        if self.state == "standing":
            # Start squat phase below 140 degrees with a debounce
            if knee_angle < 140:
                self.squat_streak += 1
                if self.squat_streak >= debounce_squat:
                    self.state = "squatting"
                    self.min_knee_angle = knee_angle
                    self.rep_pitches = [pitch]
                    self.rep_torso_angles = [torso_angle]
                    self.rep_knee_angles = [knee_angle]
                    self.rep_pitch_thresholds = [pitch_threshold]
                    self.rep_frame_errors = list(frame_errors)  # capture any errors already present at transition
                    self.squat_streak = 0
            else:
                self.squat_streak = 0
        elif self.state == "squatting":
            # Track peak metrics at the bottom of the movement
            self.min_knee_angle = min(self.min_knee_angle, knee_angle)
            self.rep_pitches.append(pitch)
            self.rep_torso_angles.append(torso_angle)
            self.rep_knee_angles.append(knee_angle)
            self.rep_pitch_thresholds.append(pitch_threshold)
            # Accumulate any per-frame errors so the rep classification reflects
            # issues that occurred at ANY point — not only at peak depth.
            if frame_errors:
                self.rep_frame_errors.extend(frame_errors)
            # Finish rep when returning past 150 degrees with a debounce
            if knee_angle > 150:
                self.stand_streak += 1
                if self.stand_streak >= debounce_stand:
                    # For webcam mode, use a robust median of the 3 deepest frames to filter out coordinate noise spikes.
                    # For video files, use the raw minimum knee angle to preserve exact peak metrics.
                    sorted_knees = sorted(self.rep_knee_angles)
                    if self.is_webcam:
                        peak_count = min(3, len(sorted_knees))
                        robust_min_knee = np.median(sorted_knees[:peak_count]) if sorted_knees else knee_angle
                    else:
                        robust_min_knee = sorted_knees[0] if sorted_knees else knee_angle
                    # Require crossing below 120 degrees to count as a genuine squat attempt
                    if robust_min_knee < 120.0:
                        self.total_reps += 1
                        self.last_rep_time = time.time()
                        rep_errors = []

                        # ── PRIORITY CHECK: real-time frame errors collected during the rep
                        # are strong evidence, but a single isolated occurrence (e.g. one noisy
                        # frame right at a transition boundary) should not unconditionally fail
                        # an otherwise clean rep. Count occurrences per distinct error message
                        # and only carry forward messages that occurred often enough to be real.
                        # ── UPDATED (v3): previously ANY single accumulated frame_errors entry
                        # auto-failed the rep regardless of how it got there. Combined with the
                        # old flat 18% heel threshold, this meant one false-positive frame during
                        # descent/ascent was enough to mark a perfect rep "incorrect." Now that
                        # the live heel check is depth-aware (see heel_drop_threshold_for_knee),
                        # false positives are far less likely, but we still require at least
                        # HEEL_REP_FAIL_MIN_FRAMES occurrences (or 2, whichever is fewer, for
                        # non-heel errors) before trusting carried-over frame errors.
                        if self.rep_frame_errors:
                            from collections import Counter
                            counts = Counter(self.rep_frame_errors)
                            for msg, cnt in counts.items():
                                min_needed = HEEL_REP_FAIL_MIN_FRAMES if "Heel" in msg else 2
                                if cnt >= min_needed and msg not in rep_errors:
                                    rep_errors.append(msg)
                        # ── STATISTICAL CHECKS over the bottom phase (always run, add additional errors)
                        # We define bottom phase as frames within 15 degrees of the peak depth.
                        bottom_indices = [i for i, k in enumerate(self.rep_knee_angles) if k <= robust_min_knee + 15.0]
                        if bottom_indices:
                            bottom_pitches = [self.rep_pitches[i] for i in bottom_indices]
                            bottom_torso = [self.rep_torso_angles[i] for i in bottom_indices]
                            bottom_thresholds = [self.rep_pitch_thresholds[i] for i in bottom_indices]
                            rep_pitch = np.median(bottom_pitches)
                            # Use MAX torso angle in the bottom phase — any bad lean moment fails the rep
                            rep_torso = max(bottom_torso)
                            rep_threshold = np.median(bottom_thresholds)
                        else:
                            rep_pitch = np.median(self.rep_pitches) if self.rep_pitches else pitch
                            rep_torso = max(self.rep_torso_angles) if self.rep_torso_angles else torso_angle
                            rep_threshold = pitch_threshold
                        # 1. Depth check
                        if robust_min_knee > 101.5:
                            if "Too shallow - squat deeper!" not in rep_errors:
                                rep_errors.append("Too shallow - squat deeper!")
                        # 2. Heel lift check using the heel-rise signal over the bottom phase.
                        # ── UPDATED (v3): same depth-aware threshold as the live per-frame
                        # check, applied per-frame across the bottom window instead of using
                        # a single min() value against one flat threshold (a single noisy
                        # low-confidence frame in the window could fail the whole rep on its
                        # own). Now we count how many bottom-phase frames actually exceed
                        # their own (knee-angle-specific) threshold, and only fail the rep if
                        # there's enough consistent evidence (HEEL_REP_FAIL_MIN_FRAMES frames
                        # AND/OR HEEL_REP_FAIL_MIN_FRACTION of the window) rather than one spike.
                        if not is_frontal_foot:
                            if self.standing_pitch_baseline is not None:
                                bottom_knees = [self.rep_knee_angles[i] for i in bottom_indices] if bottom_indices else self.rep_knee_angles
                                violation_count = 0
                                for bp, bk in zip(bottom_pitches, bottom_knees):
                                    bt = heel_drop_threshold_for_knee(self.standing_pitch_baseline, bk)
                                    if (self.standing_pitch_baseline - bp) > bt:
                                        violation_count += 1
                                total_bottom = max(1, len(bottom_pitches))
                                violation_fraction = violation_count / total_bottom
                                if violation_count >= HEEL_REP_FAIL_MIN_FRAMES or violation_fraction >= HEEL_REP_FAIL_MIN_FRACTION:
                                    if "Heels lifted off the ground!" not in rep_errors:
                                        rep_errors.append("Heels lifted off the ground!")
                            else:
                                if rep_pitch < rep_threshold:
                                    if "Heels lifted off the ground!" not in rep_errors:
                                        rep_errors.append("Heels lifted off the ground!")
                        # 3. Torso lean check (uses max — worst lean angle during bottom phase)
                        if not is_frontal_foot:
                            torso_thresh = 70.0 if both_sides_visible else TORSO_LEAN_THRESHOLD
                            if rep_torso > torso_thresh:
                                if "Chest dropped - keep torso upright!" not in rep_errors:
                                    rep_errors.append("Chest dropped - keep torso upright!")
                        _min_p  = min(bottom_pitches) if bottom_pitches else 0.0
                        _base   = self.standing_pitch_baseline if self.standing_pitch_baseline is not None else -999.0
                        _thresh_at_min = heel_drop_threshold_for_knee(_base, robust_min_knee) if _base > -999 else pitch_threshold
                        print(f"[DEBUG TRACKER] Rep {self.total_reps}: min_knee={robust_min_knee:.1f}, bottom_count={len(bottom_indices)}, min_heel_sig={_min_p:.4f}, baseline={_base:.4f}, heel_drop_at_min={_base-_min_p:.4f}/thresh_at_min={_thresh_at_min:.4f}, rep_torso={rep_torso:.2f}, frame_errs={len(self.rep_frame_errors)}")
                        self.last_rep_errors = rep_errors

                        if rep_errors:
                            self.incorrect_reps += 1
                            self.last_rep_type = "incorrect"
                        elif robust_min_knee <= 80:
                            self.perfect_reps += 1
                            self.last_rep_type = "perfect"
                        else:
                            self.parallel_reps += 1
                            self.last_rep_type = "parallel"
                    # Reset squat tracking for next repetition
                    self.state = "standing"
                    self.min_knee_angle = 180.0
                    self.rep_pitches = []
                    self.rep_torso_angles = []
                    self.rep_knee_angles = []
                    self.rep_pitch_thresholds = []
                    self.rep_frame_errors = []
                    self.stand_streak = 0
            else:
                self.stand_streak = 0
        return frame_errors


class SideSelector:
    """
    NEW: Provides hysteresis ("sticky") side selection so a single noisy
    Z-depth or X-position comparison cannot instantly flip which leg is drawn
    as the primary (analysed) side, and cannot instantly flip the facing
    direction used for toe-crossover correction. A new candidate side must
    agree for several consecutive frames before the active assignment changes.
    """
    def __init__(self, confirm_frames=5):
        self.confirm_frames = confirm_frames
        self.primary_is_left = None
        self.primary_streak = 0
        self.is_facing_right = None
        self.facing_streak = 0

    def reset(self):
        self.primary_is_left = None
        self.primary_streak = 0
        self.is_facing_right = None
        self.facing_streak = 0

    def update_primary_side(self, candidate_is_left):
        if self.primary_is_left is None:
            self.primary_is_left = candidate_is_left
            self.primary_streak = 0
            return self.primary_is_left
        if candidate_is_left != self.primary_is_left:
            self.primary_streak += 1
            if self.primary_streak >= self.confirm_frames:
                self.primary_is_left = candidate_is_left
                self.primary_streak = 0
        else:
            self.primary_streak = 0
        return self.primary_is_left

    def update_facing(self, candidate_is_facing_right):
        if self.is_facing_right is None:
            self.is_facing_right = candidate_is_facing_right
            self.facing_streak = 0
            return self.is_facing_right
        if candidate_is_facing_right != self.is_facing_right:
            self.facing_streak += 1
            if self.facing_streak >= self.confirm_frames:
                self.is_facing_right = candidate_is_facing_right
                self.facing_streak = 0
        else:
            self.facing_streak = 0
        return self.is_facing_right

def analyze_squat_video(video_path,
                        model_path=None,
                        output_path=None):
    """
    Reads a video file or live webcam stream, executes frame-by-frame pose estimation,
    runs the rep counter state machine, overlays skeletons, and draws real-time HUD metrics.
    """
    if model_path is None:
        model_path = MODEL_FILE

    is_webcam = False
    if str(video_path).lower() == "webcam":
        is_webcam = True
        src = 0
    elif str(video_path).isdigit():
        is_webcam = True
        src = int(video_path)

    if not is_webcam:
        # Resolve input path: check relative to CWD first, then check inside weight_loss test videos folder
        if not os.path.exists(video_path):
            # 1. Try directly joining inside WEIGHT_LOSS_TEST_VIDEOS
            alt_path = os.path.join(WEIGHT_LOSS_TEST_VIDEOS, video_path)
            if os.path.exists(alt_path):
                video_path = alt_path
            else:
                # 2. Try just the filename inside WEIGHT_LOSS_TEST_VIDEOS
                alt_path_fn = os.path.join(WEIGHT_LOSS_TEST_VIDEOS, os.path.basename(video_path))
                if os.path.exists(alt_path_fn):
                    video_path = alt_path_fn

    if not os.path.exists(model_path):
        print(f"Error: Pose Landmarker model not found at {model_path}")
        return

    is_webcam = False
    if str(video_path).lower() == "webcam":
        is_webcam = True
        src = 0
    elif str(video_path).isdigit():
        is_webcam = True
        src = int(video_path)

    # Initialize video capture stream
    if is_webcam:
        print(f"Initializing webcam index {src} (zero-latency threaded reader)... Press 'q' to quit.")
        webcam_stream = WebcamStream(src=src).start()
        time.sleep(1.0)  # Wait for warm-up
        grabbed, test_frame, _ = webcam_stream.read()
        if not grabbed or test_frame is None:
            print("Error: Could not read from webcam. Check camera connection/index.")
            webcam_stream.release()
            return
        frame_h, frame_w, _ = test_frame.shape
        if src == 1:
            frame_h, frame_w = frame_w, frame_h
        video_fps = 30.0
    else:
        if not os.path.exists(video_path):
            print(f"Error: Video file not found at {video_path}")
            return
        print(f"Loading video: '{video_path}'")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error: Could not open video file.")
            return
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if video_fps <= 0:
            video_fps = 30.0
        print(f"Video resolution: {frame_w}x{frame_h} @ {video_fps:.2f} FPS")
    # Resize large frames to standard size (e.g. maximum dimension 960px) to ensure they fit on screen and process fast
    max_dim = 960
    scale = 1.0
    if max(frame_w, frame_h) > max_dim:
        scale = max_dim / max(frame_w, frame_h)
        frame_w = int(frame_w * scale)
        frame_h = int(frame_h * scale)
        print(f"Large video detected. Resizing frames to {frame_w}x{frame_h} (scale factor: {scale:.3f})")
    # Set up VideoWriter if output_path is specified, or generate default for files/webcams
    writer = None
    if output_path is None:
        if is_webcam:
            output_path = os.path.join(WEIGHT_LOSS_PROCESSED_VIDEOS, "webcam_analyzed.mp4")
        else:
            stem = os.path.splitext(os.path.basename(video_path))[0]
            output_path = os.path.join(WEIGHT_LOSS_PROCESSED_VIDEOS, f"{stem}_analyzed.mp4")
    elif os.path.isdir(output_path):
        if is_webcam:
            output_path = os.path.join(output_path, "webcam_analyzed.mp4")
        else:
            stem = os.path.splitext(os.path.basename(video_path))[0]
            output_path = os.path.join(output_path, f"{stem}_analyzed.mp4")
    if output_path is not None:
        print(f"Saving analyzed output to: '{output_path}'")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, video_fps, (frame_w, frame_h))
    # Tracker, metrics, and FPS counters
    tracker = SquatTracker()
    tracker.reset(is_webcam=is_webcam)
    side_selector = SideSelector(confirm_frames=5)  # NEW: sticky side selection
    prev_time = time.time()
    fps_val = 0.0
    frame_count = 0
    no_human_frames = 0
    smoothed_knee = None
    smoothed_torso = None
    smoothed_pitch = None
    raw_pitch = 0.0          # Unsmoothed pitch — used for heel detection only
    stable_pri_pts = {}
    stable_sec_pts = {}
    stable_w3 = {}
    # Configure Pose Landmarker for Video mode to optimize temporal tracking consistency
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        output_segmentation_masks=False
    )
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        last_frame_id = -1
        last_timestamp_ms = -1
        start_time = time.time()
        while True:
            if is_webcam:
                # Wait for a new frame to be available
                while True:
                    grabbed, frame, frame_id = webcam_stream.read()
                    if not grabbed or frame is None:
                        break
                    if frame_id != last_frame_id:
                        last_frame_id = frame_id
                        break
                    time.sleep(0.001)
            else:
                grabbed, frame = cap.read()
            if not grabbed or frame is None:
                break
            if is_webcam and src == 1:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            if scale != 1.0:
                frame = cv2.resize(frame, (frame_w, frame_h), interpolation=cv2.INTER_AREA)
            frame_count += 1
            is_frontal_foot = False
            h, w, _ = frame.shape
            # Convert frame to MediaPipe Image format
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            # Use real-time milliseconds for webcam, else video file timestamp
            if is_webcam:
                curr_ms = int((time.time() - start_time) * 1000)
                if curr_ms <= last_timestamp_ms:
                    curr_ms = last_timestamp_ms + 1
                timestamp_ms = curr_ms
                last_timestamp_ms = timestamp_ms
            else:
                timestamp_ms = int(frame_count * 1000.0 / video_fps)
            # Detect landmarks
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            if result.pose_landmarks:
                img_lms   = result.pose_landmarks[0]
                world_lms = result.pose_world_landmarks[0]

                # ── Side selection via world Z-depth ─────────────────
                # ── UPDATED: candidate computed each frame as before, but now
                # passed through SideSelector for hysteresis instead of being
                # used directly. This prevents the primary/secondary skeleton
                # assignment from instantly flipping on a single noisy frame.
                l_knee_z = world_lms[L_KNEE].z
                r_knee_z = world_lms[R_KNEE].z
                candidate_primary_is_left = l_knee_z < r_knee_z
                primary_is_left = side_selector.update_primary_side(candidate_primary_is_left)
                primary_label = "LEFT" if primary_is_left else "RIGHT"
                # Use 3D world landmarks to compute scale-invariant frontal view detection
                wl_hip = np.array([world_lms[L_HIP].x, world_lms[L_HIP].y, world_lms[L_HIP].z])
                wr_hip = np.array([world_lms[R_HIP].x, world_lms[R_HIP].y, world_lms[R_HIP].z])
                world_hip_width = np.linalg.norm(wl_hip - wr_hip)
                world_hip_dx = abs(world_lms[L_HIP].x - world_lms[R_HIP].x)
                cos_angle = world_hip_dx / (world_hip_width + 1e-9)
                knee_dx = abs(img_lms[L_KNEE].x - img_lms[R_KNEE].x)
                both_sides_visible = knee_dx >= SIDE_PROFILE_KNEE_THRESHOLD
                frontal_warning = both_sides_visible and cos_angle > 0.85
                # Define side index maps
                left_indices = {
                    "shoulder": L_SHOULDER, "hip": L_HIP, "knee": L_KNEE,
                    "ankle": L_ANKLE, "heel": L_HEEL, "foot_idx": L_FOOT_IDX
                }
                right_indices = {
                    "shoulder": R_SHOULDER, "hip": R_HIP, "knee": R_KNEE,
                    "ankle": R_ANKLE, "heel": R_HEEL, "foot_idx": R_FOOT_IDX
                }
                if primary_is_left:
                    pri_indices, sec_indices = left_indices, right_indices
                else:
                    pri_indices, sec_indices = right_indices, left_indices
                pri_knee_x = img_lms[pri_indices["knee"]].x
                pri_ankle_x = img_lms[pri_indices["ankle"]].x
                # ── UPDATED: facing direction also goes through hysteresis ──
                candidate_is_facing_right = pri_knee_x > pri_ankle_x
                is_facing_right = side_selector.update_facing(candidate_is_facing_right)
                # Pre-compute pixel coordinates with correction
                pri_pts = get_side_pixels(img_lms, w, h, pri_indices,
                                          check_crossover=True,
                                          is_facing_right=is_facing_right)
                if both_sides_visible:
                    sec_pts = get_side_pixels(img_lms, w, h, sec_indices,
                                              check_crossover=False,
                                              is_facing_right=not is_facing_right)
                else:
                    sec_pts = {}
                # Sample-and-Hold: if a joint has low visibility in this frame, carry forward the last stable coordinate
                for name in ["shoulder", "hip", "knee", "ankle", "heel", "foot_idx"]:
                    if name in pri_pts:
                        stable_pri_pts[name] = pri_pts[name]
                    elif name in stable_pri_pts:
                        pri_pts[name] = stable_pri_pts[name]
                if both_sides_visible:
                    for name in ["shoulder", "hip", "knee", "ankle", "heel", "foot_idx"]:
                        if name in sec_pts:
                            stable_sec_pts[name] = sec_pts[name]
                        elif name in stable_sec_pts:
                            sec_pts[name] = stable_sec_pts[name]
                # Extract world-space 3D coordinates (with Sample-and-Hold fallback)
                def w3(idx, name):
                    lm = world_lms[idx]
                    if img_lms[idx].visibility >= MIN_VIS:
                        val = [lm.x, lm.y, lm.z]
                        stable_w3[name] = val
                        return val
                    elif name in stable_w3:
                        return stable_w3[name]
                    else:
                        return [lm.x, lm.y, lm.z]
                w_shoulder = w3(pri_indices["shoulder"], "shoulder")
                w_hip      = w3(pri_indices["hip"], "hip")
                w_knee     = w3(pri_indices["knee"], "knee")
                w_ankle    = w3(pri_indices["ankle"], "ankle")
                w_heel     = w3(pri_indices["heel"], "heel")
                w_toe      = w3(pri_indices["foot_idx"], "foot_idx")
                # Compute angles
                knee_angle  = angle_at_vertex(w_hip, w_knee, w_ankle)
                torso_angle = angle_from_vertical_3d(w_shoulder, w_hip)
                shin_angle  = angle_from_vertical_3d(w_knee, w_ankle)
                # Heel-rise signal: normalized (heel_y - ankle_y) / hip-knee-dist.
                # This is DORSIFLEXION-INDEPENDENT: the heel stays at floor level
                # even as the ankle dorsiflexes during a squat. Only genuine heel lift
                # changes this signal. Signal decreases when heel rises.
                raw_pitch = heel_rise_signal(w_heel, w_ankle, w_hip, w_knee)
                # NEW: secondary flatness signal (heel vs toe height) — currently
                # computed and available on the HUD/debug output for visibility,
                # and can be combined into the primary check above if desired.
                raw_flatness = heel_flatness_signal(w_heel, w_toe, w_knee, w_ankle)
                pitch_threshold = HEEL_RISE_THRESHOLD
                # Apply EMA smoothing for knee/torso display stability.
                # NOTE: raw_pitch AND raw_torso bypass EMA for detection accuracy —
                # EMA would dampen momentary lifts/bends below the threshold.
                raw_torso = torso_angle  # save raw (pre-EMA) for detection
                alpha = 0.35 if is_webcam else 1.0
                if smoothed_knee is None:
                    smoothed_knee = knee_angle
                    smoothed_torso = torso_angle
                    smoothed_pitch = raw_pitch
                else:
                    smoothed_knee  = alpha * knee_angle  + (1 - alpha) * smoothed_knee
                    smoothed_torso = alpha * torso_angle + (1 - alpha) * smoothed_torso
                    smoothed_pitch = alpha * raw_pitch   + (1 - alpha) * smoothed_pitch

                # For the STATE MACHINE: use smoothed knee (reduces jitter-driven false transitions).
                # For TORSO DETECTION: use raw_torso (catches real bends without EMA lag).
                # For HEEL DETECTION: use raw_pitch (catches momentary lifts without EMA dampening).
                # For HUD DISPLAY: use smoothed values so the numbers don't jitter.
                knee_angle    = smoothed_knee
                torso_angle   = raw_torso    # raw — used for form detection
                torso_display = smoothed_torso  # smoothed — used only for HUD numbers
                pitch = raw_pitch

                # Check visibility of key primary joints to ensure tracking is stable
                is_tracking_stable = True
                for idx in [pri_indices["shoulder"], pri_indices["hip"], pri_indices["knee"], pri_indices["ankle"]]:
                    if img_lms[idx].visibility < MIN_VIS:
                        is_tracking_stable = False
                        break
                # Ensure user is fully in the frame boundaries
                is_in_frame = is_fully_in_frame(img_lms, pri_indices)
                if not is_in_frame:
                    is_tracking_stable = False
                # Update state machine and get warnings
                frame_errors = tracker.update(
                    knee_angle, torso_angle, pitch, pitch_threshold,
                    both_sides_visible=both_sides_visible, is_frontal_foot=frontal_warning,
                    is_tracking_stable=is_tracking_stable
                )
                # Determine line color and live feedback status based on real-time correctness
                # Overridden by the "hold result" feature for 1.0s after a rep finishes (only when standing)
                # ── UPDATED (v3): previously the hold window unconditionally forced the
                # color to reflect tracker.last_rep_type for a full second after standing
                # up, even if frame_errors showed a genuine LIVE issue (e.g. heels lifted
                # while standing). That caused red-skeleton-with-no-message frames: the
                # color came from the stale last-rep result while the message line came
                # from (empty) current frame_errors. Now: if the CURRENT frame has live
                # errors, they always take priority over the hold-window color, so color
                # and message can never disagree about what's happening right now.
                hold_duration = 1.0
                time_since_rep = time.time() - tracker.last_rep_time if hasattr(tracker, 'last_rep_time') else 999.0
                if not is_in_frame:
                    pri_color = STARTING_COLOR   # Light Blue
                    live_feedback = "Set your position for accurate analysis"
                elif not is_tracking_stable:
                    pri_color = STARTING_COLOR   # Light Blue
                    live_feedback = "Set your position for accurate analysis"
                elif not tracker.is_calibrated:
                    pri_color = STARTING_COLOR   # Light Blue
                    live_feedback = f"Set your position for accurate analysis ({tracker.stable_standing_frames}/10)"
                elif frame_errors:
                    # Live, current-frame issue — always wins, never masked by hold window.
                    pri_color = (0, 0, 255)   # Red
                    live_feedback = "INCORRECT SQUAT"
                elif tracker.state == "standing" and time_since_rep < hold_duration:
                    if tracker.last_rep_type == "perfect":
                        pri_color = (0, 255, 0)   # Green
                        live_feedback = "PERFECT SQUAT!"
                    elif tracker.last_rep_type == "parallel":
                        pri_color = (0, 255, 255) # Yellow
                        live_feedback = "PARALLEL SQUAT"
                    else:
                        pri_color = (0, 0, 255)   # Red
                        live_feedback = "INCORRECT SQUAT"
                elif knee_angle <= 80:
                    pri_color = (0, 255, 0)   # Green
                    live_feedback = "PERFECT SQUAT!"
                elif knee_angle <= 100.5:
                    pri_color = (0, 255, 255) # Yellow
                    live_feedback = "PARALLEL SQUAT"
                elif knee_angle < 140:
                    pri_color = STARTING_COLOR # Light Blue
                    live_feedback = "SQUATTING... GO DEEPER"
                else:
                    pri_color = STARTING_COLOR # Light Blue
                    live_feedback = "READY: START SQUAT"
                # DRAW: Skeletons (Only drawn when calibrated)
                if tracker.is_calibrated:
                    sec_color = SECONDARY_COLOR
                    if both_sides_visible and not frontal_warning and not is_frontal_foot:
                        draw_side_skeleton(frame, sec_pts, sec_color, thickness=3, joint_radius=6, draw_foot=True)
                    draw_side_skeleton(frame, pri_pts, pri_color, thickness=6, joint_radius=8, draw_foot=True)
            else:
                no_human_frames += 1
                if no_human_frames >= 15:
                    tracker.reset(is_webcam=is_webcam)
                    side_selector.reset()  # NEW: clear sticky side state on tracking loss
                    smoothed_knee = None
                    smoothed_torso = None
                    smoothed_pitch = None
                    raw_pitch = 0.0
                    stable_pri_pts = {}
                    stable_sec_pts = {}
                    stable_w3 = {}
                frame_errors = []
                frontal_warning = False
                live_feedback = "NO HUMAN DETECTED"
                primary_label = "N/A"
                knee_angle = 0.0
                torso_angle = 0.0
                torso_display = 0.0
                pitch = 0.0
                pitch_threshold = 0.0
                knee_dx = 0.0
                font = cv2.FONT_HERSHEY_SIMPLEX
                cv2.putText(frame, "NO HUMAN DETECTED", (w//2 - 180, h//2), font, 1.0, (0, 0, 255), 3)
            # Compute actual processing Frame Rate
            curr_time = time.time()
            elapsed = curr_time - prev_time
            prev_time = curr_time
            fps_val = 0.9 * fps_val + 0.1 * (1.0 / (elapsed + 1e-9)) if fps_val > 0 else 1.0 / (elapsed + 1e-9)
            # DRAW: Translucent HUD Panel
            panel_w = min(480, w - 20)
            is_compact = panel_w < 440
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.50 if is_compact else 0.60
            font_scale_title = 0.55 if is_compact else 0.65

            hud_lines = []
            hud_lines.append(("TRU MOTION SQUAT ANALYZER", (255, 255, 255), font_scale_title, 2))

            if live_feedback == "INCORRECT SQUAT":
                status_col = (60, 60, 240)   # Red
            elif live_feedback == "PERFECT SQUAT!":
                status_col = (60, 230, 60)   # Green
            elif live_feedback == "PARALLEL SQUAT":
                status_col = (0, 255, 255)   # Yellow
            else:
                status_col = (200, 200, 200) # Gray/White
            hud_lines.append((f"Live: {live_feedback}", status_col, font_scale, 2))
            if is_compact:
                hud_lines.append((f"Total Reps: {tracker.total_reps}", (255, 255, 255), font_scale, 2))
                hud_lines.append((f"Perf: {tracker.perfect_reps} | Parl: {tracker.parallel_reps} | Inc: {tracker.incorrect_reps}", (255, 255, 255), font_scale - 0.05, 1))
            else:
                hud_lines.append((f"Total Reps: {tracker.total_reps}", (255, 255, 255), font_scale, 2))
                hud_lines.append((f"Perfect: {tracker.perfect_reps}  Parallel: {tracker.parallel_reps}  Incorrect: {tracker.incorrect_reps}", (255, 255, 255), font_scale, 2))
            if tracker.is_calibrated:
                _live_thresh = (heel_drop_threshold_for_knee(tracker.standing_pitch_baseline, knee_angle)
                                if tracker.standing_pitch_baseline is not None else None)
                if is_compact:
                    hud_lines.append((f"Knee Angle : {knee_angle:.1f} deg", (255, 255, 255), font_scale - 0.05, 1))
                    hud_lines.append((f"Torso Angle: {torso_display:.1f} deg", (255, 255, 255), font_scale - 0.05, 1))
                    hud_lines.append((f"Heel Sig  : {smoothed_pitch:.3f}(raw:{pitch:.3f})", (255, 255, 255), font_scale - 0.05, 1))
                    hud_lines.append((f"Base:{tracker.standing_pitch_baseline:.3f} Thr:{_live_thresh:.3f}" if _live_thresh is not None else "Baseline  : N/A", (200, 200, 200), font_scale - 0.05, 1))
                else:
                    hud_lines.append((f"Knee Angle : {knee_angle:.1f} deg   Torso Angle: {torso_display:.1f} deg", (255, 255, 255), font_scale - 0.05, 1))
                    hud_lines.append((f"Heel Sig : {smoothed_pitch:.3f} (raw:{pitch:.3f}) Base:{tracker.standing_pitch_baseline:.3f} LiveThr:{_live_thresh:.3f}" if _live_thresh is not None else f"Heel Sig : {smoothed_pitch:.3f} (raw:{pitch:.3f}) Base:N/A", (255, 255, 255), font_scale - 0.05, 1))
            else:
                if is_compact:
                    hud_lines.append(("Knee Angle : N/A", (180, 180, 180), font_scale - 0.05, 1))
                    hud_lines.append(("Torso Angle: N/A", (180, 180, 180), font_scale - 0.05, 1))
                    hud_lines.append(("Foot Pitch : N/A", (180, 180, 180), font_scale - 0.05, 1))
                    hud_lines.append(("Pitch Thresh: N/A", (180, 180, 180), font_scale - 0.05, 1))
                else:
                    hud_lines.append(("Knee Angle : N/A   Torso Angle: N/A", (180, 180, 180), font_scale - 0.05, 1))
                    hud_lines.append(("Foot Pitch : N/A (Thresh: N/A)", (180, 180, 180), font_scale - 0.05, 1))
            if tracker.total_reps > 0:
                if tracker.last_rep_type == "perfect":
                    rep_col = (60, 230, 60)
                    rep_text = "Last Rep: PERFECT DEEP SQUAT"
                elif tracker.last_rep_type == "parallel":
                    rep_col = (0, 255, 255)
                    rep_text = "Last Rep: PARALLEL SQUAT"
                else:
                    rep_col = (60, 60, 240)
                    rep_err = f" ({tracker.last_rep_errors[0]})" if tracker.last_rep_errors else ""
                    rep_text = f"Last Rep: INCORRECT{rep_err}"
                    if is_compact and len(rep_text) > 35:
                        rep_text = rep_text[:32] + "..."
                hud_lines.append((rep_text, rep_col, font_scale, 2))

            if frame_errors:
                for err in frame_errors:
                    hud_lines.append((f" * {err}", (60, 60, 240), font_scale - 0.05, 1))
            else:
                if frontal_warning:
                    hud_lines.append((" Front view: Posture checks bypassed", (0, 255, 255), font_scale - 0.05, 1))
                    hud_lines.append((" Stand at side angle for full analysis", (180, 180, 180), font_scale - 0.05, 1))
                else:
                    hud_lines.append((" Keep heels flat on the floor", (180, 180, 180), font_scale - 0.05, 1))
                    hud_lines.append((" Keep chest up and torso upright", (180, 180, 180), font_scale - 0.05, 1))
            footer_text = f"Side: {primary_label} | Gap: {knee_dx:.3f} | FPS: {fps_val:.1f}"
            if is_compact:
                footer_text = f"Side: {primary_label} | FPS: {fps_val:.1f}"
            hud_lines.append((footer_text, (200, 200, 200), font_scale - 0.05, 1))

            line_height = 18 if is_compact else 24
            padding = 10
            panel_h = padding * 2 + len(hud_lines) * line_height

            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 10), (panel_w + 10, panel_h + 10), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)

            y = 10 + padding + line_height - 5
            for text, color, scale, thickness in hud_lines:
                cv2.putText(frame, text, (20, y), font, scale, color, thickness)
                y += line_height
            # Write annotated frame
            if writer is not None:
                writer.write(frame)
            # Display window
            try:
                cv2.imshow("TRU Motion Squat Analyzer", frame)
                delay = int(1000.0 / video_fps) if not is_webcam else 1
                if cv2.waitKey(max(1, delay)) & 0xFF == ord('q'):
                    print("Analysis cancelled by user.")
                    break
            except cv2.error:
                if frame_count % 30 == 0:
                    print(f"Processed {frame_count} frames | Reps: {tracker.total_reps} | Processing FPS: {fps_val:.1f}")
    # Clean up and release streams
    if is_webcam:
        webcam_stream.release()
    else:
        cap.release()
    if writer is not None:
        writer.release()
        print(f"Analyzed video saved to '{output_path}'")
    print(f"\n--- Squat Analysis Summary ---")
    print(f"Total Reps       : {tracker.total_reps}")
    print(f"  Perfect Reps   : {tracker.perfect_reps}")
    print(f"  Parallel Reps  : {tracker.parallel_reps}")
    print(f"  Incorrect Reps : {tracker.incorrect_reps}")
    print(f"------------------------------\n")
    try:
        cv2.destroyAllWindows()
    except:
        pass
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Image mode  : python squat_analyzer_prototype.py <image_path> [output_path]")
        print("  Video mode  : python squat_analyzer_prototype.py <video_path> [output_path]")
        print("  Webcam mode : python squat_analyzer_prototype.py webcam [webcam_index]")
        print("Examples:")
        print("  python squat_analyzer_prototype.py squat.jpg result.jpg")
        print("  python squat_analyzer_prototype.py squat_video.mp4")
        print("  python squat_analyzer_prototype.py webcam 0")
    elif len(sys.argv) == 3:
        inp = sys.argv[1]
        out = sys.argv[2]
        if inp.lower() == "webcam":
            analyze_squat_video(out)  # out is treated as index in this order
        elif inp.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.wmv')) or inp.isdigit():
            analyze_squat_video(inp, output_path=out)
        else:
            analyze_squat_image(inp, output_path=out)
    else:
        inp = sys.argv[1]
        if inp.lower() == "webcam":
            analyze_squat_video("webcam")
        elif inp.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.wmv')) or inp.isdigit():
            analyze_squat_video(inp)
        else:
            analyze_squat_image(inp)