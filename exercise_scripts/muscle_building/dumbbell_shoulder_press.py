"""
Dumbbell Shoulder Press rep counter using MediaPipe Pose Landmarker.
Scope:
- Video files and live webcam (camera index 0 or 1).
- Front view only.
- 2D image landmarks (x, y) are used for primary exercise scoring.
- MediaPipe 3D world landmarks are used only for the elbow-forward edge case;
  elbow-forward is measured from 3D shoulder-relative elbow depth, normalized
  by 3D shoulder width.
- Bilateral press: both arms must satisfy the movement requirements.
- Position gate: skeleton is not drawn until both arms' required landmarks
  (shoulder, elbow, wrist, hip) are visible.
- Skeleton hip drawing is lifted toward the shoulders for display only;
  scoring always uses raw MediaPipe hips.
- Webcam: mirrored selfie view, WebcamStream, analysis at WEBCAM_PROCESS_FPS (30).
- Webcam overrides (video thresholds unchanged): skip asymmetric start/end
  Elbow Forward latching; skip forward excursion; bottom absolute forward
  0.60 only in start-band shoulders 55-100 (lap rest cannot poison next
  rep); mid-press / pre-press bilateral absolute forward 0.62 while
  shoulders >= 55; uneven mid-press also in DOWN after movement starts;
  uneven also latches at score from confirm-peak streak (>=20 deg for 7
  frames) so descent asymmetry that equalizes at the bottom still counts;
  absolute elbow-flare 0.75 soft abs (no relative, no session start-flare)
  plus asymmetric lateral hi>=0.68 and L/R gap>=0.06 (3-in-8); wide-hold
  flare 0.77 x 10 at bottom; webcam mid-press chicken-wing disabled;
  press start requires both arms; one-arm work is a non-counting
  rejection ("Please move both arms", red landmarks; Valid/Invalid
  unchanged; PRESSING/DOWN live + peak-at-score; not on TOP descent);
  Elbow Forward and Excessive elbow flare are never combined at score
  (abs/wide-hold flare wins over forward); TOP flare still scores when
  bottom_now if elbow < 150; partial-stall 0.6 s; result hold 90 frames
  (cleared when next press starts); all pending form evidence cleared
  on every score so prior Forward/flare cannot poison the next rep.
Edge cases implemented:
- Full-range bilateral repetition.
- Partial press.
- Partial lowering / no return to the bottom.
- Uneven arms (peak shoulder elevation gap, sustained mid-press gap, or
  score-time confirm-peak; independent of Elbow Forward).
- Excessive lateral elbow flare (soft abs / asymmetric / wide-hold;
  chicken-wing off).
- One-arm press (non-counting "Please move both arms" rejection).
- Elbow moving excessively forward toward the camera (3D world landmarks).
- Insufficient bottom range.
- Low landmark visibility / temporary occlusion.
- Temporal jitter protection for angles and state transitions.
- Lowering-interruption detection during the TOP-phase descent.
What changed in this version (v4) - interrupted lowering (last rep of
dumbbellshoulderpress7):
  Observed: the lifter lowered to ~95-145 deg elbow, hovered / re-pressed
  slightly, never reached the bottom pose, then dropped the arms onto the
  armrests. The rep was scored "Elbow Forward + Excessive elbow flare +
  Uneven arms" and "Partial lowering" was never reported.
  Root causes (all in the TOP-phase handling):
    1) The old lowering-stall rule needed 30 CONSECUTIVE frames with a
       shoulder-mean change < 0.3 deg/frame; one noisy frame reset the counter
       and it could not see a descent that REVERSES.
    2) Flare / forward evidence was also collected on the frames that confirm
       the return to the bottom (RETURN_CONFIRM_FRAMES). When the arms drop
       onto the armrests the elbows rest wider than the pre-press baseline, so
       those 3 frames alone satisfied the 3-in-8 flare rule.
    3) Evidence collected while the lowering was already interrupted was still
       attributed to the rep.
  Changes (thresholds for flare / forward were NOT touched):
    A) update_lowering_stall: Partial lowering is latched when, during the
       descent, either
         - HOLD: the mean shoulder angle stays inside a LOWERING_HOLD_RANGE_DEG
           band for LOWERING_STALL_MAX_SECONDS, or
         - REVERSAL: the mean shoulder angle rises LOWERING_REVERSAL_DEG above
           its lowest point of this descent.
    B) In the TOP phase, flare / forward evidence is NOT collected on frames
       that already satisfy the bottom pose (bottom posture is judged by the
       dedicated start / end posture checks).
    C) When Partial lowering latches, the rep is already decided. Flare /
       forward faults that were first latched during the TOP phase (overhead
       hold + lowering) are not attributed to that rep, and no more TOP-phase
       form evidence is collected for it. Faults latched before the top
       (start posture, PRESSING) and Uneven arms are kept. Disable with
       --keep-descent-faults.
  Diagnostics: --debug-latch prints the frame where each fault latches and each
  rep result, so regressions can be checked per video.
Usage:
    python dumbbell_shoulder_press.py video.mp4
    python dumbbell_shoulder_press.py video.mp4 --log-csv log.csv
    python dumbbell_shoulder_press.py video.mp4 --debug-latch
    python dumbbell_shoulder_press.py video.mp4 --keep-descent-faults
    python dumbbell_shoulder_press.py 0
    python dumbbell_shoulder_press.py 1
"""
import argparse
import csv
import math
import os
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
# =============================================================================
# Path configuration
# =============================================================================
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_ROOT = os.path.dirname(_THIS_DIR)
MODELS_DIR = os.path.join(_SCRIPTS_ROOT, "models")
MODEL_FILE = os.path.join(MODELS_DIR, "pose_landmarker_full.task")
MUSCLE_BUILDING_VIDEOS_DIR = os.path.join(
    _SCRIPTS_ROOT, "videos", "muscle_building"
)
MUSCLE_BUILDING_TEST_VIDEOS = os.path.join(
    MUSCLE_BUILDING_VIDEOS_DIR, "test_videos"
)
MUSCLE_BUILDING_PROCESSED_VIDEOS = os.path.join(
    MUSCLE_BUILDING_VIDEOS_DIR, "processed_videos"
)
def ensure_directories():
    for directory in [
        MODELS_DIR,
        MUSCLE_BUILDING_TEST_VIDEOS,
        MUSCLE_BUILDING_PROCESSED_VIDEOS,
    ]:
        os.makedirs(directory, exist_ok=True)
ensure_directories()
# =============================================================================
# MediaPipe landmarks
# =============================================================================
LEFT = {
    "shoulder": 11,
    "elbow": 13,
    "wrist": 15,
    "hip": 23,
}
RIGHT = {
    "shoulder": 12,
    "elbow": 14,
    "wrist": 16,
    "hip": 24,
}
REQUIRED_KEYS = ("shoulder", "elbow", "wrist", "hip")
# Draw-only: seated webcam hips often sit on the thigh. Lift display
# hips toward the shoulder. Never used for scoring.
DISPLAY_HIP_LIFT = 0.22
# =============================================================================
# Exercise thresholds / stabilization
# =============================================================================
# These are detector thresholds, not universal biomechanical constants.
# Keep them configurable so they can be calibrated against the target videos.
VISIBILITY_THRESHOLD = 0.50
VISIBILITY_HOLD_FRAMES = 4
POSITION_LOST_RESET_FRAMES = 8
# Live webcam analysis rate. Frame-count confirms were tuned against typical
# ~30 FPS full-frame video, so webcam analyzes at 30 FPS (not 15).
WEBCAM_PROCESS_FPS = 30.0
LANDMARK_LABELS = {
    "shoulder": "Shoulder",
    "elbow": "Elbow",
    "wrist": "Wrist",
    "hip": "Hip",
}
# Elbow angle: Shoulder -> Elbow -> Wrist
BOTTOM_ELBOW_MAX = 120.0
TOP_ELBOW_MIN = 150.0
# Shoulder/arm elevation angle: Hip -> Shoulder -> Elbow
BOTTOM_SHOULDER_MAX = 100.0
TOP_SHOULDER_MIN = 150.0
# Both wrists should reach approximately above the shoulder line at the top.
TOP_WRIST_BELOW_ALLOWANCE_RATIO = 0.03
# Bilateral asymmetry: peak shoulder elevation plus sustained mid-press gap.
# Short 3-frame mid-press gaps false-fire on elbow-forward 2D distortion;
# 10-frame confirm catches lag-then-lockout while peaks still catch never-
# reaches-height. Elbow-angle differences are not used. Independent of Forward.
UNEVEN_ANGLE_GAP_MAX = 20.0
UNEVEN_CONFIRM_FRAMES = 3  # retained for Attempt field compatibility
UNEVEN_MIDPRESS_CONFIRM_FRAMES = 10
# Score-time latch: highest consecutive same-frame gap streak this attempt.
# Catches descent uneven (~7 frames on Video Project 49) that collapses
# before RETURN_CONFIRM so uneven_confirm resets to 0 at score. Still
# requires gap >= UNEVEN_ANGLE_GAP_MAX; does not lower the 20 deg bar.
UNEVEN_SCORE_CONFIRM_PEAK_FRAMES = 7
# -----------------------------------------------------------------------------
# Press-start logic
# -----------------------------------------------------------------------------
LEAVE_BOTTOM_ELBOW_MIN = 125.0
LEAVE_BOTTOM_SHOULDER_MIN = 105.0
PRESS_START_CONFIRM_FRAMES = 3
# Relative movement is used only as early movement evidence. It does NOT by
# itself start/count a repetition.
MIN_PRESS_ANGLE_CHANGE = 8.0
MIN_WRIST_RISE_RATIO = 0.01
PRESTART_ANGLE_CHANGE = 4.0
PRESTART_WRIST_RISE_RATIO = 0.005
PRESTART_CLEAR_FRAMES = 3
# -----------------------------------------------------------------------------
# Front-view elbow-flare logic (2D only)
# -----------------------------------------------------------------------------
# Lateral ratio per arm:
#   (|elbow_x - torso_cx| - |shoulder_x - torso_cx|) / shoulder_width
# Positive = elbow is farther from the torso centre than its own shoulder.
# ABSOLUTE rule: a frame is flared if the ratio is >= ABSOLUTE_MAX while the
# elbow is below the overhead range. This catches lifters whose bottom
# position is already wide (a baseline-relative rule cannot).
# CALIBRATED from measured rep data (3rd-highest lateral value per arm while
# the elbow is below 150 deg, the quantity the 3-frames-in-8 rule responds to):
#   correct-form reps : 0.71, 0.73
#   flared reps       : 0.80, 0.81, 0.86, 0.88
# 0.77 sits between the two groups. Only 2 clean reps from 1 person / 1 camera
# setup were available, so re-check with --log-csv when the camera angle or
# subject changes.
ELBOW_LATERAL_ABSOLUTE_MAX_RATIO = 0.77
# Webcam soft abs lateral (3-in-8). Calibrated on 182127/182617 (flared peaks
# often 0.65-0.79, never latching at 0.79) vs clean 020238 (peaks ~0.70-0.72
# with zero frames >= 0.75). Video keeps ELBOW_LATERAL_ABSOLUTE_MAX_RATIO.
# Relative +0.20 stays disabled on webcam.
WEBCAM_ELBOW_LATERAL_ABSOLUTE_MAX_RATIO = 0.75
# Webcam asymmetric flare (one-arm-dominant lateral): hi >= HI and hi-lo >= GAP
# for 3-in-8. Catches 182127 under-0.75 flares; clean 020238 L/R gaps ~0.02-0.04.
WEBCAM_FLARE_ASYM_HI_MIN = 0.68
WEBCAM_FLARE_ASYM_GAP_MIN = 0.06
# Webcam mid-press chicken-wing threshold (helper retained unused). Disabled
# in PRESSING/TOP: false-fired on valid 020238/020325.
WEBCAM_CHICKEN_WING_MAX_RATIO = 0.14
# RELATIVE rule (video): elbow moved farther out than the user's own bottom
# baseline during the rep. Disabled on webcam.
ELBOW_LATERAL_RELATIVE_MAX_RATIO = 0.20
ELBOW_LATERAL_MIN_CURRENT_RATIO = 0.20
ELBOW_FLARE_WINDOW_FRAMES = 8
ELBOW_FLARE_BAD_FRAMES_REQUIRED = 3
FLARE_BASELINE_MEDIAN_WINDOW = 5
# Webcam: one-arm work confirm. Live checks run in PRESSING and DOWN (not TOP
# descent — a finished bilateral return naturally has one arm idle while the
# other is still high). Score also uses peak shoulders.
BOTH_ARMS_CONFIRM_FRAMES = 10
# Starting-position outlier check against previously accepted VALID reps.
VALID_BOTTOM_ENVELOPE_REPS = 3
START_FLARE_OUTLIER_DELTA = 0.15
START_FLARE_BAD_FRAMES_REQUIRED = 3
START_FLARE_WINDOW_FRAMES = 6
# During the completed TOP state, the overhead pose itself is excluded from
# flare scoring because the direct 2D lateral ratio can naturally rise there.
# Flare scoring resumes automatically as each elbow leaves the overhead range.
# Temporal stability.
DOWN_CONFIRM_FRAMES = 4
TOP_CONFIRM_FRAMES = 3
RETURN_CONFIRM_FRAMES = 3
# -----------------------------------------------------------------------------
# Lowering-interruption rule (TOP phase only)  -- v4
# -----------------------------------------------------------------------------
# While lowering (both elbows below the overhead range, bottom pose not yet
# reached) the mean shoulder angle must keep falling. The lowering counts as
# interrupted ("Partial lowering") when, within the same descent:
#   HOLD     : the mean shoulder angle stays inside a band narrower than
#              LOWERING_HOLD_RANGE_DEG for LOWERING_STALL_MAX_SECONDS, or
#   REVERSAL : the mean shoulder angle rises by LOWERING_REVERSAL_DEG above
#              its lowest value of this descent.
# A band / excursion over a window is used instead of a per-frame speed so a
# single noisy frame cannot reset the detection, and the reversal term catches
# a descent that goes back up, which a pure speed test cannot see.
# The time limit is converted to frames from the input FPS.
LOWERING_HOLD_RANGE_DEG = 6.0
LOWERING_STALL_MAX_SECONDS = 1.0
# Webcam: shorter stall so Partial lowering latches sooner on hover.
WEBCAM_LOWERING_STALL_MAX_SECONDS = 0.6
LOWERING_REVERSAL_DEG = 8.0
# When Partial lowering latches, form faults first latched during the TOP phase
# are not attributed to the rep (see module docstring, change C).
DISCARD_TOP_FAULTS_ON_PARTIAL_LOWERING = True
# -----------------------------------------------------------------------------
# Elbow-forward logic (3D MediaPipe world landmarks)
# -----------------------------------------------------------------------------
# The forward signal is each elbow's camera-depth position relative to its own
# shoulder, normalized by 3D shoulder width. A larger value means the elbow is
# farther forward (closer to the camera) than that shoulder.
# RELATIVE (excursion) rule: the current signal is compared with that
# repetition's stabilized bottom baseline (median of confirmed bottom frames,
# frozen when the press starts). Confirmed over a rolling temporal window.
# Limitation of the relative rule: it is self-referenced. If the elbows are
# already forward at the bottom, the baseline absorbs that drift and the
# excursion stays small. The ABSOLUTE rules below close that gap.
ELBOW_FORWARD_EXCURSION_MAX_RATIO = 0.15
# Webcam: mid-press excursion is skipped entirely (false Elbow Forward on
# valid reps). Webcam forward uses absolute bottom (0.60) in the start-band
# (shoulders 55-100) plus bilateral mid-press / pre-press absolute
# (WEBCAM_ELBOW_FORWARD_ACTIVE_ABS_MAX_RATIO) while shoulders >= 55.
ELBOW_FORWARD_WINDOW_FRAMES = 8
ELBOW_FORWARD_BAD_FRAMES_REQUIRED = 3
# Bottom start/end posture check (asymmetric). Intentionally conjunctive:
# 1) one elbow must be clearly forward, and
# 2) the two elbows must also differ substantially in forward depth.
ELBOW_FORWARD_START_END_MAX_RATIO = 0.15
ELBOW_FORWARD_START_END_ASYMMETRY_MAX_RATIO = 0.15
ELBOW_FORWARD_START_END_CONFIRM_FRAMES = 3
# START-position ASYMMETRY persistence (separate from the 3-frame window above,
# which is still used by the end-position check and the absolute bottom check).
# Why: ELBOW_FORWARD_START_END_MAX_RATIO (0.15) is below every resting forward
# value measured (0.34-0.69 in all videos), so for the start check the only
# effective condition is |L-R| >= 0.15. Measured natural bottom asymmetry:
#   dumbbellshoulderpress4 (clean)  : <= ~0.04
#   dumbbellshoulderpress6 (forward): <= ~0.11
#   dumbbellshoulderpress3          : 0.10-0.16 (a lifter whose right elbow
#                                   reads ~0.13 deeper than the left at rest)
# In ...press3 the asymmetry touched 0.15-0.16 for 5 consecutive frames
# (f133-f137) and was then back at 0.10-0.14 for the rest of the 70-frame
# bottom position; 3 frames was enough to latch a false "Elbow Forward".
# Even if every value read from the overlay were rounded down by 0.01, the
# longest run at >= 0.15 would be 10 frames, so the asymmetric start fault now
# needs the condition on 15 consecutive stable-bottom frames (0.5 s at 30 fps).
ELBOW_FORWARD_START_ASYM_CONFIRM_FRAMES = 15
# START-position evidence must come from a STATIC posture. A frame only counts
# toward the start-position forward checks (absolute and asymmetric) when none
# of the four stabilized angles (L/R elbow, L/R shoulder) changed by this many
# degrees since the previous frame. It reuses PRESTART_ANGLE_CHANGE (4 deg).
# Why: in dumbbellshoulderpress2, while the dumbbells were being lowered after
# rep 2 (f192-f198) the forward value spiked to 0.59-0.67 (min of both elbows)
# while the arms moved 3-18 deg/frame. Those 7 frames satisfied the "bottom"
# conditions, latched a start-position fault, and the latch was carried 80
# frames later (after the arms had rested at the sides and the camera had cut
# to a different shot) into rep 3 as a false "Elbow Forward". In the forward-
# elbow video (press6) the bottom position is static (<= 1 deg/frame), so the
# gate does not remove genuine evidence.
ELBOW_FORWARD_START_STATIC_MAX_DEG_PER_FRAME = PRESTART_ANGLE_CHANGE
# ABSOLUTE forward limits (baseline-independent). PLACEHOLDER VALUES:
# calibrate from a CLEAN video with --log-csv (clean max + ~0.04) and confirm
# the faulty video sits clearly above them.
#   BOTTOM: applied at the stable bottom/start posture; catches BOTH elbows
#           drifting forward together (no asymmetry required).
#   ACTIVE: applied during PRESSING / TOP while the elbow is below the
#           overhead range (shoulder-relative depth can change naturally
#           when the arms are fully overhead).
# BOTTOM limit: applied to the LOWER of the two elbows (bilateral), at the
# stable bottom/start posture only.
#   clean video  (dumbbellshoulderpress4): bottom forward 0.34-0.45 per elbow,                                 lower-of-two elbows <= ~0.41
#   forward-elbow video (...press6)      : bottom forward 0.51-0.69 per elbow,                             lower-of-two elbows >= ~0.51
# 0.47 sits in that gap. Read from the overlay of ~25 sampled frames of the
# clean video, so it is a starting calibration (1 person / 1 camera), not a
# proven limit. Re-check with --log-csv (column forward_abs_bottom_bad).
ELBOW_FORWARD_BOTTOM_ABS_MAX_RATIO = 0.47
# Webcam resting bottoms often read ~0.48-0.57 (false near 0.55); true forward
# in live sessions sits ~0.65+. Webcam-only; video keeps 0.47.
WEBCAM_ELBOW_FORWARD_BOTTOM_ABS_MAX_RATIO = 0.60
# ACTIVE limit stays DISABLED (None) on video: during the press the clean
# values (0.28-0.44) and the forward-elbow values (0.35-0.58) overlap, so a
# fixed either-arm limit cannot separate them there.
ELBOW_FORWARD_ACTIVE_ABS_MAX_RATIO = None
# Webcam mid-press forward (bilateral min of both elbows). Calibrated from
# webcam_20261009_190128: valid mid-press min(fwd) ~0.57; intentional forward
# min(fwd) ~0.64+. Either-arm at 0.62 would false-fire a valid 0.63/0.57 frame.
WEBCAM_ELBOW_FORWARD_ACTIVE_ABS_MAX_RATIO = 0.62
# Webcam start / press shoulder band (deg). Lap rest (shoulders << 55) is not
# a start posture; start-forward and bilateral mid-press require this floor.
WEBCAM_START_SHOULDER_MIN = 55.0
# Sustained wide bottom hold (webcam): valid peaks stayed <=~0.74; flared
# holds sat ~0.80 for long DOWN stretches that never hit movement_evidence.
WEBCAM_FLARE_WIDE_HOLD_RATIO = 0.77
WEBCAM_FLARE_WIDE_HOLD_FRAMES = 10
ELBOW_FORWARD_ABS_WINDOW_FRAMES = 8
ELBOW_FORWARD_ABS_BAD_FRAMES_REQUIRED = 3
FORWARD_DEPTH_MEDIAN_WINDOW = 5
FORWARD_BOTTOM_BASELINE_FRAMES = 5
MEDIAN_WINDOW_SIZE = 5
ANGLE_EMA_ALPHA = 0.30
MAX_ANGLE_JUMP_PER_FRAME_DEG = 25.0
# Rep-result display hold (video ~0.8 s at 30 FPS; webcam longer for readability).
RESULT_HOLD_FRAMES = 24
WEBCAM_RESULT_HOLD_FRAMES = 90
# =============================================================================
# Display colors (BGR)
# =============================================================================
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
UI_PANEL = (45, 45, 45)
UI_PANEL_BORDER = (105, 105, 105)
UI_PANEL_TEXT = (245, 245, 245)
UI_BOTTOM_PANEL = (35, 27, 20)
UI_BOTTOM_TEXT = (236, 241, 246)
UI_BOTTOM_MUTED = (190, 200, 210)
UI_BOTTOM_ALPHA = 0.56
# =============================================================================
# MediaPipe pose detector
# =============================================================================
class PoseDetector:
    def __init__(self, detection_confidence=0.70, tracking_confidence=0.70):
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
        self._last_timestamp_ms = -1

    def close(self):
        self.pose.close()

    def detect(self, image, timestamp_ms):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=image_rgb,
        )
        timestamp_ms = int(timestamp_ms)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        return self.pose.detect_for_video(mp_image, timestamp_ms)
# =============================================================================
# Stable 2D landmark handling
# =============================================================================
class LandmarkHold:
    """
    Keep a brief last-good XY position for drawing when a landmark's visibility
    temporarily drops. Scoring itself still requires current visibility.
    """
    def __init__(self, max_hold_frames=VISIBILITY_HOLD_FRAMES):
        self.max_hold_frames = max_hold_frames
        self.last_xy = {}
        self.low_visibility_frames = {}

    def reset(self):
        self.last_xy.clear()
        self.low_visibility_frames.clear()

    def update(self, points):
        display_points = {}
        tracked_indices = set(points.keys()) | set(self.last_xy.keys())
        for idx in tracked_indices:
            x, y, visibility = points.get(idx, (0.0, 0.0, 0.0))
            if idx in points and visibility >= VISIBILITY_THRESHOLD:
                self.last_xy[idx] = (x, y)
                self.low_visibility_frames[idx] = 0
                display_points[idx] = (x, y, visibility)
                continue
            previous = self.last_xy.get(idx)
            count = self.low_visibility_frames.get(idx, 0) + 1
            self.low_visibility_frames[idx] = count
            if previous is not None and count <= self.max_hold_frames:
                display_points[idx] = (previous[0], previous[1], visibility)
        return display_points
# =============================================================================
# Angle smoothing
# =============================================================================
class RollingMedian:
    def __init__(self, window_size):
        self.window = deque(maxlen=max(1, int(window_size)))

    def update(self, value):
        self.window.append(float(value))
        return statistics.median(self.window)

    def reset(self):
        self.window.clear()

class StableAngle:
    """
    Stabilize angle values without smoothing the landmark positions.
    Order:
    1) reject/cap implausible single-frame jumps
    2) rolling median
    3) EMA
    The same stabilized value is used for display and rep-state decisions.
    """
    def __init__(self):
        self.median = RollingMedian(MEDIAN_WINDOW_SIZE)
        self.previous_accepted = None
        self.ema = None

    def reset(self):
        self.median.reset()
        self.previous_accepted = None
        self.ema = None

    def _cap_jump(self, value):
        if self.previous_accepted is None:
            return value
        delta = value - self.previous_accepted
        if abs(delta) > MAX_ANGLE_JUMP_PER_FRAME_DEG:
            value = self.previous_accepted + math.copysign(
                MAX_ANGLE_JUMP_PER_FRAME_DEG, delta
            )
        return value

    def update(self, value):
        if value is None:
            return self.ema
        value = self._cap_jump(float(value))
        self.previous_accepted = value
        med = self.median.update(value)
        if self.ema is None:
            self.ema = med
        else:
            self.ema = (
                ANGLE_EMA_ALPHA * med
                + (1.0 - ANGLE_EMA_ALPHA) * self.ema
            )
        return self.ema
# =============================================================================
# Geometry
# =============================================================================
def angle_2d(a, b, c):
    """Angle at b formed by a-b-c, in degrees."""
    v1x = a[0] - b[0]
    v1y = a[1] - b[1]
    v2x = c[0] - b[0]
    v2y = c[1] - b[1]
    len1 = math.hypot(v1x, v1y)
    len2 = math.hypot(v2x, v2y)
    if len1 < 1e-6 or len2 < 1e-6:
        return None
    cos_value = (v1x * v2x + v1y * v2y) / (len1 * len2)
    cos_value = max(-1.0, min(1.0, cos_value))
    return math.degrees(math.acos(cos_value))

def extract_pose_points(results, width, height):
    """Return {landmark_id: (pixel_x, pixel_y, visibility)} for the first pose."""
    if not results or not results.pose_landmarks:
        return None
    pose = results.pose_landmarks[0]
    points = {}
    for idx, lm in enumerate(pose):
        points[idx] = (
            float(lm.x * width),
            float(lm.y * height),
            float(lm.visibility),
        )
    return points

def extract_world_pose_points(results):
    """Return {landmark_id: (x, y, z, visibility)} for the first pose."""
    if not results or not results.pose_world_landmarks:
        return None
    pose = results.pose_world_landmarks[0]
    points = {}
    for idx, lm in enumerate(pose):
        visibility = getattr(lm, "visibility", None)
        if visibility is None:
            visibility = 1.0
        points[idx] = (
            float(lm.x),
            float(lm.y),
            float(lm.z),
            float(visibility),
        )
    return points

def required_world_points(points):
    if points is None:
        return None
    needed = {
        LEFT["shoulder"], LEFT["elbow"], LEFT["hip"],
        RIGHT["shoulder"], RIGHT["elbow"], RIGHT["hip"],
    }
    if not needed.issubset(points.keys()):
        return None
    return {
        "L": {
            "shoulder": points[LEFT["shoulder"]],
            "elbow": points[LEFT["elbow"]],
            "hip": points[LEFT["hip"]],
        },
        "R": {
            "shoulder": points[RIGHT["shoulder"]],
            "elbow": points[RIGHT["elbow"]],
            "hip": points[RIGHT["hip"]],
        },
    }

def world_forward_points_visible(side_points):
    return (
        side_points is not None
        and side_points["shoulder"][3] >= VISIBILITY_THRESHOLD
        and side_points["elbow"][3] >= VISIBILITY_THRESHOLD
        and side_points["hip"][3] >= VISIBILITY_THRESHOLD
    )

def distance_3d(a, b):
    return math.sqrt(
        (a[0] - b[0]) ** 2
        + (a[1] - b[1]) ** 2
        + (a[2] - b[2]) ** 2
    )

def elbow_shoulder_forward_signal(world_current):
    """Return normalized 3D elbow-forward depth relative to each shoulder.
    MediaPipe world z becomes smaller toward the camera. Therefore:
        shoulder_z - elbow_z
    is positive when the elbow is in front of its own shoulder. The result is
    normalized by 3D shoulder width so the signal is scale-aware.
    The torso center is deliberately not used as the reference because the
    supplied video analysis showed that the torso reference drifted materially
    between otherwise similar bottom positions. Referencing each elbow to its
    own shoulder makes the intended edge case explicit: elbow too far forward
    relative to shoulder.
    """
    if world_current is None:
        return None, None
    if not (
        world_forward_points_visible(world_current["L"])
        and world_forward_points_visible(world_current["R"])
    ):
        return None, None
    ls = world_current["L"]["shoulder"]
    le = world_current["L"]["elbow"]
    rs = world_current["R"]["shoulder"]
    re = world_current["R"]["elbow"]
    shoulder_width = distance_3d(ls, rs)
    if shoulder_width < 1e-4:
        return None, None
    left_forward = (ls[2] - le[2]) / shoulder_width
    right_forward = (rs[2] - re[2]) / shoulder_width
    return float(left_forward), float(right_forward)

def required_points(points):
    if points is None:
        return None
    needed = set(
        [
            LEFT["shoulder"], LEFT["elbow"], LEFT["wrist"], LEFT["hip"],
            RIGHT["shoulder"], RIGHT["elbow"], RIGHT["wrist"], RIGHT["hip"],
        ]
    )
    if not needed.issubset(points.keys()):
        return None
    return {
        "L": {key: points[idx] for key, idx in LEFT.items()},
        "R": {key: points[idx] for key, idx in RIGHT.items()},
    }
def visible_for_scoring(side_points):
    return all(
        side_points[key][2] >= VISIBILITY_THRESHOLD
        for key in REQUIRED_KEYS
    )
def side_angles(side_points):
    shoulder = side_points["shoulder"]
    elbow = side_points["elbow"]
    wrist = side_points["wrist"]
    hip = side_points["hip"]
    elbow_angle = angle_2d(shoulder[:2], elbow[:2], wrist[:2])
    shoulder_angle = angle_2d(hip[:2], shoulder[:2], elbow[:2])
    return elbow_angle, shoulder_angle

def elbow_flare_signal(left_points, right_points):
    """
    Return front-view elbow flare metrics for both arms.

    Lateral: how far the elbow lies outside its own shoulder relative to the
    torso centerline, normalized by shoulder width.

    Chicken-wing: how far the elbow lies outside the wrist relative to the
    torso centerline, normalized by shoulder width (positive when the elbow
    is more outboard than the wrist).

    Returns:
        (left_lateral, right_lateral, left_tilt, right_tilt,
         left_chicken_wing, right_chicken_wing)
    """
    lsx = left_points["shoulder"][0]
    rsx = right_points["shoulder"][0]
    lex = left_points["elbow"][0]
    rex = right_points["elbow"][0]
    lwx = left_points["wrist"][0]
    rwx = right_points["wrist"][0]
    ley = left_points["elbow"][1]
    rey = right_points["elbow"][1]
    lwy = left_points["wrist"][1]
    rwy = right_points["wrist"][1]
    shoulder_width = abs(lsx - rsx)
    if shoulder_width < 1.0:
        return None, None, None, None, None, None
    torso_cx = 0.5 * (lsx + rsx)
    def elbow_lateral_ratio(shoulder_x, elbow_x):
        # Positive when the elbow is farther from the torso centerline than
        # the shoulder itself. Absolute distances make this mirror-safe.
        return (
            abs(elbow_x - torso_cx)
            - abs(shoulder_x - torso_cx)
        ) / shoulder_width
    def chicken_wing_ratio(elbow_x, wrist_x):
        return (
            abs(elbow_x - torso_cx)
            - abs(wrist_x - torso_cx)
        ) / shoulder_width
    lateral_l = elbow_lateral_ratio(lsx, lex)
    lateral_r = elbow_lateral_ratio(rsx, rex)
    wing_l = chicken_wing_ratio(lex, lwx)
    wing_r = chicken_wing_ratio(rex, rwx)
    left_dx = abs(lwx - lex)
    right_dx = abs(rwx - rex)
    left_dy = max(1.0, abs(lwy - ley))
    right_dy = max(1.0, abs(rwy - rey))
    tilt_l = math.degrees(math.atan2(left_dx, left_dy))
    tilt_r = math.degrees(math.atan2(right_dx, right_dy))
    return lateral_l, lateral_r, tilt_l, tilt_r, wing_l, wing_r

def midpoint_xy(a, b):
    return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)

def torso_height(left_points, right_points):
    shoulder_mid = midpoint_xy(
        left_points["shoulder"], right_points["shoulder"]
    )
    hip_mid = midpoint_xy(left_points["hip"], right_points["hip"])
    return max(1.0, math.hypot(
        shoulder_mid[0] - hip_mid[0],
        shoulder_mid[1] - hip_mid[1],
    ))

def wrists_at_or_above_shoulders(left_points, right_points):
    height = torso_height(left_points, right_points)
    allowance = TOP_WRIST_BELOW_ALLOWANCE_RATIO * height
    return (
        left_points["wrist"][1] <= left_points["shoulder"][1] + allowance
        and right_points["wrist"][1] <= right_points["shoulder"][1] + allowance
    )
# =============================================================================
# Exercise state and scoring
# =============================================================================
@dataclass
class Attempt:
    active: bool = False
    reached_top: bool = False
    top_confirm: int = 0
    return_confirm: int = 0
    uneven_confirm: int = 0
    # Highest consecutive uneven_confirm streak this attempt (kept when the
    # live streak resets after the gap collapses near the bottom).
    uneven_confirm_peak: int = 0
    flare_confirm_l: int = 0
    flare_confirm_r: int = 0
    flare_bad_history_l: object = None
    flare_bad_history_r: object = None
    peak_left_elbow: float = 0.0
    peak_right_elbow: float = 0.0
    peak_left_shoulder: float = 0.0
    peak_right_shoulder: float = 0.0
    peak_flare: float = 0.0
    max_angle_gap: float = 0.0
    elbow_flare_latched: bool = False
    # True only for absolute lateral / wide-hold flare (not chicken-wing).
    elbow_flare_abs_latched: bool = False
    uneven_latched: bool = False
    both_arms_required_latched: bool = False
    both_arms_confirm: int = 0
    chicken_wing_history: object = None
    # Webcam asymmetric lateral flare (hi vs lo gap) 3-in-8 history.
    flare_asym_history: object = None
    movement_seen: bool = False
    start_confirm: int = 0
    baseline_flare_l: float | None = None
    baseline_flare_r: float | None = None
    baseline_forward_l: float | None = None
    baseline_forward_r: float | None = None
    forward_confirm_l: int = 0
    forward_confirm_r: int = 0
    forward_bad_history_l: object = None
    forward_bad_history_r: object = None
    # Absolute (baseline-independent) forward-fault history.
    forward_abs_history_l: object = None
    forward_abs_history_r: object = None
    elbow_forward_latched: bool = False
    elbow_forward_start_end_latched: bool = False
    end_forward_posture_bad_history: object = None
    lowering_stalled_latched: bool = False
    # v4: lowering-interruption state.
    descent_hist: object = None            # recent mean-shoulder values of this descent
    descent_min: float | None = None       # lowest mean-shoulder value of this descent
    # v4: (flare, forward) latch state at the moment the TOP phase was entered.
    top_entry_snapshot: object = None

    def __post_init__(self):
        self.flare_bad_history_l = deque(maxlen=ELBOW_FLARE_WINDOW_FRAMES)
        self.flare_bad_history_r = deque(maxlen=ELBOW_FLARE_WINDOW_FRAMES)
        self.chicken_wing_history = deque(maxlen=ELBOW_FLARE_WINDOW_FRAMES)
        self.flare_asym_history = deque(maxlen=ELBOW_FLARE_WINDOW_FRAMES)
        self.forward_bad_history_l = deque(maxlen=ELBOW_FORWARD_WINDOW_FRAMES)
        self.forward_bad_history_r = deque(maxlen=ELBOW_FORWARD_WINDOW_FRAMES)
        self.forward_abs_history_l = deque(maxlen=ELBOW_FORWARD_ABS_WINDOW_FRAMES)
        self.forward_abs_history_r = deque(maxlen=ELBOW_FORWARD_ABS_WINDOW_FRAMES)
        self.end_forward_posture_bad_history = deque(
            maxlen=ELBOW_FORWARD_START_END_CONFIRM_FRAMES
        )
        self.descent_hist = []

    def reset(self):
        self.active = False
        self.reached_top = False
        self.top_confirm = 0
        self.return_confirm = 0
        self.uneven_confirm = 0
        self.uneven_confirm_peak = 0
        self.flare_confirm_l = 0
        self.flare_confirm_r = 0

        if self.flare_bad_history_l is None:
            self.flare_bad_history_l = deque(maxlen=ELBOW_FLARE_WINDOW_FRAMES)
        else:
            self.flare_bad_history_l.clear()

        if self.flare_bad_history_r is None:
            self.flare_bad_history_r = deque(maxlen=ELBOW_FLARE_WINDOW_FRAMES)
        else:
            self.flare_bad_history_r.clear()
        if self.chicken_wing_history is None:
            self.chicken_wing_history = deque(maxlen=ELBOW_FLARE_WINDOW_FRAMES)
        else:
            self.chicken_wing_history.clear()
        if self.flare_asym_history is None:
            self.flare_asym_history = deque(maxlen=ELBOW_FLARE_WINDOW_FRAMES)
        else:
            self.flare_asym_history.clear()
        self.peak_left_elbow = 0.0
        self.peak_right_elbow = 0.0
        self.peak_left_shoulder = 0.0
        self.peak_right_shoulder = 0.0
        self.peak_flare = 0.0
        self.max_angle_gap = 0.0
        self.elbow_flare_latched = False
        self.elbow_flare_abs_latched = False
        self.uneven_latched = False
        self.both_arms_required_latched = False
        self.both_arms_confirm = 0
        self.movement_seen = False
        self.start_confirm = 0
        self.baseline_flare_l = None
        self.baseline_flare_r = None
        self.baseline_forward_l = None
        self.baseline_forward_r = None
        self.forward_confirm_l = 0
        self.forward_confirm_r = 0
        if self.forward_bad_history_l is None:
            self.forward_bad_history_l = deque(maxlen=ELBOW_FORWARD_WINDOW_FRAMES)
        else:
            self.forward_bad_history_l.clear()
        if self.forward_bad_history_r is None:
            self.forward_bad_history_r = deque(maxlen=ELBOW_FORWARD_WINDOW_FRAMES)
        else:
            self.forward_bad_history_r.clear()
        if self.forward_abs_history_l is None:
            self.forward_abs_history_l = deque(maxlen=ELBOW_FORWARD_ABS_WINDOW_FRAMES)
        else:
            self.forward_abs_history_l.clear()

        if self.forward_abs_history_r is None:
            self.forward_abs_history_r = deque(maxlen=ELBOW_FORWARD_ABS_WINDOW_FRAMES)
        else:
            self.forward_abs_history_r.clear()
        self.elbow_forward_latched = False
        self.elbow_forward_start_end_latched = False
        if self.end_forward_posture_bad_history is None:
            self.end_forward_posture_bad_history = deque(
                maxlen=ELBOW_FORWARD_START_END_CONFIRM_FRAMES
            )
        else:
            self.end_forward_posture_bad_history.clear()
        self.lowering_stalled_latched = False
        self.descent_hist = []
        self.descent_min = None
        self.top_entry_snapshot = None

# =============================================================================
# Drawing helpers
# =============================================================================
def put_text(image, text, org, scale, color, thickness=2):
    x, y = int(org[0]), int(org[1])
    cv2.putText(
        image,
        str(text),
        (x + 1, y + 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        COLOR_TEXT_SHADOW,
        thickness + 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        str(text),
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )

def _text_width(text, scale, thick):
    return cv2.getTextSize(str(text), cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]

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

def blend_box(image, x, y, w, h, alpha=0.62, border=True):
    ih, iw = image.shape[:2]
    x = int(max(0, min(x, iw - 1)))
    y = int(max(0, min(y, ih - 1)))
    w = int(max(1, min(w, iw - x)))
    h = int(max(1, min(h, ih - y)))
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), UI_PANEL, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0, image)
    if border:
        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            UI_PANEL_BORDER,
            1,
            cv2.LINE_AA,
        )
def display_points_for_skeleton(points):
    """Copy of points with hips lifted toward shoulders for drawing only."""
    if not points:
        return points
    display = dict(points)
    for side in (LEFT, RIGHT):
        shoulder_idx = side["shoulder"]
        hip_idx = side["hip"]
        if shoulder_idx not in points or hip_idx not in points:
            continue
        sx, sy = float(points[shoulder_idx][0]), float(points[shoulder_idx][1])
        hx, hy = float(points[hip_idx][0]), float(points[hip_idx][1])
        vis = points[hip_idx][2] if len(points[hip_idx]) > 2 else 1.0
        lift = float(DISPLAY_HIP_LIFT)
        display[hip_idx] = (
            hx + lift * (sx - hx),
            hy + lift * (sy - hy),
            vis,
        )
    return display

def draw_skeleton(image, points, color):
    if not points:
        return
    points = display_points_for_skeleton(points)
    ih, iw = image.shape[:2]
    thickness = max(3, int(max(ih, iw) / 280))
    radius = max(5, int(max(ih, iw) / 110))
    connections = [
        (LEFT["shoulder"], LEFT["elbow"]),
        (LEFT["elbow"], LEFT["wrist"]),
        (LEFT["shoulder"], LEFT["hip"]),
        (RIGHT["shoulder"], RIGHT["elbow"]),
        (RIGHT["elbow"], RIGHT["wrist"]),
        (RIGHT["shoulder"], RIGHT["hip"]),
        (LEFT["shoulder"], RIGHT["shoulder"]),
        (LEFT["hip"], RIGHT["hip"]),
    ]
    for a, b in connections:
        if a not in points or b not in points:
            continue
        pa = (int(points[a][0]), int(points[a][1]))
        pb = (int(points[b][0]), int(points[b][1]))
        cv2.line(image, pa, pb, color, thickness, cv2.LINE_AA)
    for idx in [
        LEFT["shoulder"], LEFT["elbow"], LEFT["wrist"], LEFT["hip"],
        RIGHT["shoulder"], RIGHT["elbow"], RIGHT["wrist"], RIGHT["hip"],
    ]:
        if idx not in points:
            continue
        p = (int(points[idx][0]), int(points[idx][1]))
        cv2.circle(image, p, radius, color, -1, cv2.LINE_AA)
        cv2.circle(image, p, max(2, radius // 3), COLOR_TEXT, -1, cv2.LINE_AA)

def draw_title(image):
    ih, iw = image.shape[:2]
    scale = max(0.75, min(1.15, max(ih, iw) / 1050.0))
    text = "DUMBBELL SHOULDER PRESS - FRONT VIEW"
    (tw, th), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2
    )
    x, y = 18, 18
    blend_box(image, x, y, tw + 30, th + 28, alpha=0.62)
    put_text(image, text, (x + 15, y + th + 9), scale, COLOR_TEXT, 2)


def draw_angle_panel(
    image,
    left_elbow,
    right_elbow,
    left_shoulder,
    right_shoulder,
    flare_l,
    flare_r,
    forward_l=None,
    forward_r=None,
):
    ih, iw = image.shape[:2]
    scale = max(0.62, min(0.95, max(ih, iw) / 1250.0))
    line_h = int(28 * scale / 0.7)
    width = int(max(250, iw * 0.25))
    height = int(line_h * 8 + 28)
    x = iw - width - 18
    y = 18

    blend_box(image, x, y, width, height, alpha=0.60)
    put_text(image, "ANGLES", (x + 14, y + 25), scale, UI_PANEL_TEXT, 2)

    rows = [
        ("L Elbow", left_elbow),
        ("R Elbow", right_elbow),
        ("L Shoulder", left_shoulder),
        ("R Shoulder", right_shoulder),
        ("L Elbow Lateral", None if flare_l is None else f"{flare_l:.2f}"),
        ("R Elbow Lateral", None if flare_r is None else f"{flare_r:.2f}"),
        ("L Elbow Fwd", None if forward_l is None else f"{forward_l:.2f}"),
        ("R Elbow Fwd", None if forward_r is None else f"{forward_r:.2f}"),
    ]

    yy = y + 25 + line_h
    for label, value in rows:
        shown = "n/a" if value is None else (
            f"{value:.1f} deg" if isinstance(value, (int, float)) else str(value)
        )
        put_text(
            image,
            f"{label}: {shown}",
            (x + 14, yy),
            scale * 0.92,
            UI_PANEL_TEXT,
            2,
        )
        yy += line_h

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
    """Full-width tip / last-rep bar (same layout as dumbbell_front_raise)."""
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
    panel_quality = last_rep_quality
    if panel_quality == "INVALID":
        panel_quality = "BAD"
    if panel_quality == "VALID":
        rep_parts.append(("   Last Rep: GOOD", SKL_GREEN))
    elif panel_quality == "BAD":
        rep_parts.append(("   Last Rep: BAD", SKL_RED))
    total_w = sum(_text_width(t, scale_mid, thick) for t, _ in rep_parts)
    rx = iw // 2 - total_w // 2
    for text, color in rep_parts:
        put_text(image, text, (rx, row2_y), scale_mid, color, thick)
        rx += _text_width(text, scale_mid, thick)
    if panel_quality in ("VALID", "BAD") and last_rep_detail:
        prefix = "REASON:"
        body = last_rep_detail
        reason_color = SKL_GREEN if panel_quality == "VALID" else SKL_RED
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

def tip_for_shoulder_press(phase, gate_ok=True):
    if not gate_ok:
        return "Stand facing the camera until both arms are fully visible."
    if phase == "WAITING":
        return "Get into the bottom press position with both dumbbells."
    if phase == "DOWN":
        return "Press both arms overhead evenly, then lower under control."
    if phase == "PRESSING":
        return "Keep both arms moving together to full overhead lockout."
    if phase == "TOP":
        return "Lower both dumbbells under control back to the bottom."
    return "Press both arms overhead, then return to the bottom position."

def live_label_for_shoulder_press(phase, gate_ok, just_scored_invalid, feedback_quality):
    if not gate_ok:
        return "ALIGN VIEW", COLOR_WARN
    if feedback_quality == "VALID":
        return "GOOD REP", SKL_GREEN
    if feedback_quality == "INVALID" or just_scored_invalid:
        return "BAD REP", SKL_RED
    if phase == "WAITING":
        return "GET READY", SKL_BLUE
    if phase == "DOWN":
        return "READY", SKL_BLUE
    if phase == "PRESSING":
        return "PRESSING", SKL_YELLOW
    if phase == "TOP":
        return "TOP", SKL_GREEN
    return str(phase), COLOR_INFO

def format_angle(value):
    return "n/a" if value is None else f"{value:.1f} deg"

def check_front_position_gate(current):
    """Both arms must be visible; no skeleton until this passes."""
    missing = []
    if current is None:
        for side_name in ("Left", "Right"):
            for key in REQUIRED_KEYS:
                missing.append(f"{side_name} {LANDMARK_LABELS[key]}")
        return False, missing

    for side_name, side in (("Left", current["L"]), ("Right", current["R"])):
        for key in REQUIRED_KEYS:
            if side[key][2] < VISIBILITY_THRESHOLD:
                missing.append(f"{side_name} {LANDMARK_LABELS[key]}")
    return len(missing) == 0, missing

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
    (tw, _), _ = cv2.getTextSize(
        title, cv2.FONT_HERSHEY_SIMPLEX, scale * 1.1, thick + 1
    )
    ty = int(ih * 0.18)
    put_text(
        image, title, (iw // 2 - tw // 2, ty), scale * 1.1, COLOR_WARN, thick + 1
    )
    if has_any_person:
        instruction = "Face the camera with both arms and torso in frame."
    else:
        instruction = "Step into the frame so the camera can see you."
    (iw2, _), _ = cv2.getTextSize(
        instruction, cv2.FONT_HERSHEY_SIMPLEX, scale, thick
    )
    put_text(
        image,
        instruction,
        (iw // 2 - iw2 // 2, ty + line_height),
        scale,
        COLOR_TEXT,
        thick,
    )
    if missing_parts:
        oy = ty + line_height * 2 + int(10 * S)
        heading = "MISSING FROM FRAME:"
        (hw, _), _ = cv2.getTextSize(
            heading, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.85, thick
        )
        put_text(
            image, heading, (iw // 2 - hw // 2, oy), scale * 0.85, COLOR_WARN, thick
        )
        oy += line_height
        for part in missing_parts:
            bullet = f"  X  {part}"
            (bw, _), _ = cv2.getTextSize(
                bullet, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.80, thick
            )
            put_text(
                image,
                bullet,
                (iw // 2 - bw // 2, oy),
                scale * 0.80,
                COLOR_BAD,
                thick,
            )
            oy += int(line_height * 0.9)
    pulse = int(abs(math.sin(time.time() * 2.5)) * 3) + 1
    cv2.rectangle(
        image,
        (pulse, pulse),
        (iw - pulse, ih - pulse),
        COLOR_WARN,
        pulse + 1,
        cv2.LINE_AA,
    )
# =============================================================================
# Source / output paths
# =============================================================================

def resolve_source(value):
    value = str(value).strip()
    if not value:
        raise ValueError("Source cannot be empty.")

    if value.isdigit():
        camera_index = int(value)
        if camera_index not in (0, 1):
            raise ValueError("Webcam index must be 0 or 1.")
        return camera_index

    candidate = os.path.expanduser(value)
    if os.path.isfile(candidate):
        return os.path.abspath(candidate)

    bare = os.path.join(MUSCLE_BUILDING_TEST_VIDEOS, value)
    if os.path.isfile(bare):
        return os.path.abspath(bare)

    if not os.path.splitext(value)[1]:
        for extension in (".mp4", ".avi", ".mov", ".mkv", ".m4v"):
            candidate = os.path.join(
                MUSCLE_BUILDING_TEST_VIDEOS, value + extension
            )
            if os.path.isfile(candidate):
                return os.path.abspath(candidate)

    return os.path.abspath(value)


def resolve_output_path(source, requested, is_webcam=False):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if requested:
        requested = os.path.expanduser(requested)
        if os.path.isdir(requested):
            if is_webcam:
                return os.path.join(
                    requested, f"webcam_{stamp}_processed.mp4"
                )
            stem = os.path.splitext(os.path.basename(source))[0]
            return os.path.join(requested, f"{stem}_processed.mp4")
        return requested
    if is_webcam:
        return os.path.join(
            MUSCLE_BUILDING_PROCESSED_VIDEOS,
            f"webcam_{stamp}_processed.mp4",
        )
    stem = os.path.splitext(os.path.basename(source))[0]
    return os.path.join(
        MUSCLE_BUILDING_PROCESSED_VIDEOS,
        f"{stem}_processed.mp4",
    )

# =============================================================================
# Webcam helpers
# =============================================================================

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
# =============================================================================
# Rep-scoring helpers
# =============================================================================
def bottom_pose_ok(le, re, ls, rs):
    return (
        le <= BOTTOM_ELBOW_MAX
        and re <= BOTTOM_ELBOW_MAX
        and ls <= BOTTOM_SHOULDER_MAX
        and rs <= BOTTOM_SHOULDER_MAX
    )


def top_pose_ok(
    le,
    re,
    ls,
    rs,
    left_points,
    right_points,
):
    return (
        le >= TOP_ELBOW_MIN
        and re >= TOP_ELBOW_MIN
        and ls >= TOP_SHOULDER_MIN
        and rs >= TOP_SHOULDER_MIN
        and wrists_at_or_above_shoulders(left_points, right_points)
    )

def capture_bottom_motion_baseline(
    le, re, ls, rs, current, flare_l, flare_r,
    forward_l=None, forward_r=None,
):
    torso_h = torso_height(current["L"], current["R"])
    return {
        "le": float(le),
        "re": float(re),
        "ls": float(ls),
        "rs": float(rs),
        "lw_y": float(current["L"]["wrist"][1]),
        "rw_y": float(current["R"]["wrist"][1]),
        "torso_h": float(torso_h),
        # Direct elbow lateral ratios (not elbow-wrist differences).
        "flare_l": None if flare_l is None else float(flare_l),
        "flare_r": None if flare_r is None else float(flare_r),
        # Normalized 3D elbow-vs-own-shoulder depth baselines.
        "forward_l": None if forward_l is None else float(forward_l),
        "forward_r": None if forward_r is None else float(forward_r),
    }

def update_bottom_forward_baseline_history(
    forward_l,
    forward_r,
    history_l,
    history_r,
):
    """Build a robust bottom elbow-vs-shoulder depth baseline."""
    if forward_l is not None:
        history_l.append(float(forward_l))
    if forward_r is not None:
        history_r.append(float(forward_r))

    median_l = float(statistics.median(history_l)) if history_l else None
    median_r = float(statistics.median(history_r)) if history_r else None
    return median_l, median_r


def start_press_motion_absolute(le, re, ls, rs, require_both=False):
    """Confirm a real press start using leave-bottom angle gates.

    Video keeps OR (either arm) so studio clips are unchanged. Webcam uses
    AND so a one-arm press cannot open PRESSING by itself.
    """
    left_started = (
        le >= LEAVE_BOTTOM_ELBOW_MIN
        and ls >= LEAVE_BOTTOM_SHOULDER_MIN
    )
    right_started = (
        re >= LEAVE_BOTTOM_ELBOW_MIN
        and rs >= LEAVE_BOTTOM_SHOULDER_MIN
    )
    if require_both:
        return left_started and right_started
    return left_started or right_started


def prestart_movement_evidence(le, re, ls, rs, current, baseline):
    """Detect early upward movement without creating/counting a rep."""
    if baseline is None:
        return False

    torso_h = max(1.0, float(baseline["torso_h"]))
    wrist_rise_min = PRESTART_WRIST_RISE_RATIO * torso_h

    def side_evidence(elbow, shoulder, wrist_y, base_elbow, base_shoulder, base_wrist_y):
        elbow_move = (elbow - base_elbow) >= PRESTART_ANGLE_CHANGE
        shoulder_move = (shoulder - base_shoulder) >= PRESTART_ANGLE_CHANGE
        wrist_move = (base_wrist_y - wrist_y) >= wrist_rise_min
        return int(elbow_move) + int(shoulder_move) + int(wrist_move) >= 2

    return (
        side_evidence(
            le, ls, current["L"]["wrist"][1],
            baseline["le"], baseline["ls"], baseline["lw_y"],
        )
        or side_evidence(
            re, rs, current["R"]["wrist"][1],
            baseline["re"], baseline["rs"], baseline["rw_y"],
        )
    )
def session_bottom_reference(history):
    """Return the median of previously accepted bottom lateral ratios."""
    if not history:
        return None
    return float(statistics.median(history))

def update_pending_start_flare(
    flare_l, flare_r, ref_l, ref_r, history_l, history_r
):
    """Track an unusually wide bottom position without counting a rep."""
    bad_l = (
        flare_l is not None
        and ref_l is not None
        and (float(flare_l) - ref_l) >= START_FLARE_OUTLIER_DELTA
    )
    bad_r = (
        flare_r is not None
        and ref_r is not None
        and (float(flare_r) - ref_r) >= START_FLARE_OUTLIER_DELTA
    )
    history_l.append(bool(bad_l))
    history_r.append(bool(bad_r))
    return (
        sum(history_l) >= START_FLARE_BAD_FRAMES_REQUIRED
        or sum(history_r) >= START_FLARE_BAD_FRAMES_REQUIRED
    )

def flare_evaluation_active(elbow_angle):
    """Return True while the elbow is below the confirmed overhead range."""
    if elbow_angle is None:
        return False
    return float(elbow_angle) < TOP_ELBOW_MIN

def is_flare_frame(flare, elbow_angle, baseline, absolute_max, allow_relative=True):
    """
    Decide whether one arm is flared on this frame.
    ABSOLUTE rule: lateral ratio >= absolute_max (works even when the user's
    own bottom position is already wide).
    RELATIVE rule: elbow moved out by ELBOW_LATERAL_RELATIVE_MAX_RATIO beyond
    the user's own bottom baseline (video; disabled on webcam).
    Both are skipped in the overhead range.
    """
    if flare is None or not flare_evaluation_active(elbow_angle):
        return False
    absolute_bad = flare >= absolute_max
    relative_bad = (
        allow_relative
        and baseline is not None
        and (flare - baseline) >= ELBOW_LATERAL_RELATIVE_MAX_RATIO
        and flare >= ELBOW_LATERAL_MIN_CURRENT_RATIO
    )
    return bool(absolute_bad or relative_bad)

def update_elbow_flare_fault(
    attempt,
    flare_l,
    flare_r,
    left_elbow,
    right_elbow,
    absolute_max,
    allow_relative=True,
):
    """Update direct elbow-lateral flare state for an active attempt.
    Each side keeps its own rolling history, aged on every evaluated frame,
    so alternating left/right noise cannot combine into one fault and old
    observations cannot survive a long overhead pause.
    """
    if flare_l is None or flare_r is None:
        return
    bad_l = is_flare_frame(
        flare_l,
        left_elbow,
        attempt.baseline_flare_l,
        absolute_max,
        allow_relative=allow_relative,
    )
    bad_r = is_flare_frame(
        flare_r,
        right_elbow,
        attempt.baseline_flare_r,
        absolute_max,
        allow_relative=allow_relative,
    )
    attempt.flare_bad_history_l.append(bad_l)
    attempt.flare_bad_history_r.append(bad_r)
    attempt.flare_confirm_l = sum(attempt.flare_bad_history_l)
    attempt.flare_confirm_r = sum(attempt.flare_bad_history_r)
    if attempt.flare_confirm_l >= ELBOW_FLARE_BAD_FRAMES_REQUIRED:
        attempt.elbow_flare_latched = True
        attempt.elbow_flare_abs_latched = True
    if attempt.flare_confirm_r >= ELBOW_FLARE_BAD_FRAMES_REQUIRED:
        attempt.elbow_flare_latched = True
        attempt.elbow_flare_abs_latched = True

def update_webcam_asymmetric_flare_fault(
    attempt,
    flare_l,
    flare_r,
    left_elbow,
    right_elbow,
    left_shoulder,
    right_shoulder,
    hi_min=WEBCAM_FLARE_ASYM_HI_MIN,
    gap_min=WEBCAM_FLARE_ASYM_GAP_MIN,
):
    """Webcam one-arm-dominant lateral flare (additive to soft abs 0.75).
    Latches when max(L,R) >= hi_min and |L-R| >= gap_min on the same frame,
    both elbows below overhead, shoulders in the press band. Confirmed 3-in-8.
    Sets elbow_flare_abs_latched so score exclusivity treats it as real flare.
    """
    if flare_l is None or flare_r is None:
        return
    if attempt.flare_asym_history is None:
        attempt.flare_asym_history = deque(maxlen=ELBOW_FLARE_WINDOW_FRAMES)
    if not webcam_press_band_ok(left_shoulder, right_shoulder):
        attempt.flare_asym_history.append(False)
        return
    if not (
        flare_evaluation_active(left_elbow)
        and flare_evaluation_active(right_elbow)
    ):
        attempt.flare_asym_history.append(False)
        return
    hi = max(float(flare_l), float(flare_r))
    lo = min(float(flare_l), float(flare_r))
    bad = hi >= float(hi_min) and (hi - lo) >= float(gap_min)
    attempt.flare_asym_history.append(bool(bad))
    if sum(attempt.flare_asym_history) >= ELBOW_FLARE_BAD_FRAMES_REQUIRED:
        attempt.elbow_flare_latched = True
        attempt.elbow_flare_abs_latched = True

def update_chicken_wing_flare_fault(
    attempt,
    wing_l,
    wing_r,
    left_elbow,
    right_elbow,
    left_shoulder,
    right_shoulder,
    wing_max=WEBCAM_CHICKEN_WING_MAX_RATIO,
    forward_l=None,
    forward_r=None,
):
    """Webcam mid-press bilateral chicken-wing flare (additive to abs 0.79).

    Requires both arms in the press band with elbows below overhead, and both
    chicken-wing ratios >= wing_max on the same frame. Confirmed 3-in-8.
    Does not progress while Elbow Forward is already latched or both elbows
    are in the bilateral forward band (2D wing rises with forward posture).
    Sets elbow_flare_latched only — never elbow_flare_abs_latched.
    """
    if wing_l is None or wing_r is None:
        return
    if attempt.chicken_wing_history is None:
        attempt.chicken_wing_history = deque(maxlen=ELBOW_FLARE_WINDOW_FRAMES)
    if not webcam_press_band_ok(left_shoulder, right_shoulder):
        attempt.chicken_wing_history.append(False)
        return
    forward_elevated = bool(attempt.elbow_forward_latched)
    if (
        not forward_elevated
        and forward_l is not None
        and forward_r is not None
    ):
        forward_elevated = (
            min(float(forward_l), float(forward_r))
            >= WEBCAM_ELBOW_FORWARD_ACTIVE_ABS_MAX_RATIO
        )
    if forward_elevated:
        attempt.chicken_wing_history.append(False)
        return
    bad = (
        flare_evaluation_active(left_elbow)
        and flare_evaluation_active(right_elbow)
        and float(wing_l) >= float(wing_max)
        and float(wing_r) >= float(wing_max)
    )
    attempt.chicken_wing_history.append(bool(bad))
    if sum(attempt.chicken_wing_history) >= ELBOW_FLARE_BAD_FRAMES_REQUIRED:
        attempt.elbow_flare_latched = True

def both_arms_one_sided(left_shoulder, right_shoulder, include_lag=True):
    """True when one arm has left the bottom and the other has not caught up.

    Path A (lap idle): working shoulder >= leave-bottom and other < start-band
    floor (55). Path B (lag below leave): max >= leave-bottom, min < leave-
    bottom, and |L-R| >= UNEVEN_ANGLE_GAP_MAX so a side-held arm ~70-100 deg
    still counts while even bilateral presses (both >= leave) do not.

    DOWN pre-press uses Path A only (include_lag=False) so a leading arm
    during a normal bilateral start cannot reject the rep before AND-start.
    """
    if left_shoulder is None or right_shoulder is None:
        return False
    ls = float(left_shoulder)
    rs = float(right_shoulder)
    left_working = ls >= LEAVE_BOTTOM_SHOULDER_MIN
    right_working = rs >= LEAVE_BOTTOM_SHOULDER_MIN
    left_idle = ls < WEBCAM_START_SHOULDER_MIN
    right_idle = rs < WEBCAM_START_SHOULDER_MIN
    lap_one_sided = (left_working and right_idle) or (right_working and left_idle)
    if not include_lag:
        return bool(lap_one_sided)
    lag_one_sided = (
        max(ls, rs) >= LEAVE_BOTTOM_SHOULDER_MIN
        and min(ls, rs) < LEAVE_BOTTOM_SHOULDER_MIN
        and abs(ls - rs) >= UNEVEN_ANGLE_GAP_MAX
    )
    return bool(lap_one_sided or lag_one_sided)

def update_both_arms_required_fault(
    attempt,
    left_shoulder,
    right_shoulder,
    confirm_frames=BOTH_ARMS_CONFIRM_FRAMES,
):
    """Latch Please move both arms when one arm presses and the other rests.

    Intended for PRESSING / DOWN live checks. Do not run on TOP descent — a
    normal bilateral return is temporarily one-sided by path A/B.
    """
    if both_arms_one_sided(left_shoulder, right_shoulder):
        attempt.both_arms_confirm += 1
        if attempt.both_arms_confirm >= int(confirm_frames):
            attempt.both_arms_required_latched = True
    else:
        attempt.both_arms_confirm = 0

def apply_both_arms_from_peaks(attempt):
    """Latch one-arm work from peak shoulder heights at score time.

    If one arm reached overhead and the other never left the bottom band,
    the rep is not a bilateral press. Independent of Uneven (same-frame gap).
    """
    if attempt.both_arms_required_latched:
        return
    peak_hi = max(
        float(attempt.peak_left_shoulder), float(attempt.peak_right_shoulder)
    )
    peak_lo = min(
        float(attempt.peak_left_shoulder), float(attempt.peak_right_shoulder)
    )
    if peak_hi >= TOP_SHOULDER_MIN and peak_lo < LEAVE_BOTTOM_SHOULDER_MIN:
        attempt.both_arms_required_latched = True

def update_elbow_forward_fault(
    attempt,
    forward_l,
    forward_r,
    excursion_threshold=ELBOW_FORWARD_EXCURSION_MAX_RATIO,
):
    """Latch an elbow-forward fault from shoulder-relative depth excursion.
    A fault requires the current elbow-vs-shoulder depth ratio to exceed that
    same arm's stabilized bottom baseline by at least ``excursion_threshold``.
    Each arm has its own 3-in-8 confirmation window. Missing 3D frames are
    neutral so unreliable depth data cannot accumulate a fault by itself.
    """
    bad_l = False
    bad_r = False
    if forward_l is not None and attempt.baseline_forward_l is not None:
        bad_l = (
            float(forward_l) - float(attempt.baseline_forward_l)
        ) >= float(excursion_threshold)
    if forward_r is not None and attempt.baseline_forward_r is not None:
        bad_r = (
            float(forward_r) - float(attempt.baseline_forward_r)
        ) >= float(excursion_threshold)
    attempt.forward_bad_history_l.append(bool(bad_l))
    attempt.forward_bad_history_r.append(bool(bad_r))
    attempt.forward_confirm_l = sum(attempt.forward_bad_history_l)
    attempt.forward_confirm_r = sum(attempt.forward_bad_history_r)
    if attempt.forward_confirm_l >= ELBOW_FORWARD_BAD_FRAMES_REQUIRED:
        attempt.elbow_forward_latched = True
    if attempt.forward_confirm_r >= ELBOW_FORWARD_BAD_FRAMES_REQUIRED:
        attempt.elbow_forward_latched = True

def update_elbow_forward_absolute_fault(
    attempt,
    forward_l,
    forward_r,
    left_elbow,
    right_elbow,
    abs_max=ELBOW_FORWARD_ACTIVE_ABS_MAX_RATIO,
):
    """Baseline-independent elbow-forward check for an active attempt.
    The relative excursion rule compares with a baseline built from the same
    rep, so forward drift already present at the bottom is absorbed into that
    baseline. This rule instead compares the shoulder-relative depth with a
    fixed limit. It is evaluated only while the elbow is below the overhead
    range (same gating as the flare rule). Missing 3D data counts as
    "not bad" so unreliable depth data cannot accumulate a fault.
    It can only latch the existing ``elbow_forward_latched`` fault; it never
    clears or changes any other state. Disabled when ``abs_max`` is None.
    """
    if abs_max is None:
        return
    bad_l = (
        forward_l is not None
        and flare_evaluation_active(left_elbow)
        and float(forward_l) >= float(abs_max)
    )
    bad_r = (
        forward_r is not None
        and flare_evaluation_active(right_elbow)
        and float(forward_r) >= float(abs_max)
    )

    attempt.forward_abs_history_l.append(bool(bad_l))
    attempt.forward_abs_history_r.append(bool(bad_r))

    if (
        sum(attempt.forward_abs_history_l) >= ELBOW_FORWARD_ABS_BAD_FRAMES_REQUIRED
        or sum(attempt.forward_abs_history_r) >= ELBOW_FORWARD_ABS_BAD_FRAMES_REQUIRED
    ):
        attempt.elbow_forward_latched = True


def webcam_start_band_ok(ls, rs):
    """True when both shoulders sit in the real start-position band (not lap)."""
    return (
        WEBCAM_START_SHOULDER_MIN <= float(ls) <= BOTTOM_SHOULDER_MAX
        and WEBCAM_START_SHOULDER_MIN <= float(rs) <= BOTTOM_SHOULDER_MAX
    )


def webcam_press_band_ok(ls, rs):
    """True when both shoulders are at/above the start-band floor (not lap)."""
    return (
        float(ls) >= WEBCAM_START_SHOULDER_MIN
        and float(rs) >= WEBCAM_START_SHOULDER_MIN
    )


def update_elbow_forward_bilateral_absolute_fault(
    attempt,
    forward_l,
    forward_r,
    left_elbow,
    right_elbow,
    abs_max=WEBCAM_ELBOW_FORWARD_ACTIVE_ABS_MAX_RATIO,
    left_shoulder=None,
    right_shoulder=None,
):
    """Webcam mid-press Elbow Forward: both elbows forward (lower of two).

    Uses the same 3-in-8 absolute history deques as the either-arm active
    check. On webcam that either-arm path is disabled (abs_max None), so these
    histories are free for the bilateral rule. Requires both elbows below the
    overhead gate so a single near-top spike cannot latch alone. When shoulder
    angles are provided, both must be in the press band (not lap).
    """
    if abs_max is None:
        return
    in_press_band = True
    if left_shoulder is not None and right_shoulder is not None:
        in_press_band = webcam_press_band_ok(left_shoulder, right_shoulder)
    bad = (
        in_press_band
        and forward_l is not None
        and forward_r is not None
        and flare_evaluation_active(left_elbow)
        and flare_evaluation_active(right_elbow)
        and min(float(forward_l), float(forward_r)) >= float(abs_max)
    )
    attempt.forward_abs_history_l.append(bool(bad))
    attempt.forward_abs_history_r.append(bool(bad))
    if sum(attempt.forward_abs_history_l) >= ELBOW_FORWARD_ABS_BAD_FRAMES_REQUIRED:
        attempt.elbow_forward_latched = True


def start_end_forward_posture_bad(forward_l, forward_r):
    """Return whether the bottom posture shows a clearly asymmetric forward elbow.

    The check is intentionally conjunctive. A side must be clearly forward on
    its own, and the two sides must also differ substantially in forward depth.
    This is used only at a confirmed bottom/start or bottom/end posture; it is
    not used while the arms are travelling overhead.
    """
    if forward_l is None or forward_r is None:
        return False

    forward_l = float(forward_l)
    forward_r = float(forward_r)
    max_forward = max(forward_l, forward_r)
    depth_asymmetry = abs(forward_l - forward_r)

    return (
        max_forward >= ELBOW_FORWARD_START_END_MAX_RATIO
        and depth_asymmetry >= ELBOW_FORWARD_START_END_ASYMMETRY_MAX_RATIO
    )


def start_forward_absolute_bad(
    forward_l,
    forward_r,
    abs_max=ELBOW_FORWARD_BOTTOM_ABS_MAX_RATIO,
):
    """Bottom/start posture: BOTH elbows forward (lower of the two >= limit).
    The asymmetric start/end check needs |L - R| to be large, so it misses the
    common case of both elbows drifting forward together. Using the LOWER of
    the two elbows keeps one noisy elbow reading from flagging a clean setup:
    in the calibration videos the clean lower-of-two stays <= ~0.41 and the
    forward-elbow video stays >= ~0.51.
    """
    if abs_max is None or forward_l is None or forward_r is None:
        return False
    return min(float(forward_l), float(forward_r)) >= float(abs_max)

def update_end_forward_posture_fault(attempt, forward_l, forward_r, bottom_now):
    """Confirm a start/end forward-posture fault only at the returned bottom."""
    if not bottom_now:
        attempt.end_forward_posture_bad_history.clear()
        return
    bad = start_end_forward_posture_bad(forward_l, forward_r)
    attempt.end_forward_posture_bad_history.append(bool(bad))

    if (
        len(attempt.end_forward_posture_bad_history)
        >= ELBOW_FORWARD_START_END_CONFIRM_FRAMES
        and all(attempt.end_forward_posture_bad_history)
    ):
        attempt.elbow_forward_start_end_latched = True
        attempt.elbow_forward_latched = True


def update_lowering_stall(
    attempt,
    le,
    re,
    ls,
    rs,
    bottom_now,
    hold_range_max,
    hold_frames_required,
    reversal_deg=LOWERING_REVERSAL_DEG,
):
    """TOP-phase lowering-interruption check (v4).
    Active only while lowering: both elbows below the overhead range and the
    bottom pose not yet reached. The mean shoulder angle of this descent is
    tracked; Partial lowering is latched when either
      HOLD     : the last ``hold_frames_required`` values all lie inside a band
                 narrower than ``hold_range_max`` degrees (the lowering stopped
                 / hovered), or
      REVERSAL : the current value is ``reversal_deg`` above the lowest value
                 of this descent (the lowering went back up).
    The window is cleared whenever the descent is not in progress (arms back
    overhead, or bottom pose reached), so each descent is judged on its own.
    """
    if bottom_now or max(le, re) >= TOP_ELBOW_MIN:
        attempt.descent_hist.clear()
        attempt.descent_min = None
        return
    shoulder_mean = 0.5 * (ls + rs)
    if attempt.descent_min is None:
        attempt.descent_min = shoulder_mean
    else:
        attempt.descent_min = min(attempt.descent_min, shoulder_mean)
    attempt.descent_hist.append(shoulder_mean)
    if len(attempt.descent_hist) > hold_frames_required:
        attempt.descent_hist.pop(0)
    reversed_ = (shoulder_mean - attempt.descent_min) >= reversal_deg
    held = (
        len(attempt.descent_hist) >= hold_frames_required
        and (max(attempt.descent_hist) - min(attempt.descent_hist)) < hold_range_max
    )
    if reversed_ or held:
        attempt.lowering_stalled_latched = True

def update_uneven_from_peaks(attempt, gap_max=UNEVEN_ANGLE_GAP_MAX):
    """Latch Uneven arms from peak shoulder elevation gap.

    Peak elevation catches arms that never reach matching height. Mid-press
    sustained gaps are handled separately by update_uneven_midpress. Does not
    suppress co-existing Elbow Forward.
    """
    peak_gap = abs(
        float(attempt.peak_left_shoulder) - float(attempt.peak_right_shoulder)
    )
    attempt.max_angle_gap = max(float(attempt.max_angle_gap), peak_gap)
    if peak_gap >= float(gap_max):
        attempt.uneven_latched = True

def update_uneven_midpress(
    attempt,
    angle_gap,
    gap_max=UNEVEN_ANGLE_GAP_MAX,
    confirm_frames=UNEVEN_MIDPRESS_CONFIRM_FRAMES,
):
    """Latch Uneven from sustained mid-press shoulder elevation asymmetry.
    Uses a longer confirm than the old 3-frame rule so brief forward-induced
    2D gaps do not latch, while lag-then-lockout still can. Tracks
    uneven_confirm_peak so a long streak that ends before score can still
    latch via apply_uneven_confirm_peak. Independent of Elbow Forward.
    """
    attempt.max_angle_gap = max(float(attempt.max_angle_gap), float(angle_gap))
    if float(angle_gap) >= float(gap_max):
        attempt.uneven_confirm += 1
        attempt.uneven_confirm_peak = max(
            int(attempt.uneven_confirm_peak), int(attempt.uneven_confirm)
        )
        if attempt.uneven_confirm >= int(confirm_frames):
            attempt.uneven_latched = True
    else:
        attempt.uneven_confirm = 0

def apply_uneven_confirm_peak(attempt):
    """Latch Uneven at score from the highest same-frame gap streak this attempt.

    Requires the streak was built only from frames with gap >=
    UNEVEN_ANGLE_GAP_MAX (enforced in update_uneven_midpress). Does not
    suppress co-existing Elbow Forward.
    """
    if attempt.uneven_latched:
        return
    if int(attempt.uneven_confirm_peak) >= int(UNEVEN_SCORE_CONFIRM_PEAK_FRAMES):
        attempt.uneven_latched = True

def resolve_forward_flare_exclusive(attempt):
    """Ensure Elbow Forward and Excessive elbow flare are never both reported.

    Detectors may latch independently during the rep; this resolves the
    displayed pair at score time. Absolute / wide-hold flare wins over
    forward; forward wins over chicken-wing-only flare.
    """
    if attempt.elbow_flare_abs_latched:
        attempt.elbow_flare_latched = True
        attempt.elbow_forward_latched = False
    elif attempt.elbow_forward_latched:
        attempt.elbow_flare_latched = False
    elif attempt.elbow_flare_latched:
        attempt.elbow_forward_latched = False


def build_faults(attempt, include_partial):
    if attempt.both_arms_required_latched:
        return ["Please move both arms"]
    resolve_forward_flare_exclusive(attempt)
    faults = []
    if include_partial:
        faults.append("Partial press")
    if attempt.lowering_stalled_latched:
        faults.append("Partial lowering")
    if attempt.elbow_forward_latched:
        faults.append("Elbow Forward")
    if attempt.elbow_flare_latched:
        faults.append("Excessive elbow flare")
    if attempt.uneven_latched:
        faults.append("Uneven arms")
    return faults

def score_closed_attempt(attempt):
    apply_uneven_confirm_peak(attempt)
    update_uneven_from_peaks(attempt)
    apply_both_arms_from_peaks(attempt)
    if attempt.both_arms_required_latched:
        return "REJECT", "Please move both arms"
    faults = build_faults(attempt, include_partial=not attempt.reached_top)
    if faults:
        return "INVALID", " + ".join(dict.fromkeys(faults))
    return "VALID", "Good shoulder press"


def latch_state(attempt, pending_start_forward):
    """Compact view of the fault latches, used only by --debug-latch."""
    return (
        bool(attempt.elbow_flare_latched),
        bool(attempt.elbow_forward_latched),
        bool(attempt.lowering_stalled_latched),
        bool(attempt.uneven_latched),
        bool(pending_start_forward),
    )


LATCH_NAMES = (
    "flare",
    "forward",
    "partial_lowering",
    "uneven",
    "PENDING_START_FORWARD",
)

# =============================================================================
# Main processing loop
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Dumbbell shoulder press rep counter - video or live webcam, "
            "front view only, using 2D image landmarks plus 3D world landmarks "
            "for elbow-forward."
        )
    )
    parser.add_argument(
        "source",
        help=(
            "Video path, bare filename under "
            "videos/muscle_building/test_videos/, or webcam index 0 / 1."
        ),
    )
    parser.add_argument(
        "output_path",
        nargs="?",
        default=None,
        help="Optional output video path or directory.",
    )
    parser.add_argument(
        "--forward-threshold",
        "--forward-excursion-threshold",
        dest="forward_excursion_threshold",
        type=float,
        default=ELBOW_FORWARD_EXCURSION_MAX_RATIO,
        help=(
            "Normalized 3D elbow-forward depth excursion relative to the own shoulder "
            "beyond the rep's stabilized bottom baseline "
            f"(default {ELBOW_FORWARD_EXCURSION_MAX_RATIO}). Calibrate against labeled videos."
        ),
    )
    parser.add_argument(
        "--forward-abs-active",
        type=float,
        default=ELBOW_FORWARD_ACTIVE_ABS_MAX_RATIO,
        help=(
            "Absolute elbow-forward ratio (3D, shoulder-relative) at/above which "
            "a PRESSING/TOP frame counts as forward, independent of any baseline "
            "(default: disabled). Calibrate with --log-csv from clean AND faulty videos."
        ),
    )
    parser.add_argument(
        "--forward-abs-bottom",
        type=float,
        default=ELBOW_FORWARD_BOTTOM_ABS_MAX_RATIO,
        help=(
            "Absolute elbow-forward ratio at/above which the stable bottom/start "
            "posture counts as forward when BOTH elbows are at/above it "
            f"(default {ELBOW_FORWARD_BOTTOM_ABS_MAX_RATIO}). "
            "Calibrate with --log-csv from clean AND faulty videos."
        ),
    )
    parser.add_argument(
        "--start-asym-confirm",
        type=int,
        default=ELBOW_FORWARD_START_ASYM_CONFIRM_FRAMES,
        help=(
            "Consecutive stable-bottom frames the asymmetric elbow-forward "
            "start condition must hold before it counts "
            f"(default {ELBOW_FORWARD_START_ASYM_CONFIRM_FRAMES})."
        ),
    )
    parser.add_argument(
        "--flare-threshold",
        type=float,
        default=ELBOW_LATERAL_ABSOLUTE_MAX_RATIO,
        help=(
            "Absolute elbow lateral ratio at/above which a frame counts as "
            f"flared (default {ELBOW_LATERAL_ABSOLUTE_MAX_RATIO}). "
            "Calibrate with --log-csv."
        ),
    )
    parser.add_argument(
        "--lowering-hold-range",
        type=float,
        default=LOWERING_HOLD_RANGE_DEG,
        help=(
            "Mean-shoulder-angle band (deg) that, if not exceeded for "
            f"{LOWERING_STALL_MAX_SECONDS:.1f} s during the descent, counts as a "
            f"hover / stalled lowering (default {LOWERING_HOLD_RANGE_DEG})."
        ),
    )
    parser.add_argument(
        "--lowering-reversal",
        type=float,
        default=LOWERING_REVERSAL_DEG,
        help=(
            "Rise (deg) of the mean shoulder angle above its lowest value of the "
            "descent that counts as a lowering reversal "
            f"(default {LOWERING_REVERSAL_DEG})."
        ),
    )
    parser.add_argument(
        "--keep-descent-faults",
        action="store_true",
        help=(
            "Do NOT drop TOP-phase flare/forward faults when Partial lowering "
            "latches (disables change C)."
        ),
    )
    parser.add_argument(
        "--debug-latch",
        action="store_true",
        help="Print the frame where each fault latches and each rep result.",
    )
    parser.add_argument(
        "--log-csv",
        default=None,
        help="Optional CSV path for per-frame angles / lateral / forward values.",
    )
    args = parser.parse_args()
    flare_abs = float(args.flare_threshold)
    forward_excursion = float(args.forward_excursion_threshold)
    start_asym_confirm = max(1, int(args.start_asym_confirm))
    lowering_hold_range = float(args.lowering_hold_range)
    lowering_reversal = float(args.lowering_reversal)
    discard_top_faults = (
        DISCARD_TOP_FAULTS_ON_PARTIAL_LOWERING and not args.keep_descent_faults
    )
    debug_latch = bool(args.debug_latch)
    forward_abs_active = (
        None if args.forward_abs_active is None else float(args.forward_abs_active)
    )
    forward_abs_bottom = (
        None if args.forward_abs_bottom is None else float(args.forward_abs_bottom)
    )

    try:
        source = resolve_source(args.source)
    except ValueError as exc:
        print(f"Error: {exc}")
        return

    is_webcam = isinstance(source, int)
    # Webcam-only defaults (video constants unchanged). Custom CLI values still
    # override when they differ from the video defaults.
    flare_allow_relative = True
    result_hold_frames = RESULT_HOLD_FRAMES
    lowering_stall_seconds = LOWERING_STALL_MAX_SECONDS
    if (
        is_webcam
        and abs(flare_abs - ELBOW_LATERAL_ABSOLUTE_MAX_RATIO) < 1e-9
    ):
        flare_abs = WEBCAM_ELBOW_LATERAL_ABSOLUTE_MAX_RATIO
    if is_webcam:
        # Absolute flare only; mid-press excursion skipped (bottom abs remains).
        flare_allow_relative = False
        result_hold_frames = WEBCAM_RESULT_HOLD_FRAMES
        lowering_stall_seconds = WEBCAM_LOWERING_STALL_MAX_SECONDS
    if (
        is_webcam
        and forward_abs_bottom is not None
        and abs(forward_abs_bottom - ELBOW_FORWARD_BOTTOM_ABS_MAX_RATIO) < 1e-9
    ):
        forward_abs_bottom = WEBCAM_ELBOW_FORWARD_BOTTOM_ABS_MAX_RATIO
    webcam_stream = None
    cap = None
    first_frame = None
    process_interval = None
    consecutive_grab_fails = 0
    last_process_time = 0.0
    last_annotated_frame = None
    webcam_t0 = None
    total_frames = 0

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
        input_fps = WEBCAM_PROCESS_FPS
        process_interval = 1.0 / WEBCAM_PROCESS_FPS
        output_path = resolve_output_path(source, args.output_path, is_webcam=True)
    else:
        if not os.path.exists(source):
            print(f"Error: video file not found: {source}")
            return
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Error: could not open video: {source}")
            return
        input_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if input_fps <= 1 or input_fps > 120:
            input_fps = 30.0
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        output_path = resolve_output_path(source, args.output_path, is_webcam=False)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)

    writer_fps = WEBCAM_PROCESS_FPS if is_webcam else input_fps
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        writer_fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        if webcam_stream is not None:
            webcam_stream.release()
        elif cap is not None:
            cap.release()
        print(f"Error: could not create output video: {output_path}")
        return

    csv_file = None
    csv_writer = None
    if args.log_csv:
        csv_file = open(args.log_csv, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            [
                "frame", "phase", "lat_l", "lat_r",
                "tilt_l", "tilt_r", "chicken_wing_l", "chicken_wing_r",
                "l_elbow", "r_elbow", "l_shoulder", "r_shoulder",
                "elbow_forward_l", "elbow_forward_r",
                "forward_depth_asymmetry", "forward_start_end_bad",
                "forward_baseline_l", "forward_baseline_r",
                "forward_excursion_l", "forward_excursion_r",
                "forward_abs_bottom_bad", "start_posture_static",
            ]
        )

    detector = None
    # Defaults so the final summary is safe even if setup fails early.
    valid_count = 0
    invalid_count = 0

    try:
        detector = PoseDetector()
        if is_webcam:
            webcam_t0 = time.time()

        left_elbow_filter = StableAngle()
        right_elbow_filter = StableAngle()
        left_shoulder_filter = StableAngle()
        right_shoulder_filter = StableAngle()
        left_flare_baseline_filter = RollingMedian(FLARE_BASELINE_MEDIAN_WINDOW)
        right_flare_baseline_filter = RollingMedian(FLARE_BASELINE_MEDIAN_WINDOW)
        left_forward_depth_filter = RollingMedian(FORWARD_DEPTH_MEDIAN_WINDOW)
        right_forward_depth_filter = RollingMedian(FORWARD_DEPTH_MEDIAN_WINDOW)
        landmark_hold = LandmarkHold()

        phase = "WAITING"
        down_confirm = 0
        start_confirm = 0
        prestart_clear_confirm = 0
        position_lost_frames = 0

        attempt = Attempt()
        valid_count = 0
        invalid_count = 0
        last_feedback = ""
        last_feedback_quality = None
        result_hold = 0
        just_scored_invalid = False

        last_left_elbow = None
        last_right_elbow = None
        last_left_shoulder = None
        last_right_shoulder = None
        last_flare_l = None
        last_flare_r = None
        last_flare_tilt_l = None
        last_flare_tilt_r = None
        last_draw_points = None

        # Frozen bottom reference for the next repetition. While in DOWN it is
        # refreshed only when there is no early movement evidence.
        latest_bottom_baseline = None
        bottom_forward_history_l = deque(maxlen=FORWARD_BOTTOM_BASELINE_FRAMES)
        bottom_forward_history_r = deque(maxlen=FORWARD_BOTTOM_BASELINE_FRAMES)

        # Early flare evidence collected before the normal press-start
        # thresholds are reached. It cannot create a rep by itself; it is
        # transferred to the attempt once a real press start is confirmed.
        pending_flare_history_l = deque(maxlen=ELBOW_FLARE_WINDOW_FRAMES)
        pending_flare_history_r = deque(maxlen=ELBOW_FLARE_WINDOW_FRAMES)
        pending_peak_flare = 0.0

        # Bottom lateral baselines from completed VALID repetitions.
        valid_bottom_lateral_l = deque(maxlen=VALID_BOTTOM_ENVELOPE_REPS)
        valid_bottom_lateral_r = deque(maxlen=VALID_BOTTOM_ENVELOPE_REPS)

        # Starting-position flare evidence (outlier vs earlier VALID reps).
        pending_start_flare_history_l = deque(maxlen=START_FLARE_WINDOW_FRAMES)
        pending_start_flare_history_r = deque(maxlen=START_FLARE_WINDOW_FRAMES)
        pending_start_flare_latched = False

        # Start-position elbow-forward evidence. This is deliberately separate
        # from the rep baseline-excursion detector because a bad first starting
        # posture can become its own baseline and otherwise be invisible.
        pending_start_end_forward_bad_history = deque(
            maxlen=ELBOW_FORWARD_START_END_CONFIRM_FRAMES
        )
        pending_start_end_forward_latched = False
        # Asymmetric start check uses its own, longer persistence window.
        pending_start_asym_history = deque(maxlen=start_asym_confirm)
        # Webcam: uneven / bilateral-forward / wide-hold collected in DOWN
        # before PRESSING (lag-then-lockout and pre-press forward).
        pending_uneven_confirm = 0
        pending_uneven_confirm_peak = 0
        pending_uneven_latched = False
        pending_uneven_max_gap = 0.0
        pending_bilateral_forward_history = deque(
            maxlen=ELBOW_FORWARD_ABS_WINDOW_FRAMES
        )
        pending_bilateral_forward_latched = False
        pending_wide_hold_confirm = 0
        pending_wide_hold_latched = False
        # Webcam: one-arm press while still in DOWN (AND start blocks PRESSING).
        pending_both_arms_confirm = 0
        # Previous-frame stabilized angles, used to require a static posture
        # for the start-position forward evidence (None = unknown).
        prev_stable_angles = None

        def clear_pending_form_evidence():
            """Clear all pre-PRESSING / cross-rep form buffers.

            Called on every score and phase reset so Elbow Forward / flare /
            uneven pending from a prior attempt cannot transfer into the next
            press. Does not change thresholds; only clears state.
            """
            nonlocal pending_peak_flare
            nonlocal pending_start_flare_latched
            nonlocal pending_start_end_forward_latched
            nonlocal pending_uneven_confirm
            nonlocal pending_uneven_confirm_peak
            nonlocal pending_uneven_latched
            nonlocal pending_uneven_max_gap
            nonlocal pending_bilateral_forward_latched
            nonlocal pending_wide_hold_confirm
            nonlocal pending_wide_hold_latched
            nonlocal pending_both_arms_confirm

            pending_flare_history_l.clear()
            pending_flare_history_r.clear()
            pending_peak_flare = 0.0
            pending_start_flare_history_l.clear()
            pending_start_flare_history_r.clear()
            pending_start_flare_latched = False
            pending_start_end_forward_bad_history.clear()
            pending_start_asym_history.clear()
            pending_start_end_forward_latched = False
            pending_uneven_confirm = 0
            pending_uneven_confirm_peak = 0
            pending_uneven_latched = False
            pending_uneven_max_gap = 0.0
            pending_bilateral_forward_history.clear()
            pending_bilateral_forward_latched = False
            pending_wide_hold_confirm = 0
            pending_wide_hold_latched = False
            pending_both_arms_confirm = 0

        def emit_both_arms_rejection(source_label):
            """Show Please move both arms without counting Valid or Invalid."""
            nonlocal just_scored_invalid
            nonlocal last_feedback
            nonlocal last_feedback_quality
            nonlocal result_hold
            nonlocal start_confirm
            nonlocal prestart_clear_confirm

            just_scored_invalid = True
            last_feedback = "Please move both arms"
            last_feedback_quality = "INVALID"
            result_hold = result_hold_frames
            if debug_latch:
                print(
                    f"[f{frame_index}] REJECT (no count, {source_label}): "
                    f"{last_feedback}"
                )
            clear_pending_form_evidence()
            start_confirm = 0
            prestart_clear_confirm = 0

        def reset_attempt_to_down():
            """Clear the active attempt and return to DOWN after a decision."""
            nonlocal phase
            nonlocal down_confirm
            nonlocal start_confirm
            nonlocal prestart_clear_confirm
            nonlocal latest_bottom_baseline

            attempt.reset()
            phase = "DOWN"
            down_confirm = 0
            start_confirm = 0
            prestart_clear_confirm = 0
            latest_bottom_baseline = None
            bottom_forward_history_l.clear()
            bottom_forward_history_r.clear()
            left_flare_baseline_filter.reset()
            right_flare_baseline_filter.reset()
            left_forward_depth_filter.reset()
            right_forward_depth_filter.reset()
            clear_pending_form_evidence()

        frame_index = 0
        end_of_video_scored = False
        window_title = "Dumbbell Shoulder Press"

        if is_webcam:
            print(f"Input              : webcam:{source}")
            print(f"Output video       : {output_path}")
            print(f"Analysis FPS       : {input_fps:.2f}")
            print(f"Webcam frame size  : {frame_width}x{frame_height}")
        else:
            print(f"Input video     : {source}")
            print(f"Output video    : {output_path}")
            print(f"Input FPS       : {input_fps:.2f}")
            print(f"Resolution      : {frame_width}x{frame_height}")
            print(f"Total frames    : {total_frames}")
        print(f"Flare threshold : {flare_abs:.2f} (absolute lateral ratio)")
        if is_webcam:
            print("Flare relative  : disabled on webcam (absolute only)")
            print("Session start-flare envelope: disabled on webcam")
            print("Elbow-forward excursion: disabled on webcam")
            print(
                "Elbow-forward start/end asymmetry: disabled on webcam "
                "(absolute bottom still active)"
            )
            print(
                "Webcam overrides : "
                f"flare abs {flare_abs:.2f} (no relative, no start-flare envelope), "
                f"wide-hold flare {WEBCAM_FLARE_WIDE_HOLD_RATIO:.2f}x"
                f"{WEBCAM_FLARE_WIDE_HOLD_FRAMES}, "
                f"forward excursion off, "
                f"forward bottom abs "
                f"{'off' if forward_abs_bottom is None else f'{forward_abs_bottom:.2f}'} "
                f"(start-band shoulders "
                f"{WEBCAM_START_SHOULDER_MIN:.0f}-{BOTTOM_SHOULDER_MAX:.0f}), "
                f"forward mid-press bilateral abs "
                f"{WEBCAM_ELBOW_FORWARD_ACTIVE_ABS_MAX_RATIO:.2f} "
                f"(shoulders>={WEBCAM_START_SHOULDER_MIN:.0f}), "
                f"uneven also in DOWN+movement + score confirm-peak "
                f"{UNEVEN_SCORE_CONFIRM_PEAK_FRAMES}, "
                f"chicken-wing disabled; soft abs {WEBCAM_ELBOW_LATERAL_ABSOLUTE_MAX_RATIO:.2f} "
                f"+ asym hi>={WEBCAM_FLARE_ASYM_HI_MIN:.2f} gap>={WEBCAM_FLARE_ASYM_GAP_MIN:.2f}, "
                f"bilateral press start + both-arms fault, "
                f"stall {lowering_stall_seconds:.1f}s, "
                f"result hold {result_hold_frames} frames"
            )
        else:
            print(
                f"Elbow-forward excursion: {forward_excursion:.2f} "
                "(vs. stabilized bottom baseline)"
            )
            print(
                f"Elbow-forward start/end: {ELBOW_FORWARD_START_END_MAX_RATIO:.2f} "
                f"+ asymmetry {ELBOW_FORWARD_START_END_ASYMMETRY_MAX_RATIO:.2f}"
            )
            print(
                f"Elbow-forward start asymmetry: must persist {start_asym_confirm} frames"
            )
        _fa = "off" if forward_abs_active is None else f"{forward_abs_active:.2f}"
        _fb = "off" if forward_abs_bottom is None else f"{forward_abs_bottom:.2f}"
        print(f"Elbow-forward absolute : active >= {_fa}, bottom >= {_fb}")

        stall_frames_required = max(1, round(lowering_stall_seconds * input_fps))
        print(
            f"Partial lowering: hold band < {lowering_hold_range:.1f} deg for "
            f"{lowering_stall_seconds:.1f} s ({stall_frames_required} frames) "
            f"or reversal >= {lowering_reversal:.1f} deg"
        )
        print(
            "Drop TOP-phase flare/forward faults on Partial lowering: "
            f"{'yes' if discard_top_faults else 'no'}"
        )
        if is_webcam:
            print(f"Analysis        : webcam at {WEBCAM_PROCESS_FPS:.0f} FPS (mirrored)")
        else:
            print("Analysis        : every video frame")
        print("Press q or Esc in the preview window to stop early.")

        while True:
            if first_frame is not None:
                frame = first_frame
                first_frame = None
            elif is_webcam:
                ok, frame, _ = webcam_stream.read()
                if not ok or frame is None:
                    consecutive_grab_fails += 1
                    if consecutive_grab_fails > 90:
                        break
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:
                        break
                    continue
                consecutive_grab_fails = 0
                frame = cv2.flip(frame, 1)
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
            if frame.shape[1] != frame_width or frame.shape[0] != frame_height:
                frame = cv2.resize(frame, (frame_width, frame_height))
            now = time.time()
            if is_webcam and process_interval is not None:
                if (
                    last_process_time > 0.0
                    and (now - last_process_time) < process_interval
                ):
                    display = (
                        last_annotated_frame
                        if last_annotated_frame is not None
                        else frame
                    )
                    cv2.imshow(window_title, display)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:
                        break
                    continue
                last_process_time = now
            # True only on the frame where an invalid repetition is scored.
            # It keeps the invalid result visible even after the attempt state
            # is reset before drawing.
            just_scored_invalid = False
            if is_webcam:
                timestamp_ms = int((now - webcam_t0) * 1000.0)
            else:
                timestamp_ms = int((frame_index / input_fps) * 1000.0)
            results = detector.detect(frame, timestamp_ms)
            raw_points = extract_pose_points(results, frame_width, frame_height)
            world_points = extract_world_pose_points(results)
            held_points = landmark_hold.update(raw_points or {})
            current = required_points(raw_points)
            world_current = required_world_points(world_points)
            current_visible = (
                current is not None
                and visible_for_scoring(current["L"])
                and visible_for_scoring(current["R"])
            )

            if held_points:
                last_draw_points = held_points

            left_elbow = last_left_elbow
            right_elbow = last_right_elbow
            left_shoulder = last_left_shoulder
            right_shoulder = last_right_shoulder
            flare_l = last_flare_l
            flare_r = last_flare_r
            flare_tilt_l = last_flare_tilt_l
            flare_tilt_r = last_flare_tilt_r
            chicken_wing_l = None
            chicken_wing_r = None

            forward_l = None
            forward_r = None
            raw_forward_l, raw_forward_r = elbow_shoulder_forward_signal(world_current)
            if raw_forward_l is not None and raw_forward_r is not None:
                forward_l = left_forward_depth_filter.update(raw_forward_l)
                forward_r = right_forward_depth_filter.update(raw_forward_r)

            if current_visible:
                position_lost_frames = 0

                raw_le, raw_ls = side_angles(current["L"])
                raw_re, raw_rs = side_angles(current["R"])

                left_elbow = left_elbow_filter.update(raw_le)
                right_elbow = right_elbow_filter.update(raw_re)
                left_shoulder = left_shoulder_filter.update(raw_ls)
                right_shoulder = right_shoulder_filter.update(raw_rs)

                (
                    flare_l,
                    flare_r,
                    flare_tilt_l,
                    flare_tilt_r,
                    chicken_wing_l,
                    chicken_wing_r,
                ) = elbow_flare_signal(current["L"], current["R"])

                last_left_elbow = left_elbow
                last_right_elbow = right_elbow
                last_left_shoulder = left_shoulder
                last_right_shoulder = right_shoulder
                last_flare_l = flare_l
                last_flare_r = flare_r
                last_flare_tilt_l = flare_tilt_l
                last_flare_tilt_r = flare_tilt_r

                all_angles_ready = all(
                    value is not None
                    for value in [
                        left_elbow,
                        right_elbow,
                        left_shoulder,
                        right_shoulder,
                    ]
                )

                if all_angles_ready:
                    le = float(left_elbow)
                    re = float(right_elbow)
                    ls = float(left_shoulder)
                    rs = float(right_shoulder)

                    # Bilateral symmetry is evaluated from shoulder elevation only.
                    # The elbow angle can legitimately differ when one elbow is
                    # positioned farther forward, so including elbow-angle gap
                    # would couple the Uneven arms fault to Elbow Forward.
                    angle_gap = abs(ls - rs)
                    bottom_now = bottom_pose_ok(le, re, ls, rs)

                    # Static posture: no stabilized angle moved by
                    # ELBOW_FORWARD_START_STATIC_MAX_DEG_PER_FRAME or more
                    # since the previous frame. Unknown history = not static.
                    cur_angles = (le, re, ls, rs)
                    angles_static = (
                        prev_stable_angles is not None
                        and max(
                            abs(a - b)
                            for a, b in zip(cur_angles, prev_stable_angles)
                        )
                        < ELBOW_FORWARD_START_STATIC_MAX_DEG_PER_FRAME
                    )
                    prev_stable_angles = cur_angles

                    if debug_latch:
                        latch_before = latch_state(
                            attempt, pending_start_end_forward_latched
                        )

                    # ======================================================
                    # WAITING: establish a stable bottom reference.
                    # ======================================================
                    if phase == "WAITING":
                        if bottom_now:
                            down_confirm += 1

                            if flare_l is not None and flare_r is not None:
                                latest_bottom_baseline = capture_bottom_motion_baseline(
                                    le, re, ls, rs, current, flare_l, flare_r,
                                    forward_l, forward_r,
                                )
                                baseline_l, baseline_r = update_bottom_forward_baseline_history(
                                    forward_l,
                                    forward_r,
                                    bottom_forward_history_l,
                                    bottom_forward_history_r,
                                )
                                latest_bottom_baseline["forward_l"] = baseline_l
                                latest_bottom_baseline["forward_r"] = baseline_r
                        else:
                            down_confirm = 0

                        if down_confirm >= DOWN_CONFIRM_FRAMES:
                            phase = "DOWN"
                            down_confirm = 0
                            start_confirm = 0
                            prestart_clear_confirm = 0
                            attempt.reset()
                            clear_pending_form_evidence()
                    # ======================================================
                    # DOWN: keep the bottom baseline stable and collect early
                    # flare evidence without starting/counting a rep.
                    # ======================================================
                    elif phase == "DOWN":
                        movement_evidence = prestart_movement_evidence(
                            le, re, ls, rs, current, latest_bottom_baseline
                        )
                        in_start_band = (not is_webcam) or webcam_start_band_ok(ls, rs)

                        # Start-position elbow-forward check is deliberately
                        # evaluated only while the person is stably at the bottom
                        # before the real press begins.
                        #
                        # Absolute (both elbows forward) runs on video and webcam.
                        # Webcam: only in the real start-band (shoulders 55-100);
                        # lap rest clears any pending latch so it cannot poison
                        # the next clean press. Asymmetric L/R depth is video-only.
                        if is_webcam and not in_start_band:
                            pending_start_end_forward_bad_history.clear()
                            pending_start_asym_history.clear()
                            pending_start_end_forward_latched = False
                        elif (
                            bottom_now
                            and not movement_evidence
                            and start_confirm == 0
                            and angles_static
                            and in_start_band
                        ):
                            # Absolute (both elbows forward): 3-frame window.
                            start_bad_abs = start_forward_absolute_bad(
                                forward_l, forward_r, forward_abs_bottom
                            )
                            pending_start_end_forward_bad_history.append(
                                bool(start_bad_abs)
                            )
                            if (
                                len(pending_start_end_forward_bad_history)
                                >= ELBOW_FORWARD_START_END_CONFIRM_FRAMES
                                and all(pending_start_end_forward_bad_history)
                            ):
                                pending_start_end_forward_latched = True
                            # Asymmetric forward elbow: video only.
                            if not is_webcam:
                                start_bad_asym = start_end_forward_posture_bad(
                                    forward_l, forward_r
                                )
                                pending_start_asym_history.append(bool(start_bad_asym))
                                if (
                                    len(pending_start_asym_history)
                                    >= start_asym_confirm
                                    and all(pending_start_asym_history)
                                ):
                                    pending_start_end_forward_latched = True
                        else:
                            pending_start_end_forward_bad_history.clear()
                            pending_start_asym_history.clear()
                        # A later starting position materially wider than the
                        # previously accepted VALID-rep bottoms is pending
                        # form evidence only; it cannot count a repetition.
                        session_ref_l = session_bottom_reference(valid_bottom_lateral_l)
                        session_ref_r = session_bottom_reference(valid_bottom_lateral_r)
                        # Session start-flare envelope is video-only. On webcam
                        # it false-fires Excessive elbow flare after VALID
                        # bottoms without mid-press lateral ever reaching soft abs.
                        if (
                            (not is_webcam)
                            and bottom_now
                            and not movement_evidence
                            and flare_l is not None
                            and flare_r is not None
                            and (session_ref_l is not None or session_ref_r is not None)
                        ):
                            pending_start_flare_latched = (
                                update_pending_start_flare(
                                    flare_l,
                                    flare_r,
                                    session_ref_l,
                                    session_ref_r,
                                    pending_start_flare_history_l,
                                    pending_start_flare_history_r,
                                )
                                or pending_start_flare_latched
                            )
                        # Rebuild the baseline only while there is no early
                        # movement evidence, so it cannot follow a moving
                        # elbow during the start of the rep.
                        if not movement_evidence and start_confirm == 0 and bottom_now:
                            if flare_l is not None and flare_r is not None:
                                latest_bottom_baseline = capture_bottom_motion_baseline(
                                    le, re, ls, rs, current, flare_l, flare_r,
                                    forward_l, forward_r,
                                )
                                baseline_l, baseline_r = update_bottom_forward_baseline_history(
                                    forward_l,
                                    forward_r,
                                    bottom_forward_history_l,
                                    bottom_forward_history_r,
                                )
                                latest_bottom_baseline["forward_l"] = baseline_l
                                latest_bottom_baseline["forward_r"] = baseline_r

                        actual_start = start_press_motion_absolute(
                            le, re, ls, rs, require_both=is_webcam
                        )
                        if actual_start:
                            start_confirm += 1
                            prestart_clear_confirm = 0
                        else:
                            start_confirm = 0
                            if not movement_evidence and bottom_now:
                                prestart_clear_confirm += 1
                            else:
                                prestart_clear_confirm = 0

                        # Early flare is evaluated only when the arms have
                        # started moving. The evidence is retained until a
                        # real repetition start is confirmed.
                        if movement_evidence and flare_l is not None and flare_r is not None:
                            baseline_l = (
                                latest_bottom_baseline["flare_l"]
                                if latest_bottom_baseline is not None
                                else None
                            )
                            baseline_r = (
                                latest_bottom_baseline["flare_r"]
                                if latest_bottom_baseline is not None
                                else None
                            )
                            bad_l = is_flare_frame(
                                flare_l,
                                le,
                                baseline_l,
                                flare_abs,
                                allow_relative=flare_allow_relative,
                            )
                            bad_r = is_flare_frame(
                                flare_r,
                                re,
                                baseline_r,
                                flare_abs,
                                allow_relative=flare_allow_relative,
                            )
                            pending_flare_history_l.append(bool(bad_l))
                            pending_flare_history_r.append(bool(bad_r))
                            pending_peak_flare = max(
                                pending_peak_flare,
                                flare_l if flare_evaluation_active(le) else 0.0,
                                flare_r if flare_evaluation_active(re) else 0.0,
                            )

                        # Webcam wide-hold flare at a stable wide bottom.
                        if (
                            is_webcam
                            and bottom_now
                            and flare_l is not None
                            and flare_r is not None
                        ):
                            if max(float(flare_l), float(flare_r)) >= (
                                WEBCAM_FLARE_WIDE_HOLD_RATIO
                            ):
                                pending_wide_hold_confirm += 1
                                if (
                                    pending_wide_hold_confirm
                                    >= WEBCAM_FLARE_WIDE_HOLD_FRAMES
                                ):
                                    pending_wide_hold_latched = True
                            else:
                                pending_wide_hold_confirm = 0

                        # Webcam: uneven + bilateral forward while leaving the
                        # bottom (before PRESSING), same thresholds as mid-press.
                        if is_webcam and movement_evidence:
                            pending_uneven_max_gap = max(
                                pending_uneven_max_gap, float(angle_gap)
                            )
                            if float(angle_gap) >= UNEVEN_ANGLE_GAP_MAX:
                                pending_uneven_confirm += 1
                                pending_uneven_confirm_peak = max(
                                    pending_uneven_confirm_peak,
                                    pending_uneven_confirm,
                                )
                                if (
                                    pending_uneven_confirm
                                    >= UNEVEN_MIDPRESS_CONFIRM_FRAMES
                                ):
                                    pending_uneven_latched = True
                            else:
                                pending_uneven_confirm = 0

                            if webcam_press_band_ok(ls, rs):
                                bad_fwd = (
                                    forward_l is not None
                                    and forward_r is not None
                                    and flare_evaluation_active(le)
                                    and flare_evaluation_active(re)
                                    and min(float(forward_l), float(forward_r))
                                    >= WEBCAM_ELBOW_FORWARD_ACTIVE_ABS_MAX_RATIO
                                )
                                pending_bilateral_forward_history.append(bool(bad_fwd))
                                if (
                                    sum(pending_bilateral_forward_history)
                                    >= ELBOW_FORWARD_ABS_BAD_FRAMES_REQUIRED
                                ):
                                    pending_bilateral_forward_latched = True

                        # Webcam: true one-arm (other at lap) while AND-start
                        # blocks PRESSING. Lap-idle only — lag-below-leave is
                        # normal before both arms clear the start gate.
                        if is_webcam and movement_evidence:
                            if both_arms_one_sided(ls, rs, include_lag=False):
                                pending_both_arms_confirm += 1
                                if (
                                    pending_both_arms_confirm
                                    >= BOTH_ARMS_CONFIRM_FRAMES
                                ):
                                    emit_both_arms_rejection("DOWN one-arm")
                            else:
                                pending_both_arms_confirm = 0

                        if (
                            prestart_clear_confirm >= PRESTART_CLEAR_FRAMES
                            and not actual_start
                            and not pending_start_flare_latched
                        ):
                            pending_flare_history_l.clear()
                            pending_flare_history_r.clear()
                            pending_peak_flare = 0.0
                            pending_uneven_confirm = 0
                            pending_uneven_confirm_peak = 0
                            pending_uneven_latched = False
                            pending_uneven_max_gap = 0.0
                            pending_bilateral_forward_history.clear()
                            pending_bilateral_forward_latched = False
                            pending_both_arms_confirm = 0

                        if start_confirm >= PRESS_START_CONFIRM_FRAMES:
                            phase = "PRESSING"
                            # Clear previous-rep HUD so the old REASON does not
                            # look like it scored this new press.
                            result_hold = 0
                            attempt.reset()
                            attempt.active = True
                            attempt.movement_seen = True

                            if latest_bottom_baseline is not None:
                                attempt.baseline_flare_l = latest_bottom_baseline["flare_l"]
                                attempt.baseline_flare_r = latest_bottom_baseline["flare_r"]
                                attempt.baseline_forward_l = latest_bottom_baseline.get("forward_l")
                                attempt.baseline_forward_r = latest_bottom_baseline.get("forward_r")

                            # Transfer flare evidence collected before PRESSING.
                            attempt.flare_bad_history_l.extend(pending_flare_history_l)
                            attempt.flare_bad_history_r.extend(pending_flare_history_r)
                            attempt.flare_confirm_l = sum(attempt.flare_bad_history_l)
                            attempt.flare_confirm_r = sum(attempt.flare_bad_history_r)
                            attempt.peak_flare = pending_peak_flare
                            # Webcam: absolute flare history + wide-hold only
                            # (no session start-flare envelope). Video still
                            # transfers the envelope latch.
                            abs_flare_transfer = (
                                attempt.flare_confirm_l
                                >= ELBOW_FLARE_BAD_FRAMES_REQUIRED
                                or attempt.flare_confirm_r
                                >= ELBOW_FLARE_BAD_FRAMES_REQUIRED
                            )
                            if is_webcam:
                                abs_flare_transfer = (
                                    abs_flare_transfer or pending_wide_hold_latched
                                )
                                attempt.elbow_flare_latched = abs_flare_transfer
                                attempt.elbow_flare_abs_latched = abs_flare_transfer
                            else:
                                attempt.elbow_flare_latched = (
                                    pending_start_flare_latched or abs_flare_transfer
                                )
                                attempt.elbow_flare_abs_latched = (
                                    pending_start_flare_latched or abs_flare_transfer
                                )

                            # Transfer start-band elbow-forward (lap latch was
                            # already cleared outside the start band).
                            if pending_start_end_forward_latched:
                                attempt.elbow_forward_start_end_latched = True
                                attempt.elbow_forward_latched = True

                            # Webcam: transfer pre-press uneven / bilateral forward.
                            if is_webcam:
                                attempt.uneven_confirm_peak = max(
                                    int(attempt.uneven_confirm_peak),
                                    int(pending_uneven_confirm_peak),
                                )
                                attempt.max_angle_gap = max(
                                    float(attempt.max_angle_gap),
                                    float(pending_uneven_max_gap),
                                )
                                if pending_uneven_latched or (
                                    pending_uneven_confirm_peak
                                    >= UNEVEN_SCORE_CONFIRM_PEAK_FRAMES
                                ):
                                    attempt.uneven_latched = True
                                    attempt.uneven_confirm = pending_uneven_confirm
                                if pending_bilateral_forward_latched:
                                    attempt.elbow_forward_latched = True
                                    attempt.forward_abs_history_l.extend(
                                        pending_bilateral_forward_history
                                    )
                                    attempt.forward_abs_history_r.extend(
                                        pending_bilateral_forward_history
                                    )

                            clear_pending_form_evidence()
                            start_confirm = 0
                            prestart_clear_confirm = 0

                    # ======================================================
                    # PRESSING: real repetition is active. Form faults are
                    # tracked here but never control the rep count itself.
                    # ======================================================
                    elif phase == "PRESSING":
                        attempt.active = True
                        attempt.movement_seen = True

                        attempt.peak_left_elbow = max(attempt.peak_left_elbow, le)
                        attempt.peak_right_elbow = max(attempt.peak_right_elbow, re)
                        attempt.peak_left_shoulder = max(attempt.peak_left_shoulder, ls)
                        attempt.peak_right_shoulder = max(attempt.peak_right_shoulder, rs)
                        attempt.max_angle_gap = max(attempt.max_angle_gap, angle_gap)
                        update_uneven_midpress(attempt, angle_gap)

                        if flare_l is not None and flare_r is not None:
                            if flare_evaluation_active(le):
                                attempt.peak_flare = max(attempt.peak_flare, flare_l)
                            if flare_evaluation_active(re):
                                attempt.peak_flare = max(attempt.peak_flare, flare_r)

                            update_elbow_flare_fault(
                                attempt,
                                flare_l,
                                flare_r,
                                le,
                                re,
                                flare_abs,
                                allow_relative=flare_allow_relative,
                            )
                            if is_webcam:
                                update_webcam_asymmetric_flare_fault(
                                    attempt,
                                    flare_l,
                                    flare_r,
                                    le,
                                    re,
                                    ls,
                                    rs,
                                )

                        both_arms_rejected = False
                        if is_webcam:
                            # Chicken-wing mid-press disabled (false-fired on
                            # valid form). Soft abs + asymmetric lateral apply.
                            update_both_arms_required_fault(attempt, ls, rs)
                            if attempt.both_arms_required_latched:
                                emit_both_arms_rejection("PRESSING live")
                                reset_attempt_to_down()
                                both_arms_rejected = True

                        if not both_arms_rejected:
                            # Elbow-forward excursion: video only. Webcam uses
                            # absolute bottom forward (excursion false-fires on
                            # valid mid-press).
                            if not is_webcam:
                                update_elbow_forward_fault(
                                    attempt,
                                    forward_l,
                                    forward_r,
                                    forward_excursion,
                                )

                            # Baseline-independent absolute forward check
                            # (video CLI / either-arm). Webcam: bilateral.
                            update_elbow_forward_absolute_fault(
                                attempt,
                                forward_l,
                                forward_r,
                                le,
                                re,
                                forward_abs_active,
                            )
                            if is_webcam:
                                update_elbow_forward_bilateral_absolute_fault(
                                    attempt,
                                    forward_l,
                                    forward_r,
                                    le,
                                    re,
                                    WEBCAM_ELBOW_FORWARD_ACTIVE_ABS_MAX_RATIO,
                                    left_shoulder=ls,
                                    right_shoulder=rs,
                                )

                            if bottom_now:
                                attempt.return_confirm += 1
                            else:
                                attempt.return_confirm = 0
                            if attempt.return_confirm >= RETURN_CONFIRM_FRAMES:
                                apply_uneven_confirm_peak(attempt)
                                update_uneven_from_peaks(attempt)
                                apply_both_arms_from_peaks(attempt)
                                if attempt.both_arms_required_latched:
                                    emit_both_arms_rejection("PRESSING score")
                                    reset_attempt_to_down()
                                else:
                                    faults = build_faults(
                                        attempt, include_partial=True
                                    )
                                    invalid_count += 1
                                    just_scored_invalid = True
                                    last_feedback = " + ".join(
                                        dict.fromkeys(faults)
                                    )
                                    last_feedback_quality = "INVALID"
                                    result_hold = result_hold_frames
                                    if debug_latch:
                                        print(
                                            f"[f{frame_index}] REP INVALID "
                                            f"(from PRESSING): {last_feedback}"
                                        )
                                    reset_attempt_to_down()
                                # No `continue` here: the frame must still be
                                # drawn, written and counted.
                            else:
                                if top_pose_ok(
                                    le,
                                    re,
                                    ls,
                                    rs,
                                    current["L"],
                                    current["R"],
                                ):
                                    attempt.top_confirm += 1
                                else:
                                    attempt.top_confirm = 0

                                if attempt.top_confirm >= TOP_CONFIRM_FRAMES:
                                    attempt.reached_top = True
                                    phase = "TOP"
                                    attempt.return_confirm = 0
                                    update_uneven_from_peaks(attempt)
                                    # v4: remember which flare / forward faults
                                    # were already latched BEFORE the TOP phase
                                    # (start posture + PRESSING). Faults latched
                                    # afterwards belong to the overhead hold /
                                    # lowering and can be dropped if the
                                    # lowering turns out to be interrupted.
                                    attempt.top_entry_snapshot = (
                                        bool(attempt.elbow_flare_latched),
                                        bool(attempt.elbow_forward_latched),
                                        bool(attempt.elbow_flare_abs_latched),
                                    )
                    # ======================================================
                    # TOP: hold until the same repetition returns to bottom.
                    # Flare checking resumes as soon as each elbow leaves the
                    # overhead range.
                    # ======================================================
                    elif phase == "TOP":
                        attempt.active = True
                        attempt.reached_top = True
                        attempt.max_angle_gap = max(attempt.max_angle_gap, angle_gap)
                        attempt.peak_left_elbow = max(attempt.peak_left_elbow, le)
                        attempt.peak_right_elbow = max(attempt.peak_right_elbow, re)
                        attempt.peak_left_shoulder = max(attempt.peak_left_shoulder, ls)
                        attempt.peak_right_shoulder = max(attempt.peak_right_shoulder, rs)
                        update_uneven_from_peaks(attempt)
                        update_uneven_midpress(attempt, angle_gap)

                        # v4 (A): lowering-interruption check runs FIRST so the
                        # decision is known before this frame's form evidence.
                        partial_before = attempt.lowering_stalled_latched
                        update_lowering_stall(
                            attempt,
                            le,
                            re,
                            ls,
                            rs,
                            bottom_now,
                            lowering_hold_range,
                            stall_frames_required,
                            lowering_reversal,
                        )
                        # v4 (C): the lowering was just found interrupted ->
                        # the rep is decided as Partial lowering. Faults first
                        # latched in the TOP phase are not attributed to it.
                        if (
                            discard_top_faults
                            and attempt.lowering_stalled_latched
                            and not partial_before
                            and attempt.top_entry_snapshot is not None
                        ):
                            snap = attempt.top_entry_snapshot
                            if len(snap) >= 3:
                                snap_flare, snap_forward, snap_flare_abs = snap
                            else:
                                snap_flare, snap_forward = snap
                                snap_flare_abs = False
                            attempt.elbow_flare_latched = snap_flare
                            attempt.elbow_forward_latched = snap_forward
                            attempt.elbow_flare_abs_latched = snap_flare_abs
                            attempt.flare_bad_history_l.clear()
                            attempt.flare_bad_history_r.clear()
                            if attempt.chicken_wing_history is not None:
                                attempt.chicken_wing_history.clear()
                            if attempt.flare_asym_history is not None:
                                attempt.flare_asym_history.clear()
                            attempt.forward_bad_history_l.clear()
                            attempt.forward_bad_history_r.clear()
                            attempt.forward_abs_history_l.clear()
                            attempt.forward_abs_history_r.clear()
                            attempt.end_forward_posture_bad_history.clear()
                        partial_decided = (
                            discard_top_faults and attempt.lowering_stalled_latched
                        )
                        # v4 (B): bottom-pose frames are not scored for form
                        # on video (start/end checks own the bottom). Webcam
                        # still scores flare while elbow < 150 even if
                        # bottom_now (wide settle), but not forward at bottom.
                        # Nothing more is collected once Partial lowering
                        # decides the rep.
                        if not partial_decided:
                            collect_flare = (not bottom_now) or is_webcam
                            if collect_flare and flare_l is not None and flare_r is not None:
                                if flare_evaluation_active(le):
                                    attempt.peak_flare = max(attempt.peak_flare, flare_l)
                                if flare_evaluation_active(re):
                                    attempt.peak_flare = max(attempt.peak_flare, flare_r)
                                update_elbow_flare_fault(
                                    attempt,
                                    flare_l,
                                    flare_r,
                                    le,
                                    re,
                                    flare_abs,
                                    allow_relative=flare_allow_relative,
                                )
                                if is_webcam:
                                    update_webcam_asymmetric_flare_fault(
                                        attempt,
                                        flare_l,
                                        flare_r,
                                        le,
                                        re,
                                        ls,
                                        rs,
                                    )
                            # Webcam chicken-wing mid-press disabled (see
                            # PRESSING). Soft abs + asymmetric / wide-hold apply.
                            # Both-arms live check is PRESSING/DOWN only.
                            # TOP descent is naturally one-sided; peak latch
                            # at score covers true one-arm lockouts.
                            if not bottom_now:
                                # Continue excursion check in TOP (video only).
                                if not is_webcam:
                                    update_elbow_forward_fault(
                                        attempt,
                                        forward_l,
                                        forward_r,
                                        forward_excursion,
                                    )
                                # Baseline-independent absolute forward check
                                # (video CLI / either-arm). Webcam: bilateral.
                                update_elbow_forward_absolute_fault(
                                    attempt,
                                    forward_l,
                                    forward_r,
                                    le,
                                    re,
                                    forward_abs_active,
                                )
                                if is_webcam:
                                    update_elbow_forward_bilateral_absolute_fault(
                                        attempt,
                                        forward_l,
                                        forward_r,
                                        le,
                                        re,
                                        WEBCAM_ELBOW_FORWARD_ACTIVE_ABS_MAX_RATIO,
                                        left_shoulder=ls,
                                        right_shoulder=rs,
                                    )

                        # End-position elbow-forward check is evaluated only
                        # while the completed repetition is returning to the
                        # confirmed bottom position (and the rep is not already
                        # decided as Partial lowering). Video only: webcam skips
                        # asymmetric end latching (same L/R depth bias as start).
                        if not partial_decided and not is_webcam:
                            update_end_forward_posture_fault(
                                attempt,
                                forward_l,
                                forward_r,
                                bottom_now,
                            )
                        if bottom_now:
                            attempt.return_confirm += 1
                        else:
                            attempt.return_confirm = 0
                        if attempt.return_confirm >= RETURN_CONFIRM_FRAMES:
                            quality, detail = score_closed_attempt(attempt)
                            if quality == "VALID":
                                valid_count += 1
                                if attempt.baseline_flare_l is not None:
                                    valid_bottom_lateral_l.append(float(attempt.baseline_flare_l))
                                if attempt.baseline_flare_r is not None:
                                    valid_bottom_lateral_r.append(float(attempt.baseline_flare_r))
                                last_feedback = detail
                                last_feedback_quality = quality
                                result_hold = result_hold_frames
                                if debug_latch:
                                    print(
                                        f"[f{frame_index}] REP {quality} "
                                        f"(from TOP): {detail}"
                                    )
                                reset_attempt_to_down()
                            elif quality == "REJECT":
                                emit_both_arms_rejection("TOP score")
                                reset_attempt_to_down()
                            else:
                                invalid_count += 1
                                just_scored_invalid = True
                                last_feedback = detail
                                last_feedback_quality = quality
                                result_hold = result_hold_frames
                                if debug_latch:
                                    print(
                                        f"[f{frame_index}] REP {quality} "
                                        f"(from TOP): {detail}"
                                    )
                                reset_attempt_to_down()

                    if debug_latch:
                        latch_after = latch_state(
                            attempt, pending_start_end_forward_latched
                        )
                        for name, was, now in zip(
                            LATCH_NAMES, latch_before, latch_after
                        ):
                            if now and not was:
                                print(
                                    f"[f{frame_index}] latched {name:<22} "
                                    f"phase={phase} bottom_now={bottom_now} "
                                    f"le={le:.0f} re={re:.0f} ls={ls:.0f} rs={rs:.0f} "
                                    f"fwdL={'n/a' if forward_l is None else f'{forward_l:.2f}'} "
                                    f"fwdR={'n/a' if forward_r is None else f'{forward_r:.2f}'} "
                                    f"latL={'n/a' if flare_l is None else f'{flare_l:.2f}'} "
                                    f"latR={'n/a' if flare_r is None else f'{flare_r:.2f}'}"
                                )

                    if csv_writer:
                        # Baseline for logging: the frozen attempt baseline while
                        # a rep is active, otherwise the live bottom baseline.
                        if attempt.active:
                            log_base_l = attempt.baseline_forward_l
                            log_base_r = attempt.baseline_forward_r
                        elif latest_bottom_baseline is not None:
                            log_base_l = latest_bottom_baseline.get("forward_l")
                            log_base_r = latest_bottom_baseline.get("forward_r")
                        else:
                            log_base_l = None
                            log_base_r = None

                        exc_l = (
                            None if (forward_l is None or log_base_l is None)
                            else forward_l - log_base_l
                        )
                        exc_r = (
                            None if (forward_r is None or log_base_r is None)
                            else forward_r - log_base_r
                        )

                        csv_writer.writerow(
                            [
                                frame_index,
                                phase,
                                "" if flare_l is None else f"{flare_l:.3f}",
                                "" if flare_r is None else f"{flare_r:.3f}",
                                "" if flare_tilt_l is None else f"{flare_tilt_l:.2f}",
                                "" if flare_tilt_r is None else f"{flare_tilt_r:.2f}",
                                "" if chicken_wing_l is None else f"{chicken_wing_l:.3f}",
                                "" if chicken_wing_r is None else f"{chicken_wing_r:.3f}",
                                f"{le:.1f}",
                                f"{re:.1f}",
                                f"{ls:.1f}",
                                f"{rs:.1f}",
                                "" if forward_l is None else f"{forward_l:.4f}",
                                "" if forward_r is None else f"{forward_r:.4f}",
                                "" if (forward_l is None or forward_r is None) else f"{abs(forward_l - forward_r):.4f}",
                                int(start_end_forward_posture_bad(forward_l, forward_r)),
                                "" if log_base_l is None else f"{log_base_l:.4f}",
                                "" if log_base_r is None else f"{log_base_r:.4f}",
                                "" if exc_l is None else f"{exc_l:.4f}",
                                "" if exc_r is None else f"{exc_r:.4f}",
                                int(start_forward_absolute_bad(
                                    forward_l, forward_r, forward_abs_bottom
                                )),
                                int(angles_static),
                            ]
                        )
            else:
                prev_stable_angles = None
                position_lost_frames += 1
                if position_lost_frames >= POSITION_LOST_RESET_FRAMES:
                    phase = "WAITING"
                    down_confirm = 0
                    start_confirm = 0
                    prestart_clear_confirm = 0
                    attempt.reset()
                    left_elbow_filter.reset()
                    right_elbow_filter.reset()
                    left_shoulder_filter.reset()
                    right_shoulder_filter.reset()
                    left_flare_baseline_filter.reset()
                    right_flare_baseline_filter.reset()
                    left_forward_depth_filter.reset()
                    right_forward_depth_filter.reset()
                    landmark_hold.reset()
                    latest_bottom_baseline = None
                    bottom_forward_history_l.clear()
                    bottom_forward_history_r.clear()
                    clear_pending_form_evidence()
                    position_lost_frames = 0
            # -----------------------------------------------------------------
            # Final-frame handling (video only). If the last successfully read
            # frame ends with an active PRESSING/TOP attempt that has not
            # completed its return, score that unfinished repetition before
            # drawing.
            # -----------------------------------------------------------------
            is_last_frame = (
                (not is_webcam)
                and total_frames > 0
                and frame_index >= total_frames - 1
            )
            if is_last_frame and not end_of_video_scored:
                if phase == "PRESSING" and attempt.active and attempt.movement_seen:
                    apply_uneven_confirm_peak(attempt)
                    update_uneven_from_peaks(attempt)
                    apply_both_arms_from_peaks(attempt)
                    end_of_video_scored = True
                    if attempt.both_arms_required_latched:
                        emit_both_arms_rejection("video end, PRESSING")
                    else:
                        faults = build_faults(attempt, include_partial=True)
                        invalid_count += 1
                        last_feedback = " + ".join(dict.fromkeys(faults))
                        last_feedback_quality = "INVALID"
                        result_hold = result_hold_frames
                        just_scored_invalid = True
                        if debug_latch:
                            print(
                                f"[f{frame_index}] REP INVALID "
                                f"(video end, PRESSING): {last_feedback}"
                            )
                elif phase == "TOP" and attempt.active and attempt.reached_top:
                    apply_uneven_confirm_peak(attempt)
                    update_uneven_from_peaks(attempt)
                    apply_both_arms_from_peaks(attempt)
                    end_of_video_scored = True
                    if attempt.both_arms_required_latched:
                        emit_both_arms_rejection("video end, TOP")
                    else:
                        invalid_count += 1
                        last_feedback = "Partial lowering"
                        last_feedback_quality = "INVALID"
                        result_hold = result_hold_frames
                        just_scored_invalid = True
                        if debug_latch:
                            print(
                                f"[f{frame_index}] REP INVALID "
                                f"(video end, TOP): {last_feedback}"
                            )
            # -----------------------------------------------------------------
            # Drawing. Skeleton only when the front position gate passes;
            # stabilized angles are used for the angle/status display.
            # -----------------------------------------------------------------
            gate_ok, missing_parts = check_front_position_gate(current)
            has_person = raw_points is not None
            hold_feedback = last_feedback if result_hold > 0 else ""
            hold_quality = last_feedback_quality if result_hold > 0 else ""
            live_label, live_color = live_label_for_shoulder_press(
                phase if gate_ok else "ALIGN",
                gate_ok,
                just_scored_invalid and result_hold > 0,
                hold_quality,
            )
            tip_text = tip_for_shoulder_press(phase, gate_ok=gate_ok)

            if not gate_ok:
                draw_position_gate_overlay(frame, missing_parts, has_person)
                draw_title(frame)
                draw_bottom_status_bar(
                    frame,
                    valid_count,
                    invalid_count,
                    live_label,
                    live_color,
                    hold_quality,
                    hold_feedback,
                    tip_text,
                )
            else:
                if just_scored_invalid:
                    skeleton_color = SKL_RED
                elif (
                    attempt.elbow_flare_latched
                    or attempt.uneven_latched
                    or attempt.elbow_forward_latched
                    or attempt.lowering_stalled_latched
                    or attempt.both_arms_required_latched
                ):
                    skeleton_color = SKL_RED
                elif phase in ("WAITING", "DOWN"):
                    skeleton_color = SKL_BLUE
                elif phase == "TOP" or attempt.reached_top:
                    skeleton_color = SKL_GREEN
                else:
                    # PRESSING
                    skeleton_color = SKL_YELLOW
                if last_draw_points:
                    draw_skeleton(frame, last_draw_points, skeleton_color)
                draw_title(frame)
                draw_angle_panel(
                    frame,
                    left_elbow,
                    right_elbow,
                    left_shoulder,
                    right_shoulder,
                    flare_l,
                    flare_r,
                    forward_l,
                    forward_r,
                )
                draw_bottom_status_bar(
                    frame,
                    valid_count,
                    invalid_count,
                    live_label,
                    live_color,
                    hold_quality,
                    hold_feedback,
                    tip_text,
                )
            if result_hold > 0:
                result_hold -= 1
            writer.write(frame)
            if is_webcam:
                last_annotated_frame = frame.copy()
            cv2.imshow(window_title, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            frame_index += 1
        # ---------------------------------------------------------------------
        # End-of-session fallback. Normally the final video frame above handles
        # this before it is rendered. This block prevents an unfinished attempt
        # from being silently lost if the loop ends without processing a usable
        # last frame (video EOF or webcam quit).
        # ---------------------------------------------------------------------
        if not end_of_video_scored:
            if phase == "PRESSING" and attempt.active and attempt.movement_seen:
                apply_uneven_confirm_peak(attempt)
                update_uneven_from_peaks(attempt)
                apply_both_arms_from_peaks(attempt)
                if attempt.both_arms_required_latched:
                    last_feedback = "Please move both arms"
                    last_feedback_quality = "INVALID"
                    just_scored_invalid = True
                else:
                    faults = build_faults(attempt, include_partial=True)
                    last_feedback = " + ".join(dict.fromkeys(faults))
                    last_feedback_quality = "INVALID"
                    invalid_count += 1
            elif phase == "TOP" and attempt.active and attempt.reached_top:
                apply_uneven_confirm_peak(attempt)
                update_uneven_from_peaks(attempt)
                apply_both_arms_from_peaks(attempt)
                if attempt.both_arms_required_latched:
                    last_feedback = "Please move both arms"
                    last_feedback_quality = "INVALID"
                    just_scored_invalid = True
                else:
                    invalid_count += 1
                    last_feedback = "Partial lowering"
                    last_feedback_quality = "INVALID"
    except KeyboardInterrupt:
        print("Processing interrupted by user.")

    finally:
        if detector is not None:
            detector.close()
        if webcam_stream is not None:
            webcam_stream.release()
        elif cap is not None:
            cap.release()
        writer.release()
        if csv_file is not None:
            csv_file.close()
        cv2.destroyAllWindows()
    print(f"Valid reps    : {valid_count}")
    print(f"Invalid reps  : {invalid_count}")
    print(f"Saved         : {output_path}")
    if args.log_csv:
        print(f"Log CSV       : {args.log_csv}")
if __name__ == "__main__":
    main()