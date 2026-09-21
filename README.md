# TRU Motion Project
Welcome to the **TRU Motion Project** documentation. This document provides an overview of the system's architecture, dependencies, commands, coding style, implementation status, and critical guidelines for development.
## (1) Project Context
The **TRU Motion Project** is a fitness tracking and posture analysis ecosystem designed to help users log their health metrics and receive real-time, high-precision form feedback on physical exercises.
The project is organized into three primary components:
1. **`FitnessApp`**: A backend server built with FastAPI that manages user registration, authentication, database persistence, and profile information.
2. **`exercise_scripts/weight_loss/`**: Computer vision engineers for weight-loss-focused exercises (e.g., squat analysis) utilizing **MediaPipe Pose Landmarker** and **OpenCV**. Tracks, counts, and analyzes exercise form from static images, video files, or a live webcam stream.
3. **`exercise_scripts/muscle_building/`**: Computer vision engineers for muscle-building exercises (e.g., bicep curl and good morning analysis). Bicep curl provides automatic side/front view detection, elbow drift and flare detection, symmetry checks, and spine alignment validation. Good morning is a side-view hip-hinge counter (`UNARMED → TOP → DOWN → TOP`) scoring Valid/Invalid from hip depth, knee bend, and rounded back on video files and live webcam (15 FPS analysis); multiple faults on the same rep are combined with ` + `.
4. **`exercise_scripts/full_body/`**: Computer vision engineers for full-body exercises (e.g., push-up analysis). Provides automatic visible-side selection, elbow-angle repetition counting, hip sagging/piking detection, phase-based hand-placement checks (top-position wrist placement and bottom-position forearm tilt checks), and bottom-position elbow-flare validation.
5. **`exercise_scripts/Abs/`**: Computer vision engineers for core/abs exercises (e.g., side-view crunch analysis). Supports video files and live webcam with threaded capture; provides automatic visible-side selection, per-person hip-angle baseline calibration, knee-bend gating (tucked/straight Invalids), over-flexion detection, independent webcam scoring, mid-UP form-Invalid splitting, rise/dip invalid counting (video), occlusion discard, and annotated/timestamped video output.
6. **`exercise_scripts/keep_fit/`**: Computer vision engineers for keep-fit / cardio exercises (e.g., front-view jumping jack analysis). Counts Valid/Invalid reps from video or webcam using arm elevation, normalized ankle spread, per-leg outward form gates, and unilateral warn-only feedback.
7. **`exercise_scripts/chest/`**: Computer vision engineers for chest exercises (e.g., side-view bench dip analysis). Bench dips count Valid/Invalid reps from elbow-angle depth plus forward-body checks (`UNARMED → TOP → DOWN`), scoring insufficient depth, torso-too-forward, and hips-too-far-from-bench as Invalid.
---
## (2) Project Architecture

The directory structure and core modules are organized as follows:

```text
d:/TRU Motion Project/
├── README.md                          # Project documentation (this file)
├── .gitignore                         # Git ignore rules
│
├── exercise_scripts/                  # All CV-based exercise analyzers
│   ├── __init__.py
│   ├── models/
│   │   └── pose_landmarker_full.task  # Pre-trained MediaPipe Pose Landmarker model
│   ├── images/                        # Input/output images organized by category
│   │   ├── muscle_building/           # Muscle building test & processed images
│   │   └── weight_loss/               # Weight loss test & processed images
│   ├── videos/                        # Input/output videos organized by category
│   │   ├── muscle_building/
│   │   └── weight_loss/
│   ├── muscle_building/               # Muscle-building exercise scripts
│   │   ├── __init__.py
│   │   ├── bicep_curl.py              # Bicep curl form checker (side & front view)
│   │   └── good_morning.py            # Side-view good morning hinge counter (video + webcam)
│   └── weight_loss/                   # Weight-loss exercise scripts
│       ├── __init__.py
│       └── squat_analyzer.py          # Core squat tracking and visual analysis engine
│
└── FitnessApp/                        # FastAPI Backend
    ├── main.py                        # Application entry point, configures exception handlers & routes
    ├── config.py                      # Settings management using Pydantic Settings (loads from .env)
    ├── .env                           # Environment variables for database, mail, secret keys
    ├── requirements.txt               # Python dependencies
    ├── TruMotion.db                   # SQLite database file
    ├── auth/
    │   ├── dependencies.py            # Auth dependency injection (current user resolution)
    │   ├── jwt_handler.py             # JWT token creation and decoding
    │   └── password.py                # Password hashing and verification utilities
    ├── models/
    │   ├── database.py                # SQLAlchemy setup and session dependency (get_db)
    │   ├── users.py                   # User SQLAlchemy model and enums (Gender, Goals, Focus, Units)
    │   └── schemas.py                 # Pydantic schemas (UserRegister, UserLogin, Token, UserResponse)
    ├── routes/
    │   ├── auth_routes.py             # Authentication routes (/api/auth/register, /api/auth/login)
    │   └── user_routes.py             # User profile and dashboard routes (/api/users/me, /api/users/dashboard)
    ├── handlers/
    │   └── auth_handlers.py           # Route logic handlers for registration and login
    ├── services/
    │   └── user_service.py            # Password hashing, JWT token handling, database operations
    ├── utils/
    │   ├── file_handler.py            # Handles saving uploaded files (profile images) safely
    │   └── email_sender.py            # Configures fastapi-mail for background onboarding emails
    ├── middleware/
    │   └── cors_middleware.py         # Configures cross-origin resource sharing
    ├── exceptions/
    │   └── handler.py                 # Formats validation, database, and generic HTTP exceptions
    └── uploads/                       # Uploaded user profile images (auto-created)
```
---
### Module Breakdown

#### FitnessApp
- **`main.py`**: Mounts static directories (e.g. uploads), handles CORS setup, binds the SQLAlchemy database engine to generate tables, and hooks up validation, database, and generic error handlers.
- **`auth/dependencies.py`**: Resolves the currently authenticated user from the JWT token for use as a FastAPI dependency.
- **`auth/jwt_handler.py`**: Handles creation and decoding of JWT access tokens.
- **`auth/password.py`**: Provides bcrypt-based password hashing and verification.

#### exercise_scripts/muscle_building/bicep_curl.py
- **Dual View Support**: Automatically detects whether the user is in a **side view** or **front view** using a multi-signal heuristic in `detect_view`: shoulder-width ratio, hip-width ratio, nose-outside-shoulder offset, and MediaPipe z-depth. Depth separation (`FRONT_DEPTH_MAX_Z_DIFF`) is checked inside the `strong_front` condition itself, preventing side-view videos from being misclassified as front-view.
- **Math Helpers**: Computes elbow angles (`angle_between_three_points`), spine lean (`spine_lean_angle`), and signed elbow-to-torso drift ratios (`signed_elbow_position`).
- **Side View Validation (`check_side_view`)**: Checks elbow forward/backward drift using facing-direction-aware signed ratio, spine lean angle, and arm phase (UP / MID / DOWN) for the visible arm.
- **Front View Elbow Flare (`compute_front_flare_ratio`, `classify_flare_level`, `check_front_view`)**: Measures how far the elbow drifts outward past the shoulder relative to the body center line (`torso_center_x`). Thresholds: GOOD ≤ 0.22, WARNING ≤ 0.32, ERROR > 0.32. Low-confidence frames (small/unreliable shoulder width or landmark visibility < 0.65) are capped at WARNING instead of ERROR.
- **Front-View Stability (`FrontFormStabilizer`)**: Holds per-video EMA state to eliminate false positives from measurement noise:
  - **Shoulder-width EMA** (`SHOULDER_WIDTH_SMOOTHING_ALPHA = 0.25`): Raw per-frame width is noisy. A stabilized value is maintained; frames where raw width collapses (< 10% of frame width, or > 30% drop from stable) fall back to the smoothed value.
  - **Flare-ratio EMA per side** (`FLARE_SMOOTHING_ALPHA = 0.35`): Smooths the computed ratio before thresholding, so a brief noisy spike cannot flip GOOD/WARNING/ERROR by itself.
- **Front-View Arm Synchronization (`classify_front_arm_symmetry`, `apply_front_symmetry`)**: Checks that left and right arms are curling together during the active phase (elbow angle 65°–145°). Flags `SYMMETRY OK` / `SLIGHT ASYMMETRY` / `ASYMMETRIC CURL` based on inter-arm angle difference (thresholds: GOOD ≤ 18°, WARNING ≤ 35°) and wrist-height ratio. Ignored when both arms are at the DOWN position.
- **Side-View Primary Arm Selection (`StableSideArmTracker`, `side_selection_signal`)**: Picks the camera-facing arm using MediaPipe landmark visibility (weight 0.75) and z-depth (weight 0.25). Locks to a side after 5 consistent frames and requires 8 frames of disagreement before switching. Prevents one noisy frame from changing which arm is tracked.
- **Facing-Direction Elbow Drift (`determine_side_facing`, `classify_drift_direction_by_signed_ratio`)**: Determines which way the person faces by comparing nose vs. shoulder X positions and maps the signed elbow ratio to a forward/backward drift direction.
- **Spine Alignment Check**: Flags upright vs. leaning posture using the torso-to-vertical angle.
- **UI Cards with Contextual Messages**: Status cards display the actual warning or error message when an issue occurs. The bottom tip line is generated contextually based on the active issue.
- **Auto Model Download**: Automatically downloads `pose_landmarker_full.task` if not present in `exercise_scripts/models/`.
- **Video Path Constants**: Mirrors the image directory structure with `MUSCLE_BUILDING_VIDEOS_DIR`, `MUSCLE_BUILDING_TEST_VIDEOS`, and `MUSCLE_BUILDING_PROCESSED_VIDEOS` constants. `ensure_directories()` creates all six directories (images + videos) on startup.
- **Path Resolver (`resolve_input_path`)**: Resolves a bare filename by searching the current directory, then `test_images/`, then `test_videos/` — so `python bicep_curl.py Video1.mp4` works without specifying the full path.
- **Stable View Tracker (`StableViewTracker`)**: Locks the video analysis to a single view (FRONT or SIDE) after 8 consecutive consistent frames. Prevents one misclassified frame from flipping the drawing and rep-counting logic mid-video.
- **Video Body Point Extraction (`get_body_points_for_video_frame`)**: Runs MediaPipe Pose Landmarker in `VIDEO` running mode with monotonic timestamps. Stores landmark visibility (index 3) alongside pixel coordinates for use in low-confidence detection.
- **Time-Based Rep Counter (`CurlRepCounter`)**: State-machine with time-based (not frame-count-based) bad-form detection. A rep is BAD only if ERROR form is sustained continuously for ≥ 350 ms (`CONTINUOUS_ERROR_BAD_MS`), OR if ERROR time makes up ≥ 30% (`ERROR_RATIO_BAD`) of the active curl time once ≥ 250 ms have accumulated. WARNING alone never makes a rep bad. ERROR at the DOWN position is ignored. The video rep panel shows live error streak (ms) and error ratio for debugging.
- **Video UI Overlays**: `draw_video_rep_panel` renders a centered rep-count panel (valid reps, bad reps, state, error streak, error ratio). `draw_awareness_message` renders a contextual guidance message when the user is not yet in counting state.
- **Entry Point (`main`)**: Accepts a video path, optional output path, and optional processing FPS as CLI arguments. Runs analysis at up to `process_fps` frames per second, writes a fully annotated output video to `exercise_scripts/videos/muscle_building/processed_videos/`, and prints a final rep summary to the console.

#### exercise_scripts/muscle_building/good_morning.py
- **Side-View Good Morning Counter**: Processes side-on video files or live webcam with MediaPipe Pose Landmarker (`VIDEO` mode). Tracks locked-side hip angle (`shoulder → hip → knee`) for hinge ROM and knee angle (`hip → knee → ankle`) for squat-vs-hinge form. Rounded-back uses raw pose **segmentation-mask** posterior silhouette curvature vs the shoulder–hip chord (**absolute** `curve_score` at `HIP_DEPTH`, not delta-vs-standing). Invalid latch is **enabled** with `CURVE_SCORE_THRESHOLD = 0.3824` and `CURVE_SCORING_ENABLED = True` (re-run `calibrate_curve_threshold.py` to update T when labeled flat vs rounded clips change).
- **UNARMED → TOP → DOWN → TOP State Machine**: Arms after standing lockout (`HIP_TOP = 155°`) is held for `TOP_READY_FRAMES` (5) on video, or `TOP_READY_MS` on webcam. Scores on return to standing. A clip that starts already hinging stays unarmed until the first tall stand. After each score, stays in **TOP** with cooldown before the next DOWN.
- **Valid / Invalid Rep Scoring**: Discard tiny ROM (`< MIN_HIP_RANGE = 15°`). Invalid faults on the same rep are combined with ` + ` (knee bend, rounded back, insufficient depth). Else Valid (`Good hinge`). Attempt state resets so faults never affect the next rep. Torso-too-forward is out of scope for this pass.
- **Webcam Capture (`open_webcam_robust`, `WebcamStream`)**: Robust camera open plus threaded latest-frame reader. Live frames are mirrored; analysis is throttled at `WEBCAM_PROCESS_FPS` (15) with millisecond confirm thresholds equivalent to the video frame counts at 30 FPS. Live window holds the last annotated overlay between analysis ticks (display-only; scoring / writer unchanged).
- **Position Gate**: Blocks skeleton/scoring until shoulder, hip, knee, and ankle on the locked side are visible (`VISIBILITY_THRESHOLD = 0.50`).
- **Setup Draw Gate**: Skeleton and angle pills unlock only after standing side-on setup is held; soft-leave hides them again if the user leaves setup while not mid-DOWN.
- **UI**: Title pill, hip/knee/Curve pills, hinge-only skeleton (shoulder–hip–knee–ankle; no elbow/wrist), dynamic colors (blue ready, yellow hinging, green good depth, red on latched form faults / brief flash after Invalid), and a 3-row bottom status bar.
- **Landmark XY Stabilization**: Hinge joints use visibility hold (plus bounded shoulder fallback). Elbow/wrist are unused by scoring and are not drawn.
- **Path Configuration**: `__file__`-relative `MUSCLE_BUILDING_*` dirs; `ensure_directories()` creates `test_*` / `processed_*` on startup. Bare video names resolve from `videos/muscle_building/test_videos/`; integer CLI args open webcam. Outputs: `{stem}_processed.mp4` for files, or timestamped `webcam_YYYYMMDD_HHMMSS_processed.mp4` for live. Video analyzes every frame at input FPS; live analyzes at 15 FPS.

#### exercise_scripts/weight_loss/squat_analyzer.py
- **Math Helpers**: Computes angles at joints (`angle_at_vertex`), vertical deviations (`angle_from_vertical_3d`), and heel elevation ratios (`heel_rise_signal`, `heel_flatness_signal`).
- **Heuristic Calibration**: Employs a depth-aware variable threshold (`heel_drop_threshold_for_knee`) to prevent ankle dorsiflexion from being incorrectly flagged as a heel lift.
- **`WebcamStream`**: Implements a threaded reader to run camera frame grabs asynchronously, eliminating OpenCV processing lag.
- **`SquatTracker`**: Coordinates state transitions (standing vs. squatting), evaluates rep quality metrics, and counts valid repetitions.

#### exercise_scripts/keep_fit/jumping_jack_exercise.py
- **Front-View Jumping Jack Counter**: Processes front-facing video or live webcam with MediaPipe Pose Landmarker (`VIDEO` mode). Tracks left/right arm elevation (`hip → shoulder → wrist`), normalized ankle spread (`ankle_distance / hip_width`), and per-leg outward ratios (`left_out` / `right_out` from hip midpoint).
- **CLOSED → OPEN → CLOSED State Machine**: Confirms open/closed with a short frame window (`OPEN_CONFIRM_FRAMES` / `CLOSED_CONFIRM_FRAMES` = 3). Scores on return to CLOSED after a real attempt; EOF flush scores an open attempt if the clip ends mid-rep.
- **Same-Frame Leg Peaks**: When spread sets a new peak, snapshot both `left_out` and `right_out` from that frame (do not use independent lifetime maxima for asymmetry — that invents phantom Uneven feet on return).
- **Valid / Invalid ROM Scoring**: Valid when both arm peaks ≥ `ARM_OPEN_MIN` (150°), spread ≥ `SPREAD_OPEN_MIN` (1.90), both legs ≥ `LEG_OUT_OPEN_MIN` (0.75), no high-ROM weak side (`HIGH_SPREAD_MIN` / `WEAK_SIDE_AT_HIGH_SPREAD`), and absolute asymmetry ≤ `LEG_ASYM_MAX` (0.55). Combined Invalid messages via `invalid_detail` (e.g. `Arms not high enough + Feet not wide enough`).
- **Unilateral Warn-Only**: One-arm-only with legs still, or one-leg form with arms down, is live feedback only (`Wrong position` / red UI) — does not increment Valid or Invalid.
- **Webcam Attempt Gate**: Invalid counting requires arm+foot movement, or both arms at open height (arms-overhead incomplete jacks). Blocks sway-only false Invalids while standing.
- **Position Gate**: Blocks counting until shoulders, wrists, hips, and ankles are visible (`VISIBILITY_THRESHOLD = 0.50`); shows a darkened “position yourself” overlay for front-facing full-body setup.
- **Timestamps**: File video uses frame-index MediaPipe timestamps (`frame_index * 1000 / fps`); webcam uses wall-clock time.
- **UI**: Title pill, shoulder/spread metric pills, dynamic skeleton colors (blue ready/CLOSED, yellow moving, green open, brief frame-based red after Invalid then blue in down). Bottom status bar: live label, Valid/Invalid counts, Last Rep status; tip row shows `WHY:` + full Invalid reason when last rep was BAD, otherwise normal `TIP:` guidance.
- **Path Configuration**: `__file__`-relative `KEEP_FIT_*` dirs under `images/keep_fit/` and `videos/keep_fit/`; `ensure_directories()` creates `test_*` / `processed_*` on startup. Bare video names resolve from `videos/keep_fit/test_videos/`. Outputs go to `videos/keep_fit/processed_videos/` (`{stem}_processed.mp4` for files; timestamped `webcam_YYYYMMDD_HHMMSS_processed.mp4` for live).

#### exercise_scripts/chest/bench_dips.py
- **Side-View Bench Dip Counter**: Processes side-on video or live webcam with MediaPipe Pose Landmarker (`VIDEO` mode). Tracks the locked-side elbow angle (`shoulder → elbow → wrist`) plus forward-body geometry from shoulder, hip, wrist, and knee/ankle landmarks.
- **UNARMED → TOP → DOWN State Machine**: Arms after lockout (`ELBOW_TOP = 155°`) is held for `TOP_READY_FRAMES` (5). Scores on return to lockout. A clip that starts already descending stays unarmed until the first lockout.
- **Valid / Invalid Rep Scoring**: A real attempt (`MIN_ELBOW_RANGE = 25°`) that confirms `ELBOW_DEPTH = 100°` for 3 frames and keeps the torso upright / hips near the bench is Valid (`Good depth`). The same attempt is Invalid if it never reaches depth (`Insufficient depth`), if the torso rotates too far toward the knees, or if the hips drift too far from the planted hands / bench proxy. Tiny lockout wiggles are discarded. EOF flush scores an open `DOWN` attempt the same way.
- **Forward-Body Checks**: Uses the planted wrist as a side-view bench proxy and torso-length-normalized `hip_gap` to detect when the body slides too far away from the bench. A separate signed torso-lean angle from vertical detects when the chest pitches too far toward the knees. Both checks use short confirmation windows to avoid single-frame false Invalids.
- **Position Gate**: Blocks skeleton/scoring until shoulder, elbow, and wrist on the locked side are visible (`VISIBILITY_THRESHOLD = 0.50`).
- **UI**: Title pill, elbow-angle pill, dynamic skeleton (blue ready, yellow descending, green good depth, brief red after Invalid), and a 3-row bottom status bar.
- **Path Configuration**: `__file__`-relative `CHEST_*` dirs under `images/chest/` and `videos/chest/`; `ensure_directories()` creates `test_*` / `processed_*` on startup. Bare video names resolve from `videos/chest/test_videos/`. Outputs go to `videos/chest/processed_videos/` (`{stem}_processed.mp4` for files; timestamped `webcam_YYYYMMDD_HHMMSS_processed.mp4` for live).

#### exercise_scripts/full_body/push_ups.py
- **Visible-Side Selection (`select_side`, `side_quality_score`)**: Automatically detects and locks onto the visible side (left or right) using visibility and arm/body length metrics. Requires sustained other-side scores before switching to prevent noisy side-flipping.
- **Position Gate Overlay (`check_pushup_position_gate`, `draw_position_gate_overlay`)**: Gates skeleton drawing and form analysis until key landmarks (shoulder, elbow, wrist, hip, knee, ankle) of the selected side are all visible (`VISIBILITY_THRESHOLD = 0.50`). Displays a darkened overlay specifying missing joints when positioning is incomplete.
- **Elbow-Angle Repetition Counting**: Implements a state-machine that tracks reps using elbow flexion/extension landmarks (upper arm extension `ELBOW_ARM_THRESHOLD = 158`, bent bottom `ELBOW_DOWN_THRESHOLD = 125`, and return to `ELBOW_RETURN_THRESHOLD = 155`).
- **Hip Sagging and Piking Detection (`classify_hip_position`)**: Uses vertical/horizontal body-line offsets and angle calculations (`HIP_ANGLE_MIN = 160`, `HIP_ANGLE_MAX = 180`) to identify hip deviations with hysteresis (`HIP_INVALID_ENTER_THRESHOLD = 0.060`, `HIP_INVALID_EXIT_THRESHOLD = 0.045`) to prevent flicker.
- **Phase-Based Hand-Placement Validation**:
  - **Top Check (`classify_top_hand_position`)**: Evaluates wrist position relative to shoulder normalized by torso length (flags `Hands Too Forward` or `Hands Too Backward`).
  - **Planted Wrist Movement Check (`classify_planted_hand_movement`)**: Tracks planted wrist displacement relative to its stable top-position baseline to avoid treating elbow movement or hip piking as hand travel.
- **Dynamic Skeleton Color System (`get_pushup_skeleton_color`)**: Colors the skeleton in real-time based on form state: **Blue** (ready/start position), **Green** (good form in-motion), **Yellow** (cosmetic warning band near threshold), and **Red** (sustained invalid form). Full-body skeleton includes shoulder-elbow-wrist and shoulder-hip-knee-ankle lines.
- **Modernized Overlay UI (`draw_title_pill`, `draw_bottom_status_bar`)**: Clean top-left title pill showing exercise and active side, along with a 3-row bottom status bar rendering live state, valid/invalid counts, last rep quality/details, and dynamic contextual form tips.
- **Video & Live Webcam Modes**: Full support for both video files (original orientation) and live webcam input (mirrored selfie-view), writing fully annotated outputs to `exercise_scripts/videos/push_ups/processed_videos/`.

>>>>>>> Stashed changes
---

## (3) Code Style

To keep the codebase maintainable and uniform, follow these styling patterns:

- **Modular Architecture**: Route configurations are decoupled from controller/handler functions (`handlers/`) and business-logic operations (`services/`). Exercise scripts are separated by goal category (`muscle_building/`, `weight_loss/`).
- **Data Validation & Typing**:
  - Leverage Pydantic models for incoming request bodies and query parameters.
  - Enforce type hints throughout all function definitions and return statements.
- **Exception Handlers**: Never return raw Python tracebacks. Standardize user-facing API responses with clean JSON structures on exceptions (e.g., status, code, custom messages, list of errors).
- **Config Isolation**: Manage credentials and server ports exclusively through Pydantic settings. Avoid hardcoding database URLs or secret keys.
- **Feedback Levels**: Exercise analyzers use a consistent four-level feedback system: `GOOD`, `INFO`, `WARNING`, `ERROR` — mapped to distinct overlay colors.

---

## (4) Preferred Libraries

The workspace utilizes the following key libraries:

- **FastAPI**: Core framework for building APIs with speed and standard-compliant OpenAPI documentation.
- **SQLAlchemy**: Object-Relational Mapping (ORM) library for schema design and query abstraction.
- **Pydantic / Pydantic Settings**: Data parsing, structural validation, and system environment variables binding.
- **OpenCV (`opencv-python`)**: Underpins all video capturing, frame manipulation, threshold drawings, and skeleton overlay displays.
- **MediaPipe**: Provides the machine-learning pipeline for 33-point body skeleton landmark extraction.
- **Numpy**: Handles vector math operations, distance measurements, and angle calculations.
- **Pillow (`PIL`)**: Supports reading and loading multi-format images (e.g., WEBP, AVIF) before passing them to OpenCV.
- **FastAPI-Mail**: Asynchronous email delivery integration.

---

## (5) Commands

### 1. Installation

Install project dependencies from the `requirements.txt` file inside the `FitnessApp` directory:

```bash
pip install -r FitnessApp/requirements.txt
```

### 2. Run Backend Application

Navigate to the `FitnessApp` directory and launch the development server using Uvicorn:

```bash
cd FitnessApp
uvicorn main:app --reload
```

### 3. Run Bicep Curl Analyzer — Image Mode

Analyze a single image for bicep curl form (run from the project root):

```bash
python exercise_scripts/muscle_building/bicep_curl.py <image_path> [output_path]
```

**Example:**
```bash
python exercise_scripts/muscle_building/bicep_curl.py curl_photo.jpg
```

The annotated result image is saved automatically to:
`exercise_scripts/images/muscle_building/processed_images/`

### 4. Run Bicep Curl Analyzer — Video Mode

Analyze a video file for bicep curl form with rep counting (run from `exercise_scripts/muscle_building/` or the project root):

```bash
python exercise_scripts/muscle_building/bicep_curl.py <video_path> [output_path] [process_fps]
```

| Argument | Description | Required |
|---|---|---|
| `<video_path>` | Path to input video file (e.g. `Video1.mp4`). Bare filenames are auto-resolved from `test_videos/`. | ✅ Yes |
| `[output_path]` | Path or directory for the annotated output video. | ❌ Optional |
| `[process_fps]` | Number of frames per second to analyze (default: `15`). | ❌ Optional |

**Examples:**
```bash
# Bare filename — auto-resolved from test_videos/
python exercise_scripts/muscle_building/bicep_curl.py Video1.mp4

# With explicit output and processing FPS
python exercise_scripts/muscle_building/bicep_curl.py Video1.mp4 output_result.mp4 15
```

The annotated result video is saved automatically to:
`exercise_scripts/videos/muscle_building/processed_videos/`

### 5. Run Squat Analyzer

Launch the squat tracker engine for weight-loss exercise analysis:

```bash
python exercise_scripts/weight_loss/squat_analyzer.py
```

### 6. Run Push-Up Analyzer

Launch the push-up tracker engine for full-body exercise analysis (run from the project root):

```bash
python exercise_scripts/full_body/push_ups.py [source]
```

| Argument | Description | Required |
|---|---|---|
| `[source]` | Path to input video file or webcam index (default: `0` for default webcam). Bare filenames are auto-resolved from `test_videos/`. | ❌ Optional |

**Examples:**
```bash
# Run on default webcam
python exercise_scripts/full_body/push_ups.py

# Run on a specific video (auto-resolved from test_videos/)
python exercise_scripts/full_body/push_ups.py Video1.mp4
```

### 7. Run Jumping Jack Analyzer

Launch the front-view jumping jack tracker (run from the project root):

```bash
python exercise_scripts/keep_fit/jumping_jack_exercise.py [source]
```

| Argument | Description | Required |
|---|---|---|
| `[source]` | Path to input video file or webcam index `0` / `1` (default: `0` for default webcam). Bare filenames are auto-resolved from `videos/keep_fit/test_videos/`. | ❌ Optional |

**Examples:**
```bash
# Run on default webcam
python exercise_scripts/keep_fit/jumping_jack_exercise.py

# Live webcam (camera 0 or 1) — mirrored selfie view
python exercise_scripts/keep_fit/jumping_jack_exercise.py 0
python exercise_scripts/keep_fit/jumping_jack_exercise.py 1

# Bare filename — auto-resolved from test_videos/
python exercise_scripts/keep_fit/jumping_jack_exercise.py jumping_jack1.mp4
```

Live webcam notes:
- Frames are mirrored for a natural selfie view; original orientation is kept for video files.
- Annotated output is saved under `exercise_scripts/videos/keep_fit/processed_videos/` as `webcam_YYYYMMDD_HHMMSS_processed.mp4`.

The annotated result video is saved automatically to:
`exercise_scripts/videos/keep_fit/processed_videos/`

### 8. Run Abs / Crunch Analyzer

Analyze a side-view crunch from a video file or live webcam (run from the project root). Defaults to `abs3.mp4` when no input is given:

```bash
python exercise_scripts/Abs/abs.py [source] [output_path]
```

| Argument | Description | Required |
|---|---|---|
| `[source]` | Video path or webcam index `0` / `1` (default: `abs3.mp4`). Bare video filenames are auto-resolved from `videos/abs/test_videos/`. | ❌ Optional |
| `[output_path]` | Path for the annotated output video. Defaults: `{stem}_processed.mp4` for files; timestamped `webcam_YYYYMMDD_HHMMSS_processed.mp4` for live. | ❌ Optional |

**Examples:**
```bash
# Default input (abs3.mp4 from test_videos/)
python exercise_scripts/Abs/abs.py

# Bare filename — auto-resolved from test_videos/
python exercise_scripts/Abs/abs.py abs6.mp4

# Live webcam (camera 0 or 1) — mirrored selfie view, analyzed at 15 FPS
python exercise_scripts/Abs/abs.py 0
python exercise_scripts/Abs/abs.py 1

# Explicit output path
python exercise_scripts/Abs/abs.py abs3.mp4 exercise_scripts/videos/abs/processed_videos/abs3_custom.mp4
```

Live webcam notes:
- Frames are mirrored for a natural selfie view; capture uses `open_webcam_robust` + threaded `WebcamStream`.
- MediaPipe / scoring run at **15 FPS**; skeleton and scoring stay gated until side-view crunch setup is held for `SETUP_CONFIRM_SECONDS` (knees in `50°–95°`, hip ≥ `SETUP_MIN_HIP_DEG`, lying side-on). Leaving the lying pose soft-relocks after `WEBCAM_LEAVE_LYING_SECONDS`; the gate overlay keeps the last-rep status bar.
- Annotated output is saved under `exercise_scripts/videos/abs/processed_videos/` as `webcam_YYYYMMDD_HHMMSS_processed.mp4`.
- A raw mirrored clip (no landmarks/HUD) is also saved under `exercise_scripts/videos/abs/test_videos/` as `webcam_YYYYMMDD_HHMMSS.mp4`.

The annotated result video is saved automatically to:
`exercise_scripts/videos/abs/processed_videos/`

### 9. Run Bench Dip Analyzer

Launch the side-view bench dip depth counter (run from the project root):

```bash
python exercise_scripts/chest/bench_dips.py [source]
```

| Argument | Description | Required |
|---|---|---|
| `[source]` | Path to input video file or webcam index `0` / `1` (default: `0` for default webcam). Bare filenames are auto-resolved from `videos/chest/test_videos/`. | ❌ Optional |

**Examples:**
```bash
# Run on default webcam
python exercise_scripts/chest/bench_dips.py

# Live webcam (camera 0 or 1) — mirrored selfie view
python exercise_scripts/chest/bench_dips.py 0
python exercise_scripts/chest/bench_dips.py 1

# Bare filename — auto-resolved from test_videos/
python exercise_scripts/chest/bench_dips.py Video1.mp4
```

Live webcam notes:
- Frames are mirrored for a natural selfie view; original orientation is kept for video files.
- Annotated output is saved under `exercise_scripts/videos/chest/processed_videos/` as `webcam_YYYYMMDD_HHMMSS_processed.mp4`.

v1 scores **Valid** when a real dip reaches ~90° elbow depth (`ELBOW_DEPTH = 100°`) and returns to lockout. A real attempt that never reaches depth is **Invalid** (`Insufficient depth`). Hip-forward and other form checks are not scored in this pass.

The annotated result video is saved automatically to:
`exercise_scripts/videos/chest/processed_videos/`

### 10. Run Good Morning Analyzer

Launch the side-view good morning hinge counter for a video file or live webcam (run from the project root):

```bash
python exercise_scripts/muscle_building/good_morning.py <source>
```

| Argument | Description | Required |
|---|---|---|
| `<source>` | Path to input video file or webcam index `0` / `1`. Bare filenames are auto-resolved from `videos/muscle_building/test_videos/`. | ✅ Yes |

**Examples:**
```bash
# Bare filename — auto-resolved from test_videos/
python exercise_scripts/muscle_building/good_morning.py goodmorning3.mp4

# Explicit path
python exercise_scripts/muscle_building/good_morning.py exercise_scripts/videos/muscle_building/test_videos/goodmorning3.mp4

# Live webcam (camera 0 or 1) — mirrored selfie view, analyzed at 15 FPS
python exercise_scripts/muscle_building/good_morning.py 0
python exercise_scripts/muscle_building/good_morning.py 1
```

Live webcam notes:
- Frames are mirrored for a natural selfie view; original orientation is kept for video files.
- Capture uses `open_webcam_robust` + threaded `WebcamStream`; MediaPipe / scoring run at **15 FPS** with time-based confirms matched to the video frame counts at 30 FPS.
- Annotated output is saved under `exercise_scripts/videos/muscle_building/processed_videos/` as `webcam_YYYYMMDD_HHMMSS_processed.mp4`.

Scores **Valid** when a real hip hinge confirms `HIP_DEPTH = 120°` and returns to standing without sustained knee collapse or rounded back. Discard attempts with hip range `< MIN_HIP_RANGE = 15°`. A real attempt that never reaches depth is **Invalid** (`Insufficient depth`). Sustained knee bend (`≤ KNEE_INVALID = 140°`) is **Invalid** (`Too much knee bend`). Rounded-back Invalid uses absolute silhouette `curve_score` at depth (`CURVE_SCORING_ENABLED = True`, `CURVE_SCORE_THRESHOLD = 0.3824`). Multiple faults on the same rep are joined with ` + ` (e.g. `Too much knee bend + Rounded back -- keep your chest up and spine flat`). Recalibrate with:

```bash
python exercise_scripts/muscle_building/calibrate_curve_threshold.py
```

If flat vs rounded max absolute curve scores at depth separate, paste the printed `CURVE_SCORE_THRESHOLD` into `good_morning.py` (keep `CURVE_SCORING_ENABLED = True`). Torso-too-forward is not scored in this pass. Video mode still analyzes every frame at the input FPS. On live webcam, the window holds the last annotated overlay between 15 FPS analysis ticks (display-only).

The annotated result video is saved automatically to:
`exercise_scripts/videos/muscle_building/processed_videos/`

>>>>>>> Stashed changes
---

## (6) Implementation Status

The progress and current status of system features are summarized below:

- [x] **Database & ORM Integration**: SQLite database connection and user schema definitions.
- [x] **User Registration & Hashed Login**: Pydantic input checking, password strength warnings, and JWT creation.
- [x] **Auth Module Refactor**: JWT, password hashing, and dependency injection separated into a dedicated `auth/` package.
- [x] **Profile Picture Storage**: Local file system upload and directory isolation.
- [x] **Background Email System**: Automated welcome emails sent via background tasks.
- [x] **Skeleton Detection Engine**: High-fidelity MediaPipe vision pipeline setup.
- [x] **State-Machine Repetition Counter (Squats)**: Debounced threshold-driven counting of reps.
- [x] **Custom Heel-Lift Metrics**: Calibration logic with depth-aware threshold mappings.
- [x] **Crossover & View Alignment Checks**: Frontal view angle warning and toe location correction.
- [x] **Exercise Script Organization**: Scripts restructured into `muscle_building/` and `weight_loss/` categories under `exercise_scripts/`.
- [x] **Bicep Curl Form Analyzer**: Static image analysis with elbow drift detection (forward/backward via z-depth), spine lean check, and annotated visual output.
- [x] **Bicep Curl Dual-View Detection**: Automatic side vs. front view classification using shoulder-width ratio and MediaPipe z-depth (`detect_view`), with view-appropriate validation pipelines applied per detection.
- [x] **Bicep Curl Front View Validation**: Elbow outward flare detection relative to shoulder width (`classify_front_elbow_flare`) and spine lean checks for both arms independently in front view.
- [x] **Bicep Curl Front Symmetry Check**: Left vs. right elbow angle comparison (`check_front_symmetry`) to detect and flag asymmetric curls (`BALANCED` / `SLIGHT UNEVEN` / `UNEVEN`).
- [x] **Contextual UI Cards & Bottom Tips**: Status cards display the actual warning/error message on issue, and the bottom tip line is generated contextually per the active issue type (e.g., backward elbow → "Bring elbow forward and keep it close to torso.").
- [x] **Facing-Direction Elbow Drift Detection**: Side-view elbow drift now determined using `determine_side_facing` (nose vs. shoulder X position) and `classify_drift_direction_by_signed_ratio` (signed ratio mapped to forward/backward based on which way the person faces). Replaces the earlier raw z-depth approach.
- [x] **Improved View Detection Heuristics**: `detect_view` upgraded to use nose-outside-shoulder signal, hip-width ratio, and `FRONT_DEPTH_MAX_Z_DIFF` inside the `strong_front` condition for significantly more accurate side vs. front view classification.
- [x] **Front Elbow Flare — Center-Line Logic**: `compute_front_flare_ratio` measures how far the elbow is from the body center line vs. the shoulder. Eliminates the mirror/direction bug of the old side-specific logic. Thresholds: GOOD ≤ 0.22, WARNING ≤ 0.32, ERROR > 0.32.
- [x] **Front-View Measurement Stability (`FrontFormStabilizer`)**: EMA-smoothed shoulder width (α=0.25) and per-side flare ratio (α=0.35) prevent brief landmark noise from flipping GOOD→ERROR. Frames where raw shoulder width collapses (< 10% of frame width or > 30% drop from stable) use the stabilized width instead.
- [x] **Low-Confidence Frame Capping**: When shoulder width is unreliable or landmark visibility < 0.65, over-threshold flare readings are capped at WARNING (not ERROR), since a single noisy frame is not reliable enough to invalidate a rep.
- [x] **Front-View Arm Synchronization (`classify_front_arm_symmetry`)**: Checks inter-arm angle difference and wrist-height ratio during the active curl range (65°–145°). Flags `SYMMETRY OK` / `SLIGHT ASYMMETRY` / `ASYMMETRIC CURL`. Symmetry is ignored at the DOWN position to avoid false BAD reps during setup.
- [x] **Side-View Primary Arm Selection (`StableSideArmTracker`, `side_selection_signal`)**: Picks and locks the camera-facing arm using landmark visibility (75%) and z-depth (25%). Locks after 5 consistent frames, switches only after 8 frames of sustained disagreement. Replaces the old error-level-based arm selection.
- [x] **Time-Based Rep Validity (`CurlRepCounter`)**: Rep quality is decided by elapsed time (ms), not a fixed frame count. A rep is BAD only if ERROR form is sustained continuously ≥ 350 ms, OR ERROR time makes up ≥ 30% of active curl time (evaluated after ≥ 250 ms of active time). WARNING alone never fails a rep.
- [x] **Video Path Constants & Directory Setup**: `MUSCLE_BUILDING_VIDEOS_DIR`, `MUSCLE_BUILDING_TEST_VIDEOS`, and `MUSCLE_BUILDING_PROCESSED_VIDEOS` constants added, mirroring the image directory structure. `ensure_directories()` creates all directories on startup.
- [x] **Video Input Path Auto-Resolution**: `resolve_input_path` now searches `test_images/` and `test_videos/` automatically, so bare filenames (e.g. `Video1.mp4`) resolve without specifying the full path.
- [x] **Side-View Detection Fix for Video**: `detect_view` updated so that depth separation (`FRONT_DEPTH_MAX_Z_DIFF`) is evaluated inside the `strong_front` condition, preventing side-view videos from being locked into front-view analysis.
- [x] **Stable View Tracker (`StableViewTracker`)**: Locks the video to a single view (FRONT or SIDE) after 8 consecutive consistent frames. Eliminates mid-video view flips from single misclassified frames.
- [x] **Bicep Curl Video Mode**: Full video file analysis mode. Runs MediaPipe in `VIDEO` running mode with monotonic timestamps, writes an annotated output video, and processes at a configurable frame rate (default 15 FPS).
- [x] **Video UI Overlays**: `draw_video_rep_panel` shows valid/bad reps, state, error streak (ms), and error ratio for live debugging. `draw_awareness_message` renders contextual guidance when the user is not yet in counting state.
- [ ] **Bodyweight Squat Heel-Lift Refinements**: Further improvements necessary for the heel-lift detection algorithm to enhance accuracy at varying depths. *(Pending)*
- [ ] **Bicep Curl Webcam / Live Mode**: Live webcam stream support for the bicep curl analyzer. *(Pending)*
- [x] **Push-Up Form Analyzer**: Side-view push-up repetition counter tracking elbow extension/flexion, hip sagging/piking, and visible-side locking.
- [x] **Push-Up Hand Placement Validation**: Phase-based checks for top wrist placement and planted wrist movement, with error thresholding.
- [x] **Push-Up Error Persistence & Buffering**: Isolating checkers in separate buffers, resetting on phase changes, and requiring consecutive frames to flag errors.
- [x] **Push-Up Position Gate & Overlay**: Multi-joint visibility check preventing skeleton rendering until all required side landmarks are in frame, displaying missing landmark feedback.
- [x] **Push-Up Modern UI & Dynamic Skeleton**: Styled title pill, 3-row status bar with real-time tips, full skeleton rendering with knee joint, and blue/green/yellow/red skeleton states.
- [x] **Push-Up Webcam & Video Support**: Supports live camera selfie-view stream (with frame mirroring) and offline video file analysis with processed video output generation.
- [x] **Abs / Side-View Crunch Analyzer**: Crunch counter using hip (shoulder–hip–knee) ROM and knee (hip–knee–ankle) gating, with visible-side lock, position gate, and annotated output under `videos/abs/processed_videos/`. Supports video files and live webcam (`0` / `1`).
- [x] **Abs Per-Person Hip Baseline**: Non-blocking down-position calibration (`HipCalibration`) with refinement window and slow upward adapt. Video adapts `target_rom` after valid full-depth reps; webcam scoring is independent and does not couple reps through `target_rom`.
- [x] **Abs Knee Gate & Over-Flexion**: Absolute knee band `50°–95°` (tucked `<50°` or straight `>95°` Invalid on a real curl); over-flexion when hip < 40° or hip < `baseline − MAX_CRUNCH_ROM_DEG` (42°).
- [x] **Abs Mid-UP Peak Split & Rise/Dip Invalids**: Webcam mid-UP Invalid only when `rep_broken`, ROM ≥ `WEBCAM_MIN_FORM_INVALID_ROM_DEG` (18°), and `score_quality_ok`; form-OK valleys wait for DOWN/soft-recover/EOF. Video sub-threshold dips and rise episodes increment Invalid only for knees too straight (`knee_too_straight`); DIP/RISE are disabled on webcam.
- [x] **Abs Webcam / Live Mode**: Threaded `WebcamStream` with mirrored selfie view, 15 FPS analysis throttle, time-based setup confirm / soft leave re-lock, independent absolute-ROM scoring (`WEBCAM_MIN_VALID_ROM_DEG = 12°`), occlusion discard on leave/EOF (`valley_quality_ok`), full last-rep HUD on gate frames, and timestamped processed + raw webcam outputs.
- [x] **Bench Dip Analyzer (v1 Depth Only)**: Side-view `UNARMED → TOP → DOWN` elbow counter. Valid when a real attempt confirms `ELBOW_DEPTH = 100°`; Invalid only for `Insufficient depth`. Paths under `images/chest/` and `videos/chest/`; video/webcam output to `CHEST_PROCESSED_VIDEOS`.
- [x] **Good Morning Analyzer (Depth + Knee + Rounded Back)**: Side-view `UNARMED → TOP → DOWN → TOP` hip-hinge counter. Valid when a real attempt confirms `HIP_DEPTH = 120°` and returns to standing without sustained knee collapse or rounded back; discard ROM `< MIN_HIP_RANGE = 15°`; Invalid detail combines faults on that rep with ` + ` (`Insufficient depth`, `Too much knee bend`, `Rounded back`). Paths under `images/muscle_building/` and `videos/muscle_building/`; video/webcam output to `MUSCLE_BUILDING_PROCESSED_VIDEOS`.
- [x] **Good Morning Webcam / Live Mode**: Threaded `WebcamStream` with mirrored selfie view, 15 FPS analysis throttle, wall-clock MediaPipe timestamps, millisecond confirm thresholds equivalent to the video frame counts at 30 FPS, and live HUD hold of the last annotated frame between analysis ticks. Timestamped processed output under `MUSCLE_BUILDING_PROCESSED_VIDEOS`. Video mode still processes every frame at the input FPS.
- [x] **Good Morning Rounded-Back Invalid (silhouette)**: Absolute posterior-mask `curve_score` at `HIP_DEPTH` with calibrated `CURVE_SCORE_THRESHOLD = 0.3824` and `CURVE_SCORING_ENABLED = True` (via `calibrate_curve_threshold.py`). Re-run calibrator to update T when labeled flat vs rounded groups change.
- [ ] **Good Morning Torso-Too-Forward Invalid**: Hip-back / forward-lean form Invalid for good mornings. *(Pending)*
>>>>>>> Stashed changes
---

## (7) Critical Rules

Developers must strictly adhere to the following rules during modification and extension of this repository:

1. **Dorsiflexion vs. Heel Lift**: Do not use a flat/constant threshold to detect heel rises during squatting. Always calculate the allowed heel-drop dynamically using `heel_drop_threshold_for_knee` as it scales with knee flexion.
2. **Threaded Webcam Processing**: Never capture webcam feeds directly inside the main UI/processing loop. Always use `WebcamStream` or another threaded framework to prevent OpenCV buffering delay.
3. **Coordinate Consistency**:
   - Use **world coordinates** (metric 3D) for physical/biomechanical metrics (e.g., joint angles, heel-ankle drops).
   - Use **image coordinates** (normalized 2D) solely for skeleton rendering and visual layouts.
4. **Database Connection Management**: Use the database dependency generator `get_db` to ensure that connections are automatically closed and cleaned up in routers.
5. **Standardized Response Envelopes**: All custom handler responses must return JSONs matching the unified status keys (`status`, `code`, `message`, `errors`).
6. **Elbow Drift Direction (Side View)**: In the bicep curl analyzer, determine forward/backward elbow drift using `determine_side_facing` and `classify_drift_direction_by_signed_ratio`. Do not use raw z-depth alone (`classify_drift_direction_by_z`) for elbow direction — it is less reliable across varying camera distances. Z-depth is still used as one of multiple signals in `detect_view`.
7. **Exercise Script Placement**: New exercise scripts must be placed under the appropriate category subdirectory inside `exercise_scripts/` (`muscle_building/` or `weight_loss/`). Do not place analyzer scripts in the project root.
8. **View Detection Consistency**: In the bicep curl analyzer, always use `detect_view` to classify the camera angle before running form checks. Never hard-code a single view — side and front validations use different metrics and must not be mixed.
9. **Stable View Locking in Video Mode**: When processing video files, always pass the raw `detect_view` output through `StableViewTracker` before dispatching to `check_front_view` / `check_side_view`. Never use the raw per-frame view directly — single misclassified frames will corrupt both drawing and rep-counting.
10. **Video Output Directory**: Processed videos must be saved to `MUSCLE_BUILDING_PROCESSED_VIDEOS` (`exercise_scripts/videos/muscle_building/processed_videos/`). Do not save video output into the images folder (`MUSCLE_BUILDING_PROCESSED_IMAGES`).
11. **Front-View Flare Measurement**: Always pass `FrontFormStabilizer` into `check_front_view` during video processing. Do not use the raw per-frame shoulder width or raw flare ratio directly for thresholding — they are too noisy on partial rotations and distance changes. Raw values are available in the result dict as `raw_shoulder_width` and `raw_flare_ratio` for debugging only.
12. **Low-Confidence Frame Handling**: Never escalate a low-confidence frame (small shoulder width or landmark visibility < 0.65) to `LEVEL_ERROR` in the front-view flare check. Pass `low_confidence=True` to `classify_flare_level` so those frames are capped at `LEVEL_WARNING`.
13. **Rep Validity Must Be Time-Based**: In `CurlRepCounter`, rep quality is decided by elapsed milliseconds, not frame counts. Always pass `timestamp_ms` to `counter.update()`. Do not count consecutive error frames — that logic is FPS-dependent and was removed.
14. **Side-View Arm Locking**: In video mode, always route side-view results through `StableSideArmTracker.update(points)` and `filter_results_by_primary_side()`. Do not select the primary arm based on elbow error level — that creates a feedback loop where bad form causes the wrong arm to be analyzed.
14. **Side-View Arm Locking**: In video mode, always route side-view results through `StableSideArmTracker.update(points)` and `filter_results_by_primary_side()`. Do not select the primary arm based on elbow error level — that creates a feedback loop where bad form causes the wrong arm to be analyzed.
15. **Push-Up Hand Error Persistence**: In the push-up analyzer, hand errors require consecutive invalid frames (`HAND_INVALID_MIN_FRAMES = 5`) within the same check phase before being flagged as bad. Reset buffers and consecutive frame counts when transitions between check phases ("TOP", "BOTTOM", "NONE") occur.
16. **Push-Up Phase Isolation**: Maintain separate measurement smoothing buffers for top hand checking and bottom forearm checking in the push-up analyzer. Do not mix top and bottom checks in a single buffer as they use different geometries.
17. **Push-Up Elbow Flare Evaluation**: In the push-up analyzer, evaluate elbow flare (`get_elbow_flare_metrics`) only when the elbow angle is within the bottom range (`70°–100°`). Use independent smoothing and persistence (`ELBOW_FLARE_MIN_FRAMES = 5`) to prevent false invalidations from transition movement.
18. **Push-Up Position Gate**: Do not draw skeleton lines or perform rep counting until all required landmarks (shoulder, elbow, wrist, hip, knee, ankle) for the selected side are visible above `VISIBILITY_THRESHOLD = 0.50`. Display `draw_position_gate_overlay` with missing joint labels when gate criteria are not met.
19. **Push-Up Skeleton Dynamic Colors**: Use `get_pushup_skeleton_color` to render the skeleton in Blue (ready/start position), Green (good form in-motion), Yellow (cosmetic warning band), or Red (sustained invalid form).
20. **Push-Up Webcam Mirroring**: Always mirror frames for live webcam input (`cv2.flip(frame, 1)`) for natural selfie view while keeping original frame orientation for video files.
21. **Abs Path Resolution**: In `abs.py`, use `__file__`-relative `ABS_*` constants, `ensure_directories()`, `resolve_source()`, and `resolve_video_path()`. Do not hard-code absolute disk paths for models, test videos, or processed outputs. Integer CLI args open webcam indices. Live defaults write timestamped `webcam_YYYYMMDD_HHMMSS_processed.mp4` under `ABS_PROCESSED_VIDEOS` and a raw mirrored clip under `ABS_TEST_VIDEOS`.
22. **Abs Position Gate**: Do not draw skeleton lines or run crunch scoring until shoulder, hip, knee, and ankle on the locked side pass `side_landmarks_reliable` (`VISIBILITY_THRESHOLD` / `PRESENCE_THRESHOLD = 0.50`). Use `draw_position_gate_overlay` when the gate fails, and pass last-rep HUD fields (`gate_hud_kwargs`) so Valid/Invalid counts and the last rep message remain visible after the user leaves the frame.
23. **Abs Mid-UP Scoring**: Form-OK valleys keep `min_hip` for DOWN/EOF (or webcam soft-recover). Never update `target_rom` from mid-UP scores. Skip DOWN/EOF scoring if that valley was already scored mid-UP. On webcam, mid-UP Invalid fires only when `rep_broken` is true, achieved ROM ≥ `WEBCAM_MIN_FORM_INVALID_ROM_DEG` (18°), and `score_quality_ok`.
24. **Abs Rise vs Dip Mutual Exclusion**: Rise and dip episode trackers are video-only and must not both count the same motion. DIP/RISE Invalids require knees too straight (`knee_too_straight`); tucked knees must not fire micro-movement Invalids. UP clears an open rise without incrementing invalid; EOF must not count open rises. Rearm rise only after hip drops below baseline. Do not run DIP/RISE Invalid increments on webcam.
25. **Abs Webcam Setup Gate**: On live webcam, do not draw the skeleton or run scoring until crunch setup is confirmed (knee in `50°–95°`, hip ≥ `SETUP_MIN_HIP_DEG`, lying side-on held for `SETUP_CONFIRM_SECONDS`). Soft-relock when the user leaves the lying pose for `WEBCAM_LEAVE_LYING_SECONDS`. Mirror live frames with `cv2.flip(frame, 1)`; keep original orientation for video files. Analyze live at `WEBCAM_PROCESS_FPS` (15) via `WebcamStream` / `open_webcam_robust`.
26. **Abs Webcam Independent Scoring**: Webcam reps must be scored with `independent=True` (absolute ROM vs `WEBCAM_MIN_VALID_ROM_DEG`, no `TOO_SHALLOW`, no `target_rom` update). Do not let one webcam curl’s depth change the validity threshold of the next.
27. **Abs Occlusion Must Not Count**: Never increment Valid or Invalid from occluded or physically implausible webcam valleys. Use `webcam_valley_counts` / `webcam_valley_discard_reason` and leave/EOF plausibility (`valley_quality_ok`, hip/ROM bounds, `angles_physically_plausible`) so junk dips and track-loss frames are discarded.
28. **Keep-Fit Path Resolution**: In `jumping_jack_exercise.py`, use `__file__`-relative `KEEP_FIT_*` constants, `ensure_directories()`, `resolve_source()`, and `resolve_video_path()`. Do not hard-code absolute disk paths. Integer CLI args open webcam indices. Live defaults write timestamped `webcam_YYYYMMDD_HHMMSS_processed.mp4` under `KEEP_FIT_PROCESSED_VIDEOS`.
29. **Keep-Fit Same-Frame Leg Peaks**: Snapshot `left_out` / `right_out` together when `spread` sets a new peak. Do not track independent lifetime maxima of each leg for asymmetry — that invents phantom Uneven feet during return and on live webcam.
30. **Keep-Fit Uneven Feet**: Use absolute `LEG_ASYM_MAX` only for Uneven feet. Prefer **One leg not out** (per-leg floor + high-ROM weak side) as the primary one-foot-out rule. Do not reintroduce fragile mid-open relative bands that trade jack1 vs jack7.
31. **Keep-Fit Attempt Gate**: Do not count Invalid from standing sway. Require arm+foot movement, or both arms at open height, before scoring an incomplete attempt.
32. **Keep-Fit Position Gate**: Do not draw skeleton lines or run jack scoring until shoulders, wrists, hips, and ankles are visible above `VISIBILITY_THRESHOLD = 0.50`. Use `draw_position_gate_overlay` when the gate fails. Mirror live frames with `cv2.flip(frame, 1)`; keep original orientation for video files.
33. **Bench Dip Path Resolution**: In `bench_dips.py`, use `__file__`-relative `CHEST_*` constants, `ensure_directories()`, `resolve_source()`, and `resolve_video_path()`. Do not hard-code absolute disk paths. Integer CLI args open webcam indices. Live defaults write timestamped `webcam_YYYYMMDD_HHMMSS_processed.mp4` under `CHEST_PROCESSED_VIDEOS`.
34. **Bench Dip Depth Scoring (v1)**: Score on return to lockout (and EOF while `DOWN`). Discard attempts with elbow range `< MIN_ELBOW_RANGE`. Valid only when `ELBOW_DEPTH` is confirmed for `DEPTH_CONFIRM_FRAMES`. The only Invalid in v1 is `Insufficient depth`. Do not mix hip-forward or other form checks into this pass. Stay `UNARMED` until lockout is held; a clip that starts mid-descent must not score the first half-rep.
35. **Good Morning Path Resolution**: In `good_morning.py`, use `__file__`-relative `MUSCLE_BUILDING_*` constants, `ensure_directories()`, `resolve_source()`, and `resolve_video_path()`. Do not hard-code absolute disk paths. Bare filenames resolve from `videos/muscle_building/test_videos/`. Integer CLI args open webcam indices. Live defaults write timestamped `webcam_YYYYMMDD_HHMMSS_processed.mp4` under `MUSCLE_BUILDING_PROCESSED_VIDEOS`.
36. **Good Morning State Machine**: After the first standing arm, reps cycle **TOP → DOWN → TOP**. Score on return to standing (and EOF / quit while `DOWN`). Stay `UNARMED` until `HIP_TOP` is held for `TOP_READY_FRAMES` (video) or `TOP_READY_MS` (webcam); a clip that starts mid-hinge must not score the first half-rep. After a score, remain in **TOP** with cooldown before the next DOWN.
37. **Good Morning Scoring**: Discard attempts with hip range `< MIN_HIP_RANGE = 15°`. Invalid detail combines all faults on that rep with ` + `: `Too much knee bend` (sustained `≤ KNEE_INVALID`), `Rounded back` when `CURVE_SCORING_ENABLED` and absolute silhouette curve at depth confirms (`CURVE_SCORE_THRESHOLD = 0.3824`), and/or `Insufficient depth` (never confirmed `HIP_DEPTH`). Attempt state resets so faults never affect the next rep. Do not mix torso-too-forward into this pass. Process every video frame at the input FPS. On live webcam, analyze at `WEBCAM_PROCESS_FPS` (15) via `WebcamStream` / `open_webcam_robust`, mirror with `cv2.flip(frame, 1)`, hold the last annotated HUD between analysis ticks (display-only), and use the millisecond confirm thresholds.