# TRU Motion Project
Welcome to the **TRU Motion Project** documentation. This document provides an overview of the system's architecture, dependencies, commands, coding style, implementation status, and critical guidelines for development.
## (1) Project Context
The **TRU Motion Project** is a fitness tracking and posture analysis ecosystem designed to help users log their health metrics and receive real-time, high-precision form feedback on physical exercises.
The project is organized into two primary components:
1. **`FitnessApp`**: A backend server built with FastAPI that manages user registration, authentication, database persistence, profile information, and authenticated AI workout plan generation.
2. **`exercise_scripts/`**: Computer vision exercise analyzers built with **MediaPipe Pose Landmarker** and **OpenCV**, organized by category (`Abs/`, `chest/`, `full_body/`, `keep_fit/`, `muscle_building/`, `weight_loss/`). Each analyzer tracks and scores form from images, video files, and/or a live webcam as documented under Module Breakdown and Commands.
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
│   │   ├── abs/                       # Abs test & processed images
│   │   ├── muscle_building/           # Muscle building test & processed images
│   │   └── weight_loss/               # Weight loss test & processed images
│   ├── videos/                        # Input/output videos organized by category
│   │   ├── abs/
│   │   ├── chest/
│   │   ├── keep_fit/
│   │   ├── muscle_building/
│   │   ├── push_ups/
│   │   └── weight_loss/
│   ├── Abs/                           # Core / abs exercise scripts
│   │   └── abs.py                     # Side-view crunch counter (video + webcam)
│   ├── chest/                         # Chest exercise scripts
│   │   └── bench_dips.py              # Side-view bench dip counter (video + webcam)
│   ├── full_body/                     # Full-body exercise scripts
│   │   └── push_ups.py                # Side-view push-up form counter (video + webcam)
│   ├── keep_fit/                      # Keep-fit / cardio exercise scripts
│   │   └── jumping_jack_exercise.py   # Front-view jumping jack counter (video + webcam)
│   ├── muscle_building/               # Muscle-building exercise scripts
│   │   ├── __init__.py
│   │   ├── bicep_curl.py              # Bicep curl form checker (side & front view, image + video)
│   │   ├── bicep_curl_webcam.py       # Live webcam bicep curl form checker
│   │   ├── dumbbell_front_raise.py    # Front raise counter — side + front view (video + webcam)
│   │   ├── dumbbell_one_arm_row.py    # Side-view one-arm row counter (video first)
│   │   ├── dumbbell_shoulder_press.py # Front-view shoulder press counter (video + webcam)
│   │   └── good_morning.py            # Side-view good morning hinge counter (video + webcam)
│   └── weight_loss/                   # Weight-loss exercise scripts
│       ├── __init__.py
│       └── squat_analyzer.py          # Core squat tracking and visual analysis engine
│
├── FitnessApp/                        # FastAPI Backend
│   ├── main.py                        # Application entry point, configures exception handlers & routes
│   ├── config.py                      # Settings management using Pydantic Settings (loads from .env)
│   ├── .env                           # Environment variables for database, mail, secret keys, GROQ_API_KEY, EXERCISE_DB_PATH
│   ├── requirements.txt               # Python dependencies
│   ├── TruMotion.db                   # SQLite database file
│   ├── exercises_details.json         # Exercise catalog used for AI workout plan generation
│   ├── auth/
│   │   ├── dependencies.py            # Auth dependency injection (current user resolution)
│   │   ├── jwt_handler.py             # JWT token creation and decoding
│   │   └── password.py                # Password hashing and verification utilities
│   ├── models/
│   │   ├── database.py                # SQLAlchemy setup and session dependency (get_db)
│   │   ├── users.py                   # User SQLAlchemy model and enums (gender, physique, goal, timeline, body focus, equipment, injury, height/weight units)
│   │   ├── schemas.py                 # Pydantic schemas (UserRegister, UserLogin, Token, UserResponse, WorkoutRequest, display helpers)
│   │   ├── physique_enums.py          # Composition / physique enums
│   │   └── physique_schemas.py        # CompositionPhysiqueResponse, MeshImagesSchema
│   ├── routes/
│   │   ├── auth_routes.py             # Authentication routes (/api/auth/register, /api/auth/login)
│   │   └── user_routes.py             # User profile/dashboard (/api/users/me, /api/users/dashboard) and plan_router (POST /api/v1/generate-plan, POST /api/v1/complete-day, GET /api/v1/plans, POST /api/v1/classify-physique-composition, GET /api/v1/physique-mesh/{mesh_id}/{mesh_folder_name})
│   ├── handlers/
│   │   ├── auth_handlers.py           # Route logic handlers for registration, login, generate-plan, complete-day, and list-plans
│   │   └── physique_handlers.py       # classify-physique-composition + physique-mesh download
│   ├── services/
│   │   ├── user_service.py            # Password hashing, JWT, database ops, profile upsert, plan progress, and Groq recommendation service
│   │   └── physique/
│   │       ├── pathc_runner.py        # Path C subprocess (HMR2 venv)
│   │       ├── navy_bfp.py            # US Navy body-fat %
│   │       ├── composition_classifier.py  # body_type decision tree
│   │       ├── composition_thresholds.py  # threshold loader
│   │       ├── composition_thresholds.json
│   │       └── mesh_assets.py         # mesh_id resolve + mesh_measurements.zip
│   ├── utils/
│   │   ├── file_handler.py            # Profile image uploads and exercise JSON database loader
│   │   └── email_sender.py            # Configures fastapi-mail for background onboarding emails
│   ├── middleware/
│   │   └── cors_middleware.py         # Configures cross-origin resource sharing
│   ├── exceptions/
│   │   └── handler.py                 # Formats validation, database, and generic HTTP exceptions
│   └── uploads/                       # Uploaded user profile images (auto-created)
│
└── third_party/Human-Body-Measurements-using-Computer-Vision/  # HMR2 Path C (canonical_multiview); invoked by pathc_runner
```
---
### Module Breakdown
#### FitnessApp
- **`main.py`**: Mounts static directories (e.g. uploads), handles CORS setup, binds the SQLAlchemy database engine to generate tables, and hooks up validation, database, and generic error handlers.
- **`auth/dependencies.py`**: Resolves the currently authenticated user from the JWT token for use as a FastAPI dependency.
- **`auth/jwt_handler.py`**: Handles creation and decoding of JWT access tokens.
- **`auth/password.py`**: Provides bcrypt-based password hashing and verification.
- **Registration**: Accepts email and password only; welcome email is still sent in the background. Profile image upload is handled on generate-plan (not register).
- **`POST /api/v1/generate-plan`**: JWT-protected multipart endpoint for AI workout plans. Height/weight units (`cm`/`in`, `kg`/`lbs`) convert to cm/kg for BMI and Groq; single `injury` field. Response includes `program_summary` (`plan_name`, `major_muscles`, `days_completed`, `plan_id`, duration fields) and a `schedule` of days shaped as `{day, is_day_completed, total_reps, total_secs, focus, exercises}`.
- **`POST /api/v1/complete-day`**: JWT-protected JSON endpoint (`plan_id`, `completed_day`) that marks one schedule day complete for the caller’s plan and updates `days_completed`.
- **`GET /api/v1/plans`**: JWT-protected list of the latest 5 plans for the current user as `plans[]` items with `program_summary` (including `plan_id` after `plan_name`) and `schedule` (newest first).
- **`POST /api/v1/classify-physique-composition`**: JWT-protected multipart. Form: `front_image`, `side_image`, `height`, `height_unit`, `current_weight`, `current_weight_unit`, `gender`, `age`, `include_debug`. Path C girths + Navy BFP + composition `body_type`. With `include_debug=true`, returns `mesh_images` (`mesh_id`, `mesh_folder_name`).
- **`GET /api/v1/physique-mesh/{mesh_id}/{mesh_folder_name}`**: JWT-protected download of Path C MeshLab assets. Use `mesh_images` from classify; product file is `mesh_measurements.zip`.
- **`/api/users/me` and `/api/users/dashboard`**: Return height/weight in the user’s preferred units via display helpers (canonical storage remains cm/kg).
- **Swagger UI**: Available at `http://127.0.0.1:8000/docs` when the backend is running.
#### exercise_scripts/Abs/abs.py
- **Side-View Crunch Counter**: Processes side-on video files or live webcam (camera index `0` or `1`) with MediaPipe Pose Landmarker. Uses hip angle (`shoulder → hip → knee`) for crunch ROM and knee angle (`hip → knee → ankle`) for tucked/straight gating.
- **Paths**: `__file__`-relative `ABS_*` dirs under `images/abs/` and `videos/abs/`; `ensure_directories()` creates `test_*` / `processed_*` on startup. Bare video names resolve from `videos/abs/test_videos/`.
- **Webcam**: Threaded `WebcamStream` with mirrored selfie view; analysis at `WEBCAM_PROCESS_FPS` (15). Setup gate requires lying side-on crunch posture (knee band `50°–95°`, hip ≥ `SETUP_MIN_HIP_DEG`) held for `SETUP_CONFIRM_SECONDS` before skeleton/scoring. Outputs timestamped processed video under `ABS_PROCESSED_VIDEOS` and a raw mirrored clip under `ABS_TEST_VIDEOS`.
- **Scoring notes (as implemented)**: Per-person hip baseline on video; independent absolute-ROM webcam scoring; mid-UP / rise-dip Invalid rules differ between video and webcam; occluded or implausible webcam valleys do not increment Valid/Invalid. See Commands and Critical Rules for the detailed gates already coded in `abs.py`.

#### exercise_scripts/chest/bench_dips.py
- **Side-View Bench Dip Counter (v2)**: Processes side-on video or live webcam with MediaPipe Pose Landmarker (`VIDEO` mode). Tracks locked-side elbow angle (`shoulder → elbow → wrist`) plus forward-body geometry. State machine: `UNARMED → TOP → DOWN`, score on return to lockout.
- **Valid / Invalid**: Real attempt (`MIN_ELBOW_RANGE = 25°`) that confirms `ELBOW_DEPTH = 106°` with torso/hips in range is Valid (`Good depth`). Invalids: `Insufficient depth`, `Torso too far forward`, `Hips too far from bench` (can combine on the same rep). Near-miss shallow dips may be discarded without scoring.
- **Gates / UI**: Landmark integrity and dip-setup gates; skeleton after dip setup; title pill, elbow-angle pill, dynamic skeleton, 3-row status bar.
- **Paths**: `__file__`-relative `CHEST_*` dirs (`images/chest/`, `videos/chest/`); `ensure_directories()` creates them on startup. Bare names resolve from `videos/chest/test_videos/`. Outputs to `videos/chest/processed_videos/` (`{stem}_processed.mp4` or timestamped `webcam_…_processed.mp4`).

#### exercise_scripts/full_body/push_ups.py
- **Side-View Push-Up Counter**: Video files and live webcam (both save a processed video). Automatic visible-side selection; elbow-angle repetition counting; hip sagging/piking detection; hand-placement checks (top wrist-to-shoulder, planted-wrist movement); invalid-form persistence.
- **Position Gate**: No skeleton until shoulder, elbow, wrist, hip, knee, and ankle are visible for the selected side (`VISIBILITY_THRESHOLD = 0.50`); otherwise a darkened “position yourself” overlay lists missing joints.
- **UI**: Dynamic skeleton colors (blue ready, green good form, yellow cosmetic warning band that does not change validity, red sustained invalid); title pill and 3-row bottom status bar. Webcam frames mirrored; video files keep original orientation. Output under `exercise_scripts/videos/push_ups/processed_videos/`.
- **Energy data**: Each completed rep can record a normalized `depth_score` (0.0–1.0) from elbow ROM for downstream reporting; it does not change rep validity, counts, thresholds, or HUD logic.

#### exercise_scripts/keep_fit/jumping_jack_exercise.py
- **Front-View Jumping Jack Counter**: Video or live webcam with MediaPipe Pose Landmarker (`VIDEO` mode). Tracks arm elevation (`hip → shoulder → wrist`), normalized ankle spread, and per-leg outward ratios. State machine: `CLOSED → OPEN → CLOSED`.
- **Scoring**: Valid/Invalid from arm height, spread, and leg-out gates; unilateral mismatch is warn-only (no count). Position gate on shoulders/wrists/hips/ankles (`VISIBILITY_THRESHOLD = 0.50`). Title pill and bottom status bar.
- **Paths**: `__file__`-relative `KEEP_FIT_*` dirs under `images/keep_fit/` and `videos/keep_fit/` (created by `ensure_directories()`). Bare names resolve from `videos/keep_fit/test_videos/`. Outputs to `videos/keep_fit/processed_videos/`.

#### exercise_scripts/muscle_building/bicep_curl.py
- **Side + Front Bicep Curl Form Checker**: Image and video analysis with MediaPipe Pose Landmarker. View detection (`detect_view`) uses shoulder-width ratio, hip-width ratio, nose-outside-shoulder signal, and z-depth (`FRONT_DEPTH_MAX_Z_DIFF` inside the strong-front condition).
- **Side view**: Elbow drift via facing-aware signed ratio (`determine_side_facing`, `classify_drift_direction_by_signed_ratio`); spine lean; primary arm via `StableSideArmTracker` / `side_selection_signal` in video mode.
- **Front view**: Elbow flare from torso center line (`classify_front_elbow_flare`) with thresholds from `FRONT_FLARE_GOOD_RATIO = 0.15` and `FRONT_FLARE_MINOR_RATIO = 0.20`. Optional `FrontElbowFlareStabilizer` (smooth window, persistence, DOWN-phase baseline) for video. **Front symmetry validation is removed** in the current file.
- **UI**: Status cards show the active warning/error message; bottom tip on its own line. Auto-downloads `pose_landmarker_full.task` if missing.
- **Video**: `StableViewTracker` (lock after 8 frames); `CurlRepCounter` counts DOWN→UP; a rep is BAD when overall level is `ERROR` (WARNING alone does not fail the rep per `_is_bad_form`); default process FPS `15`. Paths under `images/muscle_building/` and `videos/muscle_building/`; bare names resolve via `resolve_input_path`.

#### exercise_scripts/muscle_building/bicep_curl_webcam.py
- **Live Webcam Bicep Curl**: Opens camera index `0` by default (or pass another index as the first CLI arg). MediaPipe Pose Landmarker in `LIVE_STREAM` mode; mirrored selfie frames.
- **Position Gate**: No skeleton/panels until setup landmarks are visible (side: at least one side shoulder/elbow/hip; front: both sides). Darkened overlay with missing-joint guidance while failing.
- **After gate**: Full analysis overlay using the same form-checking approach as the video-file analyzer. Press Q or ESC to quit; session stats print on exit.

#### exercise_scripts/muscle_building/good_morning.py
- **Side-View Good Morning Counter**: Video files or live webcam (`0` / `1`). State machine `UNARMED → TOP → DOWN → TOP` (score on return to standing). Primary metric: hip angle (`shoulder → hip → knee`). Form gates: knee angle (`hip → knee → ankle`) and rounded-back silhouette curvature vs shoulder–hip chord (absolute `curve_score` at `HIP_DEPTH`).
- **Scoring**: Discard ROM `< MIN_HIP_RANGE = 15°`. Invalid faults on the same rep combine with ` + ` (`Insufficient depth`, `Too much knee bend`, `Rounded back` when `CURVE_SCORING_ENABLED = True` and absolute curve EMA at depth meets `CURVE_SCORE_THRESHOLD = 0.3824`). Attempt state resets so faults do not affect the next rep.
- **Webcam**: Threaded capture, mirrored view, `WEBCAM_PROCESS_FPS` (15) analysis with time-based confirms; live window holds the last annotated overlay between analysis ticks (display-only). Video processes every frame at input FPS.
- **UI / landmarks**: Position + setup draw gates; hinge-only skeleton (no elbow/wrist drawn); hip/knee/Curve pills; 3-row status bar. Paths under `MUSCLE_BUILDING_*` dirs; outputs `{stem}_processed.mp4` or timestamped `webcam_…_processed.mp4`.

#### exercise_scripts/muscle_building/dumbbell_front_raise.py
- **Dual-View Dumbbell Front Raise Counter**: MediaPipe Pose Landmarker (`VIDEO` mode). `detect_view` continuously classifies the camera as **side**, **front**, or transitional/unknown. `StableViewTracker` initially locks a stable view after `VIEW_LOCK_AFTER_FRAMES = 8` consecutive matching analysis frames; a confirmed opposite-view candidate is held as **pending** and is committed only at the safe `UNARMED` / `DOWN` boundary. A repetition that starts in one view finishes and is scored entirely by that view. Side/front use separate constants, attempt state, and scorers — never mix metrics in one score.
- **View switching / side selection**: View detection uses a softer landmark visibility threshold (`VIEW_DETECT_VISIBILITY_THRESHOLD = 0.35`) than exercise scoring/drawing (`VISIBILITY_THRESHOLD = 0.50`) so brief shoulder/hip visibility loss during rotation does not immediately change the active view. Side `LEFT` / `RIGHT` selection is not re-run during an active `UP` repetition; it may be reacquired at a safe boundary after a committed side-view switch. The active side is selected from the current frame when the side pipeline becomes active.
- **Side view**: State machine `UNARMED → DOWN → UP → DOWN` with scoring on return to arms-down. Primary metric: raise angle (`hip → shoulder → wrist`); elbow angle (`shoulder → elbow → wrist`) is used for form scoring. Height is Valid when the latched per-rep `peak_raise >= RAISE_TOP` (**78°**); under-top is **Insufficient height** only. Over-raise is latched after `OVER_RAISE = 110°` for `OVER_RAISE_CONFIRM_FRAMES = 2`; bent elbows are latched when UP elbow angle is below `ELBOW_BENT_MAX = 157°` for `ELBOW_BENT_CONFIRM_FRAMES = 2`. Bent-elbow confirmation still works when the arm geometry gate temporarily fails, so a bent-elbow movement can become an Invalid rep rather than being silently discarded. Leave-down is triggered from raise height (`raise_angle >= RAISE_LEAVE_DOWN = 35°`) once the normal setup/arm gate is active. Torso faults use held forward/backward lean, UP-period swing, or absolute/setup lean as implemented by `resolve_torso_fault`; lean updates begin at `TORSO_ACTIVE_RAISE_MIN = 50°`, with at most one torso fault per rep. The far-arm alternating check is warn-only and does not affect Valid/Invalid.
- **Side first-repetition arming**: After side view locks, `SIDE_POST_LOCK_DOWN_FRAMES = 2` confirmed arms-down observations are remembered even while the normal setup state is settling. If the first raise then reaches `RAISE_LEAVE_DOWN`, the side pipeline can enter `UP` directly so the first repetition is not lost as `GET READY`. This arming state itself never scores a rep.
- **Front view (v1 bilateral)**: Both arms together. Scoring uses MediaPipe **world-3D** angles; image XY is used only for drawing/gates/form geometry that is explicitly defined in image space. Raise: `hip → shoulder → elbow`. Elbow: `shoulder → elbow → wrist`. Front-only smoothing is median-3 plus EMA 0.5 (`FRONT_MEDIAN_WINDOW = 3`, `FRONT_EMA_ALPHA = 0.5`) with a 35° jump cap. Height is Valid when `min(peak_L, peak_R) >= FRONT_RAISE_TOP` (**80°**). Over-raise is latched when `max(raise_L, raise_R) >= FRONT_OVER_RAISE` (**120°**) for the confirmation frames. Bent elbows are latched when either arm is below `FRONT_ELBOW_BENT_MAX` (**130°**) for `FRONT_ELBOW_BENT_CONFIRM_FRAMES` (**3**) while the minimum raise is at or above the 80° peak gate. Front wrist flare is a peak-gated image-XY condition using `FRONT_WRIST_FLARE_MAX = 0.70` for `FRONT_FLARE_CONFIRM_FRAMES = 2`. Uneven arms are evaluated from synchronized same-frame L/R raise-angle gaps using a rolling window of `TOP_CONFIRM_FRAMES`; a sustained rolling gap of `FRONT_UNEVEN_PEAK_GAP_MAX = 15°` flags **Uneven arms**. If **Arms flared** is latched, it has priority over Uneven arms. After view lock, `FRONT_POST_LOCK_DOWN_FRAMES = 2` arms-down observations allow the first raise to enter `UP` directly while still `UNARMED`. No torso scoring on front v1.
- **Gates / UI / rendering**: Soft position gate uses the locked side for side view and both sides for front view. Full skeleton drawing requires the current frame's required landmarks to pass `VISIBILITY_THRESHOLD = 0.50`; currently occluded/unreliable landmarks do not produce a full skeleton. Angle values are rendered in fixed upper-right metric cards rather than on joints: side view shows **Raise Angle + Elbow Angle**; front view shows **Raise Angle (L), Elbow Angle (L), Raise Angle (R), Elbow Angle (R)**. The same proportional card renderer (`ui_card_scale` / `draw_angle_card`) and UI palette are used by webcam and video output. The top title identifies `FRONT RAISE - SIDE VIEW` or `FRONT RAISE - FRONT VIEW`. The bottom status bar shows Valid/Invalid counts, the live state, and the last-rep result/reason; completed Valid reasons use green result styling and Invalid reasons use red result styling. Skeleton colors are Blue for `UNARMED/DOWN`, Yellow for active warning/raising states, Green after confirmed good height, and Red for the short post-Invalid flash.
- **Video / webcam processing**: Video analysis runs at `DEFAULT_PROCESS_FPS = 15` by frame skip while the output writer keeps the input FPS. Non-analyzed video frames use a render-only pose pass on the **current frame** so stale landmark coordinates are not reused; the most recent analyzed-frame skeleton color is retained between analysis frames to prevent color flicker. A short `VIDEO_STARTUP_DISPLAY_GRACE_FRAMES = 8` suppresses the initial alignment flash while view tracking establishes. Webcam input is mirrored through threaded `WebcamStream`, analyzed at `WEBCAM_PROCESS_FPS = 15`, and holds the last annotated HUD between analysis ticks.

#### exercise_scripts/muscle_building/dumbbell_shoulder_press.py
- **Front-View Dumbbell Shoulder Press Counter**: Video files or live webcam (`0` / `1`) with MediaPipe Pose Landmarker. Primary scoring uses 2D image landmarks; 3D world landmarks are used only for elbow-forward depth. Bilateral press required; position gate holds skeleton until both arms’ shoulder/elbow/wrist/hip landmarks are visible. Webcam uses mirrored selfie view via `WebcamStream` at `WEBCAM_PROCESS_FPS` (30).
- **Faults scored**: `Partial press`, `Partial lowering`, `Uneven arms` (peak shoulder gap, mid-press confirm, and score-time confirm-peak), `Excessive elbow flare`, `Elbow Forward`. One-arm work shows `Please move both arms` (non-counting rejection).
- **Webcam form rules (video thresholds unchanged)**: Soft abs flare **0.75** (3-in-8); asymmetric lateral hi **>= 0.68** and L/R gap **>= 0.06** (3-in-8); wide-hold flare **0.77 x 10**; chicken-wing disabled. Elbow Forward skips excursion and asymmetric start/end; bottom abs **0.60** in start-band shoulders 55–100; mid-press bilateral abs **0.62**. Uneven also runs in DOWN after movement starts and latches from confirm-peak (**7** frames). Press start requires both arms (AND). One-arm is non-counting (`Please move both arms`, red landmarks; Valid/Invalid unchanged). Elbow Forward and Excessive elbow flare are never combined at score (abs / wide-hold / asymmetric flare wins over forward). Pending form evidence is cleared on every score so prior Forward/flare cannot poison the next rep.
- **Paths / UI**: Bare names resolve from `videos/muscle_building/test_videos/`; outputs `{stem}_processed.mp4` or timestamped `webcam_…_processed.mp4`. Title, angle panel, and bottom Valid/Invalid / last-rep bar; skeleton blue (ready) / yellow (pressing) / green (top) / red (fault or invalid).

#### exercise_scripts/muscle_building/dumbbell_one_arm_row.py
- **Side-View Dumbbell One-Arm Row Counter (video first)**: MediaPipe Pose Landmarker (`VIDEO` mode). State machine `UNARMED → DOWN → UP → DOWN` with scoring on return to hang. Primary metric: elbow angle (`shoulder → elbow → wrist`). Setup gate: torso pitch vs horizontal (`atan2(|dy|, |dx|)` on shoulder–hip) must stay in `0°–45°` for `SETUP_CONFIRM_FRAMES = 6` (“Hinge forward” otherwise; no Valid/Invalid until hinged).
- **First-rep arming**: Hang samples are remembered during hinge-setup settle (`POST_SETUP_HANG_FRAMES = 2`), not only after `setup_ready`. Leave-hang (or mid-pull catch-up once setup confirms) while `UNARMED` can enter `UP` so the first pull is not lost as `GET READY` (arming never scores alone).
- **Valid / Invalid**: Real attempt ROM ≥ `MIN_ELBOW_RANGE = 30°`. Valid when depth latches (`elbow ≤ ELBOW_DEPTH = 95°` for `DEPTH_CONFIRM_FRAMES = 2`), hang recovers (`max_elbow ≥ 150°`), and UP-only torso pitch range `< PITCH_SWING_MAX = 22°`. Invalids: `Insufficient depth`, `Fully extend your arm`, `Keep your torso still`, `Elbow too high at the top`, `Stay hinged` (combine with ` + `). Tiny ROM is discarded.
- **Mid-rep hinge loss**: During `UP`, smoothed torso pitch `> TORSO_PITCH_MAX = 45°` for `HINGE_LOST_CONFIRM_FRAMES = 2` → `Stay hinged` (gated by `HINGE_COUNTS_AS_FAULT`). Distinct from the setup hinge gate and from `Keep your torso still` (pitch range). Logged as `pitch_max` / `hinge_lost` in `[rep]` lines.
- **Elbow too high**: Signed angle of the upper arm (shoulder→elbow) above the back line (shoulder→hip), median of 3, visibility-gated, tracked in `UP` only. `≥ ELBOW_OVERPULL_MAX_DEG = 25°` for `OVERPULL_CONFIRM_FRAMES = 2` → `Elbow too high at the top` (gated by `OVERPULL_COUNTS_AS_FAULT`). 25° sits in the measured gap (valid 13–17° vs high 28–49°). Logged as `overpull_max_deg` in `[rep]` lines.
- **Lowering speed**: During `UP`, time the elbow opening from `95°` to `155°` on a separate raw elbow angle (median of 3 only, no jump cap / EMA) using real `timestamp_ms` and interpolated crossings. `lowering_ms < LOWERING_TIME_MIN_MS = 300` → `Lower the weight slowly` (gated by `LOWERING_COUNTS_AS_FAULT`). Tracking loss or frame gaps > 2.5 analysis intervals discard the measurement. Logged as `lowering_ms` in `[rep]` lines.
- **Pull speed**: Separate check from lowering. Time the elbow closing from `155°` to `95°` on the same raw median-3 timing angle (`update_pull` in `UNARMED`/`DOWN`/`UP` so the leave-hang crossing is not missed; mid-pull seed without a 155° crossing leaves `pull_ms` unset). `pull_ms < PULL_TIME_MIN_MS = 300` → `Pull the weight slowly` (gated by `PULL_COUNTS_AS_FAULT`). Logged as `pull_ms` / `jerked` in `[rep]` lines.
- **Rounded back (silhouette)**: Raw MediaPipe segmentation mask; working-arm corridor cutout (mid upper-arm→elbow→wrist) so the rowing arm does not inflate the posterior edge; absolute `curve_score = max_dev(edge → shoulder–hip) / torso_len` with EMA (`CURVE_SCORE_EMA_ALPHA = 0.25`). Knee is used only for posterior side-sign (not drawn). Unknown / bad edge → `None` (fail-open; never treated as flat or rounded). Tracked during `UP`; logged as `curve_max` / `rounded_back` in `[rep]` lines. Scoring stays off (`CURVE_SCORING_ENABLED = False`, `CURVE_SCORE_THRESHOLD = None`) until labeled flat-vs-rounded row clips show a clear separation; when enabled, confirmed EMA ≥ threshold for `CURVE_CONFIRM_FRAMES = 3` → `Rounded back -- keep your chest up and spine flat` (gated by `ROUNDED_COUNTS_AS_FAULT`).
- **Smoothing / side lock**: Angle-level jump-cap → rolling median (3) → EMA on elbow and torso pitch. `StableSideLocker` locks the working arm; no mid-`UP` side switch.
- **Paths / UI**: Bare names resolve from `videos/muscle_building/test_videos/`; analysis at `DEFAULT_PROCESS_FPS = 15` (frame skip); writer keeps input FPS; output `{stem}_processed.mp4`. Title pill, Elbow + Torso Pitch cards, bottom Valid/Invalid bar; skeleton draws shoulder/elbow/wrist/hip only (no knee/ankle); colors blue / yellow / green / red.

#### exercise_scripts/weight_loss/squat_analyzer.py
- **Math Helpers**: Joint angles (`angle_at_vertex`), vertical deviations (`angle_from_vertical_3d`), heel elevation ratios (`heel_rise_signal`, `heel_flatness_signal`).
- **Heuristic Calibration**: Depth-aware heel-drop threshold (`heel_drop_threshold_for_knee`) so ankle dorsiflexion is not misflagged as a heel lift.
- **`WebcamStream`**: Threaded camera reader to avoid OpenCV grab lag.
- **`SquatTracker`**: Standing vs squatting state, rep quality metrics, and valid rep counting. Paths under `images/weight_loss/` and `videos/weight_loss/`.

---

## (3) Code Style

To keep the codebase maintainable and uniform, follow these styling patterns:

- **Modular Architecture**: Route configurations are decoupled from controller/handler functions (`handlers/`) and business-logic operations (`services/`). Exercise scripts are separated by goal category (`Abs/`, `chest/`, `full_body/`, `keep_fit/`, `muscle_building/`, `weight_loss/`).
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

OpenAPI / Swagger UI: `http://127.0.0.1:8000/docs`

Ensure `.env` includes `GROQ_API_KEY` (required for `POST /api/v1/generate-plan`).

**Physique composition** (JWT required; server on `:8000`):

```powershell
curl.exe -s -X POST "http://127.0.0.1:8000/api/v1/classify-physique-composition" `
  -H "Authorization: Bearer <token>" `
  -F "front_image=@D:\TRU Motion Project\third_party\Live-Measurements-Api\front4.jpg" `
  -F "side_image=@D:\TRU Motion Project\third_party\Live-Measurements-Api\side4.jpg" `
  -F "height=182.88" `
  -F "height_unit=cm" `
  -F "current_weight=80" `
  -F "current_weight_unit=kg" `
  -F "gender=male" `
  -F "age=29" `
  -F "include_debug=true"
```

With `include_debug=true`, use `mesh_images.mesh_id` and `mesh_images.mesh_folder_name` from the response:

```powershell
curl.exe -s -L "http://127.0.0.1:8000/api/v1/physique-mesh/<mesh_id>/mesh_measurements.zip" `
  -H "Authorization: Bearer <token>" `
  -o mesh_measurements.zip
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

### 5. Run Bicep Curl Analyzer — Webcam Mode

Live webcam bicep curl form checking (run from the project root):

```bash
python exercise_scripts/muscle_building/bicep_curl_webcam.py
python exercise_scripts/muscle_building/bicep_curl_webcam.py 1
```

| Argument | Description | Required |
|---|---|---|
| `[camera_index]` | Webcam index (default: `0`). | ❌ Optional |

Press Q or ESC to quit. Session stats are printed on exit. Frames are mirrored; MediaPipe runs in `LIVE_STREAM` mode with a position gate before the full overlay is shown.

### 6. Run Squat Analyzer

Launch the squat tracker engine for weight-loss exercise analysis:

```bash
python exercise_scripts/weight_loss/squat_analyzer.py
```

### 7. Run Push-Up Analyzer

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

### 8. Run Jumping Jack Analyzer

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

### 9. Run Abs / Crunch Analyzer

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

### 10. Run Bench Dip Analyzer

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

v2 scores **Valid** when a real dip confirms `ELBOW_DEPTH = 106°` and returns to lockout with the torso upright and hips near the bench. A real attempt is **Invalid** for `Insufficient depth`, `Torso too far forward`, and/or `Hips too far from bench` (combined when multiple faults apply on the same rep). Near-miss shallow dips that never confirm depth may be discarded without scoring.

The annotated result video is saved automatically to:
`exercise_scripts/videos/chest/processed_videos/`

### 11. Run Good Morning Analyzer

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
- Frames are mirrored for a natural selfie view; capture uses `open_webcam_robust` + threaded `WebcamStream`.
- MediaPipe / scoring run at **15 FPS** with the same per-analyzed-frame confirmation constants used by the dual-view state machine.
- Hold a clear **front** or **side** stance until `StableViewTracker` initially locks the view. Later opposite-view detections become pending and are committed only at `UNARMED` / `DOWN`, so an active repetition is never re-routed mid-rep.
- The live and video paths use the same proportional angle-card renderer and UI palette; side shows Raise + Elbow angle cards, while front shows all four L/R angle cards in fixed upper-right positions.
- Current-frame visibility is required before the full skeleton is drawn; the renderer does not intentionally draw an old landmark position over a currently occluded pose.
- Annotated output is saved under `exercise_scripts/videos/muscle_building/processed_videos/` as `webcam_YYYYMMDD_HHMMSS_processed.mp4`.

**Side** scores **Valid** when the latched `peak_raise >= RAISE_TOP` and the raise returns to arms-down without a scored fault. **Front** scores **Valid** when `min(peak_L, peak_R) >= FRONT_RAISE_TOP` without a latched over-raise, bent-elbow, arms-flared, or uneven-arms fault (no torso on front v1). Under-top is **Insufficient height** only. Other faults on the same rep are joined with ` + `. Both views maintain independent attempt state and scoring paths. Video analysis runs at **15 FPS** (frame skip); the output writer keeps the input FPS. On live webcam, the writer runs at 15 FPS and the window holds the last annotated overlay between analysis ticks.
The annotated result video is saved automatically to:
`exercise_scripts/videos/muscle_building/processed_videos/`

### 12. Run Dumbbell Front Raise Analyzer

Launch the dual-view (side + front) dumbbell front raise counter for a video file or live webcam (run from the project root):

```bash
python exercise_scripts/muscle_building/dumbbell_front_raise.py <video|0|1> [output_path] [process_fps]
```

| Argument | Description | Required |
|---|---|---|
| `<video\|0\|1>` | Path to input video file, bare filename under `videos/muscle_building/test_videos/`, or webcam index `0` / `1`. | ✅ Yes |
| `[output_path]` | Path or directory for the annotated output video. Defaults to `{stem}_processed.mp4` (video) or timestamped `webcam_…_processed.mp4` (live). | ❌ Optional |
| `[process_fps]` | Video analysis FPS (default: `15`). Ignored for webcam (fixed `WEBCAM_PROCESS_FPS = 15`). | ❌ Optional |

**Examples:**
```bash
# Bare filename — auto-resolved from test_videos/
python exercise_scripts/muscle_building/dumbbell_front_raise.py frontraise1.mp4

# Explicit path and process FPS
python exercise_scripts/muscle_building/dumbbell_front_raise.py frontraise1.mp4 output.mp4 15

# Live webcam (camera 0 or 1) — mirrored selfie view, analyzed at 15 FPS
python exercise_scripts/muscle_building/dumbbell_front_raise.py 0
python exercise_scripts/muscle_building/dumbbell_front_raise.py 1
```

Live webcam notes:
- Frames are mirrored for a natural selfie view; capture uses `open_webcam_robust` + threaded `WebcamStream`.
- MediaPipe / scoring run at **15 FPS** with the same per-analyzed-frame confirm constants as video.
- Hold a clear **front** or **side** stance until `StableViewTracker` locks the view (then scoring starts).
- Annotated output is saved under `exercise_scripts/videos/muscle_building/processed_videos/` as `webcam_YYYYMMDD_HHMMSS_processed.mp4`.

**Side** scores **Valid** when `peak_raise >= RAISE_TOP` and the raise returns to arms-down without over-raising, bent elbows, or torso faults. **Front** scores **Valid** when `min(peak_L, peak_R) >= FRONT_RAISE_TOP` without over-raise or bent elbows (no torso on front v1). Under-top is **Insufficient height** only. Multiple other faults on the same rep are joined with ` + `. Video analysis runs at **15 FPS** (frame skip); the output writer keeps the input FPS. On live webcam, the writer runs at 15 FPS and the window holds the last annotated overlay between analysis ticks.

The annotated result video is saved automatically to:
`exercise_scripts/videos/muscle_building/processed_videos/`

### 13. Run Dumbbell Shoulder Press Analyzer

Launch the front-view dumbbell shoulder press counter for a video file or live webcam (run from the project root):

```bash
python exercise_scripts/muscle_building/dumbbell_shoulder_press.py <video|0|1> [output_path]
```

| Argument | Description | Required |
|---|---|---|
| `<video\|0\|1>` | Path to input video file, bare filename under `videos/muscle_building/test_videos/`, or webcam index `0` / `1`. | ✅ Yes |
| `[output_path]` | Path or directory for the annotated output video. Defaults to `{stem}_processed.mp4` (video) or timestamped `webcam_…_processed.mp4` (live). | ❌ Optional |
| `--debug-latch` | Print the frame where each form fault latches and each rep result (diagnostics). | ❌ Optional |

**Examples:**
```bash
# Bare filename — auto-resolved from test_videos/
python exercise_scripts/muscle_building/dumbbell_shoulder_press.py dumbbellshoulderpress2.mp4

# Explicit path
python exercise_scripts/muscle_building/dumbbell_shoulder_press.py path/to/press.mp4

# Live webcam (camera 0 or 1) — mirrored selfie view, analyzed at 30 FPS
python exercise_scripts/muscle_building/dumbbell_shoulder_press.py 0
python exercise_scripts/muscle_building/dumbbell_shoulder_press.py 1

# Diagnostics
python exercise_scripts/muscle_building/dumbbell_shoulder_press.py 1 --debug-latch
```

Live webcam notes:
- Frames are mirrored for a natural selfie view; capture uses `open_webcam_robust` + threaded `WebcamStream`.
- MediaPipe / scoring run at **30 FPS** (`WEBCAM_PROCESS_FPS`).
- Annotated output is saved under `exercise_scripts/videos/muscle_building/processed_videos/` as `webcam_YYYYMMDD_HHMMSS_processed.mp4`.

The annotated result video is saved automatically to:
`exercise_scripts/videos/muscle_building/processed_videos/`

### 14. Run Dumbbell One-Arm Row Analyzer

Launch the side-view one-arm row counter for a **video file** (run from the project root):

```bash
python exercise_scripts/muscle_building/dumbbell_one_arm_row.py <video> [output_path] [process_fps]
```

| Argument | Description | Required |
|---|---|---|
| `<video>` | Path to input video file, or bare filename under `videos/muscle_building/test_videos/`. | ✅ Yes |
| `[output_path]` | Path or directory for the annotated output video. Defaults to `{stem}_processed.mp4`. | ❌ Optional |
| `[process_fps]` | Video analysis FPS (default: `15`). | ❌ Optional |

**Examples:**
```bash
# Bare filename — auto-resolved from test_videos/
python exercise_scripts/muscle_building/dumbbell_one_arm_row.py onarow1.mp4

# Explicit path and process FPS
python exercise_scripts/muscle_building/dumbbell_one_arm_row.py onarow1.mp4 output.mp4 15
```

Notes:
- **Side view only** with the working arm facing the camera. Hinge setup (`torso pitch 0°–45°`) must confirm before scoring.
- Scores **Valid** when depth latches (`elbow ≤ 95°`), the arm returns to hang (`max elbow ≥ 150°`), and UP-only torso pitch range stays `< 22°`. Invalids: `Insufficient depth`, `Fully extend your arm`, `Keep your torso still` (joined with ` + `). ROM `< 30°` is discarded.
- Video analysis runs at **15 FPS** (frame skip); the output writer keeps the input FPS.
- Webcam support is not included in this video-first pass.

The annotated result video is saved automatically to:
`exercise_scripts/videos/muscle_building/processed_videos/`

---

## (6) Implementation Status

The progress and current status of system features are summarized below:

- [x] **Database & ORM Integration**: SQLite database connection and user schema definitions.
- [x] **User Registration & Hashed Login**: Pydantic input checking, password strength warnings, and JWT creation.
- [x] **Auth Module Refactor**: JWT, password hashing, and dependency injection separated into a dedicated `auth/` package.
- [x] **Profile Picture Storage**: Local file system upload and directory isolation (profile image accepted on generate-plan, not registration).
- [x] **Background Email System**: Automated welcome emails sent via background tasks.
- [x] **Slim Registration**: Registration accepts email and password only; auth user responses expose `email`, `is_active`, and `created_at`.
- [x] **Authenticated AI Generate-Plan Endpoint**: JWT-protected `POST /api/v1/generate-plan` returns a multi-day workout plan via Groq and `exercises_details.json`, with `program_summary` and per-day schedule fields (`is_day_completed`, `total_reps`, `total_secs`).
- [x] **Complete-Day Endpoint**: JWT-protected `POST /api/v1/complete-day` marks a plan day complete and updates `days_completed`.
- [x] **List Plans Endpoint**: JWT-protected `GET /api/v1/plans` returns the latest 5 workout plans for the authenticated user (newest first).
- [x] **Classify Physique Composition Endpoint**: JWT-protected `POST /api/v1/classify-physique-composition` returns composition `body_type` from Path C girths + Navy BFP; `include_debug=true` returns `mesh_images`.
- [x] **Physique Mesh Download Endpoint**: JWT-protected `GET /api/v1/physique-mesh/{mesh_id}/{mesh_folder_name}` downloads Path C MeshLab assets (`mesh_measurements.zip`).
- [x] **Height/Weight Unit Conversion**: Accepts `cm`/`in` and `kg`/`lbs`, converts to cm/kg for BMI and LLM, and validates against canonical ranges.
- [x] **Preferred-Unit Profile Display**: `/api/users/me` and `/api/users/dashboard` return height/weight in the user’s preferred units.
- [x] **Skeleton Detection Engine**: High-fidelity MediaPipe vision pipeline setup.
- [x] **State-Machine Repetition Counter (Squats)**: Debounced threshold-driven counting of reps.
- [x] **Custom Heel-Lift Metrics**: Calibration logic with depth-aware threshold mappings.
- [x] **Crossover & View Alignment Checks**: Frontal view angle warning and toe location correction.
- [x] **Exercise Script Organization**: Scripts restructured into `Abs/`, `chest/`, `full_body/`, `keep_fit/`, `muscle_building/`, and `weight_loss/` categories under `exercise_scripts/`.
- [x] **Bicep Curl Form Analyzer**: Static image analysis with side/front view validation, elbow drift / flare checks, spine lean, and annotated visual output.
- [x] **Bicep Curl Dual-View Detection**: Automatic side vs. front view classification (`detect_view`) using shoulder-width ratio, hip-width ratio, nose-outside-shoulder signal, and z-depth (`FRONT_DEPTH_MAX_Z_DIFF` in the strong-front condition).
- [x] **Bicep Curl Front View Validation**: Elbow outward flare vs torso center line (`classify_front_elbow_flare`) with `FRONT_FLARE_GOOD_RATIO = 0.15` / `FRONT_FLARE_MINOR_RATIO = 0.20`, plus spine lean checks per arm. Optional `FrontElbowFlareStabilizer` for video.
- [x] **Contextual UI Cards & Bottom Tips**: Status cards display the actual warning/error message on issue, and the bottom tip line is generated contextually per the active issue type (e.g., backward elbow → "Bring elbow forward and keep it close to torso.").
- [x] **Facing-Direction Elbow Drift Detection**: Side-view elbow drift using `determine_side_facing` and `classify_drift_direction_by_signed_ratio` (not raw z-depth alone for direction).
- [x] **Side-View Primary Arm Selection (`StableSideArmTracker`, `side_selection_signal`)**: Locks the camera-facing arm using landmark visibility (75%) and z-depth (25%). Locks after 5 consistent frames; switches after 8 frames of sustained disagreement.
- [x] **Video Rep Counter (`CurlRepCounter`)**: Counts DOWN→UP after setup; a rep is BAD when overall form level is `ERROR` (WARNING alone does not fail the rep).
- [x] **Video Path Constants & Directory Setup**: `MUSCLE_BUILDING_*` image/video dirs; `ensure_directories()` creates them on startup.
- [x] **Video Input Path Auto-Resolution**: `resolve_input_path` searches `test_images/` and `test_videos/` for bare filenames.
- [x] **Stable View Tracker (`StableViewTracker`)**: Locks FRONT or SIDE after 8 consecutive consistent frames.
- [x] **Bicep Curl Video Mode**: MediaPipe `VIDEO` mode with monotonic timestamps; annotated output; default process FPS 15.
- [ ] **Bodyweight Squat Heel-Lift Refinements**: Further improvements necessary for the heel-lift detection algorithm to enhance accuracy at varying depths. *(Pending)*
- [x] **Bicep Curl Webcam / Live Mode**: Live webcam via `bicep_curl_webcam.py` (`LIVE_STREAM`, mirrored frames, position gate).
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
- [x] **Bench Dip Analyzer (v2 Depth + Forward-Body)**: Side-view `UNARMED → TOP → DOWN` elbow counter. Valid when a real attempt confirms `ELBOW_DEPTH = 106°` and keeps torso/hips in range; Invalid for `Insufficient depth`, `Torso too far forward`, and/or `Hips too far from bench`. Paths under `images/chest/` and `videos/chest/`; video/webcam output to `CHEST_PROCESSED_VIDEOS`.
- [x] **Good Morning Analyzer (Depth + Knee + Rounded Back)**: Side-view `UNARMED → TOP → DOWN → TOP` hip-hinge counter. Valid when a real attempt confirms `HIP_DEPTH = 120°` and returns to standing without sustained knee collapse or rounded back; discard ROM `< MIN_HIP_RANGE = 15°`; Invalid detail combines faults on that rep with ` + ` (`Insufficient depth`, `Too much knee bend`, `Rounded back`). Paths under `images/muscle_building/` and `videos/muscle_building/`; video/webcam output to `MUSCLE_BUILDING_PROCESSED_VIDEOS`.
- [x] **Good Morning Webcam / Live Mode**: Threaded `WebcamStream` with mirrored selfie view, 15 FPS analysis throttle, wall-clock MediaPipe timestamps, millisecond confirm thresholds equivalent to the video frame counts at 30 FPS, and live HUD hold of the last annotated frame between analysis ticks. Timestamped processed output under `MUSCLE_BUILDING_PROCESSED_VIDEOS`. Video mode still processes every frame at the input FPS.
- [x] **Good Morning Rounded-Back Invalid (silhouette)**: Absolute posterior-mask `curve_score` at `HIP_DEPTH` with `CURVE_SCORE_THRESHOLD = 0.3824` and `CURVE_SCORING_ENABLED = True` in `good_morning.py`.
- [ ] **Good Morning Torso-Too-Forward Invalid**: Hip-back / forward-lean form Invalid for good mornings. *(Pending)*
- [x] **Dumbbell Front Raise Analyzer (Video)**: Dual-view `detect_view` + `StableViewTracker` with independent side/front attempt state and scorers; confirmed view switches commit only at `UNARMED` / `DOWN` boundaries. Side view uses `UNARMED → DOWN → UP → DOWN`, latched per-rep height/fault metrics, soft position gating, current-frame visibility checks, current-frame render-only inference on skipped video frames, and synchronized UI color reuse across skipped frames. Analysis uses `DEFAULT_PROCESS_FPS = 15`; output stays at input FPS. Paths under `images/muscle_building/` and `videos/muscle_building/`; output to `MUSCLE_BUILDING_PROCESSED_VIDEOS`.
- [x] **Dumbbell Front Raise Webcam / Live Mode**: Threaded `WebcamStream` with mirrored selfie view, 15 FPS analysis throttle, wall-clock MediaPipe timestamps, independent side/front scoring paths, safe-boundary view switching, fixed upper-right angle cards, bottom last-rep reason styling, and live HUD hold between analysis ticks. Timestamped processed output under `MUSCLE_BUILDING_PROCESSED_VIDEOS`.
- [x] **Dumbbell Shoulder Press (front view)**: Video + webcam bilateral press counter with webcam soft/asymmetric flare, Forward/Flare exclusivity, uneven confirm-peak, and non-counting one-arm rejection as implemented in `dumbbell_shoulder_press.py`.
- [x] **Dumbbell One-Arm Row Analyzer (Video)**: Side-view `UNARMED → DOWN → UP → DOWN` counter with hinge setup gate, post-setup first-rep hang arming (`POST_SETUP_HANG_FRAMES = 2`), elbow-depth / hang-extension / torso-rock scoring, angle-level median+EMA smoothing, working-arm side lock, hinge-only skeleton (no knee/ankle), and 15 FPS analysis (writer keeps input FPS). Paths under `images/muscle_building/` and `videos/muscle_building/`; output to `MUSCLE_BUILDING_PROCESSED_VIDEOS`. Webcam deferred.
- [x] **Dumbbell One-Arm Row Rounded-Back (silhouette, gated)**: Absolute posterior-mask `curve_score` with working-arm cutout and fail-open on unknown; `curve_max` logged per rep. `CURVE_SCORING_ENABLED = False` / `CURVE_SCORE_THRESHOLD = None` until labeled flat-vs-rounded row clips separate.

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
7. **Exercise Script Placement**: New exercise scripts must be placed under the appropriate category subdirectory inside `exercise_scripts/` (`Abs/`, `chest/`, `full_body/`, `keep_fit/`, `muscle_building/`, or `weight_loss/`). Do not place analyzer scripts in the project root.
8. **View Detection Consistency**: In the bicep curl analyzer and `dumbbell_front_raise.py`, always use `detect_view` to classify the camera angle before running form checks. Never hard-code a single view — side and front validations use different metrics and must not be mixed.
9. **Stable View Locking in Video Mode**: When processing video files (and webcam), always pass the raw `detect_view` output through `StableViewTracker` before dispatching to side vs front pipelines. Never use the raw per-frame view directly — single misclassified frames will corrupt both drawing and rep-counting. In front raise, do not score until `locked_view` is set.
10. **Video Output Directory**: Processed videos must be saved to `MUSCLE_BUILDING_PROCESSED_VIDEOS` (`exercise_scripts/videos/muscle_building/processed_videos/`). Do not save video output into the images folder (`MUSCLE_BUILDING_PROCESSED_IMAGES`).
11. **Front-View Flare Stabilization**: For video/webcam front-view checks, pass `FrontElbowFlareStabilizer` into `check_front_view` / `classify_front_elbow_flare` when available. Do not treat a single-frame raw flare spike as a durable ERROR without the stabilizer’s smoothing/persistence/baseline path.
12. **Front Flare Thresholds**: Use `FRONT_FLARE_GOOD_RATIO` and `FRONT_FLARE_MINOR_RATIO` from `bicep_curl.py` (currently `0.15` / `0.20`) for GOOD / WARNING / ERROR banding. Do not reintroduce removed front-symmetry scoring.
13. **Rep Validity (`CurlRepCounter`)**: A counted curl rep is BAD when overall form level is `ERROR`; WARNING alone does not fail the rep (`_is_bad_form`). Do not select the primary side arm based on error level.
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
34. **Bench Dip Scoring (v2)**: Score on return to lockout (and EOF while `DOWN`). Discard attempts with elbow range `< MIN_ELBOW_RANGE`. Valid when `ELBOW_DEPTH = 106°` is confirmed for `DEPTH_CONFIRM_FRAMES` and forward-body checks pass. Invalid faults on the same rep may include `Insufficient depth`, `Torso too far forward`, and/or `Hips too far from bench`. Stay `UNARMED` until lockout is held; a clip that starts mid-descent must not score the first half-rep.
35. **Good Morning Path Resolution**: In `good_morning.py`, use `__file__`-relative `MUSCLE_BUILDING_*` constants, `ensure_directories()`, `resolve_source()`, and `resolve_video_path()`. Do not hard-code absolute disk paths. Bare filenames resolve from `videos/muscle_building/test_videos/`. Integer CLI args open webcam indices. Live defaults write timestamped `webcam_YYYYMMDD_HHMMSS_processed.mp4` under `MUSCLE_BUILDING_PROCESSED_VIDEOS`.
36. **Good Morning State Machine**: After the first standing arm, reps cycle **TOP → DOWN → TOP**. Score on return to standing (and EOF / quit while `DOWN`). Stay `UNARMED` until `HIP_TOP` is held for `TOP_READY_FRAMES` (video) or `TOP_READY_MS` (webcam); a clip that starts mid-hinge must not score the first half-rep. After a score, remain in **TOP** with cooldown before the next DOWN.
37. **Good Morning Scoring**: Discard attempts with hip range `< MIN_HIP_RANGE = 15°`. Invalid detail combines all faults on that rep with ` + `: `Too much knee bend` (sustained `≤ KNEE_INVALID`), `Rounded back` when `CURVE_SCORING_ENABLED` and absolute silhouette curve at depth confirms (`CURVE_SCORE_THRESHOLD = 0.3824`), and/or `Insufficient depth` (never confirmed `HIP_DEPTH`). Attempt state resets so faults never affect the next rep. Do not mix torso-too-forward into this pass. Process every video frame at the input FPS. On live webcam, analyze at `WEBCAM_PROCESS_FPS` (15) via `WebcamStream` / `open_webcam_robust`, mirror with `cv2.flip(frame, 1)`, hold the last annotated HUD between analysis ticks (display-only), and use the millisecond confirm thresholds.
38. **Front Raise Path Resolution**: In `dumbbell_front_raise.py`, use `__file__`-relative `MUSCLE_BUILDING_*` constants, `ensure_directories()`, `resolve_source()`, and `resolve_video_path()`. Do not hard-code absolute disk paths. Bare filenames resolve from `videos/muscle_building/test_videos/`. Integer CLI args open webcam indices. Live defaults write timestamped `webcam_YYYYMMDD_HHMMSS_processed.mp4` under `MUSCLE_BUILDING_PROCESSED_VIDEOS`.
39. **Front Raise View Detection and Switching**: Always pass `detect_view` through `StableViewTracker`. Use `VIEW_DETECT_VISIBILITY_THRESHOLD = 0.35`, `VIEW_LOCK_AFTER_FRAMES = 8`, and `VIEW_SWITCH_AFTER_FRAMES = 8`. Do not dispatch side/front scoring from the raw per-frame view. A confirmed opposite view becomes `pending_view`; commit it only at `UNARMED` / `DOWN`. Never switch an active `UP` repetition to the other scorer. Reacquire the anatomical side only at a safe boundary after a committed side-view switch.
40. **Front Raise Soft Position Gate / Occlusion**: For side, require the locked side's shoulder, elbow, wrist, hip, knee, and ankle to be currently visible above `VISIBILITY_THRESHOLD = 0.50`; for front, require both sides. Use `draw_position_gate_overlay` when the gate fails. Skeleton drawing uses current-frame raw MediaPipe XY and must not draw a full skeleton from currently occluded/unreliable landmarks. On skipped video frames, run the render-only detector on the current frame rather than reusing stale landmark coordinates.
41. **Front Raise Rep Initialization / First Rep**: Side and front use independent attempt state. Reps cycle **DOWN → UP → DOWN** and score on return to arms-down; EOF / quit while `UP` also scores the open attempt. Side can arm the first post-lock raise after `SIDE_POST_LOCK_DOWN_FRAMES = 2` arms-down observations; front can do the same after `FRONT_POST_LOCK_DOWN_FRAMES = 2`. These startup arming paths never score a rep by themselves. After a score, apply `POST_SCORE_COOLDOWN_FRAMES`; clear the previous last-rep HUD when a new `UP` begins.
42. **Front Raise Scoring**: **Side** height uses the latched `peak_raise >= RAISE_TOP` (**78°**); under-top is **Insufficient height** only. Side Invalid faults are confirmed over-raise (`OVER_RAISE = 110°`), bent elbows (`ELBOW_BENT_MAX = 157°` for 2 frames), and the single resolved torso fault from `resolve_torso_fault`; far-arm alternating is warn-only. **Front** height uses `min(peak_L, peak_R) >= FRONT_RAISE_TOP` (**80°**), over-raise uses `max(raise_L, raise_R) >= FRONT_OVER_RAISE` (**120°**) with confirms, bent elbows use `FRONT_ELBOW_BENT_MAX = 130°` for 3 confirmed frames while the minimum raise is at peak-gate height, arms flare uses the peak-gated `FRONT_WRIST_FLARE_MAX = 0.70`, and uneven arms use synchronized same-frame L/R raise gaps with `TOP_CONFIRM_FRAMES` rolling-window confirmation at `FRONT_UNEVEN_PEAK_GAP_MAX = 15°`. Arms flared has priority over Uneven arms. Front v1 has no torso scoring. Never mix 2D and 3D scoring angles, and never call the side scorer from the front branch or the front scorer from the side branch.
43. **Front Raise UI / Display Consistency**: Use the shared proportional `ui_card_scale` / `draw_angle_card` renderer for both webcam and video output. Keep angle information in fixed HUD cards rather than on joints: side shows Raise + Elbow angle; front shows all four L/R angle cards. The bottom status bar shows the last-rep reason in green for Valid and red for Invalid. Reuse the latest analyzed-frame skeleton color on skipped video frames so rendering does not flicker between analysis and display frames. Keep UI-only rendering changes separate from scoring/state logic.
44. **One-Arm Row Path Resolution**: In `dumbbell_one_arm_row.py`, use `__file__`-relative `MUSCLE_BUILDING_*` constants, `ensure_directories()`, and `resolve_video_path()`. Do not hard-code absolute disk paths. Bare filenames resolve from `videos/muscle_building/test_videos/`. Video-first: no webcam path in this script.
45. **One-Arm Row Scoring**: Side view only. Gate on torso pitch `0°–45°` before scoring. Cycle **DOWN → UP → DOWN** and score on return to hang (and EOF / quit while `UP`). Remember hang with `POST_SETUP_HANG_FRAMES = 2` even during hinge-setup settle; leave-hang (or mid-pull catch-up once `setup_ready`) while `UNARMED` can enter `UP` for the first pull (arming never scores alone). Discard ROM `< MIN_ELBOW_RANGE = 30°`. Valid when depth latches (`ELBOW_DEPTH = 95°` × `DEPTH_CONFIRM_FRAMES = 2`), hang recovers (`max_elbow ≥ 150°`), and UP-phase torso pitch range `< PITCH_SWING_MAX = 22°` (pitch min/max reset and seeded on DOWN→UP; do not accumulate pitch during DOWN). Invalid faults may include `Insufficient depth`, `Fully extend your arm`, `Keep your torso still`, `Elbow too high at the top` (upper-arm angle above the shoulder–hip line, median-3, `≥ ELBOW_OVERPULL_MAX_DEG = 25°` for 2 frames during `UP`), `Stay hinged` (smoothed torso pitch `> TORSO_PITCH_MAX = 45°` for `HINGE_LOST_CONFIRM_FRAMES = 2` during `UP`), `Pull the weight slowly` (155°→95° pull `< PULL_TIME_MIN_MS = 300` on the raw median-3 elbow angle; separate from lowering), and/or `Lower the weight slowly` (95°→155° lowering `< 300 ms` on the raw median-3 elbow angle with interpolated timestamps). Rounded-back silhouette (`curve_score` with working-arm cutout; fail-open on unknown) is logged as `curve_max` during `UP` but does not Invalid until `CURVE_SCORING_ENABLED` and a calibrated `CURVE_SCORE_THRESHOLD` (do not copy good-morning `0.3824` without row-specific separation). Draw skeleton for shoulder/elbow/wrist/hip only (no knee/ankle). Analyze video at `DEFAULT_PROCESS_FPS = 15`; writer keeps input FPS. Smooth elbow/pitch with jump-cap → median → EMA; do not import torso scorers from front raise or good morning.
46. **Generate-Plan Auth**: `POST /api/v1/generate-plan` must require a Bearer JWT resolved via `get_current_user`. Do not expose plan generation as a public unauthenticated route.
47. **Height/Weight Units**: Convert inbound height/weight to cm/kg before BMI calculation and Groq prompts. On `/api/users/me` and `/api/users/dashboard`, return height/weight in the user’s preferred units (`cm`/`in`, `kg`/`lbs`) so display values match `height_unit` / `weight_unit`.
48. **Generate-Plan Enum Strings**: Use the exact enum string values defined in `FitnessApp/models/users.py` for generate-plan form fields. Examples: `equipment` must be `None` (not `None (Bodyweight)`); `goal` must be one of `KEEP FIT`, `LOSE WEIGHT`, or `BUILD MUSCLE`; `physique` must not use Sedentary (that option was removed).