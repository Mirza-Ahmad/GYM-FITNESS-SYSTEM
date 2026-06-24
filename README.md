# TRU Motion Project

Welcome to the **TRU Motion Project** documentation. This document provides an overview of the system's architecture, dependencies, commands, coding style, implementation status, and critical guidelines for development.

---

## (1) Project Context

The **TRU Motion Project** is a fitness tracking and posture analysis ecosystem designed to help users log their health metrics and receive real-time, high-precision form feedback on physical exercises.

The project is organized into three primary components:

1. **`FitnessApp`**: A backend server built with FastAPI that manages user registration, authentication, database persistence, and profile information.
2. **`exercise_scripts/weight_loss/`**: Computer vision engines for weight-loss-focused exercises (e.g., squat analysis) utilizing **MediaPipe Pose Landmarker** and **OpenCV**. Tracks, counts, and analyzes exercise form from static images, video files, or a live webcam stream.
3. **`exercise_scripts/muscle_building/`**: Computer vision engines for muscle-building exercises (e.g., bicep curl analysis). Provides real-time posture feedback, elbow drift detection, and spine alignment checks.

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
│   │   └── bicep_curl.py              # Bicep curl form checker & rep analyzer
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
- **Math Helpers**: Computes elbow angles (`angle_between_three_points`), spine lean (`spine_lean_angle`), and signed elbow-to-torso drift ratios (`signed_elbow_position`).
- **Elbow Drift Classification**: Detects elbow drift using z-depth from MediaPipe (`classify_drift_direction_by_z`) to determine forward/backward movement without relying on camera-facing left/right.
- **Spine Alignment Check**: Flags upright vs. leaning posture using the torso-to-vertical angle.
- **Visual Overlay (`draw_result`)**: Annotates the frame with colored skeleton bones, joint circles, and a floating HUD displaying form feedback per side.
- **Auto Model Download**: Automatically downloads `pose_landmarker_full.task` if not present in `exercise_scripts/models/`.
- **Entry Point (`main`)**: Accepts an image path as CLI argument, runs both left and right side analysis, and saves an annotated output image to `exercise_scripts/images/muscle_building/processed_images/`.

#### exercise_scripts/weight_loss/squat_analyzer.py
- **Math Helpers**: Computes angles at joints (`angle_at_vertex`), vertical deviations (`angle_from_vertical_3d`), and heel elevation ratios (`heel_rise_signal`, `heel_flatness_signal`).
- **Heuristic Calibration**: Employs a depth-aware variable threshold (`heel_drop_threshold_for_knee`) to prevent ankle dorsiflexion from being incorrectly flagged as a heel lift.
- **`WebcamStream`**: Implements a threaded reader to run camera frame grabs asynchronously, eliminating OpenCV processing lag.
- **`SquatTracker`**: Coordinates state transitions (standing vs. squatting), evaluates rep quality metrics, and counts valid repetitions.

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

### 3. Run Bicep Curl Analyzer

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

### 4. Run Squat Analyzer

Launch the squat tracker engine for weight-loss exercise analysis:

```bash
python exercise_scripts/weight_loss/squat_analyzer.py
```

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
- [ ] **Bodyweight Squat Heel-Lift Refinements**: Further improvements necessary for the heel-lift detection algorithm to enhance accuracy at varying depths. *(Pending)*
- [ ] **Bicep Curl Webcam / Video Mode**: Live webcam or video file support for the bicep curl analyzer. *(Pending)*
- [ ] **Rep Counting for Bicep Curl**: Automated repetition counting integrated into the bicep curl engine. *(Pending)*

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
6. **Z-Depth for Elbow Drift**: In the bicep curl analyzer, always use MediaPipe z-depth to determine forward/backward elbow drift. Do not rely on camera-facing left/right geometry, as it is unreliable across different camera angles.
7. **Exercise Script Placement**: New exercise scripts must be placed under the appropriate category subdirectory inside `exercise_scripts/` (`muscle_building/` or `weight_loss/`). Do not place analyzer scripts in the project root.