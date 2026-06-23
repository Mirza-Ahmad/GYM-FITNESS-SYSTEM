# TRU Motion Project

Welcome to the **TRU Motion Project** documentation. This document provides an overview of the system's architecture, dependencies, commands, coding style, implementation status, and critical guidelines for development.
---
## (1) Project Context
The **TRU Motion Project** is a fitness tracking and posture analysis ecosystem designed to help users log their health metrics and receive real-time, high-precision form feedback on physical exercises, specifically squats.
The project is split into two primary components:
1. **`FitnessApp`**: A backend server built with FastAPI that manages user registration, authentication, database persistence, and profile information.
2. **`squat_analyzer_prototype.py`**: A computer vision engine utilizing **MediaPipe Pose Landmarker** and **OpenCV** to track, count, and analyze squats from static images, video files, or a live webcam stream. It identifies form errors (e.g., heels lifting, excessive torso lean) and evaluates depth.
---
## (2) Project Architecture
The directory structure and core modules are organized as follows:
```text
d:/TRU Motion Project/
├── squat_analyzer_prototype.py   # Core squat tracking and visual analysis engine
├── pose_landmarker_full.task     # Pre-trained MediaPipe Pose Landmarker model
└── FitnessApp/                   # FastAPI Backend
    ├── main.py                   # Application entry point, configures exception handlers & routes
    ├── config.py                 # Settings management using Pydantic Settings (loads from .env)
    ├── .env                      # Environment variables for database, mail, secret keys
    ├── models/
    │   ├── database.py           # SQLAlchemy setup and session dependency (get_db)
    │   ├── users.py              # User SQLAlchemy model and enums (Gender, Goals, Focus, units)
    │   └── schemas.py            # Pydantic schemas (UserRegister, UserLogin, Token, UserResponse)
    ├── routes/
    │   ├── auth_routes.py        # Authentication routes (/api/auth/register, /api/auth/login)
    │   └── user_routes.py        # User profile and dashboard routes (/api/users/me, /api/users/dashboard)
    ├── handlers/
    │   └── auth_handlers.py      # Route logic handlers for registration and login
    ├── services/
    │   └── user_service.py       # Password hashing, JWT token handling, database operations
    ├── utils/
    │   ├── file_handler.py       # Handles saving uploaded files (profile images) safely
    │   └── email_sender.py       # Configures fastapi-mail for background onboarding emails
    ├── middleware/
    │   └── cors_middleware.py    # Configures cross-origin resource sharing
    └── exceptions/
        └── handler.py            # Formats validation, database, and generic HTTP exceptions
```

### Module Breakdown

*   **`main.py`**: Mounts static directories (e.g. uploads), handles CORS setup, binds the SQLAlchemy database engine to generate tables, and hooks up validation, database, and generic error handlers.
*   **`squat_analyzer_prototype.py`**:
    *   **Math Helpers**: Computes angles at joints (`angle_at_vertex`), vertical deviations (`angle_from_vertical_3d`), and heel elevation ratios (`heel_rise_signal`, `heel_flatness_signal`).
    *   **Heuristic Calibration**: Employs a depth-aware variable threshold (`heel_drop_threshold_for_knee`) to prevent ankle dorsiflexion from being incorrectly flagged as a heel lift.
    *   **`WebcamStream`**: Implements a threaded reader to run camera frame grabs asynchronously, eliminating OpenCV processing lag.
    *   **`SquatTracker`**: Coordinates state transitions (standing vs. squatting), evaluates rep quality metrics, and counts valid repetitions.

---

## (3) Code Style

To keep the codebase maintainable and uniform, follow these styling patterns:
*   **Modular Architecture**: Route configurations are decoupled from controller/handler functions (`handlers/`) and business-logic operations (`services/`).
*   **Data Validation & Typing**:
    *   Leverage Pydantic models for incoming request bodies and query parameters.
    *   Enforce type hints throughout all function definitions and return statements.
*   **Exception Handlers**: Never return raw Python tracebacks. Standardize user-facing API responses with clean JSON structures on exceptions (e.g., status, code, custom messages, list of errors).
*   **Config Isolation**: Manage credentials and server ports exclusively through Pydantic settings. Avoid hardcoding database URLs or secret keys.
---
## (4) Preferred Libraries
The workspace utilizes the following key libraries:
*   **FastAPI**: Core framework for building APIs with speed and standard-compliant OpenAPI documentation.
*   **SQLAlchemy**: Object-Relational Mapping (ORM) library for schema design and query abstraction.
*   **Pydantic / Pydantic Settings**: Data parsing, structural validation, and system environment variables binding.
*   **OpenCV (`opencv-python`)**: Underpins all video capturing, frame manipulation, threshold drawings, and skeleton overlay displays.
*   **MediaPipe**: Provides the machine-learning pipeline for 33-point body skeleton landmark extraction.
*   **Numpy**: Handles vector math operations, distance measurements, and angle calculations.
*   **Pillow (`PIL`)**: Supports reading and loading multi-format images (e.g., WEBP, AVIF) before passing them to OpenCV.
*   **FastAPI-Mail**: Asynchronous email delivery integration.
---
## (5) Commands
### 1. Installation
Install project dependencies from the requirements file inside the `FitnessApp` directory:
```bash
pip install -r FitnessApp/requirements.txt
```
### 2. Run Backend Application
Navigate to the `FitnessApp` directory and launch the development server using Uvicorn:
```bash
uvicorn main:app --reload
```
### 3. Run Squat Analyzer Prototype
Launch the squat tracker engine directly using python:
```bash
python squat_analyzer_prototype.py
```
---
## (6) Implemented and Status (Stub)
The progress and current status of system features are summarized below:
-   [x] **Database & ORM Integration**: SQLite database connection and user schema definitions.
-   [x] **User Registration & Hashed Login**: Pydantic input checking, password strength warnings, and JWT creation.
-   [x] **Profile Picture Storage**: Local file system upload and directory isolation.
-   [x] **Background Email System**: Automated welcome emails sent via background tasks.
-   [x] **Skeleton Detection Engine**: High-fidelity MediaPipe vision pipeline setup.
-   [x] **State-Machine Repetition Counter**: Debounced threshold-driven counting of reps.
-   [x] **Custom Heel-Lift Metrics**: Calibration logic with depth-aware threshold mappings.
-   [x] **Crossover & View Alignment Checks**: Frontal view angle warning and toe location correction.
-   [ ] **Bodyweight Squat Heel-Lift Refinements**: Further improvements are necessary for the heel-lift detection algorithm to enhance accuracy at varying depths. *(Pending)*
-   [ ] **Bicep Curl Exercise Analysis**: Computer vision feedback and repetition counting for bicep curls. *(Pending)*
---
## (7) Critical Rules
Developers must strictly adhere to the following rules during modification and extension of this repository:
1.  **Dorsiflexion vs. Heel Lift**: Do not use a flat/constant threshold to detect heel rises during squatting. Always calculate the allowed heel-drop dynamically using `heel_drop_threshold_for_knee` as it scales with knee flexion.
2.  **Threaded Webcam Processing**: Never capture webcam feeds directly inside the main UI/processing loop. Always use `WebcamStream` or another threaded framework to prevent OpenCV buffering delay.
3.  **Coordinate Consistency**:
    *   Use **world coordinates** (metric 3D) for physical/biomechanical metrics (e.g., joint angles, heel-ankle drops).
    *   Use **image coordinates** (normalized 2D) solely for skeleton rendering and visual layouts.
4.  **Database Connection Management**: Use the database dependency generator `get_db` to ensure that connections are automatically closed and cleaned up in routers.
5.  **Standardized Response Envelopes**: All custom handler responses must return JSONs matching the unified status keys (`status`, `code`, `message`, `errors`).