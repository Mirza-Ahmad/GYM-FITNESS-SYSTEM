from fastapi import APIRouter, Depends
from models.schemas import (
    UserResponseSchema,
    WorkoutPlanResponse,
    UserPlansResponse,
    display_height,
    display_weight,
)
from models.users import User
from auth.dependencies import get_current_user
from handlers.auth_handlers import (
    generate_plan_handler,
    complete_day_handler,
    list_plans_handler,
)
from handlers.physique_handlers import (
    classify_physique_composition_handler,
    download_physique_mesh_handler,
    # DISABLED: legacy MediaPipe classify-physique
    # classify_physique_handler,
    # get_physique_pose_guides,
)
from models.physique_schemas import (
    CompositionPhysiqueResponse,
    # PhysiqueClassifyResponse,  # DISABLED: legacy classify-physique
)
router = APIRouter(prefix="/api/users", tags=["Users"])
plan_router = APIRouter(prefix="/api/v1", tags=["Recommendations"])
@router.get("/me", response_model=UserResponseSchema, summary="Get current user profile")
def get_profile(current_user: User = Depends(get_current_user)):
    return UserResponseSchema.from_user(current_user)
@router.get("/dashboard", summary="Get user dashboard")
def get_dashboard(current_user: User = Depends(get_current_user)):
    profile_complete = current_user.age is not None and current_user.goal is not None
    return {
        "message": "Welcome back!",
        "profile_complete": profile_complete,
        "age": current_user.age,
        "goal": current_user.goal.value if current_user.goal else None,
        "physique": current_user.physique.value if current_user.physique else None,
        "body_focus": current_user.body_focus.value if current_user.body_focus else None,
        "fitness_level": (
            current_user.fitness_level.value if current_user.fitness_level else None
        ),
        "height": display_height(current_user.height_cm, current_user.height_unit),
        "height_unit": current_user.height_unit.value if current_user.height_unit else None,
        "current_weight": display_weight(
            current_user.current_weight_kg, current_user.current_weight_unit
        ),
        "current_weight_unit": (
            current_user.current_weight_unit.value
            if current_user.current_weight_unit
            else None
        ),
        "target_weight": display_weight(
            current_user.target_weight_kg, current_user.target_weight_unit
        ),
        "target_weight_unit": (
            current_user.target_weight_unit.value
            if current_user.target_weight_unit
            else None
        ),
        "profile_image": current_user.profile_image,
    }
plan_router.add_api_route(
    path="/generate-plan",
    endpoint=generate_plan_handler,
    methods=["POST"],
    summary="Generate workout plan",
    response_model=WorkoutPlanResponse,
)
plan_router.add_api_route(
    path="/complete-day",
    endpoint=complete_day_handler,
    methods=["POST"],
    summary="Mark a workout plan day as completed",
    response_model=WorkoutPlanResponse,
)
plan_router.add_api_route(
    path="/plans",
    endpoint=list_plans_handler,
    methods=["GET"],
    summary="List workout plans for the current user",
    response_model=UserPlansResponse,
)
# DISABLED: not part of HMR2 canonical_multiview composition product path
# plan_router.add_api_route(
#     path="/physique-pose-guides",
#     endpoint=get_physique_pose_guides,
#     methods=["GET"],
#     summary="Front and side pose guide avatar URLs",
# )
# plan_router.add_api_route(
#     path="/classify-physique",
#     endpoint=classify_physique_handler,
#     methods=["POST"],
#     summary="Classify physique from front and side images",
#     description=(
#         "Upload a front photo (arms slightly away from the torso) and a side photo "
#         "(arms held forward). Pose guide avatars: "
#         "/uploads/physique_guides/front_pose_guide.png and "
#         "/uploads/physique_guides/side_pose_guide.png "
#         "(also via GET /api/v1/physique-pose-guides). "
#         "Photos that fail main pose checks return 422 without a body-type category."
#     ),
#     response_model=PhysiqueClassifyResponse,
# )
# END DISABLED

plan_router.add_api_route(
    path="/classify-physique-composition",
    endpoint=classify_physique_composition_handler,
    methods=["POST"],
    summary="Classify physique via Path C girths + Navy BFP + composition tree",
    description=(
        "Upload front and side photos plus height, weight, gender, and age. "
        "Neck, waist, and hips come from Path C (canonical_multiview). "
        "Body fat % is estimated with the US Navy equation; body_type uses "
        "FFMI/FMI/WHtR only (no shoulder or chest proportion ratios). "
        "BMI class is reported separately from body_type."
    ),
    response_model=CompositionPhysiqueResponse,
)
plan_router.add_api_route(
    path="/physique-mesh/{mesh_id}/{mesh_folder_name}",
    endpoint=download_physique_mesh_handler,
    methods=["GET"],
    summary="Download Path C MeshLab OBJ (or mesh_measurements.zip)",
    description=(
        "Stream a whitelisted MeshLab asset from debug_viz/run_{mesh_id}/. "
        "Allowed mesh_folder_name values: 07_final_mesh_scaled.obj, "
        "08c_measure_loops_scaled.obj, 08b_plane_loops_scaled.obj, "
        "10_lengths_joints.obj, mesh_measurements.zip. "
        "Use mesh_images.mesh_id and mesh_images.mesh_folder_name from "
        "POST /classify-physique-composition with include_debug=true."
    ),
)