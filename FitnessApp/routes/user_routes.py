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
