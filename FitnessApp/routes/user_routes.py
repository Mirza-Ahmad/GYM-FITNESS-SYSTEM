from fastapi import APIRouter, Depends
from typing import Any, Dict, List
from models.schemas import UserResponseSchema, display_height, display_weight
from models.users import User
from auth.dependencies import get_current_user
from handlers.auth_handlers import generate_plan_handler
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
        "height": display_height(current_user.height_cm, current_user.height_unit),
        "height_unit": current_user.height_unit.value if current_user.height_unit else None,
        "weight": display_weight(current_user.weight_kg, current_user.weight_unit),
        "weight_unit": current_user.weight_unit.value if current_user.weight_unit else None,
        "profile_image": current_user.profile_image,
    }
plan_router.add_api_route(
    path="/generate-plan",
    endpoint=generate_plan_handler,
    methods=["POST"],
    summary="Generate workout plan",
    response_model=List[Dict[str, Any]],
)