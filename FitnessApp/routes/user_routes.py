from fastapi import APIRouter, Depends
from datetime import date
from models.schemas import UserResponseSchema
from models.users import User
from auth.dependencies import get_current_user
router = APIRouter(prefix = "/api/users", tags=["Users"])
@router.get("/me", response_model = UserResponseSchema, summary = "Get current user profile")
def get_profile(current_user : User = Depends(get_current_user)):
    return current_user
@router.get("/dashboard", summary = "Get user dashboard")
def get_dashboard(current_user : User = Depends(get_current_user)):
 today         = date.today()
 dob           = current_user.date_of_birth
 age           = today.year - dob.year
 if (today.month, today.day) < (dob.month, dob.day):
     age -= 1
 return {"message": "Welcome back!", "age":  age, "goal": current_user.goal, "fitness_level": current_user.fitness_level, "focus": current_user.focus,"current_weight": current_user.current_weight,"target_weight": current_user.target_weight}