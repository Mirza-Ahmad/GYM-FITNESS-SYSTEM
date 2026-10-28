from fastapi import Depends, UploadFile, File, Form, BackgroundTasks, HTTPException, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from pydantic import ValidationError
from typing import Optional
from models.database import get_db
from models.schemas import (
    UserRegisterSchema,
    UserLoginSchema,
    TokenSchema,
    AuthUserResponseSchema,
    WorkoutRequest,
    CompleteDayRequest,
    check_password_strength,
)
from models.users import (
    User,
    Gender,
    CurrentPhysique,
    PrimaryGoal,
    TargetBodyFocus,
    EquipmentAccess,
    InjuryFilter,
    HeightUnit,
    WeightUnit,
    FitnessLevel,
)
from services.user_service import UserService, RecommendationService
from utils.file_handler import save_upload_file
from utils.email_sender import send_welcome_email_background
from auth.dependencies import get_current_user
from exceptions.handler import AppBaseException

_recommendation_service = RecommendationService()


async def register_handler(
    background_tasks: BackgroundTasks,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    try:
        data = UserRegisterSchema(
            email=email,
            password=password,
        )
    except ValidationError as e:
        errors = []
        for err in e.errors():
            field = err["loc"][-1] if err["loc"] else "unknown"
            message = err["msg"].replace("Value error, ", "")
            errors.append({
                "field": str(field),
                "message": message
            })
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "status": "error",
                "code": 422,
                "message": "Validation failed",
                "errors": errors
            }
        )
    user = await UserService.register(data, db)
    send_welcome_email_background(
        background_tasks,
        email=user.email,
    )
    strength = check_password_strength(password)
    return {
        "status": "success",
        "code": 200,
        "message": "Registration successful",
        "password_strength": strength,
        "user": AuthUserResponseSchema.model_validate(user)
    }


def login_handler(data: UserLoginSchema, db: Session = Depends(get_db)) -> TokenSchema:
    try:
        result = UserService.login(
            email=data.email,
            password=data.password,
            db=db
        )
    except ValidationError as e:
        errors = []
        for err in e.errors():
            field = err["loc"][-1] if err["loc"] else "unknown"
            message = err["msg"].replace("Value error, ", "")
            errors.append({
                "field": str(field),
                "message": message
            })
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "status": "error",
                "code": 422,
                "message": "Validation failed",
                "errors": errors
            }
        )
    return TokenSchema(
        access_token=result["access_token"],
        token_type="bearer",
        user=AuthUserResponseSchema.model_validate(result["user"])
    )


async def generate_plan_handler(
    age: int = Form(...),
    gender: Gender = Form(...),
    height: float = Form(...),
    height_unit: HeightUnit = Form(...),
    current_weight: float = Form(...),
    current_weight_unit: WeightUnit = Form(...),
    target_weight: float = Form(...),
    target_weight_unit: WeightUnit = Form(...),
    fitness_level: FitnessLevel = Form(...),
    physique: CurrentPhysique = Form(...),
    goal: PrimaryGoal = Form(...),
    body_focus: TargetBodyFocus = Form(...),
    days_per_week: int = Form(...),
    equipment: EquipmentAccess = Form(...),
    injury: InjuryFilter = Form(InjuryFilter.NONE),
    profile_image: Optional[UploadFile] = File(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        data = WorkoutRequest(
            age=age,
            gender=gender,
            height=height,
            height_unit=height_unit,
            current_weight=current_weight,
            current_weight_unit=current_weight_unit,
            target_weight=target_weight,
            target_weight_unit=target_weight_unit,
            fitness_level=fitness_level,
            physique=physique,
            goal=goal,
            body_focus=body_focus,
            days_per_week=days_per_week,
            equipment=equipment,
            injury=injury,
        )
    except ValidationError as e:
        errors = []
        for err in e.errors():
            field = err["loc"][-1] if err["loc"] else "unknown"
            message = err["msg"].replace("Value error, ", "")
            errors.append({
                "field": str(field),
                "message": message
            })
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "status": False,
                "code": 422,
                "message": "Validation failed",
                "errors": errors
            }
        )

    if profile_image and profile_image.filename:
        image_path = await save_upload_file(profile_image)
    else:
        image_path = None

    UserService.update_profile_from_workout_request(
        current_user, data, db, image_path
    )
    try:
        plan = await _recommendation_service.generate_workout_plan(data)
        saved = UserService.save_workout_plan(current_user, plan, db)
        program_summary = {
            **plan["program_summary"],
            "plan_id": saved.id,
        }
        return {
            "status": True,
            "message": "Plan generated successfully",
            "code": 200,
            "program_summary": program_summary,
            "schedule": plan["schedule"],
        }
    except AppBaseException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "status": False,
                "message": exc.message,
                "code": exc.status_code,
            },
        )


async def complete_day_handler(
    data: CompleteDayRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    plan = UserService.mark_day_completed(
        current_user, data.plan_id, data.completed_day, db
    )
    return {
        "status": True,
        "message": "Day marked as completed successfully",
        "code": 200,
        "program_summary": plan["program_summary"],
        "schedule": plan["schedule"],
    }


def list_plans_handler(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    plans = UserService.list_user_workout_plans(current_user, db)
    return {
        "status": True,
        "message": "Plans fetched successfully",
        "code": 200,
        "plans": plans,
    }
