from fastapi import Depends, UploadFile, File, Form, BackgroundTasks, HTTPException, status
from sqlalchemy.orm import Session
from datetime import date
from pydantic import ValidationError       
from typing import Optional       
from models.database import get_db
from models.schemas import (
    UserRegisterSchema,
    UserLoginSchema,
    TokenSchema,
    UserResponseSchema,
    check_password_strength
)
from models.users import (
    GenderEnum,
    GoalEnum,
    FitnessLevelEnum,
    FocusEnum,
    WeightUnit,
    HeightUnit
)
from services.user_service import UserService
from utils.file_handler import save_upload_file
from utils.email_sender import send_welcome_email_background
# Register Handler
async def register_handler(
    background_tasks    : BackgroundTasks,
    email               : str              = Form(...),
    password            : str              = Form(...),
    gender              : GenderEnum       = Form(...),
    goal                : GoalEnum         = Form(...),
    fitness_level       : FitnessLevelEnum = Form(...),
    focus               : FocusEnum        = Form(...),
    date_of_birth       : date             = Form(...),
    current_weight      : float            = Form(...),
    current_weight_unit : WeightUnit       = Form(WeightUnit.kg),
    target_weight       : float            = Form(...),
    target_weight_unit  : WeightUnit       = Form(WeightUnit.kg),
    height              : float            = Form(...),
    height_unit         : HeightUnit       = Form(HeightUnit.cm),
    profile_image       : Optional[UploadFile] = File(None),
    db                  : Session          = Depends(get_db),
): 
    # Step 1: Build schema + catch validation errors 
    try:
        data = UserRegisterSchema(
            email               = email,
            password            = password,
            gender              = gender,
            goal                = goal,
            fitness_level       = fitness_level,
            focus               = focus,
            date_of_birth       = date_of_birth,
            current_weight      = current_weight,
            current_weight_unit = current_weight_unit,
            target_weight       = target_weight,
            target_weight_unit  = target_weight_unit,
            height              = height,
            height_unit         = height_unit,
        )
        # Step 2: Save profile image
        if profile_image and profile_image.filename: 
         image_path = await save_upload_file(profile_image)
        else: 
         image_path = None
    # Catch Pydantic ValidationError here
    except ValidationError as e:
        errors = []
        for err in e.errors():
            field   = err["loc"][-1] if err["loc"] else "unknown"
            message = err["msg"].replace("Value error, ", "")
            errors.append({
                "field"   : str(field),
                "message" : message
            })
        # Raise clean HTTP exception
        raise HTTPException(
            status_code = status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail      = {
                "status"  : "error",
                "code"    : 422,
                "message" : "Validation failed",
                "errors"  : errors
            }
        )
    # Step 3: Register user
    user = await UserService.register(data, db, image_path)
    # Step 4: Send welcome email in background
    send_welcome_email_background(
        background_tasks,
        email = user.email,
    )
    # Step 5: Check password strength
    strength = check_password_strength(password)
    # Step 6: Return response
    return {
        "status"           : "success",
        "code"             :  200,
        "message"          : "Registration successful",
        "password_strength": strength,
        "user"             : UserResponseSchema.model_validate(user)
    }
# Login Handler
def login_handler(data : UserLoginSchema, db: Session = Depends(get_db)) -> TokenSchema:
    # Catch Pydantic ValidationError
    try:
        result = UserService.login(
            email    = data.email,
            password = data.password,
            db       = db
        )
    except ValidationError as e:
        errors = []
        for err in e.errors():
            field   = err["loc"][-1] if err["loc"] else "unknown"
            message = err["msg"].replace("Value error, ", "")
            errors.append({
                "field"   : str(field),
                "message" : message
            })
        raise HTTPException(
            status_code = status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail      = {
                "status"  : "error",
                "code"    : 422,
                "message" : "Validation failed",
                "errors"  : errors
            }
        )
    return TokenSchema(
        access_token      = result["access_token"],
        token_type        = "bearer",
        user              = UserResponseSchema.model_validate(result["user"])
    )