from pydantic import BaseModel, EmailStr, field_validator, model_validator, Field, ConfigDict
from typing import Optional, Any, List, Dict
from datetime import datetime
import re
from .users import (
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
HEIGHT_CM_MIN = 120.0
HEIGHT_CM_MAX = 250.0
WEIGHT_KG_MIN = 30.0
WEIGHT_KG_MAX = 200.0
INCH_TO_CM = 2.54
LBS_TO_KG = 2.20462
def display_height(
    height_cm: Optional[float], height_unit: Optional[HeightUnit]
) -> Optional[float]:
    if height_cm is None:
        return None
    if height_unit == HeightUnit.inch:
        return round(height_cm / INCH_TO_CM, 2)
    return round(height_cm, 2)

def display_weight(
    weight_kg: Optional[float], weight_unit: Optional[WeightUnit]
) -> Optional[float]:
    if weight_kg is None:
        return None
    if weight_unit == WeightUnit.lbs:
        return round(weight_kg * LBS_TO_KG, 2)
    return round(weight_kg, 2)

def check_password_strength(password: str) -> str:
    """Returns password strength level"""
    has_upper = bool(re.search(r"[A-Z]", password))
    has_lower = bool(re.search(r"[a-z]", password))
    has_number = bool(re.search(r"[0-9]", password))
    has_special = bool(re.search(r'[!@#$%^&*(),.?":{}|<>]', password))
    has_length = len(password) >= 8
    score = sum([has_upper, has_lower, has_number, has_special, has_length])
    if score == 5:
        return "strong"
    elif score >= 3:
        return "medium"
    else:
        return "weak"

def validate_strong_password(password: str) -> str:
    errors = []
    if len(password) < 8:
        errors.append("Password must be at least 8 characters")
    if not re.search(r"[A-Z]", password):
        errors.append("Password must contain at least one uppercase letter")
    if not re.search(r"[a-z]", password):
        errors.append("Password must contain at least one lowercase letter")
    if not re.search(r"[0-9]", password):
        errors.append("Password must contain at least one number")
    if not re.search(r'[!@#$%^&*(),.?":{}|<>]', password):
        errors.append(
            "Password must contain at least one special character (!@#$%^&*)"
        )
    if errors:
        raise ValueError(" | ".join(errors))
    return password

class UserRegisterSchema(BaseModel):
    email: EmailStr
    password: str
    @field_validator("password")
    @classmethod
    def validate_password(cls, v):
        if not v or not v.strip():
            raise ValueError("Password is required")
        return validate_strong_password(v)
    @field_validator("email")
    @classmethod
    def validate_email(cls, v):
        if not v or not v.strip():
            raise ValueError("Email is required")
        if "@" not in v:
            raise ValueError("Email must contain @ symbol")
        email_regex = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
        if not re.match(email_regex, v):
            raise ValueError("Please enter a valid email address")
        local_part = v.split("@")[0]
        if local_part.isdigit():
            raise ValueError("Email cannot have only numbers before @")
        return v.lower()


class UserLoginSchema(BaseModel):
    email: EmailStr
    password: str

    @field_validator("email")
    @classmethod
    def validate_email(cls, v):
        if not v or not v.strip():
            raise ValueError("Email is required")
        return v.lower()

    @field_validator("password")
    @classmethod
    def validate_password(cls, v):
        if not v or not v.strip():
            raise ValueError("Password is required")
        return v


class AuthUserResponseSchema(BaseModel):
    email: str
    is_active: bool
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)

def _to_weight_kg(weight: float, weight_unit: WeightUnit) -> float:
    if weight_unit == WeightUnit.lbs:
        return weight / LBS_TO_KG
    return weight

class WorkoutRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: int = Field(..., ge=14, le=80)
    gender: Gender
    height: float
    height_unit: HeightUnit
    current_weight: float
    current_weight_unit: WeightUnit
    target_weight: float
    target_weight_unit: WeightUnit
    fitness_level: FitnessLevel
    physique: CurrentPhysique
    goal: PrimaryGoal
    body_focus: TargetBodyFocus
    days_per_week: int = Field(..., ge=1, le=7)
    equipment: EquipmentAccess
    injury: InjuryFilter = InjuryFilter.NONE
    height_cm: Optional[float] = None
    current_weight_kg: Optional[float] = None
    target_weight_kg: Optional[float] = None

    @model_validator(mode="after")
    def convert_and_validate_measurements(self):
        if self.height_unit == HeightUnit.inch:
            height_cm = self.height * INCH_TO_CM
        else:
            height_cm = self.height

        current_weight_kg = _to_weight_kg(self.current_weight, self.current_weight_unit)
        target_weight_kg = _to_weight_kg(self.target_weight, self.target_weight_unit)

        if not (HEIGHT_CM_MIN <= height_cm <= HEIGHT_CM_MAX):
            raise ValueError(
                f"Height must be between {HEIGHT_CM_MIN} and {HEIGHT_CM_MAX} cm "
                f"(or equivalent in inches) after conversion"
            )
        if not (WEIGHT_KG_MIN <= current_weight_kg <= WEIGHT_KG_MAX):
            raise ValueError(
                f"Current weight must be between {WEIGHT_KG_MIN} and {WEIGHT_KG_MAX} kg "
                f"(or equivalent in lbs) after conversion"
            )
        if not (WEIGHT_KG_MIN <= target_weight_kg <= WEIGHT_KG_MAX):
            raise ValueError(
                f"Target weight must be between {WEIGHT_KG_MIN} and {WEIGHT_KG_MAX} kg "
                f"(or equivalent in lbs) after conversion"
            )
        self.height_cm = round(height_cm, 2)
        self.current_weight_kg = round(current_weight_kg, 2)
        self.target_weight_kg = round(target_weight_kg, 2)
        return self

    @property
    def bmi(self) -> float:
        return round(
            self.current_weight_kg / ((self.height_cm / 100.0) ** 2), 1
        )

    @property
    def total_days(self) -> int:
        match = re.search(r"\d+", self.timeline.value)
        return int(match.group()) if match else 30

class UserResponseSchema(BaseModel):
    email: str
    is_active: bool
    created_at: datetime
    profile_image: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[Gender] = None
    height: Optional[float] = None
    height_unit: Optional[HeightUnit] = None
    current_weight: Optional[float] = None
    current_weight_unit: Optional[WeightUnit] = None
    target_weight: Optional[float] = None
    target_weight_unit: Optional[WeightUnit] = None
    fitness_level: Optional[FitnessLevel] = None
    physique: Optional[CurrentPhysique] = None
    goal: Optional[PrimaryGoal] = None
    body_focus: Optional[TargetBodyFocus] = None
    days_per_week: Optional[int] = None
    equipment: Optional[EquipmentAccess] = None
    injuries: Optional[str] = None
    model_config = ConfigDict(from_attributes=True)

    @classmethod
    def from_user(cls, user) -> "UserResponseSchema":
        return cls(
            email=user.email,
            is_active=user.is_active,
            created_at=user.created_at,
            profile_image=user.profile_image,
            age=user.age,
            gender=user.gender,
            height=display_height(user.height_cm, user.height_unit),
            height_unit=user.height_unit,
            current_weight=display_weight(
                user.current_weight_kg, user.current_weight_unit
            ),
            current_weight_unit=user.current_weight_unit,
            target_weight=display_weight(
                user.target_weight_kg, user.target_weight_unit
            ),
            target_weight_unit=user.target_weight_unit,
            fitness_level=user.fitness_level,
            physique=user.physique,
            goal=user.goal,
            timeline=user.timeline,
            body_focus=user.body_focus,
            days_per_week=user.days_per_week,
            equipment=user.equipment,
            injuries=user.injuries,
        )

class TokenSchema(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: AuthUserResponseSchema

class CompleteDayRequest(BaseModel):
    plan_id: int
    completed_day: int

class WorkoutPlanResponse(BaseModel):
    status: bool
    message: str
    code: int
    program_summary: Dict[str, Any]
    schedule: List[Dict[str, Any]]

class UserPlansResponse(BaseModel):
    status: bool
    message: str
    code: int
    plans: List[Dict[str, Any]]