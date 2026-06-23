from pydantic import BaseModel, EmailStr, field_validator, ConfigDict
from typing import Optional
from datetime import datetime, date
import re
from .users import GenderEnum, GoalEnum, FitnessLevelEnum, FocusEnum, WeightUnit, HeightUnit
# Password Strength Check
def check_password_strength(password: str) -> str:
    """Returns password strength level"""
    has_upper   = bool(re.search(r'[A-Z]', password))
    has_lower   = bool(re.search(r'[a-z]', password))
    has_number  = bool(re.search(r'[0-9]', password))
    has_special = bool(re.search(r'[!@#$%^&*(),.?":{}|<>]', password))
    has_length  = len(password) >= 8
    score = sum([has_upper, has_lower, has_number, has_special, has_length])
    if score == 5:
        return "strong"
    elif score >= 3:
        return "medium"
    else:
        return "weak"
# Password Validator
def validate_strong_password(password: str) -> str:
    errors = []
    if len(password) < 8:
        errors.append("Password must be at least 8 characters")
    if not re.search(r'[A-Z]', password):
        errors.append("Password must contain at least one uppercase letter")
    if not re.search(r'[a-z]', password):
        errors.append("Password must contain at least one lowercase letter")
    if not re.search(r'[0-9]', password):
        errors.append("Password must contain at least one number")
    if not re.search(r'[!@#$%^&*(),.?":{}|<>]', password):
        errors.append("Password must contain at least one special character (!@#$%^&*)")
    if errors:
        raise ValueError(" | ".join(errors))
    return password

class UserRegisterSchema(BaseModel):
    email               : EmailStr
    password            : str
    gender              : GenderEnum
    goal                : GoalEnum
    fitness_level       : FitnessLevelEnum
    focus               : FocusEnum
    date_of_birth       : date
    current_weight      : float
    current_weight_unit : WeightUnit = WeightUnit.kg
    target_weight       : float
    target_weight_unit  : WeightUnit = WeightUnit.kg
    height              : float
    height_unit         : HeightUnit = HeightUnit.cm
    # Password Validator
    @field_validator("password")
    @classmethod
    def validate_password(cls, v):
        # Check if empty
        if not v or not v.strip():
            raise ValueError("Password is required")
        return validate_strong_password(v)
    # Date of Birth Validator
    @field_validator("date_of_birth")
    @classmethod
    def validate_date_of_birth(cls, v):
        today = date.today()
        if v >= today:
            raise ValueError("Date of birth cannot be in the future")
        age = today.year - v.year - (
            (today.month, today.day) < (v.month, v.day)
        )
        if age < 10:
            raise ValueError("User must be at least 10 years old")
        if age > 100:
            raise ValueError("Please enter a valid date of birth")
        return v
    # Email Validator
    @field_validator("email")
    @classmethod
    def validate_email(cls, v):
        # Check if empty
        if not v or not v.strip():
            raise ValueError("Email is required")
        # Check @ symbol
        if "@" not in v:
            raise ValueError("Email must contain @ symbol")
        # Check proper format
        email_regex = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        if not re.match(email_regex, v):
            raise ValueError("Please enter a valid email address")
        # Check no numbers only before @
        local_part = v.split("@")[0]
        if local_part.isdigit():
            raise ValueError("Email cannot have only numbers before @")
        return v.lower()
    
class UserLoginSchema(BaseModel):
    email    : EmailStr
    password : str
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

class UserResponseSchema(BaseModel):
    id                  : int
    email               : str
    gender              : GenderEnum
    goal                : GoalEnum
    fitness_level       : FitnessLevelEnum
    focus               : FocusEnum
    date_of_birth       : date
    current_weight      : float
    current_weight_unit : WeightUnit
    target_weight       : float
    target_weight_unit  : WeightUnit
    height              : float
    height_unit         : HeightUnit
    profile_image       : Optional[str] = None
    is_active           : bool
    created_at          : datetime
    model_config = ConfigDict(from_attributes=True)

class TokenSchema(BaseModel):
    access_token     : str
    token_type       : str = "bearer"
    user             : UserResponseSchema