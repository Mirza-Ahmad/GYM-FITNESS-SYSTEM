from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, Enum as SAEnum, Text
from sqlalchemy.sql import func
from .database import Base
import enum


class Gender(str, enum.Enum):
    MALE = "Male"
    FEMALE = "Female"
    OTHER = "Other"


class CurrentPhysique(str, enum.Enum):
    SEDENTARY = "Sedentary / Beginner (Little to no activity)"
    SLIGHTLY_OVERWEIGHT = "Slightly Overweight / Soft Physique"
    ATHLETIC_LEAN = "Lean / Athletic Build"
    SKINNY = "Skinny / Low Muscle Mass"
    OBESE = "Higher Body Fat / Joint Sensitive"


class PrimaryGoal(str, enum.Enum):
    FAT_LOSS = "Fat Loss & Calorie Burn"
    MUSCLE_GAIN = "Muscle Building & Hypertrophy"
    RECOMPOSITION = "Body Recomposition"
    ENDURANCE = "Stamina & Conditioning"
    MOBILITY_HEALTH = "Mobility & Posture"


class TargetTimeline(str, enum.Enum):
    DAYS_7 = "7 Days"
    DAYS_15 = "15 Days"
    DAYS_30 = "30 Days"
    DAYS_60 = "60 Days"
    DAYS_90 = "90 Days"


class TargetBodyFocus(str, enum.Enum):
    FULL_BODY = "Full Body (Balanced upper, lower, and core targeting)"
    UPPER_BODY = (
        "Upper Body Focus (Chest, Lats, Shoulders, Biceps, Triceps, Upper Back)"
    )
    LOWER_BODY = "Lower Body Focus (Quads, Glutes, Hamstrings, Calves)"
    PUSH_PULL_LEGS = "Push / Pull / Legs Split"
    CORE_MOBILITY = "Core & Mobility Focus (Abs, Obliques, Spinal Mobility)"


class EquipmentAccess(str, enum.Enum):
    BODYWEIGHT = "None (Bodyweight)"
    DUMBBELLS = "Dumbbells"
    FULL_GYM = "Full Gym (Barbell, Cables, Machines)"


class InjuryFilter(str, enum.Enum):
    NONE = "None"
    LOWER_BACK = "Lower Back Pain"
    KNEES = "Knee Joint Pain"
    SHOULDERS = "Shoulder Strain"


class HeightUnit(str, enum.Enum):
    cm = "cm"
    inch = "in"


class WeightUnit(str, enum.Enum):
    kg = "kg"
    lbs = "lbs"


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    age = Column(Integer, nullable=True)
    gender = Column(SAEnum(Gender), nullable=True)
    height_cm = Column(Float, nullable=True)
    height_unit = Column(SAEnum(HeightUnit), nullable=True)
    weight_kg = Column(Float, nullable=True)
    weight_unit = Column(SAEnum(WeightUnit), nullable=True)
    physique = Column(SAEnum(CurrentPhysique), nullable=True)
    goal = Column(SAEnum(PrimaryGoal), nullable=True)
    timeline = Column(SAEnum(TargetTimeline), nullable=True)
    body_focus = Column(SAEnum(TargetBodyFocus), nullable=True)
    days_per_week = Column(Integer, nullable=True)
    equipment = Column(SAEnum(EquipmentAccess), nullable=True)
    injuries = Column(Text, nullable=True)
    profile_image = Column(String(500), nullable=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
