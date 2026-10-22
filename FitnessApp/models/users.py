from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, Enum as SAEnum, Text, ForeignKey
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
    KEEP_FIT = "keep Fit"
    LOSE_WEIGHT = "lose Weight"
    BUILD_MUSCLE = "build Muscle"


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


class FitnessLevel(str, enum.Enum):
    LEVEL_1 = "I easily get out of breath while walking up the stairs"
    LEVEL_2 = "My heartbeat races after doing several jumping jacks"
    LEVEL_3 = "Sometimes I do quick workouts to get my body moving"
    LEVEL_4 = "I exercise regularly at least 1-2 times a week"
    LEVEL_5 = "Fitness is an essential part of my life"
    LEVEL_6 = "Fitness is just a piece of cake for me"


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    age = Column(Integer, nullable=True)
    gender = Column(SAEnum(Gender), nullable=True)
    height_cm = Column(Float, nullable=True)
    height_unit = Column(SAEnum(HeightUnit), nullable=True)
    current_weight_kg = Column(Float, nullable=True)
    current_weight_unit = Column(SAEnum(WeightUnit), nullable=True)
    target_weight_kg = Column(Float, nullable=True)
    target_weight_unit = Column(SAEnum(WeightUnit), nullable=True)
    fitness_level = Column(SAEnum(FitnessLevel), nullable=True)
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


class WorkoutPlan(Base):
    __tablename__ = "workout_plans"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    plan_json = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
