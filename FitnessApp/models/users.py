from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, Enum as SAEnum, Date
from sqlalchemy.sql import func
from .database import Base
import enum
class GenderEnum(str, enum.Enum):
 male   = "male"
 female = "female"
 other  = "other"
class GoalEnum(str, enum.Enum):
 lose_weight  = "lose_weight"
 build_muscle = "build_muscle"
 keep_fit     = "keep_fit"
class FitnessLevelEnum(str, enum.Enum):
 level_1 = "I easily get out of breath while walking up the stairs"
 level_2 = "My heartbeat races after doing several jumping jacks"
 level_3 = "Sometimes I do quick workouts to get my body moving"
 level_4 = "I exercise regularly at least 1-2 times a week"
 level_5 = "Fitness is an essential part of my life"
 level_6 = "Fitness is just a piece of cake for me"
class FocusEnum(str, enum.Enum):
 arm       = "arm"
 chest     = "chest"
 abs       = "abs"
 leg       = "leg"
 full_body = "full_body"
class WeightUnit(str, enum.Enum):
 kg  = "kg"
 lbs = "lbs"
class HeightUnit(str, enum.Enum):
 cm = "cm"
 m  = "m"
class User(Base):
 __tablename__ = "users"
 id               = Column(Integer, primary_key=True, index=True)
 email            = Column(String(255), unique=True, index=True, nullable=False)
 hashed_password  = Column(String(255), nullable=False)
 gender           = Column(SAEnum(GenderEnum), nullable=False)
 goal             = Column(SAEnum(GoalEnum), nullable=False)
 fitness_level    = Column(SAEnum(FitnessLevelEnum), nullable=False)
 focus            = Column(SAEnum(FocusEnum), nullable=False)
 date_of_birth    = Column(Date, nullable=False)
 current_weight      = Column(Float, nullable=False)
 current_weight_unit = Column(SAEnum(WeightUnit), default=WeightUnit.kg)
 target_weight       = Column(Float, nullable=False)
 target_weight_unit  = Column(SAEnum(WeightUnit), default=WeightUnit.kg)
 height           = Column(Float, nullable=False)
 height_unit      = Column(SAEnum(HeightUnit), default=HeightUnit.cm)
 profile_image    = Column(String(500), nullable=True)
 is_active        = Column(Boolean, default=True)
 created_at       = Column(DateTime(timezone=True), server_default=func.now())
 updated_at       = Column(DateTime(timezone=True), onupdate=func.now())