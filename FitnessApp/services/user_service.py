import json
import logging
from typing import Any, Dict, List, Optional, Set
from fastapi import HTTPException, status
from sqlalchemy.orm import Session
from groq import Groq, APIError, APIConnectionError, APIStatusError
from models.users import User, WorkoutPlan, FitnessLevel
from models.schemas import UserRegisterSchema, WorkoutRequest
from auth.password import hash_password, verify_password
from auth.jwt_handler import create_access_token
from config import settings
from utils.file_handler import load_exercise_database
from exceptions.handler import (
    AppBaseException,
    LLMServiceException,
    MalformedLLMOutputException,
)

logger = logging.getLogger("fitness_api")

FITNESS_LEVEL_DIFFICULTY_MAP: Dict[FitnessLevel, Set[str]] = {
    FitnessLevel.LEVEL_1: {"Very Easy", "Easy"},
    FitnessLevel.LEVEL_2: {"Very Easy", "Easy"},
    FitnessLevel.LEVEL_3: {"Very Easy", "Easy", "Moderate"},
    FitnessLevel.LEVEL_4: {"Easy", "Moderate", "Hard"},
    FitnessLevel.LEVEL_5: {"Easy", "Moderate", "Hard", "Very Hard"},
    FitnessLevel.LEVEL_6: {"Moderate", "Hard", "Very Hard"},
}


def filter_exercises_by_fitness_level(
    exercises: List[Dict[str, Any]], fitness_level: FitnessLevel
) -> List[Dict[str, Any]]:
    allowed = FITNESS_LEVEL_DIFFICULTY_MAP[fitness_level]
    return [
        ex
        for ex in exercises
        if ex.get("difficulty") in allowed
    ]


def attach_muscle_groups(
    plan: List[Dict[str, Any]], catalog: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    by_name = {
        item["name"]: item.get("primary_body_parts") or []
        for item in catalog
        if isinstance(item, dict) and item.get("name")
    }
    for day in plan:
        if not isinstance(day, dict):
            continue
        exercises = day.get("exercises") or []
        for exercise in exercises:
            if not isinstance(exercise, dict):
                continue
            name = exercise.get("name")
            exercise["muscle_group"] = list(by_name.get(name, []))
    return plan


class UserService:
    @staticmethod
    async def register(data: UserRegisterSchema, db: Session) -> User:
        existing_user = db.query(User).filter(User.email == data.email).first()
        if existing_user:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This email is already registered.",
            )
        new_user = User(
            email=data.email,
            hashed_password=hash_password(data.password),
        )
        db.add(new_user)
        db.commit()
        db.refresh(new_user)
        return new_user

    @staticmethod
    def login(email: str, password: str, db: Session) -> dict:
        user = db.query(User).filter(User.email == email).first()
        if not user or not verify_password(password, user.hashed_password):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password",
            )
        if not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Your account has been deactivated",
            )
        token = create_access_token({"sub": str(user.id)})
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": user,
        }

    @staticmethod
    def update_profile_from_workout_request(
        user: User,
        data: WorkoutRequest,
        db: Session,
        image_path: Optional[str] = None,
    ) -> User:
        user.age = data.age
        user.gender = data.gender
        user.height_cm = data.height_cm
        user.height_unit = data.height_unit
        user.current_weight_kg = data.current_weight_kg
        user.current_weight_unit = data.current_weight_unit
        user.target_weight_kg = data.target_weight_kg
        user.target_weight_unit = data.target_weight_unit
        user.fitness_level = data.fitness_level
        user.physique = data.physique
        user.goal = data.goal
        user.timeline = data.timeline
        user.body_focus = data.body_focus
        user.days_per_week = data.days_per_week
        user.equipment = data.equipment
        user.injuries = data.injury.value
        if image_path:
            user.profile_image = image_path
        db.add(user)
        db.commit()
        db.refresh(user)
        return user

    @staticmethod
    def save_workout_plan(
        user: User, plan: List[Dict[str, Any]], db: Session
    ) -> WorkoutPlan:
        row = WorkoutPlan(
            user_id=user.id,
            plan_json=json.dumps(plan),
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return row


class RecommendationService:
    def __init__(self):
        if not settings.GROQ_API_KEY:
            raise AppBaseException(
                message="Server configuration error: GROQ_API_KEY environment variable is missing.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                code="MISSING_API_KEY",
            )
        self.client = Groq(api_key=settings.GROQ_API_KEY)
        self.model = "openai/gpt-oss-120b"

    async def generate_workout_plan(
        self, profile: WorkoutRequest
    ) -> List[Dict[str, Any]]:
        raw_db = await load_exercise_database()
        filtered_db = filter_exercises_by_fitness_level(
            raw_db, profile.fitness_level
        )
        if not filtered_db:
            raise AppBaseException(
                message="No exercises match the selected fitness level difficulty.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                code="EMPTY_EXERCISE_CATALOG",
            )
        exercise_db_str = json.dumps(filtered_db, indent=2)
        injuries_str = profile.injury.value
        total_days = profile.total_days
        system_prompt = f"""
You are an expert Strength & Conditioning AI Coach.
Your task is to structure an individualized workout plan in STRICT JSON FORMAT based on the provided exercise database.
CRITICAL JSON FORMATTING RULES:
1. Return ONLY a valid JSON array of day objects. Do NOT include any markdown codeblocks, prose, or setup text outside the JSON.
2. Output entries for ALL {total_days} DAYS (day 1 through day {total_days}).
3. "day" MUST be an integer (e.g. 1, 2, 3... {total_days}).
4. For rest days, "exercises" MUST be an empty list `[]`.
5. STRICT FIELD & DATA TYPES FOR EXERCISES:
- "name": String (exact exercise name from JSON database)
- "sets": INTEGER (e.g., 3)
- "reps_or_duration": STRING consisting of ONE single number followed by "reps" or "secs" (e.g. "12 reps" or "45 secs"). STRICTLY DO NOT USE RANGES like "8-10 reps" or "30-40 secs".
- "rest_period": INTEGER (Rest duration in seconds, e.g., 60 or 90)
- "muscle_group": ARRAY of strings (primary muscles for the exercise from the database; may be empty list)
TARGET JSON SCHEMA:
[
  {{
    "day": 1,
    "focus": "Upper Body Push",
    "exercises": [
      {{
        "name": "Cat-Cow Stretch",
        "sets": 2,
        "reps_or_duration": "45 secs",
        "rest_period": 30,
        "muscle_group": ["Spine", "Core"]
      }},
      {{
        "name": "Push-ups",
        "sets": 3,
        "reps_or_duration": "12 reps",
        "rest_period": 60,
        "muscle_group": ["Chest", "Shoulders", "Triceps"]
      }},
      {{
        "name": "Dumbbell Shoulder Press",
        "sets": 3,
        "reps_or_duration": "10 reps",
        "rest_period": 60,
        "muscle_group": ["Shoulders"]
      }},
      {{
        "name": "Child’s Pose to Cobra",
        "sets": 2,
        "reps_or_duration": "30 secs",
        "rest_period": 30,
        "muscle_group": ["Spine", "Core"]
      }}
    ]
  }},
  {{
    "day": 2,
    "focus": "Rest & Recovery",
    "exercises": []
  }}
]

EXERCISE FILTERING RULES:
1. STRICT EXCLUSIVITY: Select ONLY exercises from the provided JSON database. Do NOT introduce outside exercises.
2. EXACT NAMES: Use exact 'name' attributes as written in the database.
3. DAILY WORKOUT STRUCTURE (3 PHASES): Every active (non-rest) day MUST follow this exact sequential exercise sequence:
   - START: 1-2 Warm-up exercises (e.g., "High Knees", "Jumping Jacks", "World's Greatest Stretch", "Cat-Cow Stretch") to prep joints and raise heart rate.
   - MIDDLE: 3-4 Main exercises targeted to the day's primary muscle groups and focus.
   - END: 1-2 Cool-down exercises (e.g., "Child’s Pose to Cobra", "90/90 Hip Switches", "Bird-Dog") for flexibility and decompression.
4. BODY FOCUS: Match selected main exercises to user preference ('{profile.body_focus.value}').
5. EQUIPMENT: Match available equipment ({profile.equipment.value}). Exercise difficulty has already been filtered to the user's fitness level; do not pick exercises outside the provided database.
6. INJURY FILTERING: Exclude high/moderate impact exercises if joint restrictions are specified ({injuries_str}).

JSON EXERCISE DATABASE:
{exercise_db_str}
"""
        user_prompt = f"""
Generate the complete {total_days}-day JSON workout plan for this profile:
- Age: {profile.age} | Gender: {profile.gender.value}
- Height: {profile.height_cm} cm | Current Weight: {profile.current_weight_kg} kg | Target Weight: {profile.target_weight_kg} kg | BMI: {profile.bmi}
- Fitness Level: {profile.fitness_level.value}
- Current Physique: {profile.physique.value}
- Goal: {profile.goal.value}
- Timeline: {profile.timeline.value} ({total_days} total days)
- Target Body Focus: {profile.body_focus.value}
- Weekly Workout Frequency: {profile.days_per_week} days/week
- Equipment Available: {profile.equipment.value}
- Restrictions/Injuries: {injuries_str}
"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=8192,
            )
            content = response.choices[0].message.content.strip()

        except (APIConnectionError, APIStatusError, APIError) as e:
            logger.error(f"Groq API connection/response failed: {e}")
            raise LLMServiceException(
                message="AI service is currently unavailable. Please try again later.",
                details={"error_type": type(e).__name__},
            )
        except Exception as e:
            logger.error(f"Unexpected error communicating with LLM: {e}")
            raise LLMServiceException(
                message="An error occurred while generating the workout plan with the AI provider."
            )
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        try:
            plan = json.loads(content.strip())
        except json.JSONDecodeError:
            logger.error(
                f"Failed to parse LLM JSON response. Output snippet: {content[:200]}..."
            )
            raise MalformedLLMOutputException(
                message="AI service produced an unparseable response format. Please resubmit."
            )
        if not isinstance(plan, list):
            raise MalformedLLMOutputException(
                message="AI service produced an unparseable response format. Please resubmit."
            )
        return attach_muscle_groups(plan, filtered_db)
