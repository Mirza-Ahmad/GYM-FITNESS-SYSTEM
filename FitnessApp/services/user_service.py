import json
import logging
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple
from fastapi import HTTPException, status
from sqlalchemy.orm import Session
from groq import Groq, APIError, APIConnectionError, APIStatusError
from models.users import (
    User,
    WorkoutPlan,
    FitnessLevel,
    EquipmentAccess,
    PrimaryGoal,
)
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
ALLOWED_PROGRAM_DAYS = {14, 21, 30}
PLAN_NAME_BY_GOAL: Dict[PrimaryGoal, str] = {
    PrimaryGoal.KEEP_FIT: "Keep Fit",
    PrimaryGoal.LOSE_WEIGHT: "Lose Weight",
    PrimaryGoal.BUILD_MUSCLE: "Build Muscle",
}
DURATION_EXERCISE_NAMES: frozenset[str] = frozenset(
    {
        "Forearm Plank",
        "Side Plank",
        "Jumping Jacks",
        "High Knees",
        "Mountain Climbers",
        "Skater Hops",
        "Burpees",
        "Battle Ropes",
        "Cat-Cow Stretch",
        "World's Greatest Stretch",
        "90/90 Hip Switches",
        "Child’s Pose to Cobra",
        "Child's Pose to Cobra",
    }
)
_REPS_OR_DURATION_RE = re.compile(
    r"^\s*(\d+)\s*(reps|secs)\s*$", re.IGNORECASE
)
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
def _is_bodyweight_compatible(equipment_needed: str) -> bool:
    text = (equipment_needed or "").lower()
    return (
        "none" in text
        or "bodyweight" in text
        or "bench or chair" in text
    )
def filter_exercises_by_equipment(
    exercises: List[Dict[str, Any]], equipment: EquipmentAccess
) -> List[Dict[str, Any]]:
    if equipment == EquipmentAccess.FULL_GYM:
        return list(exercises)
    result: List[Dict[str, Any]] = []
    for ex in exercises:
        if not isinstance(ex, dict):
            continue
        needed = str(ex.get("equipment_needed") or "")
        if equipment == EquipmentAccess.BODYWEIGHT:
            if _is_bodyweight_compatible(needed):
                result.append(ex)
        elif equipment == EquipmentAccess.DUMBBELLS:
            if _is_bodyweight_compatible(needed) or "dumbbell" in needed.lower():
                result.append(ex)
    return result

def build_day_template_ids(
    total_days: int,
    days_per_week: int,
    template_ids: List[str],
) -> List[Optional[str]]:
    if not template_ids:
        raise MalformedLLMOutputException(
            message="AI service produced an unparseable response format. Please resubmit."
        )
    days_per_week = max(1, min(7, int(days_per_week)))
    weekday_patterns: Dict[int, List[int]] = {
        1: [0],
        2: [0, 3],
        3: [0, 2, 4],
        4: [0, 2, 4, 5],
        5: [0, 1, 2, 3, 4],
        6: [0, 1, 2, 3, 4, 5],
        7: [0, 1, 2, 3, 4, 5, 6],
    }
    workout_offsets = set(weekday_patterns[days_per_week])
    day_template_ids: List[Optional[str]] = []
    workout_index = 0
    for day_index in range(total_days):
        if (day_index % 7) in workout_offsets:
            day_template_ids.append(
                template_ids[workout_index % len(template_ids)]
            )
            workout_index += 1
        else:
            day_template_ids.append(None)
    return day_template_ids

def _parse_reps_or_duration(value: Any) -> Tuple[Optional[int], Optional[str]]:
    if value is None:
        return None, None
    match = _REPS_OR_DURATION_RE.match(str(value))
    if not match:
        return None, None
    return int(match.group(1)), match.group(2).lower()

def normalize_reps_or_duration(name: Any, value: Any) -> str:
    n, unit = _parse_reps_or_duration(value)
    is_duration = str(name or "") in DURATION_EXERCISE_NAMES
    if is_duration:
        if unit == "secs" and n is not None:
            return f"{n} secs"
        if n is not None and n >= 20:
            return f"{n} secs"
        return "45 secs"
    if unit == "reps" and n is not None:
        return f"{n} reps"
    if n is not None and 1 <= n <= 30:
        return f"{n} reps"
    return "12 reps"

def compute_day_totals(
    exercises: List[Dict[str, Any]],
) -> Dict[str, int]:
    total_reps = 0
    total_secs = 0
    for exercise in exercises or []:
        if not isinstance(exercise, dict):
            continue
        n, unit = _parse_reps_or_duration(exercise.get("reps_or_duration"))
        if n is None or unit is None:
            continue
        try:
            sets = int(exercise.get("sets") or 0)
        except (TypeError, ValueError):
            sets = 0
        if sets <= 0:
            continue
        if unit == "reps":
            total_reps += sets * n
        elif unit == "secs":
            total_secs += sets * n
    return {"total_reps": total_reps, "total_secs": total_secs}

def compute_major_muscles(
    schedule: List[Dict[str, Any]], limit: int = 2
) -> List[str]:
    scores: Counter[str] = Counter()
    for day in schedule:
        if not isinstance(day, dict):
            continue
        for exercise in day.get("exercises") or []:
            if not isinstance(exercise, dict):
                continue
            for part in exercise.get("primary_body_parts") or []:
                if part:
                    scores[str(part)] += 2
            for part in exercise.get("secondary_body_parts") or []:
                if part:
                    scores[str(part)] += 1
    return [label for label, _ in scores.most_common(limit)]

def expand_compact_plan(
    compact: Dict[str, Any],
    catalog: List[Dict[str, Any]],
    days_per_week: int,
    goal: PrimaryGoal,
) -> Dict[str, Any]:
    program_summary = compact.get("program_summary")
    if not isinstance(program_summary, dict):
        raise MalformedLLMOutputException(
            message="AI service produced an unparseable response format. Please resubmit."
        )
    total_days = program_summary.get("total_program_days")
    if total_days not in ALLOWED_PROGRAM_DAYS:
        raise MalformedLLMOutputException(
            message="AI service produced an unparseable response format. Please resubmit."
        )
    templates = compact.get("workout_templates")
    if not isinstance(templates, list) or not templates:
        raise MalformedLLMOutputException(
            message="AI service produced an unparseable response format. Please resubmit."
        )

    templates_by_id: Dict[str, Dict[str, Any]] = {}
    template_ids: List[str] = []
    for template in templates:
        if isinstance(template, dict) and template.get("id") is not None:
            tid = str(template["id"])
            templates_by_id[tid] = template
            template_ids.append(tid)
    if not template_ids:
        raise MalformedLLMOutputException(
            message="AI service produced an unparseable response format. Please resubmit."
        )

    day_template_ids = compact.get("day_template_ids")
    if (
        not isinstance(day_template_ids, list)
        or len(day_template_ids) != total_days
    ):
        day_template_ids = build_day_template_ids(
            total_days, days_per_week, template_ids
        )
    by_name = {
        item["name"]: item
        for item in catalog
        if isinstance(item, dict) and item.get("name")
    }
    schedule: List[Dict[str, Any]] = []
    for index, template_id in enumerate(day_template_ids):
        day_num = index + 1
        if template_id is None:
            schedule.append(
                {
                    "day": day_num,
                    "is_day_completed": False,
                    "total_reps": 0,
                    "total_secs": 0,
                    "focus": "Rest & Recovery",
                    "exercises": [],
                }
            )
            continue
        template = templates_by_id.get(str(template_id))
        if not template:
            raise MalformedLLMOutputException(
                message="AI service produced an unparseable response format. Please resubmit."
            )
        expanded_exercises: List[Dict[str, Any]] = []
        for exercise in template.get("exercises") or []:
            if not isinstance(exercise, dict):
                continue
            name = exercise.get("name")
            catalog_item = by_name.get(name, {}) if name else {}
            expanded_exercises.append(
                {
                    "name": name,
                    "primary_body_parts": list(
                        catalog_item.get("primary_body_parts") or []
                    ),
                    "secondary_body_parts": list(
                        catalog_item.get("secondary_body_parts") or []
                    ),
                    "sets": exercise.get("sets"),
                    "reps_or_duration": normalize_reps_or_duration(
                        name, exercise.get("reps_or_duration")
                    ),
                    "rest_period": exercise.get("rest_period"),
                }
            )
        day_totals = compute_day_totals(expanded_exercises)
        schedule.append(
            {
                "day": day_num,
                "is_day_completed": False,
                "total_reps": day_totals["total_reps"],
                "total_secs": day_totals["total_secs"],
                "focus": template.get("focus") or "Workout",
                "exercises": expanded_exercises,
            }
        )
    enriched_summary = dict(program_summary)
    enriched_summary["plan_name"] = PLAN_NAME_BY_GOAL.get(
        goal, "Fitness Plan"
    )
    enriched_summary["major_muscles"] = compute_major_muscles(schedule)
    enriched_summary["days_completed"] = 0
    return {
        "program_summary": enriched_summary,
        "schedule": schedule,
    }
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
        user: User, plan: Dict[str, Any], db: Session
    ) -> WorkoutPlan:
        row = WorkoutPlan(
            user_id=user.id,
            plan_json=json.dumps(plan),
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return row

    @staticmethod
    def get_user_workout_plan(
        user: User, plan_id: int, db: Session
    ) -> WorkoutPlan:
        row = (
            db.query(WorkoutPlan)
            .filter(
                WorkoutPlan.id == plan_id,
                WorkoutPlan.user_id == user.id,
            )
            .first()
        )
        if not row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Workout plan not found.",
            )
        return row

    @staticmethod
    def list_user_workout_plans(
        user: User, db: Session
    ) -> List[Dict[str, Any]]:
        rows = (
            db.query(WorkoutPlan)
            .filter(WorkoutPlan.user_id == user.id)
            .order_by(WorkoutPlan.id.desc())
            .limit(5)
            .all()
        )
        plans: List[Dict[str, Any]] = []
        for row in rows:
            try:
                plan = json.loads(row.plan_json)
            except (TypeError, json.JSONDecodeError):
                logger.error(
                    "Skipping corrupt workout plan id=%s for user_id=%s",
                    row.id,
                    user.id,
                )
                continue
            if not isinstance(plan, dict):
                logger.error(
                    "Skipping invalid workout plan id=%s for user_id=%s",
                    row.id,
                    user.id,
                )
                continue
            schedule = plan.get("schedule")
            if not isinstance(schedule, list):
                logger.error(
                    "Skipping workout plan id=%s with invalid schedule for user_id=%s",
                    row.id,
                    user.id,
                )
                continue
            summary = plan.get("program_summary")
            if isinstance(summary, dict):
                program_summary = dict(summary)
            else:
                program_summary = {}
            program_summary.pop("plan_id", None)
            plans.append(
                {
                    "plan_id": row.id,
                    "program_summary": program_summary,
                    "schedule": schedule,
                }
            )
        return plans

    @staticmethod
    def mark_day_completed(
        user: User,
        plan_id: int,
        completed_day: int,
        db: Session,
    ) -> Dict[str, Any]:
        row = UserService.get_user_workout_plan(user, plan_id, db)
        try:
            plan = json.loads(row.plan_json)
        except (TypeError, json.JSONDecodeError):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Stored workout plan is invalid.",
            )
        if not isinstance(plan, dict):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Stored workout plan is invalid.",
            )
        schedule = plan.get("schedule")
        if not isinstance(schedule, list) or not schedule:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Workout plan schedule is empty or invalid.",
            )
        day_exists = any(
            isinstance(day, dict) and day.get("day") == completed_day
            for day in schedule
        )
        if not day_exists:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Day {completed_day} does not exist in this plan.",
            )
        rebuilt_schedule: List[Dict[str, Any]] = []
        completed_count = 0
        for day in schedule:
            if not isinstance(day, dict):
                continue
            is_completed = bool(day.get("is_day_completed", False))
            if day.get("day") == completed_day:
                is_completed = True
            if is_completed:
                completed_count += 1
            try:
                day_total_reps = int(day.get("total_reps", 0) or 0)
            except (TypeError, ValueError):
                day_total_reps = 0
            try:
                day_total_secs = int(day.get("total_secs", 0) or 0)
            except (TypeError, ValueError):
                day_total_secs = 0
            rebuilt_day: Dict[str, Any] = {
                "day": day.get("day"),
                "is_day_completed": is_completed,
                "total_reps": day_total_reps,
                "total_secs": day_total_secs,
                "focus": day.get("focus"),
                "exercises": day.get("exercises") or [],
            }
            for key, value in day.items():
                if key not in rebuilt_day:
                    rebuilt_day[key] = value
            rebuilt_schedule.append(rebuilt_day)
        program_summary = plan.get("program_summary")
        if not isinstance(program_summary, dict):
            program_summary = {}
        else:
            program_summary = dict(program_summary)
        program_summary["days_completed"] = completed_count
        program_summary.pop("total_days_completed_exercises", None)
        program_summary.pop("total_reps_or_duration", None)
        program_summary.pop("major_muscle_body_part", None)
        program_summary.pop("total_reps", None)
        program_summary.pop("total_secs", None)
        program_summary["plan_id"] = row.id
        updated_plan = {
            "program_summary": program_summary,
            "schedule": rebuilt_schedule,
        }
        row.plan_json = json.dumps(updated_plan)
        db.add(row)
        db.commit()
        db.refresh(row)
        return updated_plan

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
    ) -> Dict[str, Any]:
        raw_db = await load_exercise_database()
        filtered_db = filter_exercises_by_fitness_level(
            raw_db, profile.fitness_level
        )
        filtered_db = filter_exercises_by_equipment(
            filtered_db, profile.equipment
        )
        if not filtered_db:
            raise AppBaseException(
                message="No exercises match the selected fitness level difficulty.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                code="EMPTY_EXERCISE_CATALOG",
            )
        compact_catalog = [
            {
                "name": ex.get("name"),
                "difficulty": ex.get("difficulty"),
                "equipment_needed": ex.get("equipment_needed"),
                "primary_body_parts": ex.get("primary_body_parts") or [],
            }
            for ex in filtered_db
            if isinstance(ex, dict)
        ]
        exercise_db_str = json.dumps(
            compact_catalog, separators=(",", ":")
        )
        injuries_str = profile.injury.value
        system_prompt = f"""
You are an expert Strength & Conditioning AI Coach.
Evaluate the user's physique, age, BMI, and goals. Choose program length and design reusable workout templates. Return STRICT compact JSON only (no markdown).
PROGRAM DURATION:
- Do NOT ask the user for timeline. Decide total_program_days as one of 14, 21, or 30 from physique ('{profile.physique.value}') and goal ('{profile.goal.value}').
- Include estimated_weeks_to_goal in program_summary.
COMPACT OUTPUT RULES:
1. Return ONLY a valid JSON object.
2. Do NOT return a full day-by-day schedule.
3. Do NOT return day_template_ids (the server builds the day map).
4. Provide EXACTLY 2 workout_templates with integer ids 1 and 2 (not strings, not A/B).
5. "focus" is a short human label only (e.g. aligned with body focus). Do NOT append 1, 2, A, or B to focus.
6. Each template MUST have EXACTLY 5 exercises in order: warm-up 1, main 3, cool-down 1.
7. Exercise objects include ONLY: name, sets, reps_or_duration, rest_period.
8. name MUST be an exact name from the provided database. Do NOT invent exercises.
9. Do NOT copy example/placeholder exercise names from this prompt; select only from JSON EXERCISE DATABASE.
10. reps_or_duration: one number + "reps" or "secs" (no ranges). sets and rest_period are integers.
11. Use "N secs" for isometric holds, cardio conditioning, and mobility/stretch work (e.g. planks, jumping jacks, high knees, mountain climbers, skater hops, burpees, battle ropes, cat-cow, hip switches). Use "N reps" for strength/hypertrophy movements (e.g. presses, rows, squats, curls, lunges).
12. Do NOT include plan_name, major_muscles, days_completed, plan_id, calories, or per-day total_reps/total_secs in the JSON (the server adds those fields).
13. Match body focus ('{profile.body_focus.value}') and respect injuries ({injuries_str}). Equipment already filtered.
14. Design templates suitable for about {profile.days_per_week} workout days per week.
TARGET JSON SCHEMA:
{{
  "program_summary": {{
    "total_program_days": 14,
    "estimated_weeks_to_goal": 2
  }},
  "workout_templates": [
    {{
      "id": 1,
      "focus": "Full Body",
      "exercises": [
        {{"name": "<exact name from database>", "sets": 1, "reps_or_duration": "45 secs", "rest_period": 30}},
        {{"name": "<exact name from database>", "sets": 3, "reps_or_duration": "12 reps", "rest_period": 60}},
        {{"name": "<exact name from database>", "sets": 3, "reps_or_duration": "12 reps", "rest_period": 60}},
        {{"name": "<exact name from database>", "sets": 3, "reps_or_duration": "15 reps", "rest_period": 45}},
        {{"name": "<exact name from database>", "sets": 2, "reps_or_duration": "45 secs", "rest_period": 30}}
      ]
    }},
    {{
      "id": 2,
      "focus": "Upper Body",
      "exercises": [
        {{"name": "<exact name from database>", "sets": 1, "reps_or_duration": "45 secs", "rest_period": 30}},
        {{"name": "<exact name from database>", "sets": 3, "reps_or_duration": "12 reps", "rest_period": 60}},
        {{"name": "<exact name from database>", "sets": 3, "reps_or_duration": "12 reps", "rest_period": 60}},
        {{"name": "<exact name from database>", "sets": 3, "reps_or_duration": "15 reps", "rest_period": 45}},
        {{"name": "<exact name from database>", "sets": 2, "reps_or_duration": "45 secs", "rest_period": 30}}
      ]
    }}
  ]
}}
JSON EXERCISE DATABASE:
{exercise_db_str}
"""
        user_prompt = f"""
Generate the compact workout plan JSON for this profile:
- Age: {profile.age} | Gender: {profile.gender.value}
- Height: {profile.height_cm} cm | Current Weight: {profile.current_weight_kg} kg | Target Weight: {profile.target_weight_kg} kg | BMI: {profile.bmi}
- Fitness Level: {profile.fitness_level.value}
- Current Physique: {profile.physique.value}
- Goal: {profile.goal.value}
- Target Body Focus: {profile.body_focus.value}
- Weekly Workout Frequency: {profile.days_per_week} days/week
- Equipment Available: {profile.equipment.value}
- Restrictions/Injuries: {injuries_str}
"""
        response = None
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=2500,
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
            compact_plan = json.loads(content.strip())
        except json.JSONDecodeError:
            finish_reason = None
            if response is not None and response.choices:
                finish_reason = response.choices[0].finish_reason
            logger.error(
                "Failed to parse LLM JSON response. finish_reason=%s snippet=%s...",
                finish_reason,
                content[:200],
            )
            raise MalformedLLMOutputException(
                message="AI service produced an unparseable response format. Please resubmit."
            )
        if not isinstance(compact_plan, dict):
            raise MalformedLLMOutputException(
                message="AI service produced an unparseable response format. Please resubmit."
            )
        return expand_compact_plan(
            compact_plan,
            filtered_db,
            profile.days_per_week,
            profile.goal,
        )