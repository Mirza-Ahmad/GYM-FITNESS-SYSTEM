from fastapi import HTTPException, status
from sqlalchemy.orm import Session
from typing import Optional
from models.users import User
from models.schemas import UserRegisterSchema
from auth.password import hash_password, verify_password
from auth.jwt_handler import create_access_token
class UserService:
 @staticmethod
 async def register(data : UserRegisterSchema, db : Session, profile_image : Optional[str] = None) -> User:
  existing_user = db.query(User).filter(User.email == data.email).first()
  if existing_user:
      raise HTTPException(
          status_code = status.HTTP_409_CONFLICT,
          detail      = "This email is already registered."
      )
  new_user = User(
      email               = data.email,
      hashed_password     = hash_password(data.password),
      gender              = data.gender,
      goal                = data.goal,
      fitness_level       = data.fitness_level,
      focus               = data.focus,
      date_of_birth       = data.date_of_birth,
      current_weight      = data.current_weight,
      current_weight_unit = data.current_weight_unit,
      target_weight       = data.target_weight,
      target_weight_unit  = data.target_weight_unit,
      height              = data.height,
      height_unit         = data.height_unit,
      profile_image       = profile_image,
  )
  db.add(new_user)
  db.commit()
  db.refresh(new_user)
  return new_user
 @staticmethod
 def login(email: str, password : str, db: Session) -> dict:
  user = db.query(User).filter(User.email == email).first()
  if not user or not verify_password(password, user.hashed_password):
     raise HTTPException(
          status_code = status.HTTP_401_UNAUTHORIZED,
          detail      = "Invalid email or password"
      )
  if not user.is_active:
      raise HTTPException(
          status_code = status.HTTP_403_FORBIDDEN,
          detail      = "Your account has been deactivated"
      )
  token = create_access_token({"sub": str(user.id)})
  return {
      "access_token" : token,
      "token_type"   : "bearer",
      "user"         : user
  }