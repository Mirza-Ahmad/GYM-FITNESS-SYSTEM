from pydantic_settings import BaseSettings
import os
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
class Settings(BaseSettings):
 APP_NAME: str
 DATABASE_URL: str
 SECRET_KEY: str
 ALGORITHM: str
 UPLOAD_DIR: str
 MAIL_USERNAME : str 
 MAX_FILE_SIZE : int 
 MAIL_PASSWORD : str
 MAIL_FROM : str
 MAIL_PORT : int 
 MAIL_FROM_NAME : str
 MAIL_SERVER : str 
 MAIL_STARTTLS : bool
 MAIL_SSL_TLS : bool
 USE_CREDENTIALS : bool
 GROQ_API_KEY: str
 EXERCISE_DB_PATH: str = os.path.join(ROOT_DIR, "exercises_details.json")
 class Config:
  env_file = os.path.join(ROOT_DIR, ".env")
def get_settings():
 return Settings()
settings = get_settings()