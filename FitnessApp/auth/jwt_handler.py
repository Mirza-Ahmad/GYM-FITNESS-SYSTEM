from jose import JWTError, jwt
from config import settings 
def create_access_token(data: dict) -> str:
 payload = data.copy()
 return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
def verify_access_token(token: str) -> dict:
 try:
     payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
     return payload
 except JWTError:
     return None