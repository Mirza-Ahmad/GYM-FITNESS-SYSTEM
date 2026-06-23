
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session
from models.database import get_db
from models.users import User
from auth.jwt_handler import verify_access_token
bearer_scheme = HTTPBearer(auto_error=False)
def get_current_user(credentials : HTTPAuthorizationCredentials = Depends(bearer_scheme), db : Session = Depends(get_db)) -> User:
    credentials_exception = HTTPException(
        status_code = status.HTTP_401_UNAUTHORIZED,
        detail      = "Could not validate credentials",
        headers     = {"WWW-Authenticate": "Bearer"},
    )
    # Step 1: Check token exists
    if not credentials:
        raise HTTPException(
            status_code = status.HTTP_401_UNAUTHORIZED,
            detail      = "Access denied! Please authorize yourself first",
            headers     = {"WWW-Authenticate": "Bearer"},
        )
    # Step 2: Extract token
    token = credentials.credentials
    # Step 3: Verify token
    payload = verify_access_token(token)
    if not payload:
        raise credentials_exception
    # Step 4: Get user ID
    user_id = payload.get("sub")
    if user_id is None:
        raise credentials_exception
    # Step 5: Get user from database
    user = db.query(User).filter(
        User.id == int(user_id)
    ).first()
    if not user:
        raise credentials_exception
    # Step 6: Check active
    if not user.is_active:
        raise HTTPException(
            status_code = status.HTTP_403_FORBIDDEN,
            detail      = "Your account has been deactivated"
        )
    return user