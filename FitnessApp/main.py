from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError, HTTPException
from fastapi.staticfiles import StaticFiles
from sqlalchemy.exc import SQLAlchemyError
import os
from config import settings
from models.database import Base, engine
import models.users  # noqa: F401 — register User / WorkoutPlan before create_all
from middleware.cors_middleware import add_cors
from exceptions.handler import (
    validation_exception_handler,
    sqlalchemy_exception_handler,
    generic_exception_handler,
    http_exception_handler,
    app_base_exception_handler,
    AppBaseException,
)
from routes.auth_routes import router as auth_router
from routes.user_routes import router as user_router, plan_router
# Create Database Tables
Base.metadata.create_all(bind=engine)
# Create Upload Directory
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
# Create FastAPI App
app = FastAPI(title=settings.APP_NAME)
add_cors(app)
app.add_exception_handler(
    RequestValidationError,
    validation_exception_handler
)
app.add_exception_handler(
    HTTPException,
    http_exception_handler
)
app.add_exception_handler(
    SQLAlchemyError,
    sqlalchemy_exception_handler
)
app.add_exception_handler(
    AppBaseException,
    app_base_exception_handler
)
app.add_exception_handler(
    Exception,
    generic_exception_handler
)
# Serve Uploaded Files
app.mount("/uploads", StaticFiles(directory=settings.UPLOAD_DIR), name="uploads")
# Include Routers
app.include_router(auth_router)
app.include_router(user_router)
app.include_router(plan_router)
# Health Check
@app.get("/", tags=["Health"])
def health_check():
    return {
        "status": "ok",
        "app": settings.APP_NAME,
    }