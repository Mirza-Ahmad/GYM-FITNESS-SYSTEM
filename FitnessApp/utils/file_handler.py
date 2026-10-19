import os
import json
import uuid
import logging
import aiofiles
from typing import Any, Dict, List
from fastapi import UploadFile, HTTPException, status
from config import settings, ROOT_DIR
from exceptions.handler import (
    AppBaseException,
    ExerciseDatabaseNotFoundException,
)

logger = logging.getLogger("fitness_api")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}


async def load_exercise_database() -> List[Dict[str, Any]]:
    path = settings.EXERCISE_DB_PATH
    if not os.path.isabs(path):
        path = os.path.join(ROOT_DIR, path)
    if not os.path.exists(path):
        logger.error(f"Exercise database file missing: {path}")
        raise ExerciseDatabaseNotFoundException(os.path.basename(path))
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON format in exercise database: {e}")
        raise AppBaseException(
            message="Exercise database corrupted or invalid JSON format.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="CORRUPTED_DATABASE",
        )


async def save_upload_file(file: UploadFile = None, subfolder: str = "profiles") -> str | None:
    # Allow null image
    if not file or not file.filename:
        return None
    # Check file extension
    ext = file.filename.split(".")[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "status": "error",
                "code": 400,
                "message": "Validation failed",
                "errors": [
                    {
                        "field": "profile_image",
                        "message": (
                            f"Invalid file format '{ext}'. "
                            "Allowed formats: JPG, JPEG, PNG, WEBP"
                        )
                    }
                ]
            }
        )
    # Read file content
    content = await file.read()
    # Check file size
    if len(content) > settings.MAX_FILE_SIZE:
        size_mb = settings.MAX_FILE_SIZE / (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "status": "error",
                "code": 400,
                "message": "Validation failed",
                "errors": [
                    {
                        "field": "profile_image",
                        "message": (
                            f"File too large. "
                            f"Maximum allowed size is {size_mb:.0f}MB"
                        )
                    }
                ]
            }
        )
    # Create upload directory
    dir_path = os.path.join(settings.UPLOAD_DIR, subfolder)
    os.makedirs(dir_path, exist_ok=True)
    # Generate unique filename
    filename = f"{uuid.uuid4()}.{ext}"
    file_path = os.path.join(dir_path, filename)
    # Save file
    async with aiofiles.open(file_path, "wb") as f:
        await f.write(content)
    return file_path