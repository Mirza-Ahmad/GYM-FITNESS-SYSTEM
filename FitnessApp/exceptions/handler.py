from typing import Any, Dict, List, Optional, Union
from fastapi import Request, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError, HTTPException
from sqlalchemy.exc import SQLAlchemyError
from pydantic import BaseModel
class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Optional[Union[List[Dict[str, Any]], Dict[str, Any]]] = None

class ErrorResponse(BaseModel):
    success: bool = False
    error: ErrorDetail

class AppBaseException(Exception):
    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        code: str = "INTERNAL_SERVER_ERROR",
        details: Optional[Any] = None,
    ):
        self.message = message
        self.status_code = status_code
        self.code = code
        self.details = details
        super().__init__(message)

class ExerciseDatabaseNotFoundException(AppBaseException):
    def __init__(self, filename: str):
        super().__init__(
            message=f"Exercise database file '{filename}' was not found.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="DATABASE_FILE_NOT_FOUND",
        )

class LLMServiceException(AppBaseException):
    def __init__(self, message: str, details: Optional[Any] = None):
        super().__init__(
            message=message,
            status_code=status.HTTP_502_BAD_GATEWAY,
            code="LLM_PROVIDER_ERROR",
            details=details,
        )

class MalformedLLMOutputException(AppBaseException):
    def __init__(self, message: str = "AI generated malformed JSON output."):
        super().__init__(
            message=message,
            status_code=status.HTTP_502_BAD_GATEWAY,
            code="LLM_OUTPUT_MALFORMED",
        )

async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = []
    for e in exc.errors():
        field = e["loc"][-1] if e["loc"] else "unknown"
        message = e["msg"].replace("Value error, ", "")
        errors.append({
            "field": str(field),
            "message": message
        })
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "status": "error",
            "code": 422,
            "message": "Validation failed",
            "errors": errors
        }
    )

async def http_exception_handler(request: Request, exc: HTTPException):
    if isinstance(exc.detail, dict):
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.detail
        )
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "code": exc.status_code,
            "message": exc.detail,
        }
    )
async def sqlalchemy_exception_handler(request: Request, exc: SQLAlchemyError):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "status": "error",
            "code": 500,
            "message": "Database error occurred",
        }
    )

async def generic_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "status": "error",
            "code": 500,
            "message": "Internal server error",
        }
    )

async def app_base_exception_handler(request: Request, exc: AppBaseException):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            success=False,
            error=ErrorDetail(
                code=exc.code, message=exc.message, details=exc.details
            ),
        ).model_dump(),
    )