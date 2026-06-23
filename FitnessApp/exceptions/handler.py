from fastapi import Request, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError, HTTPException
from sqlalchemy.exc import SQLAlchemyError
# Validation Error Handler
async def validation_exception_handler(request : Request, exc: RequestValidationError):
    errors = []
    for e in exc.errors():
        field   = e["loc"][-1] if e["loc"] else "unknown"
        message = e["msg"].replace("Value error, ", "")
        errors.append({
            "field"   : str(field),
            "message" : message
        })
    return JSONResponse(
        status_code = status.HTTP_422_UNPROCESSABLE_ENTITY,
        content     = {
            "status"  : "error",
            "code"    : 422,
            "message" : "Validation failed",
            "errors"  : errors
        }
    )
# HTTP Exception Handler
async def http_exception_handler(
    request : Request,
    exc     : HTTPException
):
    # Handle nested detail from ValidationError
    if isinstance(exc.detail, dict):
        return JSONResponse(
            status_code = exc.status_code,
            content     = exc.detail
        )
    # Handle simple string detail
    return JSONResponse(
        status_code = exc.status_code,
        content     = {
            "status"  : "error",
            "code"    : exc.status_code,
            "message" : exc.detail,
        }
    )
# Database Error Handler
async def sqlalchemy_exception_handler(
    request : Request,
    exc     : SQLAlchemyError
):
    return JSONResponse(
        status_code = status.HTTP_500_INTERNAL_SERVER_ERROR,
        content     = {
            "status"  : "error",
            "code"    : 500,
            "message" : "Database error occurred",
        }
    )
# Generic Error Handler
async def generic_exception_handler(
    request : Request,
    exc     : Exception
):
    return JSONResponse(
        status_code = status.HTTP_500_INTERNAL_SERVER_ERROR,
        content     = {
            "status"  : "error",
            "code"    : 500,
            "message" : "Internal server error",
        }
    )