from fastapi import APIRouter
from handlers.auth_handlers import register_handler, login_handler
router = APIRouter(
    prefix = "/api/auth",
    tags   = ["Authentication"]
)
# Register Route
router.add_api_route(
    path     = "/register",
    endpoint = register_handler,
    methods  = ["POST"],
    summary  = "Register new user"
)
# Login Route   
router.add_api_route(
    path     = "/login",
    endpoint = login_handler,
    methods  = ["POST"],
    summary  = "User login"
)