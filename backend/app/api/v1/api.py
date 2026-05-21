from fastapi import APIRouter

from app.api.v1.endpoints.health import router as health_router
from app.api.v1.endpoints.tasks import router as tasks_router
from app.api.v1.endpoints.tasks_ws import router as tasks_ws_router

api_router = APIRouter(prefix="/v1")
api_router.include_router(health_router)
api_router.include_router(tasks_router)
api_router.include_router(tasks_ws_router)