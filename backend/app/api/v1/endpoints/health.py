from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.schemas.common import HealthComponent, HealthResponse

router = APIRouter(prefix="/health", tags=["Health"])

# Health checks
@router.get("", response_model=HealthResponse)
async def health(request: Request, db: AsyncSession = Depends(get_db)) -> JSONResponse:
    components: dict[str, HealthComponent] = {}
    overall = True

    try:
        await db.execute(text("SELECT 1"))
        components["database"] = HealthComponent(healthy=True, message="connected")
    except Exception as exc:
        overall = False
        components["database"] = HealthComponent(healthy=False, message=str(exc))

    try:
        redis_ok = await request.app.state.redis.ping()
        components["redis"] = HealthComponent(
            healthy=bool(redis_ok),
            message="connected" if redis_ok else "unavailable",
        )
        overall = overall and bool(redis_ok)
    except Exception as exc:
        overall = False
        components["redis"] = HealthComponent(healthy=False, message=str(exc))

    ml_service = request.app.state.ml_service
    model_ready = bool(getattr(ml_service, "ready", False))
    components["model"] = HealthComponent(
        healthy=model_ready,
        message="loaded" if model_ready else "not loaded",
    )
    overall = overall and model_ready

    payload = HealthResponse(
        status="ok" if overall else "degraded",
        components=components,
        timestamp=datetime.now(timezone.utc),
    )

    return JSONResponse(status_code=200 if overall else 503, content=payload.model_dump(mode="json"))