from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from redis.asyncio import Redis

from app.core.config import settings
from app.services.ml_service import get_ml_service

logger = logging.getLogger(__name__)

# lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    redis_client = Redis.from_url(settings.redis_url, decode_responses=True)
    await redis_client.ping()
    app.state.redis = redis_client

    ml_service = get_ml_service(
        model_name=settings.model_name,
        max_new_tokens_limit=settings.max_new_tokens_limit,
    )
    ml_service.load()
    app.state.ml_service = ml_service

    logger.info("Application startup complete")
    try:
        yield
    finally:
        # Graceful Shutdown
        logger.info("Application shutdown started")
        await redis_client.aclose()
        ml_service.close()
        logger.info("Application shutdown complete")