import logging

from celery import Celery
from celery.signals import worker_shutdown, worker_shutting_down

from app.core.config import settings

logger = logging.getLogger(__name__)

celery = Celery(
    "ml_service",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["app.tasks"],
)

celery.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    worker_cancel_long_running_tasks_on_connection_loss=False,
    broker_transport_options={"visibility_timeout": settings.task_timeout_seconds},
)


@worker_shutting_down.connect
def on_worker_shutting_down(sig=None, how=None, exitcode=None, **kwargs) -> None:
    logger.info("Celery worker shutting down (signal=%s, how=%s)", sig, how)


@worker_shutdown.connect
def on_worker_shutdown(**kwargs) -> None:
    from app.services.ml_service import get_ml_service

    service = get_ml_service(
        model_name=settings.model_name,
        max_new_tokens_limit=settings.max_new_tokens_limit,
    )
    service.close()
    logger.info("Celery worker shutdown complete")
