from __future__ import annotations

import asyncio
import logging

from app.celery_app import celery
from app.core.config import settings
from app.core.timing import log_stage
from app.db.session import AsyncSessionLocal
from app.services.ml_service import get_ml_service
from app.services.task_service import get_task_by_id, mark_failed, mark_started, mark_succeeded

logger = logging.getLogger(__name__)

# Асинхронная очередь задач
async def _run_generation(task_id: str) -> dict:
    with log_stage("worker_load_task", task_id=task_id):
        async with AsyncSessionLocal() as session:
            task = await get_task_by_id(session, task_id)
            if task is None:
                return {"status": "missing", "task_id": task_id}
            await mark_started(session, task)
            prompt = task.prompt
            creativity = float(task.creativity)
            max_new_tokens = int(task.max_new_tokens)

    service = get_ml_service(
        model_name=settings.model_name,
        max_new_tokens_limit=settings.max_new_tokens_limit,
    )
    if not service.ready:
        service.load()

    try:
        with log_stage("worker_ml_generate", task_id=task_id):
            result = service.generate(prompt=prompt, creativity=creativity, max_new_tokens=max_new_tokens)
    except Exception as exc:
        with log_stage("worker_mark_failed", task_id=task_id):
            async with AsyncSessionLocal() as session:
                task = await get_task_by_id(session, task_id)
                if task is not None:
                    await mark_failed(session, task, str(exc))
        raise

    with log_stage("worker_persist_result", task_id=task_id):
        async with AsyncSessionLocal() as session:
            task = await get_task_by_id(session, task_id)
            if task is not None:
                await mark_succeeded(session, task, result)

    return {
        "status": "succeeded",
        "task_id": task_id,
        "metrics": result.metrics,
    }


@celery.task(bind=True, name="app.tasks.generate_text")
def generate_text(self, task_id: str) -> dict:
    logger.info("Celery task started: %s", task_id)
    return asyncio.run(_run_generation(task_id))
