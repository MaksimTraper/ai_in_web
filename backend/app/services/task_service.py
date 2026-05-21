from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import GenerationTask, TaskStatus
from app.schemas.task import GenerateRequest
from app.services.ml_service import GenerationResult

# ORM
async def create_generation_task(session: AsyncSession, payload: GenerateRequest) -> GenerationTask:
    task = GenerationTask(
        prompt=payload.prompt,
        creativity=payload.creativity,
        max_new_tokens=payload.max_new_tokens,
        status=TaskStatus.PENDING.value,
    )
    session.add(task)
    await session.commit()
    await session.refresh(task)
    return task


async def get_task_by_id(session: AsyncSession, task_id: str) -> GenerationTask | None:
    result = await session.execute(select(GenerationTask).where(GenerationTask.id == task_id))
    return result.scalar_one_or_none()


async def list_recent_tasks(session: AsyncSession, limit: int = 20) -> list[GenerationTask]:
    limit = max(1, min(limit, 100))
    result = await session.execute(
        select(GenerationTask).order_by(GenerationTask.created_at.desc()).limit(limit)
    )
    return list(result.scalars().all())


async def mark_started(session: AsyncSession, task: GenerationTask) -> GenerationTask:
    task.status = TaskStatus.STARTED.value
    task.error_message = None
    await session.commit()
    await session.refresh(task)
    return task


async def mark_succeeded(session: AsyncSession, task: GenerationTask, result: GenerationResult) -> GenerationTask:
    task.status = TaskStatus.SUCCEEDED.value
    task.result_text = result.text
    task.result_payload = result.metrics
    task.model_name = result.model_name
    task.duration_ms = result.duration_ms
    task.error_message = None
    await session.commit()
    await session.refresh(task)
    return task


async def mark_failed(session: AsyncSession, task: GenerationTask, error_message: str) -> GenerationTask:
    task.status = TaskStatus.FAILED.value
    task.error_message = error_message[:2000]
    await session.commit()
    await session.refresh(task)
    return task