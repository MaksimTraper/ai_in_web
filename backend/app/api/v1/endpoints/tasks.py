from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.timing import log_stage
from app.db.session import get_db
from app.schemas.task import (
    GenerateRequest,
    TaskCreateResponse,
    TaskListItem,
    TaskListResponse,
    TaskResultResponse,
    TaskStatusResponse,
)
from app.services.task_service import create_generation_task, get_task_by_id, list_recent_tasks
from app.tasks import generate_text

router = APIRouter(prefix="/tasks", tags=["Tasks"])


@router.get("", response_model=TaskListResponse)
async def list_tasks(limit: int = 20, db: AsyncSession = Depends(get_db)) -> TaskListResponse:
    tasks = await list_recent_tasks(db, limit=limit)
    items = [
        TaskListItem(
            task_id=task.id,
            status=task.status,
            prompt=task.prompt[:200],
            model_name=task.model_name,
            duration_ms=task.duration_ms,
            created_at=task.created_at,
            updated_at=task.updated_at,
        )
        for task in tasks
    ]
    return TaskListResponse(items=items, total=len(items))


@router.post("/generate", response_model=TaskCreateResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_task(payload: GenerateRequest, db: AsyncSession = Depends(get_db)) -> TaskCreateResponse:
    if not payload.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    with log_stage("api_create_task_record"):
        task = await create_generation_task(db, payload)

    try:
        with log_stage("api_enqueue_celery", task_id=task.id):
            generate_text.delay(task.id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Queue is unavailable: {exc}") from exc

    return TaskCreateResponse(task_id=task.id, status=task.status, detail="Task accepted and queued")


@router.get("/{task_id}/status", response_model=TaskStatusResponse)
async def get_status(task_id: str, db: AsyncSession = Depends(get_db)) -> TaskStatusResponse:
    task = await get_task_by_id(db, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")

    return TaskStatusResponse(
        task_id=task.id,
        status=task.status,
        created_at=task.created_at,
        updated_at=task.updated_at,
        error_message=task.error_message,
    )


@router.get("/{task_id}/result", response_model=TaskResultResponse)
async def get_result(task_id: str, db: AsyncSession = Depends(get_db)) -> TaskResultResponse:
    task = await get_task_by_id(db, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")

    return TaskResultResponse(
        task_id=task.id,
        status=task.status,
        prompt=task.prompt,
        result_text=task.result_text,
        result_payload=task.result_payload,
        model_name=task.model_name,
        duration_ms=task.duration_ms,
        error_message=task.error_message,
        created_at=task.created_at,
        updated_at=task.updated_at,
    )
