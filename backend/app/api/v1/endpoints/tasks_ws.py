from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.db.session import AsyncSessionLocal
from app.services.task_service import get_task_by_id

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tasks", tags=["Tasks WebSocket"])

TERMINAL_STATUSES = frozenset({"succeeded", "failed"})
POLL_INTERVAL_SECONDS = 1.0
MAX_WAIT_SECONDS = 120


# WebSocket — проверка статуса задачи
@router.websocket("/{task_id}/ws")
async def watch_task_status(websocket: WebSocket, task_id: str) -> None:
    await websocket.accept()
    elapsed = 0.0

    try:
        while elapsed <= MAX_WAIT_SECONDS:
            async with AsyncSessionLocal() as session:
                task = await get_task_by_id(session, task_id)

            if task is None:
                await websocket.send_json({"task_id": task_id, "status": "not_found", "detail": "Task not found"})
                await websocket.close(code=1008)
                return

            payload = {
                "task_id": task.id,
                "status": task.status,
                "error_message": task.error_message,
                "updated_at": task.updated_at.isoformat(),
            }
            await websocket.send_json(payload)

            if task.status in TERMINAL_STATUSES:
                await websocket.close()
                return

            await asyncio.sleep(POLL_INTERVAL_SECONDS)
            elapsed += POLL_INTERVAL_SECONDS

        await websocket.send_json(
            {
                "task_id": task_id,
                "status": "timeout",
                "detail": "Status polling exceeded time limit",
            }
        )
        await websocket.close(code=1008)
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected for task_id=%s", task_id)
    except Exception:
        logger.exception("WebSocket error for task_id=%s", task_id)
        await websocket.close(code=1011)
