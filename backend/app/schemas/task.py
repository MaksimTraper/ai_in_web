from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TaskStatusValue = Literal["pending", "started", "succeeded", "failed"]

# Валидация
class GenerateRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "prompt": "Explain why deterministic pipeline design matters.",
                "creativity": 0.7,
                "max_new_tokens": 128,
            }
        }
    )

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="User prompt for generation",
        examples=["Write a short project summary"],
    )
    creativity: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="Controls diversity of the generated text",
        examples=[0.2, 0.8],
    )
    max_new_tokens: int = Field(
        128,
        ge=16,
        le=512,
        description="Upper limit for generated tokens/words",
        examples=[64, 128],
    )


class TaskCreateResponse(BaseModel):
    task_id: str
    status: TaskStatusValue
    detail: str


class TaskStatusResponse(BaseModel):
    task_id: str
    status: TaskStatusValue
    created_at: datetime
    updated_at: datetime
    error_message: str | None = None


class TaskListItem(BaseModel):
    task_id: str
    status: TaskStatusValue
    prompt: str
    model_name: str | None = None
    duration_ms: int | None = None
    created_at: datetime
    updated_at: datetime


class TaskListResponse(BaseModel):
    items: list[TaskListItem]
    total: int


class TaskResultResponse(BaseModel):
    task_id: str
    status: TaskStatusValue
    prompt: str
    result_text: str | None = None
    result_payload: dict | None = None
    model_name: str | None = None
    duration_ms: int | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime