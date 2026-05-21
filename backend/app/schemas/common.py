from datetime import datetime

from pydantic import BaseModel, Field


class HealthComponent(BaseModel):
    healthy: bool = Field(..., description="Component availability flag")
    message: str = Field("", description="Human-readable component message")


class HealthResponse(BaseModel):
    status: str
    components: dict[str, HealthComponent]
    timestamp: datetime


class ErrorResponse(BaseModel):
    detail: str