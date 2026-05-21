from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "ml-service"
    api_prefix: str = "/api"
    debug: bool = False
    log_level: str = "INFO"

    database_url: str = "postgresql+asyncpg://app:app@postgres:5432/app_db"
    redis_url: str = "redis://redis:6379/0"

    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    model_name: str = "toy-generator-v1"
    model_path: str = "/models"
    max_new_tokens_limit: int = 512
    task_timeout_seconds: int = 120
    secret_key: str = "change-me"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()