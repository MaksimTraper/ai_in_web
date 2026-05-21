FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /uvx /bin/

ENV UV_SYSTEM_PYTHON=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# Оптимизация сборок — кэш слоёв зависимостей (uv)
COPY pyproject.toml ./
RUN mkdir -p app && touch app/__init__.py
RUN uv pip install --system .

COPY alembic.ini ./
COPY alembic ./alembic
COPY app ./app
RUN uv pip install --system --no-deps --force-reinstall .

EXPOSE 8000
