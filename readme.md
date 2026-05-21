# ML Web Service

Веб-сервис генерации текста: **FastAPI + Celery + Redis + PostgreSQL + Streamlit + Nginx** + **Prometheus/Grafana**.

Запрос → задача в БД → очередь Celery → ML-генерация → результат через REST, WebSocket или UI.

## Архитектура

```text
User → Nginx (:80)
         ├── /api/*  → FastAPI (backend)
         └── /*      → Streamlit (frontend)

FastAPI → PostgreSQL, Redis
Celery Worker → MLService.generate() → PostgreSQL

Prometheus → /metrics
Grafana    → дашборды RPS / latency
```

**Сети:** `frontend_net` (proxy, UI, API — UI без доступа к Redis), `backend_net` (API, worker, Postgres, Redis, мониторинг).

## Быстрый старт

```bash
cp .env.example .env
docker compose up --build -d
```

Проверка:

```bash
docker compose ps
curl http://localhost/api/v1/health
```

| Сервис | URL |
|--------|-----|
| UI | http://localhost/ |
| Swagger | http://localhost/api/docs |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |

Логин Grafana: `admin` / `admin` (см. `.env`).

### Масштабирование

```bash
docker compose up --build -d --scale backend=2 --scale worker=2
```

Windows:

```powershell
.\scripts\up.ps1 -BackendReplicas 2 -WorkerReplicas 2
```

## API (cURL)

**Health:**

```bash
curl http://localhost/api/v1/health
```

**Создать задачу (202):**

```bash
curl -X POST http://localhost/api/v1/tasks/generate \
  -H "Content-Type: application/json" \
  -d "{\"prompt\":\"Explain Docker Compose\",\"creativity\":0.5,\"max_new_tokens\":128}"
```

**Список задач:**

```bash
curl "http://localhost/api/v1/tasks?limit=10"
```

**Статус / результат:**

```bash
curl http://localhost/api/v1/tasks/<TASK_ID>/status
curl http://localhost/api/v1/tasks/<TASK_ID>/result
```

**WebSocket статус:**

```bash
wscat -c ws://localhost/api/v1/tasks/<TASK_ID>/ws
```

**Метрики:**

```bash
curl http://localhost/metrics
```

## Стек

| Слой | Технологии |
|------|------------|
| Backend | FastAPI, Pydantic, SQLAlchemy, Alembic, Celery, uv |
| Frontend | Streamlit, requests, websocket-client |
| Infra | Docker Compose, Nginx, Prometheus, Grafana |

## Структура

- `backend/` — API, worker, Alembic, ML (`app/services/ml_service.py`)
- `frontend/` — Streamlit UI
- `proxy/` — Nginx
- `monitoring/` — Prometheus, Grafana

Подробнее: `datasource.yml`.

## Остановка

```bash
docker compose down
```

Данные в volumes (`pgdata`, `redisdata`, `modeldata`) сохраняются.
