from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Iterator

logger = logging.getLogger(__name__)


@contextmanager
def log_stage(stage: str, *, task_id: str | None = None) -> Iterator[None]:
    """Логирование — замер длительности этапа пайплайна."""
    prefix = f"task_id={task_id} " if task_id else ""
    started = time.perf_counter()
    logger.info("%sstage=%s status=started", prefix, stage)
    try:
        yield
    except Exception:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.exception("%sstage=%s status=failed duration_ms=%s", prefix, stage, elapsed_ms)
        raise
    else:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.info("%sstage=%s status=finished duration_ms=%s", prefix, stage, elapsed_ms)
