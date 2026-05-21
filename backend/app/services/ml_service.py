from __future__ import annotations

import hashlib
import logging
import random
import re
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone

from app.core.exceptions import ModelUnavailableError
from app.core.timing import log_stage

logger = logging.getLogger(__name__)

# Изоляция ML-логики
@dataclass(slots=True)
class GenerationResult:
    text: str
    prompt_tokens: int
    output_tokens: int
    duration_ms: int
    creativity: float
    model_name: str
    generated_at: str

    @property
    def metrics(self) -> dict:
        data = asdict(self)
        data.pop("text")
        return data


class MLService:
    def __init__(self, model_name: str, max_new_tokens_limit: int) -> None:
        self.model_name = model_name
        self.max_new_tokens_limit = max_new_tokens_limit
        self.ready = False
        self.loaded_at: datetime | None = None

    def load(self) -> None:
        if self.ready:
            return
        self.ready = True
        self.loaded_at = datetime.now(timezone.utc)
        logger.info("ML service loaded: %s", self.model_name)

    def close(self) -> None:
        self.ready = False
        logger.info("ML service closed: %s", self.model_name)

    def generate(self, prompt: str, creativity: float, max_new_tokens: int) -> GenerationResult:
        if not self.ready:
            raise ModelUnavailableError("Model is not loaded")

        normalized_prompt = " ".join(prompt.split())
        if not normalized_prompt:
            raise ValueError("Prompt cannot be empty")

        token_budget = max(16, min(max_new_tokens, self.max_new_tokens_limit))
        prompt_tokens = len(normalized_prompt.split())
        seed_material = f"{normalized_prompt}|{creativity:.4f}|{token_budget}|{self.model_name}"
        seed = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest(), 16) % (2**32)
        rng = random.Random(seed)

        start = time.perf_counter()
        with log_stage("ml_inference"):
            words = re.findall(r"\w+|[^\w\s]", normalized_prompt, flags=re.UNICODE)
            if not words:
                words = normalized_prompt.split()

            vocab = [
                "структурный",
                "точный",
                "устойчивый",
                "проверяемый",
                "масштабируемый",
                "согласованный",
                "прозрачный",
                "практичный",
                "надёжный",
                "обоснованный",
            ]

            sentence_count = max(1, min(5, 1 + int(creativity * 4)))
            fragments: list[str] = []
            for idx in range(sentence_count):
                sample_size = max(1, min(len(words), 3 + int(creativity * 4)))
                sample = rng.sample(words, k=sample_size)
                adjective = rng.choice(vocab)
                fragments.append(f"Итерация {idx + 1}: {adjective} акцент на {' '.join(sample)}.")

            header = f"Модель {self.model_name} обработала запрос:"
            footer = (
                "Вывод получен в рамках ограниченного токен-бюджета "
                f"{token_budget} и параметра creativity={creativity:.2f}."
            )
            text = "\n".join([header, normalized_prompt, "", *fragments, "", footer])

            tokens = text.split()
            if len(tokens) > token_budget:
                text = " ".join(tokens[:token_budget])

        duration_ms = max(1, int((time.perf_counter() - start) * 1000))
        output_tokens = len(text.split())

        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            duration_ms=duration_ms,
            creativity=creativity,
            model_name=self.model_name,
            generated_at=datetime.now(timezone.utc).isoformat(),
        )


_service: MLService | None = None


def get_ml_service(model_name: str = "toy-generator-v1", max_new_tokens_limit: int = 512) -> MLService:
    global _service
    if _service is None:
        _service = MLService(model_name=model_name, max_new_tokens_limit=max_new_tokens_limit)
    return _service