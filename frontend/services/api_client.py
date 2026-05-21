from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import requests

try:
    from websocket import WebSocketTimeoutException, create_connection
except ImportError:
    create_connection = None
    WebSocketTimeoutException = Exception


class APIClientError(RuntimeError):
    pass


class BackendUnavailable(APIClientError):
    pass


class APIClient:
    def __init__(self, base_url: str | None = None, timeout: int = 10) -> None:
        self.base_url = (base_url or os.getenv("API_BASE_URL", "http://proxy/api/v1")).rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def _ws_url(self, path: str) -> str:
        parsed = urlparse(self.base_url)
        scheme = "wss" if parsed.scheme == "https" else "ws"
        base = f"{scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
        return f"{base}/{path.lstrip('/')}"

    def _request(self, method: str, path: str, json: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        try:
            response = self.session.request(method=method, url=url, json=json, timeout=self.timeout)
        except requests.RequestException as exc:
            raise BackendUnavailable(f"Backend is unreachable: {exc}") from exc

        if response.status_code >= 500:
            raise BackendUnavailable(f"Backend error {response.status_code}: {response.text}")

        if response.status_code >= 400:
            try:
                payload = response.json()
                detail = payload.get("detail", response.text)
            except Exception:
                detail = response.text
            raise APIClientError(f"{response.status_code}: {detail}")

        try:
            return response.json()
        except ValueError as exc:
            raise APIClientError("Invalid JSON response from backend") from exc

    def health(self) -> dict[str, Any]:
        return self._request("GET", "health")

    def create_generation_task(self, prompt: str, creativity: float, max_new_tokens: int) -> dict[str, Any]:
        return self._request(
            "POST",
            "tasks/generate",
            json={"prompt": prompt, "creativity": creativity, "max_new_tokens": max_new_tokens},
        )

    def get_task_status(self, task_id: str) -> dict[str, Any]:
        return self._request("GET", f"tasks/{task_id}/status")

    def get_task_result(self, task_id: str) -> dict[str, Any]:
        return self._request("GET", f"tasks/{task_id}/result")

    def list_tasks(self, limit: int = 10) -> dict[str, Any]:
        return self._request("GET", f"tasks?limit={limit}")

    def watch_task_status_ws(
        self,
        task_id: str,
        on_update: Callable[[dict[str, Any]], None],
        *,
        timeout_seconds: int = 120,
    ) -> dict[str, Any]:
        if create_connection is None:
            raise APIClientError("websocket-client is not installed")

        url = self._ws_url(f"tasks/{task_id}/ws")
        connection = None
        last_payload: dict[str, Any] = {"task_id": task_id, "status": "unknown"}

        try:
            connection = create_connection(url, timeout=timeout_seconds)
            while True:
                try:
                    raw = connection.recv()
                except WebSocketTimeoutException as exc:
                    raise APIClientError("WebSocket timeout while waiting for task status") from exc

                if not raw:
                    break

                payload = json.loads(raw)
                last_payload = payload
                on_update(payload)

                status = payload.get("status")
                if status in {"succeeded", "failed", "not_found", "timeout"}:
                    if status == "not_found":
                        raise APIClientError("Task not found")
                    if status == "timeout":
                        raise APIClientError(payload.get("detail", "Task status timeout"))
                    return payload
        except APIClientError:
            raise
        except Exception as exc:
            raise BackendUnavailable(f"WebSocket connection failed: {exc}") from exc
        finally:
            if connection is not None:
                connection.close()

        return last_payload

    def wait_for_task(
        self,
        task_id: str,
        on_update: Callable[[dict[str, Any]], None],
        *,
        prefer_websocket: bool = True,
        poll_interval: float = 2.0,
        max_attempts: int = 60,
    ) -> str:
        if prefer_websocket:
            try:
                payload = self.watch_task_status_ws(task_id, on_update)
                return str(payload.get("status", "unknown"))
            except (BackendUnavailable, APIClientError):
                pass

        final_status = "unknown"
        for _ in range(max_attempts):
            status_payload = self.get_task_status(task_id)
            on_update(status_payload)
            final_status = str(status_payload.get("status", "unknown"))
            if final_status in {"succeeded", "failed"}:
                return final_status
            time.sleep(poll_interval)

        return final_status
