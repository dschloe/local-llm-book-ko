import asyncio
import json
import logging
from typing import Any

import httpx

from app.guard import parse_guard_label
from app.settings import Settings

logger = logging.getLogger("secure_api")


class UpstreamError(Exception):
    def __init__(self, status_code: int, message: str, err_type: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.err_type = err_type


class GuardError(Exception):
    def __init__(self, message: str, err_type: str) -> None:
        super().__init__(message)
        self.message = message
        self.err_type = err_type


def is_context_overflow(response: httpx.Response) -> bool:
    # Ollama가 문맥 초과를 400과 이 문구로 알림
    if response.status_code != 400:
        return False
    text = response.text or ""
    return "exceeds the available context size" in text


def _model_names(data: Any) -> set[str]:
    # /api/tags 에서 모델 이름만 모음
    names: set[str] = set()
    if not isinstance(data, dict):
        return names
    for item in data.get("models") or []:
        if isinstance(item, dict):
            name = item.get("name") or item.get("model")
            if isinstance(name, str) and name:
                names.add(name)
    return names


class UpstreamClient:
    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self._client = httpx.AsyncClient(
            base_url=settings.ollama_url,
            timeout=httpx.Timeout(settings.timeout_s),
            transport=transport,
        )
        self._guard = httpx.AsyncClient(
            base_url=settings.ollama_url,
            timeout=httpx.Timeout(settings.guard_timeout_s),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
        await self._guard.aclose()

    async def health(self) -> bool:
        # 두 모델이 실제로 있는지 봄. 이름은 호출 쪽에 넘기지 않음
        try:
            response = await self._client.get("/api/tags")
            if response.status_code >= 500:
                return False
            try:
                data = response.json()
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
                return False
            names = _model_names(data)
            return self.settings.model in names and self.settings.guard_model in names
        except httpx.HTTPError:
            return False

    async def chat(self, messages: list[dict[str, str]]) -> str:
        # 생성 모델에 답 전체를 받음
        payload = {
            "model": self.settings.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "truncate": False,
            "keep_alive": self.settings.keep_alive,
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": self.settings.num_ctx,
                "num_predict": self.settings.num_predict,
            },
        }
        attempts = self.settings.retry_count + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                response = await self._client.post("/api/chat", json=payload)
                if is_context_overflow(response):
                    raise UpstreamError(400, "입력이 문맥 길이를 넘음", "context")
                if response.status_code >= 500:
                    raise UpstreamError(502, "업스트림이 응답하지 않음", "upstream_error")
                if response.status_code >= 400:
                    raise UpstreamError(502, "업스트림이 요청을 거절함", "upstream_error")
                try:
                    data = response.json()
                except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                    raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error") from exc
                content = _extract_content(data)
                if content is None:
                    raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error")
                return content
            except UpstreamError:
                raise
            except httpx.TimeoutException as exc:
                last_error = exc
                logger.info("업스트림 시간 초과 재시도 %s", attempt + 1)
            except httpx.ConnectError as exc:
                last_error = exc
                logger.info("업스트림 연결 실패 재시도 %s", attempt + 1)
            except httpx.HTTPError as exc:
                last_error = exc
                logger.info("업스트림 통신 실패 재시도 %s", attempt + 1)
            if attempt + 1 < attempts:
                await asyncio.sleep(0.05)
        raise _map_error(last_error)

    async def classify(self, messages: list[dict[str, str]]) -> str:
        # 분류 모델이 이상하면 통과시키지 않음
        payload = {
            "model": self.settings.guard_model,
            "messages": messages,
            "stream": False,
            "think": False,
            "truncate": False,
            "keep_alive": self.settings.keep_alive,
            "options": {
                "temperature": 0,
                "num_ctx": self.settings.guard_num_ctx,
                "num_predict": self.settings.guard_num_predict,
            },
        }
        try:
            response = await self._guard.post("/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise GuardError("분류 모델 시간 초과임", "guard_timeout") from exc
        except httpx.ConnectError as exc:
            raise GuardError("분류 모델이 꺼져 있음", "guard_unavailable") from exc
        except httpx.HTTPError as exc:
            raise GuardError("분류 모델을 호출하지 못함", "guard_unavailable") from exc
        if is_context_overflow(response):
            raise GuardError("입력이 문맥 길이를 넘음", "context")
        if response.status_code >= 400:
            raise GuardError("분류 모델이 응답하지 않음", "guard_unavailable")
        try:
            data = response.json()
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            raise GuardError("분류 답을 알 수 없음", "guard_unknown") from exc
        content = _extract_content(data)
        if content is None:
            raise GuardError("분류 답을 알 수 없음", "guard_unknown")
        try:
            return parse_guard_label(content)
        except ValueError as exc:
            raise GuardError("분류 답을 알 수 없음", "guard_unknown") from exc


def _extract_content(data: Any) -> str | None:
    # Ollama 채팅 답에서 본문만 꺼냄
    if not isinstance(data, dict):
        return None
    message = data.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return message["content"]
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        inner = choices[0].get("message") if isinstance(choices[0], dict) else None
        if isinstance(inner, dict) and isinstance(inner.get("content"), str):
            return inner["content"]
    return None


def _map_error(exc: Exception | None) -> UpstreamError:
    if isinstance(exc, httpx.TimeoutException):
        return UpstreamError(504, "업스트림 시간 초과임", "timeout")
    if isinstance(exc, httpx.ConnectError):
        return UpstreamError(503, "업스트림이 꺼져 있음", "upstream_unavailable")
    return UpstreamError(502, "업스트림 호출이 실패함", "upstream_error")
