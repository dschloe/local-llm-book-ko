import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.settings import Settings

logger = logging.getLogger("chat_api")


class UpstreamError(Exception):
    def __init__(self, status_code: int, message: str, err_type: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.err_type = err_type


def build_payload(settings: Settings, body: dict[str, Any]) -> dict[str, Any]:
    # 기본 모델과 생성 값을 채움
    payload = dict(body)
    payload["model"] = body.get("model") or settings.model
    if payload.get("temperature") is None:
        payload["temperature"] = settings.default_temperature
    if payload.get("seed") is None:
        payload["seed"] = settings.default_seed
    if payload.get("reasoning_effort") is None:
        payload["reasoning_effort"] = "none"
    payload["keep_alive"] = settings.keep_alive
    return payload


class UpstreamClient:
    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        timeout = httpx.Timeout(settings.timeout_s)
        self.settings = settings
        self._client = httpx.AsyncClient(
            base_url=settings.base_url,
            timeout=timeout,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def health(self) -> bool:
        # 업스트림 모델 목록으로 생존을 확인함
        try:
            response = await self._client.get("/models")
            return response.status_code < 500
        except httpx.HTTPError:
            return False

    async def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        # 시간 초과와 연결 실패는 정해진 횟수만큼 다시 시도함
        attempts = self.settings.retry_count + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                response = await self._client.post("/chat/completions", json=payload)
                if response.status_code >= 500:
                    raise UpstreamError(502, "업스트림이 응답하지 않음", "upstream_error")
                if response.status_code >= 400:
                    raise UpstreamError(502, "업스트림이 요청을 거절함", "upstream_error")
                try:
                    data = response.json()
                except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                    raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error") from exc
                if not isinstance(data, dict):
                    raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error")
                return data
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

    async def stream_chat(self, payload: dict[str, Any]) -> AsyncIterator[bytes]:
        # 첫 조각을 보내기 전에만 다시 연결함
        stream_payload = dict(payload)
        stream_payload["stream"] = True
        attempts = self.settings.retry_count + 1
        last_error: Exception | None = None
        sent_any = False
        for attempt in range(attempts):
            try:
                async with self._client.stream(
                    "POST", "/chat/completions", json=stream_payload
                ) as response:
                    if response.status_code >= 500:
                        raise UpstreamError(502, "업스트림이 응답하지 않음", "upstream_error")
                    if response.status_code >= 400:
                        raise UpstreamError(502, "업스트림이 요청을 거절함", "upstream_error")
                    async for chunk in response.aiter_bytes():
                        sent_any = True
                        yield chunk
                    return
            except UpstreamError:
                raise
            except httpx.TimeoutException as exc:
                last_error = exc
            except httpx.ConnectError as exc:
                last_error = exc
            except httpx.HTTPError as exc:
                last_error = exc
            if sent_any:
                raise _map_error(last_error)
            logger.info("업스트림 스트림 실패 재시도 %s", attempt + 1)
            if attempt + 1 < attempts:
                await asyncio.sleep(0.05)
        raise _map_error(last_error)


def _map_error(exc: Exception | None) -> UpstreamError:
    if isinstance(exc, httpx.TimeoutException):
        return UpstreamError(504, "업스트림 시간 초과임", "timeout")
    if isinstance(exc, httpx.ConnectError):
        return UpstreamError(503, "업스트림이 꺼져 있음", "upstream_unavailable")
    return UpstreamError(502, "업스트림 호출이 실패함", "upstream_error")
