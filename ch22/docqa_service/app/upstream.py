import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.guard import parse_guard_label
from app.settings import Settings

logger = logging.getLogger("docqa_service")


class UpstreamError(Exception):
    def __init__(self, status_code: int, message: str, err_type: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.err_type = err_type


class GuardError(Exception):
    def __init__(self, message: str, err_type: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.message = message
        self.err_type = err_type
        self.status_code = status_code


def is_context_overflow(response: httpx.Response) -> bool:
    if response.status_code != 400:
        return False
    text = response.text or ""
    return "exceeds the available context size" in text or "context length" in text.lower()


def ollama_root(base_url: str) -> str:
    value = (base_url or "").rstrip("/")
    if value.endswith("/v1"):
        return value[:-3]
    return value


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
        self._root = httpx.AsyncClient(
            base_url=ollama_root(settings.base_url),
            timeout=timeout,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
        await self._root.aclose()

    async def health(self) -> bool:
        try:
            response = await self._client.get("/models")
            return response.status_code < 500
        except httpx.HTTPError:
            return False

    async def warm_up(self) -> bool:
        # 큰 답변 모델을 먼저 올림. 작은 모델이 먼저 있으면 Ollama가 그것을 내리고 큰 모델을 올림
        try:
            await self.chat({"messages": [{"role": "user", "content": "준비"}], "max_tokens": 1})
            return True
        except UpstreamError:
            return False

    async def show_capabilities(self, model: str) -> list[str]:
        # 교체 전에 도구 호출 가능 여부를 봄
        try:
            response = await self._root.post("/api/show", json={"name": model})
        except httpx.HTTPError as exc:
            raise UpstreamError(503, "모델 정보를 읽지 못함", "upstream_unavailable") from exc
        if response.status_code >= 400:
            raise UpstreamError(400, "모델 정보를 읽지 못함", "invalid_request")
        try:
            data = response.json()
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error") from exc
        caps = data.get("capabilities") if isinstance(data, dict) else None
        if not isinstance(caps, list):
            return []
        return [str(item) for item in caps]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        payload = {
            "model": self.settings.embed_model,
            "input": texts,
            "keep_alive": self.settings.keep_alive,
        }
        data = await self._post_json("/embeddings", payload)
        rows = data.get("data")
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error")
        vectors = []
        for row in rows:
            embedding = row.get("embedding") if isinstance(row, dict) else None
            if not isinstance(embedding, list) or not embedding:
                raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error")
            vectors.append([float(x) for x in embedding])
        return vectors

    async def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = dict(payload)
        body["model"] = payload.get("model") or getattr(self, "active_model", None) or self.settings.model
        body.setdefault("temperature", self.settings.default_temperature)
        body.setdefault("seed", self.settings.default_seed)
        body.setdefault("reasoning_effort", "none")
        body["keep_alive"] = self.settings.keep_alive
        body["stream"] = False
        body["truncate"] = False
        return await self._post_json("/chat/completions", body)

    async def classify(self, messages: list[dict[str, str]]) -> str:
        # 분류 모델이 이상하면 통과시키지 않음. 대화만 그대로 보냄
        payload = {
            "model": self.settings.guard_model,
            "messages": messages,
            "max_tokens": 16,
            "temperature": 0,
            "stream": False,
            "truncate": False,
            "keep_alive": self.settings.keep_alive,
        }
        try:
            response = await self._client.post("/chat/completions", json=payload)
        except httpx.TimeoutException as exc:
            raise GuardError("분류 모델 시간 초과임", "guard_timeout") from exc
        except httpx.ConnectError as exc:
            raise GuardError("분류 모델이 꺼져 있음", "guard_unavailable") from exc
        except httpx.HTTPError as exc:
            raise GuardError("분류 모델을 호출하지 못함", "guard_unavailable") from exc
        if is_context_overflow(response):
            raise GuardError("입력이 문맥 길이를 넘음", "context", 400)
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

    async def stream_chat(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        body = dict(payload)
        body["model"] = payload.get("model") or getattr(self, "active_model", None) or self.settings.model
        body.setdefault("temperature", self.settings.default_temperature)
        body.setdefault("seed", self.settings.default_seed)
        body["keep_alive"] = self.settings.keep_alive
        body["stream"] = True
        body["truncate"] = False
        attempts = self.settings.retry_count + 1
        last_error: Exception | None = None
        sent_any = False
        for attempt in range(attempts):
            try:
                async with self._client.stream("POST", "/chat/completions", json=body) as response:
                    if response.status_code >= 400:
                        raise UpstreamError(502, "업스트림이 요청을 거절함", "upstream_error")
                    async for line in response.aiter_lines():
                        sent_any = True
                        yield line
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

    async def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        attempts = self.settings.retry_count + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                response = await self._client.post(path, json=payload)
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
                if not isinstance(data, dict):
                    raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error")
                return data
            except UpstreamError:
                raise
            except httpx.TimeoutException as exc:
                last_error = exc
            except httpx.ConnectError as exc:
                last_error = exc
            except httpx.HTTPError as exc:
                last_error = exc
            if attempt + 1 < attempts:
                await asyncio.sleep(0.05)
        raise _map_error(last_error)


def _extract_content(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        inner = choices[0].get("message") if isinstance(choices[0], dict) else None
        if isinstance(inner, dict) and isinstance(inner.get("content"), str):
            return inner["content"]
    message = data.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return message["content"]
    return None


def _map_error(exc: Exception | None) -> UpstreamError:
    if isinstance(exc, httpx.TimeoutException):
        return UpstreamError(504, "업스트림 시간 초과임", "timeout")
    if isinstance(exc, httpx.ConnectError):
        return UpstreamError(503, "업스트림이 꺼져 있음", "upstream_unavailable")
    return UpstreamError(502, "업스트림 호출이 실패함", "upstream_error")
