import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
import numpy as np

from app.settings import Settings

logger = logging.getLogger("rag_api")


class UpstreamError(Exception):
    def __init__(self, status_code: int, message: str, err_type: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.err_type = err_type


class UpstreamClient:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.settings = settings
        self._client = httpx.AsyncClient(
            base_url=settings.base_url,
            timeout=httpx.Timeout(settings.timeout_s),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def health(self) -> bool:
        try:
            response = await self._client.get("/models")
            return response.status_code < 500
        except httpx.HTTPError:
            return False

    async def embed(self, texts: list[str]) -> np.ndarray:
        payload = {"model": self.settings.embed_model, "input": texts}
        data = await self._post_json("/embeddings", payload)
        rows = data.get("data")
        if not isinstance(rows, list) or not rows:
            raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error")
        if len(rows) != len(texts):
            raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error")
        ordered: list[list[float] | None] = [None] * len(texts)
        dim = None
        for row in rows:
            if not isinstance(row, dict):
                raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error")
            emb = row.get("embedding")
            idx = row.get("index")
            if not isinstance(emb, list) or not isinstance(idx, int):
                raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error")
            if idx < 0 or idx >= len(texts) or ordered[idx] is not None:
                raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error")
            if idx != rows.index(row):
                raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error")
            if dim is None:
                dim = len(emb)
            if len(emb) != dim or dim == 0:
                raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error")
            ordered[idx] = emb
        if any(item is None for item in ordered):
            raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error")
        arr = np.array(ordered, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def _chat_payload(self, messages: list[dict[str, str]], stream: bool) -> dict[str, Any]:
        return {
            "model": self.settings.chat_model,
            "messages": messages,
            "temperature": 0,
            "seed": 42,
            "stream": stream,
            "max_tokens": self.settings.max_tokens,
            "reasoning_effort": "none",
        }

    async def chat(self, messages: list[dict[str, str]]) -> tuple[str, str | None]:
        payload = self._chat_payload(messages, stream=False)
        data = await self._post_json("/chat/completions", payload)
        try:
            choice = data["choices"][0]
            content = (choice.get("message") or {}).get("content") or ""
            finish = choice.get("finish_reason")
            return content, finish if isinstance(finish, str) else None
        except (KeyError, IndexError, TypeError) as exc:
            raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error") from exc

    async def stream_chat(self, messages: list[dict[str, str]]) -> AsyncIterator[tuple[str, str | None]]:
        payload = self._chat_payload(messages, stream=True)
        attempts = self.settings.retry_count + 1
        last_error: Exception | None = None
        sent_any = False
        for attempt in range(attempts):
            try:
                async with self._client.stream("POST", "/chat/completions", json=payload) as response:
                    if response.status_code >= 400:
                        raise UpstreamError(502, "업스트림이 요청을 거절함", "upstream_error")
                    saw_done = False
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        if line.startswith("data:"):
                            data = line[5:].strip()
                            if data == "[DONE]":
                                saw_done = True
                                return
                            try:
                                obj = json.loads(data)
                            except json.JSONDecodeError as exc:
                                raise UpstreamError(502, "업스트림 응답이 올바르지 않음", "upstream_error") from exc
                            choice = (obj.get("choices") or [{}])[0]
                            delta = ((choice.get("delta") or {}).get("content"))
                            finish = choice.get("finish_reason")
                            finish_s = finish if isinstance(finish, str) else None
                            if delta:
                                sent_any = True
                                yield delta, finish_s
                            elif finish_s:
                                yield "", finish_s
                    if not saw_done:
                        raise UpstreamError(502, "스트림이 완료되지 않음", "upstream_error")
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


def _map_error(exc: Exception | None) -> UpstreamError:
    if isinstance(exc, httpx.TimeoutException):
        return UpstreamError(504, "업스트림 시간 초과임", "timeout")
    if isinstance(exc, httpx.ConnectError):
        return UpstreamError(503, "업스트림이 꺼져 있음", "upstream_unavailable")
    return UpstreamError(502, "업스트림 호출이 실패함", "upstream_error")
