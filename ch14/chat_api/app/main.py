import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Receive, Scope, Send

from app.cache import ResponseCache
from app.errors import (
    error_body,
    http_exception_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)
from app.schema_check import (
    SchemaError,
    extract_json_schema,
    parse_json_content,
    validate_against_schema,
)
from app.schemas import ChatRequest
from app.settings import Settings, load_settings
from app.upstream import UpstreamClient, UpstreamError, build_payload

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger("chat_api")


class Slot:
    def __init__(self, limiter: asyncio.Semaphore) -> None:
        self._limiter = limiter
        self._released = False

    def release(self) -> None:
        # 자리는 한 번만 돌려줌
        if self._released:
            return
        self._released = True
        self._limiter.release()


class SlotStreamingResponse(StreamingResponse):
    def __init__(
        self,
        content: AsyncIterator[bytes],
        slot: Slot,
        rest: AsyncIterator[bytes],
        **kwargs: Any,
    ) -> None:
        self._slot = slot
        self._rest = rest
        super().__init__(content, **kwargs)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._rest.aclose()
            self._slot.release()


def create_app(
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    cache = ResponseCache(settings.cache_max_size, settings.cache_ttl_s)
    limiter = asyncio.Semaphore(max(1, settings.max_concurrency))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = UpstreamClient(settings, transport=transport)
        app.state.client = client
        app.state.settings = settings
        app.state.cache = cache
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(title="chat_api", lifespan=lifespan)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    @app.get("/health")
    async def health() -> JSONResponse:
        ok = await app.state.client.health()
        if not ok:
            return JSONResponse(
                status_code=503,
                content={"status": "unavailable"},
            )
        return JSONResponse(status_code=200, content={"status": "ok"})

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatRequest, request: Request):
        try:
            schema = extract_json_schema(body.response_format)
        except SchemaError:
            raise StarletteHTTPException(
                status_code=400,
                detail=error_body("잘못된 입력임", "invalid_request"),
            )

        if body.stream and schema is not None:
            raise StarletteHTTPException(
                status_code=400,
                detail=error_body("스트리밍과 구조화 출력은 함께 쓰지 않음", "invalid_request"),
            )

        payload = build_payload(settings, body.model_dump(exclude_none=True))
        temperature = float(payload.get("temperature", settings.default_temperature))
        cacheable = (not body.stream) and temperature == 0.0
        cache_key = cache.make_key(_cache_payload(payload)) if cacheable else None

        if cache_key:
            hit = cache.get(cache_key)
            if hit is not None:
                logger.info("캐시에서 응답을 돌려줌")
                return JSONResponse(content=hit)

        slot = Slot(limiter)
        try:
            await asyncio.wait_for(limiter.acquire(), timeout=settings.timeout_s)
        except TimeoutError:
            raise StarletteHTTPException(
                status_code=429,
                detail=error_body("동시 요청이 가득 참", "rate_limited"),
            )

        if await request.is_disconnected():
            slot.release()
            raise StarletteHTTPException(
                status_code=499,
                detail=error_body("클라이언트가 요청을 끊음", "client_closed"),
            )

        if body.stream:
            try:
                first, rest = await _prime_stream(app, request, payload)
            except UpstreamError as exc:
                slot.release()
                raise StarletteHTTPException(
                    status_code=exc.status_code,
                    detail=error_body(exc.message, exc.err_type),
                )
            except Exception:
                slot.release()
                raise
            return SlotStreamingResponse(
                _stream_with_limit(request, first, rest, slot.release),
                slot,
                rest,
                media_type="text/event-stream",
            )

        try:
            data = await _complete_with_schema(app, request, payload, schema)
            if cache_key and _content_ok(data, schema):
                cache.set(cache_key, data)
            usage = data.get("usage") if isinstance(data, dict) else None
            logger.info(
                "채팅 완료 stream=%s cached=%s tokens=%s",
                False,
                False,
                (usage or {}).get("total_tokens"),
            )
            return JSONResponse(content=data)
        except UpstreamError as exc:
            raise StarletteHTTPException(
                status_code=exc.status_code,
                detail=error_body(exc.message, exc.err_type),
            )
        except SchemaError:
            raise StarletteHTTPException(
                status_code=502,
                detail=error_body("구조화 출력이 스키마와 맞지 않음", "schema_error"),
            )
        finally:
            slot.release()

    return app


def _cache_payload(payload: dict[str, Any]) -> dict[str, Any]:
    # 캐시 키에서 스트리밍 여부만 뺌
    copied = dict(payload)
    copied.pop("stream", None)
    return copied


def _content_ok(data: dict[str, Any], schema: dict[str, Any] | None) -> bool:
    if schema is None:
        return True
    try:
        _validate_completion(data, schema)
        return True
    except (SchemaError, json.JSONDecodeError, KeyError, IndexError, TypeError):
        return False


def _validate_completion(data: dict[str, Any], schema: dict[str, Any]) -> None:
    try:
        content = data["choices"][0]["message"]["content"]
        parsed = parse_json_content(content)
        validate_against_schema(parsed, schema)
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise SchemaError("구조화 출력이 스키마와 맞지 않음") from exc


def _wrong_content(data: dict[str, Any]) -> str:
    # 재시도에 넣을 틀린 답을 꺼냄
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return ""
    if content is None:
        return ""
    return content if isinstance(content, str) else str(content)


async def _complete_with_schema(
    app: FastAPI,
    request: Request,
    payload: dict[str, Any],
    schema: dict[str, Any] | None,
) -> dict[str, Any]:
    data = await _call_or_cancel(app, request, payload)
    if schema is None:
        return data
    try:
        _validate_completion(data, schema)
        return data
    except SchemaError as exc:
        logger.info("구조화 출력이 맞지 않아 한 번 다시 요청함")
        retry_payload = dict(payload)
        messages = list(payload.get("messages") or [])
        messages.append({"role": "assistant", "content": _wrong_content(data)})
        messages.append(
            {
                "role": "user",
                "content": f"JSON이 스키마와 맞지 않음. {exc}. 지정한 형식으로 다시 답함",
            }
        )
        retry_payload["messages"] = messages
        data = await _call_or_cancel(app, request, retry_payload)
        _validate_completion(data, schema)
        return data


async def _call_or_cancel(app: FastAPI, request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    task = asyncio.create_task(app.state.client.chat(payload))
    try:
        while True:
            if await request.is_disconnected():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
                raise UpstreamError(499, "클라이언트가 요청을 끊음", "client_closed")
            done, _ = await asyncio.wait({task}, timeout=0.1)
            if task in done:
                return task.result()
    except asyncio.CancelledError:
        task.cancel()
        raise


async def _prime_stream(
    app: FastAPI,
    request: Request,
    payload: dict[str, Any],
) -> tuple[bytes | None, AsyncIterator[bytes]]:
    # 첫 조각을 받은 뒤에만 응답을 시작함
    agen = app.state.client.stream_chat(payload)
    first_task = asyncio.create_task(agen.__anext__())
    try:
        while True:
            if await request.is_disconnected():
                first_task.cancel()
                try:
                    await first_task
                except (asyncio.CancelledError, Exception, StopAsyncIteration):
                    pass
                await agen.aclose()
                raise UpstreamError(499, "클라이언트가 요청을 끊음", "client_closed")
            done, _ = await asyncio.wait({first_task}, timeout=0.1)
            if first_task in done:
                try:
                    first = first_task.result()
                except StopAsyncIteration:
                    return None, agen
                return first, agen
    except asyncio.CancelledError:
        first_task.cancel()
        await agen.aclose()
        raise
    except Exception:
        if not first_task.done():
            first_task.cancel()
        await agen.aclose()
        raise


async def _stream_with_limit(
    request: Request,
    first: bytes | None,
    rest: AsyncIterator[bytes],
    release: Callable[[], None],
) -> AsyncIterator[bytes]:
    try:
        try:
            if first:
                yield first
            async for chunk in rest:
                if await request.is_disconnected():
                    logger.info("클라이언트가 끊어 스트림을 멈춤")
                    break
                yield chunk
        except UpstreamError as exc:
            err = json.dumps(error_body(exc.message, exc.err_type), ensure_ascii=False)
            yield f"data: {err}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"
        logger.info("채팅 완료 stream=%s", True)
    finally:
        await rest.aclose()
        release()


app = create_app()
