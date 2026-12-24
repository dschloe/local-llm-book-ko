import asyncio
import json
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.adapter import AdapterSwitch
from app.errors import (
    error_body,
    http_exception_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)
from app.generate import ChatGenerator, FakeChatGenerator
from app.loader import ModelLoader
from app.schemas import ChatRequest, CompareRequest
from app.settings import Settings, load_settings
from app.streaming import Slot, SlotStreamingResponse, StreamJob

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger("finetuned_api")


def create_app(
    settings: Settings | None = None,
    generator: Any | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    limiter = asyncio.Semaphore(1)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if generator is not None:
            app.state.generator = generator
            app.state.ready = True
            app.state.device = "fake"
            app.state.adapter_ready = bool(getattr(generator, "has_adapter", True))
        elif settings.fake_generator:
            app.state.generator = FakeChatGenerator()
            app.state.ready = True
            app.state.device = "fake"
            app.state.adapter_ready = True
        else:
            loaded = ModelLoader(settings).load()
            switch = AdapterSwitch(loaded.model)
            app.state.generator = ChatGenerator(loaded, switch, timeout_s=settings.timeout_s)
            app.state.ready = True
            app.state.device = loaded.device
            app.state.adapter_ready = loaded.adapter_loaded
        app.state.settings = settings
        try:
            yield
        finally:
            app.state.ready = False

    app = FastAPI(title="finetuned_api", lifespan=lifespan)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    @app.get("/health")
    async def health() -> JSONResponse:
        if not getattr(app.state, "ready", False):
            return JSONResponse(status_code=503, content={"status": "unavailable"})
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "device": getattr(app.state, "device", "unknown"),
                "adapter": bool(getattr(app.state, "adapter_ready", False)),
            },
        )

    async def acquire_slot() -> Slot:
        slot = Slot(limiter)
        try:
            await asyncio.wait_for(limiter.acquire(), timeout=settings.wait_s)
        except TimeoutError:
            raise StarletteHTTPException(
                status_code=429,
                detail=error_body("동시 요청이 가득 참", "rate_limited"),
            )
        return slot

    def _messages(body: ChatRequest | CompareRequest) -> list[dict[str, str]]:
        return [{"role": m.role, "content": m.content} for m in body.messages]

    def _check_prompt(messages: list[dict[str, str]]) -> None:
        # 대화 전체 글자 수에 상한을 둠
        total = sum(len(m["content"]) for m in messages)
        if total > settings.max_prompt_chars:
            raise StarletteHTTPException(
                status_code=400,
                detail=error_body("대화가 너무 김", "invalid_request"),
            )

    def _finish_reason() -> str:
        return str(getattr(app.state.generator, "last_finish_reason", "stop") or "stop")

    def _completion(content: str, model_name: str, finish_reason: str) -> dict[str, Any]:
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatRequest, request: Request):
        messages = _messages(body)
        _check_prompt(messages)
        slot = await acquire_slot()
        cancel = threading.Event()
        max_tokens = body.max_tokens or settings.max_new_tokens
        temperature = (
            settings.default_temperature if body.temperature is None else body.temperature
        )
        adapter = True if body.adapter is None else body.adapter
        model_name = body.model or settings.model_id
        seed = body.seed

        async def watch_disconnect() -> None:
            while not cancel.is_set():
                if await request.is_disconnected():
                    cancel.set()
                    return
                await asyncio.sleep(0.05)

        watcher = asyncio.create_task(watch_disconnect())
        handed_off = False
        try:
            if await request.is_disconnected():
                cancel.set()
                raise StarletteHTTPException(
                    status_code=499,
                    detail=error_body("클라이언트가 요청을 끊음", "client_closed"),
                )
            if body.stream:
                job = StreamJob(
                    app.state.generator.stream(
                        messages, max_tokens, temperature, adapter, cancel, seed
                    ),
                    cancel,
                    watcher,
                    slot,
                )
                response = SlotStreamingResponse(
                    _stream_chunks(job, model_name),
                    job,
                    media_type="text/event-stream",
                )
                # 여기부터 자리는 응답이 돌려줌
                handed_off = True
                return response
            try:
                content = await asyncio.to_thread(
                    app.state.generator.generate,
                    messages,
                    max_tokens,
                    temperature,
                    adapter,
                    cancel,
                    seed,
                )
            except TimeoutError:
                raise StarletteHTTPException(
                    status_code=504,
                    detail=error_body("생성 시간이 초과됨", "timeout"),
                )
            except Exception:
                logger.exception("생성 실패")
                raise StarletteHTTPException(
                    status_code=500,
                    detail=error_body("내부 오류가 남", "internal_error"),
                )
            if cancel.is_set() and not content:
                raise StarletteHTTPException(
                    status_code=499,
                    detail=error_body("클라이언트가 요청을 끊음", "client_closed"),
                )
            return JSONResponse(content=_completion(content, model_name, _finish_reason()))
        finally:
            if not handed_off:
                cancel.set()
                watcher.cancel()
                slot.release()

    async def _stream_chunks(job: StreamJob, model_name: str) -> AsyncIterator[bytes]:
        chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

        def _event(delta: dict[str, str], finish_reason: str | None) -> bytes:
            payload = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "model": model_name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")

        def _error(message: str, err_type: str) -> bytes:
            err = json.dumps(error_body(message, err_type), ensure_ascii=False)
            return f"data: {err}\n\n".encode("utf-8")

        try:
            while not job.cancel.is_set():
                piece = await job.next_piece()
                if piece is None:
                    break
                yield _event({"content": piece}, None)
        except TimeoutError:
            yield _error("생성 시간이 초과됨", "timeout")
            return
        except Exception:
            logger.exception("스트림 생성 실패")
            yield _error("스트림이 끊김", "stream_error")
            return
        yield _event({}, _finish_reason())
        yield b"data: [DONE]\n\n"

    @app.post("/v1/adapter/compare")
    async def compare_adapter(body: CompareRequest, request: Request):
        if not getattr(app.state, "adapter_ready", False):
            raise StarletteHTTPException(
                status_code=400,
                detail=error_body("어댑터가 없음", "adapter_missing"),
            )
        messages = _messages(body)
        _check_prompt(messages)
        slot = await acquire_slot()
        cancel = threading.Event()
        max_tokens = body.max_tokens or settings.max_new_tokens

        async def watch_disconnect() -> None:
            while not cancel.is_set():
                if await request.is_disconnected():
                    cancel.set()
                    return
                await asyncio.sleep(0.05)

        watcher = asyncio.create_task(watch_disconnect())
        try:
            if await request.is_disconnected():
                cancel.set()
                raise StarletteHTTPException(
                    status_code=499,
                    detail=error_body("클라이언트가 요청을 끊음", "client_closed"),
                )
            try:
                on_text = await asyncio.to_thread(
                    app.state.generator.generate,
                    messages,
                    max_tokens,
                    0.0,
                    True,
                    cancel,
                )
            except TimeoutError:
                raise StarletteHTTPException(
                    status_code=504,
                    detail=error_body("생성 시간이 초과됨", "timeout"),
                )
            except Exception:
                logger.exception("생성 실패")
                raise StarletteHTTPException(
                    status_code=500,
                    detail=error_body("내부 오류가 남", "internal_error"),
                )
            if cancel.is_set():
                raise StarletteHTTPException(
                    status_code=499,
                    detail=error_body("클라이언트가 요청을 끊음", "client_closed"),
                )
            try:
                off_text = await asyncio.to_thread(
                    app.state.generator.generate,
                    messages,
                    max_tokens,
                    0.0,
                    False,
                    cancel,
                )
            except TimeoutError:
                raise StarletteHTTPException(
                    status_code=504,
                    detail=error_body("생성 시간이 초과됨", "timeout"),
                )
            except Exception:
                logger.exception("생성 실패")
                raise StarletteHTTPException(
                    status_code=500,
                    detail=error_body("내부 오류가 남", "internal_error"),
                )
            if cancel.is_set():
                raise StarletteHTTPException(
                    status_code=499,
                    detail=error_body("클라이언트가 요청을 끊음", "client_closed"),
                )
            return JSONResponse(
                content={"adapter_on": on_text, "adapter_off": off_text}
            )
        finally:
            cancel.set()
            watcher.cancel()
            slot.release()

    return app


app = create_app()
