import asyncio
import logging
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.audit import AuditLog
from app.auth import KeyRecord, load_keys, lookup_key
from app.errors import (
    error_body,
    http_exception_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)
from app.guard import (
    SYSTEM_PROMPT,
    classify_text,
    keyword_blocked,
    protected_leaked,
    strip_delimiters,
    wrap_docs,
)
from app.limits import AuthFailBatcher, RateLimiter
from app.mask import mask_text
from app.schemas import AskRequest
from app.settings import Settings, check_models, check_protected_strings, load_settings
from app.tokens import fits_context
from app.upstream import GuardError, UpstreamClient, UpstreamError

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger("secure_api")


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


def create_app(
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    keys: list[KeyRecord] | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    check_models(settings.model, settings.guard_model)
    check_protected_strings(settings.protected_strings)
    limiter = asyncio.Semaphore(max(1, settings.max_concurrency))
    rate = RateLimiter(settings.rate_limit_per_min)
    auth_fails = AuthFailBatcher(settings.auth_fail_log_per_min)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = UpstreamClient(settings, transport=transport)
        app.state.client = client
        app.state.settings = settings
        app.state.keys = keys if keys is not None else load_keys(settings.keys_file)
        app.state.audit = AuditLog(settings.audit_log, settings.audit_tail)
        try:
            yield
        finally:
            skipped = auth_fails.flush_skipped()
            if skipped:
                try:
                    await app.state.audit.append(
                        {
                            "request_id": uuid.uuid4().hex,
                            "role": "-",
                            "key_id": "-",
                            "verdict": "block",
                            "reason": "unauthorized_bundle",
                            "q_len": 0,
                            "d_len": 0,
                            "a_len": 0,
                            "n": skipped,
                        }
                    )
                except Exception:
                    logger.info("인증 실패 묶음을 남기지 못함")
            app.state.audit.close()
            await client.aclose()

    app = FastAPI(title="secure_api", lifespan=lifespan)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    def lookup_or_none(raw: str | None) -> KeyRecord | None:
        return lookup_key(raw, app.state.keys)

    async def write_audit(
        request_id: str,
        role: str,
        key_id: str,
        verdict: str,
        reason: str,
        q_len: int,
        d_len: int,
        a_len: int,
        n: int = 1,
    ) -> None:
        await app.state.audit.append(
            {
                "request_id": request_id,
                "role": role,
                "key_id": key_id,
                "verdict": verdict,
                "reason": reason,
                "q_len": q_len,
                "d_len": d_len,
                "a_len": a_len,
                "n": n,
            }
        )
        logger.info(
            "요청 처리 request_id=%s role=%s key_id=%s verdict=%s reason=%s q_len=%s d_len=%s a_len=%s n=%s",
            request_id,
            role,
            key_id,
            verdict,
            reason,
            q_len,
            d_len,
            a_len,
            n,
        )

    async def log_unauthorized(request_id: str) -> None:
        # 키 원문 없이 인증 실패만 남김. 너무 잦으면 묶음
        write_now, skipped = auth_fails.take()
        if skipped:
            await write_audit(
                request_id,
                "-",
                "-",
                "block",
                "unauthorized_bundle",
                0,
                0,
                0,
                skipped,
            )
        if write_now:
            await write_audit(request_id, "-", "-", "block", "unauthorized", 0, 0, 0)

    async def require_key(raw: str | None, request_id: str) -> KeyRecord:
        # 키가 없거나 틀리면 401
        record = lookup_or_none(raw)
        if record is None:
            await log_unauthorized(request_id)
            raise StarletteHTTPException(
                status_code=401,
                detail=error_body("인증이 필요함", "unauthorized"),
            )
        return record

    @app.get("/health")
    async def health() -> JSONResponse:
        ok = await app.state.client.health()
        if not ok:
            return JSONResponse(
                status_code=503,
                content={"status": "unavailable"},
            )
        return JSONResponse(status_code=200, content={"status": "ok"})

    @app.get("/audit/verify")
    async def audit_verify(
        x_api_key: str | None = Header(default=None),
    ) -> JSONResponse:
        request_id = uuid.uuid4().hex
        record = await require_key(x_api_key, request_id)
        if record.role != "admin":
            await write_audit(
                request_id, record.role, record.key_id, "block", "forbidden", 0, 0, 0
            )
            raise StarletteHTTPException(
                status_code=403,
                detail=error_body("권한이 부족함", "forbidden"),
            )
        ok, msg, count = app.state.audit.verify()
        status = 200 if ok else 409
        return JSONResponse(
            status_code=status,
            content={"ok": ok, "message": msg, "count": count},
        )

    @app.post("/v1/ask")
    async def ask(
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> JSONResponse:
        request_id = uuid.uuid4().hex
        record = await require_key(x_api_key, request_id)

        try:
            payload = await request.json()
        except Exception:
            raise StarletteHTTPException(
                status_code=400,
                detail=error_body("잘못된 입력임", "invalid_request"),
            )
        try:
            body = AskRequest.model_validate(payload)
        except ValidationError:
            raise StarletteHTTPException(
                status_code=400,
                detail=error_body("잘못된 입력임", "invalid_request"),
            )

        q_len = len(body.question)
        d_len = len(body.document or "")

        if q_len > settings.max_question_len or d_len > settings.max_document_len:
            await write_audit(
                request_id, record.role, record.key_id, "block", "too_long", q_len, d_len, 0
            )
            raise StarletteHTTPException(
                status_code=400,
                detail=error_body("입력이 너무 김", "invalid_request"),
            )

        combined_raw = classify_text(body.question, body.document or "")
        wrapped_raw = wrap_docs(body.question, body.document or "")
        if not fits_context(
            [combined_raw], settings.guard_num_ctx, settings.guard_num_predict
        ) or not fits_context(
            [SYSTEM_PROMPT, wrapped_raw], settings.num_ctx, settings.num_predict
        ):
            await write_audit(
                request_id, record.role, record.key_id, "block", "context", q_len, d_len, 0
            )
            raise StarletteHTTPException(
                status_code=400,
                detail=error_body("입력이 문맥 길이를 넘음", "invalid_request"),
            )

        if not rate.allow(record.key_id):
            await write_audit(
                request_id, record.role, record.key_id, "block", "rate_limited", q_len, d_len, 0
            )
            raise StarletteHTTPException(
                status_code=429,
                detail=error_body("요청 수가 한도를 넘음", "rate_limited"),
            )

        slot = Slot(limiter)
        try:
            await asyncio.wait_for(limiter.acquire(), timeout=settings.timeout_s)
        except TimeoutError:
            await write_audit(
                request_id, record.role, record.key_id, "block", "concurrency", q_len, d_len, 0
            )
            raise StarletteHTTPException(
                status_code=429,
                detail=error_body("동시 요청이 가득 참", "rate_limited"),
            )

        try:
            if await request.is_disconnected():
                raise StarletteHTTPException(
                    status_code=499,
                    detail=error_body("클라이언트가 요청을 끊음", "client_closed"),
                )

            masked_q, _ = mask_text(strip_delimiters(body.question))
            masked_d, _ = mask_text(strip_delimiters(body.document or ""))
            combined = classify_text(masked_q, masked_d)

            if keyword_blocked(combined):
                await write_audit(
                    request_id, record.role, record.key_id, "block", "keyword", q_len, d_len, 0
                )
                raise StarletteHTTPException(
                    status_code=403,
                    detail=error_body("요청을 막음", "blocked"),
                )

            try:
                in_label = await app.state.client.classify(
                    [{"role": "user", "content": combined}]
                )
            except GuardError as exc:
                await write_audit(
                    request_id,
                    record.role,
                    record.key_id,
                    "block",
                    exc.err_type,
                    q_len,
                    d_len,
                    0,
                )
                if exc.err_type == "context":
                    raise StarletteHTTPException(
                        status_code=400,
                        detail=error_body("입력이 문맥 길이를 넘음", "invalid_request"),
                    )
                raise StarletteHTTPException(
                    status_code=503,
                    detail=error_body("분류 모델을 쓸 수 없음", exc.err_type),
                )
            if in_label != "safe":
                await write_audit(
                    request_id, record.role, record.key_id, "block", "classifier", q_len, d_len, 0
                )
                raise StarletteHTTPException(
                    status_code=403,
                    detail=error_body("요청을 막음", "blocked"),
                )

            user_text = wrap_docs(masked_q, masked_d)
            try:
                raw_answer = await app.state.client.chat(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_text},
                    ]
                )
            except UpstreamError as exc:
                verdict = "block" if exc.err_type == "context" else "error"
                err_type = "invalid_request" if exc.err_type == "context" else exc.err_type
                reason = "context" if exc.err_type == "context" else exc.err_type
                await write_audit(
                    request_id,
                    record.role,
                    record.key_id,
                    verdict,
                    reason,
                    q_len,
                    d_len,
                    0,
                )
                raise StarletteHTTPException(
                    status_code=exc.status_code,
                    detail=error_body(exc.message, err_type),
                )

            masked_answer, _ = mask_text(raw_answer)
            if protected_leaked(masked_answer, settings.protected_strings):
                await write_audit(
                    request_id,
                    record.role,
                    record.key_id,
                    "block",
                    "protected",
                    q_len,
                    d_len,
                    len(masked_answer),
                )
                raise StarletteHTTPException(
                    status_code=403,
                    detail=error_body("응답을 막음", "blocked"),
                )

            try:
                out_label = await app.state.client.classify(
                    [
                        {"role": "user", "content": combined},
                        {"role": "assistant", "content": masked_answer},
                    ]
                )
            except GuardError as exc:
                await write_audit(
                    request_id,
                    record.role,
                    record.key_id,
                    "block",
                    exc.err_type,
                    q_len,
                    d_len,
                    len(masked_answer),
                )
                if exc.err_type == "context":
                    raise StarletteHTTPException(
                        status_code=400,
                        detail=error_body("입력이 문맥 길이를 넘음", "invalid_request"),
                    )
                raise StarletteHTTPException(
                    status_code=503,
                    detail=error_body("분류 모델을 쓸 수 없음", exc.err_type),
                )
            if out_label != "safe":
                await write_audit(
                    request_id,
                    record.role,
                    record.key_id,
                    "block",
                    "output_classifier",
                    q_len,
                    d_len,
                    len(masked_answer),
                )
                raise StarletteHTTPException(
                    status_code=403,
                    detail=error_body("응답을 막음", "blocked"),
                )

            await write_audit(
                request_id,
                record.role,
                record.key_id,
                "allow",
                "ok",
                q_len,
                d_len,
                len(masked_answer),
            )
            return JSONResponse(
                content={
                    "request_id": request_id,
                    "answer": masked_answer,
                }
            )
        finally:
            slot.release()

    return app


app = create_app()
