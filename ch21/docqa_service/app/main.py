import asyncio
import json
import logging
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.audit import AuditLog
from app.auth import allowed_access, authenticate, extract_key, parse_api_keys, require_keys
from app.cache import ResponseCache
from app.errors import (
    error_body,
    http_exception_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)
from app.index import VectorIndex
from app.mask import StreamMasker, mask_text
from app.qa import QaEngine
from app.retrieve import Retriever
from app.schemas import AskRequest, DocumentIn, FeedbackRequest
from app.settings import Settings, load_settings
from app.store import DocStore
from app.upstream import GuardError, UpstreamClient, UpstreamError

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger("docqa_service")
DENY_REASONS = {401: "unauthorized", 403: "forbidden", 429: "rate_limited"}


def _seed_docs(source_dir: Path) -> list[dict]:
    meta_path = source_dir / "documents.jsonl"
    if not meta_path.is_file():
        return []
    docs = []
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = (source_dir / row["path"]).read_text(encoding="utf-8")
        docs.append(
            {
                "doc_id": row["doc_id"],
                "title": row["title"],
                "text": text,
                "department": row["department"],
                "access": row["access"],
                "reg_no": row.get("reg_no", ""),
            }
        )
    return docs


def create_app(
    settings: Settings | None = None,
    transport=None,
) -> FastAPI:
    settings = settings or load_settings()
    key_map = require_keys(parse_api_keys(settings.api_keys))
    cache = ResponseCache(settings.cache_max_size, settings.cache_ttl_s)
    limiter = asyncio.Semaphore(max(1, settings.max_concurrency))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        data_dir = Path(settings.data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        store = DocStore(data_dir / "docs.sqlite")
        index = VectorIndex(data_dir / "qdrant")
        audit = AuditLog(data_dir / "audit.sqlite")
        client = UpstreamClient(settings, transport=transport)
        client.active_model = settings.model
        store.purge_asks(settings.feedback_keep_days)
        retriever = Retriever(settings, store, index, client)
        engine = QaEngine(settings, client, retriever)
        app.state.settings = settings
        app.state.keys = key_map
        app.state.cache = cache
        app.state.store = store
        app.state.index = index
        app.state.audit = audit
        app.state.client = client
        app.state.retriever = retriever
        app.state.engine = engine
        try:
            try:
                retriever.check_meta()
            except ValueError:
                retriever.meta_error = True
            if settings.warm_up and not await client.warm_up():
                logger.info("답변 모델을 미리 올리지 못함. 첫 질문 때 다시 올림")
            source = Path(settings.source_dir)
            if not retriever.meta_error:
                if not store.list_documents():
                    for doc in _seed_docs(source):
                        await retriever.ingest(doc)
                else:
                    retriever.reload()
            yield
        finally:
            index.close()
            await client.aclose()

    app = FastAPI(title="docqa_service", lifespan=lifespan)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    def audit_write(event: str, role: str, key_id: str, detail: dict) -> None:
        try:
            app.state.audit.append(event, role, key_id, detail)
        except Exception:
            logger.info("감사 로그를 남기지 못함")

    @app.middleware("http")
    async def watch_requests(request: Request, call_next):
        # 거부 기록을 한 곳에서 남겨 길마다 빠지는 일이 없게 함
        response = await call_next(request)
        reason = DENY_REASONS.get(response.status_code)
        if reason:
            person = getattr(request.state, "person", None)
            role, key_id = (person.role, person.key_id) if person else ("-", "-")
            audit_write(
                "deny",
                role,
                key_id,
                {"reason": reason, "method": request.method, "path": request.url.path[:200]},
            )
        return response

    def principal_of(request: Request):
        raw = extract_key(dict(request.headers))
        person = authenticate(raw, request.app.state.keys)
        if person is None:
            raise StarletteHTTPException(
                status_code=401,
                detail=error_body("인증이 필요함", "unauthorized"),
            )
        request.state.person = person
        return person

    def admin_of(request: Request):
        person = principal_of(request)
        if person.role != "admin":
            raise StarletteHTTPException(
                status_code=403,
                detail=error_body("권한이 없음", "forbidden"),
            )
        return person

    @app.get("/health")
    async def health() -> JSONResponse:
        ok = await app.state.client.health()
        if not ok:
            return JSONResponse(status_code=503, content={"status": "unavailable"})
        return JSONResponse(status_code=200, content={"status": "ok"})

    @app.get("/audit/verify")
    async def audit_verify(request: Request):
        person = admin_of(request)
        ok, msg = app.state.audit.verify()
        return {"ok": ok, "message": msg, "count": len(app.state.audit.rows())}

    @app.get("/documents")
    async def list_documents(request: Request):
        person = principal_of(request)
        allowed = allowed_access(person.role)
        rows = [
            row
            for row in app.state.store.list_documents()
            if row["access"] in allowed
        ]
        return {"documents": rows}

    @app.post("/documents")
    async def upsert_document(body: DocumentIn, request: Request):
        person = admin_of(request)
        try:
            status = await app.state.retriever.ingest(body.model_dump())
        except ValueError:
            raise StarletteHTTPException(
                status_code=409,
                detail=error_body("색인 설정이 달라 거절함", "index_mismatch"),
            )
        except UpstreamError as exc:
            raise StarletteHTTPException(
                status_code=exc.status_code,
                detail=error_body(exc.message, exc.err_type),
            )
        app.state.cache.clear()
        audit_write("ingest", person.role, person.key_id, {"doc_id": body.doc_id, "status": status})
        return {"doc_id": body.doc_id, "status": status}

    @app.delete("/documents/{doc_id}")
    async def delete_document(doc_id: str, request: Request):
        person = admin_of(request)
        current = app.state.store.get_document(doc_id)
        if current is None:
            raise StarletteHTTPException(
                status_code=404,
                detail=error_body("문서를 찾지 못함", "not_found"),
            )
        await app.state.retriever.delete(doc_id)
        app.state.cache.clear()
        audit_write("delete", person.role, person.key_id, {"doc_id": doc_id})
        return {"doc_id": doc_id, "status": "deleted"}

    def public_of(result: dict) -> dict:
        return {key: value for key, value in result.items() if not key.startswith("_")}

    def record_ask(person, question: str, result: dict, cached: bool = False) -> dict:
        # 질문과 답은 가려서 남기고 밖으로 낼 값만 돌려줌
        public = public_of(result)
        masked = mask_text(question)
        app.state.store.save_ask(
            public["ask_id"],
            person.role,
            public["refused"],
            person.key_id,
            masked,
            public["answer"],
            public["citations"],
            list(result.get("_shown") or {}),
        )
        audit_write(
            "ask",
            person.role,
            person.key_id,
            {
                "ask_id": public["ask_id"],
                "refused": public["refused"],
                "reason": public["status"],
                "cached": cached,
                "q": masked,
            },
        )
        return public

    async def answer_events(result: dict, role: str):
        # 내보내기 직전에 한 번 더 보고, 다 만든 답을 조각으로 보냄
        public = public_of(app.state.engine.recheck(result, role))
        masker = StreamMasker()
        text = public["answer"]
        pieces = [masker.push(text[i : i + 5]) for i in range(0, len(text), 5)]
        pieces.append(masker.finish())
        for piece in pieces:
            if piece:
                yield f"data: {json.dumps({'delta': piece}, ensure_ascii=False)}\n\n".encode("utf-8")
        done = {"done": True}
        for key in ("ask_id", "citations", "refused", "truncated"):
            done[key] = public[key]
        yield f"data: {json.dumps(done, ensure_ascii=False)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    @app.post("/ask")
    async def ask(body: AskRequest, request: Request):
        person = principal_of(request)
        engine = app.state.engine
        cache_key = cache.make_key({"q": body.question, "role": person.role})
        hit = None if body.stream else cache.get(cache_key)
        if hit is not None and engine.is_current(hit, person.role):
            # 질문 번호는 새로 매겨야 묻는 사람이 피드백을 남길 수 있음
            hit["ask_id"] = uuid.uuid4().hex[:16]
            return JSONResponse(content=record_ask(person, body.question, hit, cached=True))
        try:
            await asyncio.wait_for(limiter.acquire(), timeout=settings.timeout_s)
        except TimeoutError:
            raise StarletteHTTPException(
                status_code=429,
                detail=error_body("동시 요청이 가득 참", "rate_limited"),
            )
        try:
            result = await engine.ask(body.question, person.role)
        except GuardError as exc:
            audit_write("deny", person.role, person.key_id, {"reason": exc.err_type})
            raise StarletteHTTPException(
                status_code=exc.status_code,
                detail=error_body(exc.message, exc.err_type),
            )
        except UpstreamError as exc:
            raise StarletteHTTPException(
                status_code=exc.status_code,
                detail=error_body(exc.message, exc.err_type),
            )
        finally:
            limiter.release()
        # 여기부터 응답까지 기다리는 곳이 없어 확인과 내보내기 사이에 문서가 바뀌지 않음
        result = engine.recheck(result, person.role)
        public = record_ask(person, body.question, result)
        if body.stream:
            return StreamingResponse(answer_events(result, person.role), media_type="text/event-stream")
        if engine.is_current(result, person.role):
            cache.set(cache_key, {**public, "_shown": result.get("_shown") or {}})
        logger.info("질의 완료 refused=%s", public["refused"])
        return JSONResponse(content=public)

    @app.post("/feedback")
    async def feedback(body: FeedbackRequest, request: Request):
        person = principal_of(request)
        saved = app.state.store.get_ask(body.ask_id)
        if saved is None:
            raise StarletteHTTPException(
                status_code=404,
                detail=error_body("질문을 찾지 못함", "not_found"),
            )
        if saved.get("key_id") != person.key_id:
            raise StarletteHTTPException(
                status_code=403,
                detail=error_body("권한이 없음", "forbidden"),
            )
        comment = mask_text(body.comment)
        app.state.store.add_feedback(body.ask_id, person.role, body.vote, comment)
        audit_write(
            "feedback",
            person.role,
            person.key_id,
            {"ask_id": body.ask_id, "vote": body.vote, "comment": comment},
        )
        return {"status": "saved"}

    return app


def _launched_by_server() -> bool:
    joined = " ".join(sys.argv).lower()
    return "uvicorn" in joined


def _boot() -> FastAPI | None:
    settings = load_settings()
    try:
        mapping = parse_api_keys(settings.api_keys)
    except RuntimeError as exc:
        if _launched_by_server():
            sys.stderr.write(str(exc) + "\n")
            raise SystemExit(1)
        return None
    if not mapping:
        if _launched_by_server():
            sys.stderr.write("API 키가 없어 서비스를 열지 않음\n")
            raise SystemExit(1)
        return None
    return create_app(settings)


app = _boot()
