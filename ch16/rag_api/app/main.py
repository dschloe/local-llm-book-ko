import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Receive, Scope, Send

from app.cache import SemanticCache
from app.errors import (
    error_body,
    http_exception_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)
from app.parse import chunk_article, clean_text, extract_raw, pdf_page_count, safe_filename
from app.rerank import RerankService
from app.schemas import AskRequest, SearchRequest
from app.search import HybridIndex
from app.settings import Settings, load_settings
from app.upstream import UpstreamClient, UpstreamError

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger("rag_api")

REFUSAL = "문서에서 답을 찾지 못함"
# [1], [1, 2], [1,2]를 모두 번호로 읽음
CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class SlotStreamingResponse(StreamingResponse):
    # 생성기가 한 번도 돌지 않아도 자리를 반납함
    def __init__(self, content: Any, limiter: asyncio.Semaphore, **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self._limiter = limiter
        self._released = False

    def _release(self) -> None:
        if not self._released:
            self._released = True
            self._limiter.release()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._release()


async def read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    # 한도를 넘기면 나머지를 읽지 않음
    size = getattr(upload, "size", None)
    if isinstance(size, int) and size > max_bytes:
        raise StarletteHTTPException(400, error_body("파일 크기가 너무 큼", "invalid_request"))
    buf = bytearray()
    while True:
        piece = await upload.read(64 * 1024)
        if not piece:
            break
        buf.extend(piece)
        if len(buf) > max_bytes:
            raise StarletteHTTPException(400, error_body("파일 크기가 너무 큼", "invalid_request"))
    return bytes(buf)


def create_app(
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    reranker: Any | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    index = HybridIndex()
    cache = SemanticCache(settings.cache_threshold, settings.cache_max_items)
    ask_limiter = asyncio.Semaphore(max(1, settings.max_concurrency))
    search_limiter = asyncio.Semaphore(max(1, settings.max_concurrency))
    mutate_lock = asyncio.Lock()
    docs: dict[str, str] = {}
    doc_parts: dict[str, tuple[list[dict], np.ndarray]] = {}
    rerank_impl = reranker
    if rerank_impl is None and settings.rerank_enabled:
        rerank_impl = RerankService(settings.hf_hub_cache, settings.rerank_device)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = UpstreamClient(settings, transport=transport)
        app.state.client = client
        app.state.settings = settings
        app.state.index = index
        app.state.cache = cache
        app.state.docs = docs
        app.state.doc_parts = doc_parts
        app.state.mutate_lock = mutate_lock
        app.state.reranker = rerank_impl
        app.state.rerank_ready = True
        if settings.rerank_enabled:
            if rerank_impl is None:
                app.state.rerank_ready = False
            else:
                try:
                    loader = getattr(rerank_impl, "load", None)
                    if callable(loader):
                        await asyncio.to_thread(loader)
                    app.state.rerank_ready = True
                except Exception:
                    logger.info("재순위화 모델을 올리지 못함")
                    app.state.rerank_ready = False
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(title="rag_api", lifespan=lifespan)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    @app.get("/health")
    async def health() -> JSONResponse:
        ok = await app.state.client.health()
        if not ok:
            return JSONResponse(status_code=503, content={"status": "unavailable"})
        if app.state.settings.rerank_enabled and not app.state.rerank_ready:
            return JSONResponse(status_code=503, content={"status": "unavailable"})
        idx = app.state.index
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "chunks": len(idx.chunks),
                "cache": len(app.state.cache),
                "files": len(app.state.docs),
            },
        )

    @app.get("/documents")
    async def list_documents():
        idx = app.state.index
        files = sorted(app.state.docs)
        return {"files": files, "chunks": len(idx.chunks)}

    @app.delete("/documents/{name}")
    async def delete_document(name: str):
        try:
            filename = safe_filename(name)
        except ValueError:
            raise StarletteHTTPException(400, error_body("잘못된 입력임", "invalid_request"))
        await _acquire_mutate(app, settings.timeout_s)
        try:
            if filename not in app.state.docs:
                raise StarletteHTTPException(400, error_body("문서가 없음", "invalid_request"))
            new_docs = dict(app.state.docs)
            new_docs.pop(filename, None)
            chunks = await _commit_docs(app, new_docs, allow_empty=True)
        except UpstreamError as exc:
            raise StarletteHTTPException(exc.status_code, error_body(exc.message, exc.err_type))
        finally:
            app.state.mutate_lock.release()
        return {"files": sorted(app.state.docs), "chunks": chunks}

    @app.post("/documents")
    async def documents(files: list[UploadFile] = File(...)):
        if not files:
            raise StarletteHTTPException(400, error_body("잘못된 입력임", "invalid_request"))
        if len(files) > settings.max_files:
            raise StarletteHTTPException(400, error_body("파일 개수가 너무 많음", "invalid_request"))
        await _acquire_mutate(app, settings.timeout_s)
        try:
            saved = []
            parsed: dict[str, str] = {}
            total = 0
            for upload in files:
                try:
                    filename = safe_filename(upload.filename or "")
                except ValueError:
                    raise StarletteHTTPException(400, error_body("잘못된 입력임", "invalid_request"))
                data = await read_upload_limited(upload, settings.max_upload_bytes)
                total += len(data)
                if total > settings.max_total_upload_bytes:
                    raise StarletteHTTPException(400, error_body("파일 합계 크기가 너무 큼", "invalid_request"))
                if not data:
                    raise StarletteHTTPException(400, error_body("잘못된 입력임", "invalid_request"))
                try:
                    if filename.lower().endswith(".pdf"):
                        pages = await asyncio.to_thread(pdf_page_count, data)
                        if pages > settings.max_pdf_pages:
                            raise ValueError("PDF 쪽수가 너무 큼")
                    raw = await asyncio.to_thread(extract_raw, filename, data, settings.max_pdf_pages)
                    text = await asyncio.to_thread(clean_text, raw)
                except StarletteHTTPException:
                    raise
                except Exception:
                    raise StarletteHTTPException(400, error_body("문서를 읽지 못함", "invalid_request"))
                if not text.strip():
                    raise StarletteHTTPException(400, error_body("문서에 글자가 없음", "invalid_request"))
                parsed[filename] = text
                saved.append(filename)
            new_docs = dict(app.state.docs)
            new_docs.update(parsed)
            chunks = await _commit_docs(app, new_docs, allow_empty=False)
            logger.info("문서 적재 파일=%s 조각=%s", len(saved), chunks)
            return {"files": saved, "chunks": chunks, "stored": sorted(app.state.docs)}
        except UpstreamError as exc:
            raise StarletteHTTPException(exc.status_code, error_body(exc.message, exc.err_type))
        finally:
            app.state.mutate_lock.release()

    @app.post("/search")
    async def search(body: SearchRequest):
        idx = app.state.index
        if not idx.chunks:
            raise StarletteHTTPException(400, error_body("문서가 없음", "invalid_request"))
        _check_rerank_flag(app, body.use_rerank)
        await _acquire(search_limiter, settings.timeout_s)
        try:
            hits = await _retrieve(app, idx, body.query, body.top_k, body.use_rerank)
        except UpstreamError as exc:
            raise StarletteHTTPException(exc.status_code, error_body(exc.message, exc.err_type))
        finally:
            search_limiter.release()
        return {"query": body.query, "hits": hits}

    @app.post("/ask")
    async def ask(body: AskRequest, request: Request):
        idx = app.state.index
        if not idx.chunks:
            raise StarletteHTTPException(400, error_body("문서가 없음", "invalid_request"))
        _check_rerank_flag(app, body.use_rerank)
        await _acquire(ask_limiter, settings.timeout_s)
        streaming = False
        started_version = idx.version
        use_rerank = _rerank_on(app, body.use_rerank)
        try:
            qvec = (await app.state.client.embed([_as_query(body.question)]))[0]
            if body.use_cache and not body.stream:
                hit = app.state.cache.lookup(qvec, body.question, body.top_k, use_rerank)
                if hit is not None:
                    logger.info("시맨틱 캐시에서 답을 돌려줌")
                    return JSONResponse(content=hit["payload"])
            hits = await _retrieve_with_vector(app, idx, body.question, qvec, body.top_k, body.use_rerank)
            if not hits:
                payload = _answer_payload(REFUSAL, [], refused=True)
                _maybe_cache(app, body, qvec, payload, use_rerank, started_version)
                if body.stream:
                    streaming = True
                    return _sse_release(payload, ask_limiter)
                return payload
            messages = [{"role": "user", "content": _prompt(body.question, hits)}]
            if body.stream:
                streaming = True
                return SlotStreamingResponse(
                    _stream_answer(app, request, messages, hits),
                    limiter=ask_limiter,
                    media_type="text/event-stream",
                )
            raw, finish = await app.state.client.chat(messages)
            payload = _finalize_answer(raw, hits, truncated=(finish == "length"))
            _maybe_cache(app, body, qvec, payload, use_rerank, started_version)
            return payload
        except UpstreamError as exc:
            raise StarletteHTTPException(exc.status_code, error_body(exc.message, exc.err_type))
        finally:
            if not streaming:
                ask_limiter.release()

    return app


async def _acquire(limiter: asyncio.Semaphore, timeout_s: float) -> None:
    try:
        await asyncio.wait_for(limiter.acquire(), timeout=timeout_s)
    except TimeoutError:
        raise StarletteHTTPException(429, error_body("동시 요청이 가득 참", "rate_limited"))


async def _acquire_mutate(app: FastAPI, timeout_s: float) -> None:
    # 적재와 삭제는 한 번에 하나만 함
    try:
        await asyncio.wait_for(app.state.mutate_lock.acquire(), timeout=timeout_s)
    except TimeoutError:
        raise StarletteHTTPException(429, error_body("동시 요청이 가득 참", "rate_limited"))


def _check_rerank_flag(app: FastAPI, use_rerank: bool | None) -> None:
    if use_rerank is True and not app.state.settings.rerank_enabled:
        raise StarletteHTTPException(400, error_body("재순위화가 꺼져 있음", "invalid_request"))
    if _rerank_on(app, use_rerank) and not app.state.rerank_ready:
        raise StarletteHTTPException(503, error_body("재순위화 모델을 쓸 수 없음", "unavailable"))


def _rerank_on(app: FastAPI, use_rerank: bool | None) -> bool:
    if use_rerank is None:
        return bool(app.state.settings.rerank_enabled)
    return bool(use_rerank)


def _maybe_cache(app, body: AskRequest, qvec, payload, use_rerank: bool, started_version: int) -> None:
    if not body.use_cache or body.stream:
        return
    # 답을 만드는 동안 색인이 바뀌면 넣지 않음
    if app.state.index.version != started_version:
        return
    app.state.cache.add(body.question, qvec, payload, body.top_k, use_rerank, started_version)


def _split_parts(
    index: HybridIndex,
) -> dict[str, tuple[list[dict], np.ndarray]]:
    grouped: dict[str, list[int]] = {}
    for i, chunk in enumerate(index.chunks):
        grouped.setdefault(chunk["doc_id"], []).append(i)
    parts: dict[str, tuple[list[dict], np.ndarray]] = {}
    for doc_id, ids in grouped.items():
        chunks = [index.chunks[i] for i in ids]
        if index.vectors is None:
            vectors = np.zeros((len(chunks), 1), dtype=np.float32)
        else:
            vectors = np.array(index.vectors[ids], dtype=np.float32)
        parts[doc_id] = (chunks, vectors)
    return parts


async def _commit_docs(app: FastAPI, new_docs: dict[str, str], allow_empty: bool = True) -> int:
    # 새 색인이 다 만들어진 뒤에만 문서와 색인을 함께 바꿈
    old_docs: dict[str, str] = app.state.docs
    old_parts: dict[str, tuple[list[dict], np.ndarray]] = app.state.doc_parts
    if not old_parts and app.state.index.chunks:
        old_parts = _split_parts(app.state.index)
    max_chars = app.state.settings.max_chunk_chars
    new_parts: dict[str, tuple[list[dict], np.ndarray]] = {}
    all_chunks: list[dict] = []
    vectors_list: list[np.ndarray] = []
    for filename, text in new_docs.items():
        reuse = (
            filename in old_docs
            and old_docs[filename] == text
            and filename in old_parts
        )
        if reuse:
            chunks, vectors = old_parts[filename]
            chunks = list(chunks)
            vectors = np.array(vectors, dtype=np.float32)
        else:
            chunks = await asyncio.to_thread(chunk_article, filename, text, max_chars)
            if chunks:
                vectors = await _embed_docs(app, chunks)
            else:
                vectors = np.zeros((0, 1), dtype=np.float32)
        new_parts[filename] = (chunks, vectors)
        if chunks:
            all_chunks.extend(chunks)
            vectors_list.append(vectors)
    if not all_chunks and not allow_empty:
        raise StarletteHTTPException(400, error_body("문서를 읽지 못함", "invalid_request"))
    current: HybridIndex = app.state.index
    if not all_chunks:
        new_index = current.clear()
    else:
        stacked = np.vstack(vectors_list)
        new_index = await asyncio.to_thread(current.build, all_chunks, stacked)
    app.state.docs = new_docs
    app.state.doc_parts = new_parts
    app.state.index = new_index
    app.state.cache.clear()
    return len(all_chunks)


async def _embed_docs(app: FastAPI, chunks: list[dict]) -> np.ndarray:
    texts = [f"title: {c['title']} | text: {c['text']}" for c in chunks]
    batch = max(1, app.state.settings.embed_batch_size)
    parts = []
    for i in range(0, len(texts), batch):
        parts.append(await app.state.client.embed(texts[i : i + batch]))
    return np.vstack(parts)


def _as_query(text: str) -> str:
    return f"task: search result | query: {text.strip()}"


async def _retrieve(
    app: FastAPI,
    idx: HybridIndex,
    query: str,
    top_k: int,
    use_rerank: bool | None,
) -> list[dict]:
    qvec = (await app.state.client.embed([_as_query(query)]))[0]
    return await _retrieve_with_vector(app, idx, query, qvec, top_k, use_rerank)


async def _retrieve_with_vector(
    app: FastAPI,
    idx: HybridIndex,
    query: str,
    qvec: np.ndarray,
    top_k: int,
    use_rerank: bool | None,
) -> list[dict]:
    cand = await asyncio.to_thread(idx.hybrid, query, qvec, max(top_k, 8))
    enabled = _rerank_on(app, use_rerank)
    if enabled and app.state.reranker is not None and cand:
        if not app.state.rerank_ready:
            raise UpstreamError(503, "재순위화 모델을 쓸 수 없음", "unavailable")
        passages = [idx.chunks[i]["text"] for _, i in cand]
        scores = await asyncio.to_thread(app.state.reranker.scores, query, passages)
        order = sorted(range(len(cand)), key=lambda i: (-scores[i], cand[i][1]))
        cand = [(float(scores[i]), cand[i][1]) for i in order]
    hits = []
    for n, (score, pos) in enumerate(cand[:top_k], start=1):
        chunk = idx.chunks[pos]
        hits.append(
            {
                "n": n,
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "text": chunk["text"],
                "score": round(float(score), 4),
            }
        )
    return hits


def _prompt(question: str, hits: list[dict]) -> str:
    lines = [f"[{h['n']}] ({h['doc_id']}) {h['text']}" for h in hits]
    context = "\n\n".join(lines)
    return (
        "아래 근거만 써서 한국어로 짧게 답함. "
        "답에 근거 번호를 [1]처럼 붙임. "
        f"근거가 없으면 다른 말 없이 '{REFUSAL}'만 씀.\n\n"
        f"질문: {question}\n\n근거:\n{context}"
    )


def _cite_numbers(inner: str) -> list[int]:
    return [int(part) for part in re.split(r"\s*,\s*", inner) if part]


def _filter_cites(answer: str, n_hits: int) -> tuple[str, list[int]]:
    kept: list[int] = []

    def repl(match: re.Match) -> str:
        good = []
        for num in _cite_numbers(match.group(1)):
            if 1 <= num <= n_hits:
                good.append(num)
                if num not in kept:
                    kept.append(num)
        return "".join(f"[{num}]" for num in good)

    cleaned = CITE_RE.sub(repl, answer)
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned, kept


def _is_full_refusal(text: str) -> bool:
    compact = re.sub(r"\s+", "", text or "")
    target = re.sub(r"\s+", "", REFUSAL)
    return compact == target or compact == target + "."


def _finalize_answer(raw: str, hits: list[dict], truncated: bool = False) -> dict:
    text = (raw or "").strip()
    if not hits or not text or _is_full_refusal(text):
        payload = _answer_payload(REFUSAL, [], refused=True)
        payload["truncated"] = truncated
        return payload
    cleaned, cites = _filter_cites(text, len(hits))
    if not cleaned or not cites:
        payload = _answer_payload(REFUSAL, [], refused=True)
        payload["truncated"] = truncated
        return payload
    cited = [h for h in hits if h["n"] in cites]
    payload = _answer_payload(cleaned, cited, refused=False)
    payload["truncated"] = truncated
    if truncated:
        payload["answer"] = cleaned + " (답이 잘렸음)"
    return payload


def _answer_payload(answer: str, citations: list[dict], refused: bool) -> dict:
    return {"answer": answer, "citations": citations, "refused": refused, "truncated": False}


def _sse_release(payload: dict, limiter: asyncio.Semaphore) -> StreamingResponse:
    async def gen() -> AsyncIterator[bytes]:
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    return SlotStreamingResponse(gen(), limiter=limiter, media_type="text/event-stream")


async def _stream_answer(
    app: FastAPI,
    request: Request,
    messages: list[dict[str, str]],
    hits: list[dict],
) -> AsyncIterator[bytes]:
    pieces: list[str] = []
    finish: str | None = None
    try:
        async for delta, reason in app.state.client.stream_chat(messages):
            if await request.is_disconnected():
                break
            if reason:
                finish = reason
            if delta:
                pieces.append(delta)
                yield f"data: {json.dumps({'delta': delta}, ensure_ascii=False)}\n\n".encode("utf-8")
        payload = _finalize_answer("".join(pieces), hits, truncated=(finish == "length"))
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"
    except UpstreamError as exc:
        err = json.dumps(error_body(exc.message, exc.err_type), ensure_ascii=False)
        yield f"data: {err}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"


app = create_app()
