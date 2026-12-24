"""PM 2차 검수 항목 1~6. 고치기 전에는 실패해야 함."""

import asyncio
import json
import time
from typing import Any

import httpx
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import SAMPLE_MD, default_handler, make_settings

SEC_MD = """제1조 목적
이 문서는 보안만 다룬다.
제2조 화면
자리를 비울 때 화면을 잠근다.
""".encode("utf-8")

LEAVE2 = """제1조 목적
이 규정은 휴가를 정한다.
제2조 연차휴가
연차휴가는 사용 예정일 5일 전까지 신청한다.
""".encode("utf-8")


def _files(name: str, data: bytes) -> dict:
    return {"files": (name, data, "text/markdown")}


# --- 1. 임베딩이 꺼져도 삭제는 남은 벡터로 색인을 만듦 ---


def test_review2_01_delete_without_embedding_keeps_list_and_search_in_sync():
    embed_ok = {"on": True}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            if not embed_ok["on"]:
                return httpx.Response(500, json={"error": "down"})
        return default_handler(request)

    app = create_app(settings=make_settings(retry_count=0), transport=httpx.MockTransport(handler))

    async def run() -> dict[str, Any]:
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                assert (await client.post("/documents", files=_files("a.md", SAMPLE_MD))).status_code == 200
                assert (await client.post("/documents", files=_files("b.md", SEC_MD))).status_code == 200
                embed_ok["on"] = False
                deleted = await client.delete("/documents/a.md")
                listed = await client.get("/documents")
                embed_ok["on"] = True
                found = await client.post("/search", json={"query": "연차휴가는 며칠 전에 신청하나", "top_k": 10})
                return {
                    "deleted": deleted.status_code,
                    "files": listed.json().get("files"),
                    "chunks": listed.json().get("chunks"),
                    "search": found.status_code,
                    "doc_ids": [h.get("doc_id") for h in (found.json().get("hits") or [])],
                }

    result = asyncio.run(run())
    assert result["deleted"] == 200
    assert "a.md" not in (result["files"] or [])
    assert "b.md" in (result["files"] or [])
    assert result["search"] == 200
    assert "a.md" not in result["doc_ids"]
    assert "b.md" in result["doc_ids"]


def test_review2_01_reingest_embeds_only_changed_document():
    seen: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            payload = json.loads(request.content.decode("utf-8"))
            raw = payload.get("input")
            texts = raw if isinstance(raw, list) else [raw]
            seen.append(list(texts))
        return default_handler(request)

    with TestClient(create_app(settings=make_settings(), transport=httpx.MockTransport(handler))) as client:
        assert client.post("/documents", files=[("files", ("a.md", SAMPLE_MD, "text/markdown"))]).status_code == 200
        first_n = len(seen)
        assert client.post("/documents", files=[("files", ("b.md", SEC_MD, "text/markdown"))]).status_code == 200
        later = [text for batch in seen[first_n:] for text in batch]
        joined = " ".join(later)
        assert later
        assert "화면" in joined
        assert "연차휴가" not in joined


# --- 2. 재순위 중 색인이 바뀌어도 요청은 시작 때 잡은 색인을 씀 ---


def test_review2_02_search_survives_delete_during_rerank():
    class SlowReranker:
        def scores(self, query: str, passages: list[str]) -> list[float]:
            time.sleep(0.8)
            return [float(len(passages) - i) for i in range(len(passages))]

    settings = make_settings(rerank_enabled=True, timeout_s=5, max_concurrency=2)
    app = create_app(settings=settings, transport=httpx.MockTransport(default_handler), reranker=SlowReranker())

    async def run() -> tuple[int, dict[str, Any], list[str]]:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=10) as client:
                assert (await client.post("/documents", files=_files("a.md", SAMPLE_MD))).status_code == 200
                assert (await client.post("/documents", files=_files("b.md", SEC_MD))).status_code == 200
                task = asyncio.create_task(
                    client.post("/search", json={"query": "연차휴가", "use_rerank": True, "top_k": 10})
                )
                await asyncio.sleep(0.15)
                deleted = await client.delete("/documents/a.md")
                searched = await task
                listed = await client.get("/documents")
                return searched.status_code, searched.json() if searched.status_code == 200 else {}, listed.json().get("files")

    status, body, files = asyncio.run(run())
    assert status == 200
    hits = body.get("hits") or []
    assert hits
    # 시작 때 잡은 색인을 쓰므로 진행 중 검색은 a.md를 볼 수 있음
    assert any(h.get("doc_id") == "a.md" for h in hits)
    assert "a.md" not in (files or [])


def test_review2_02_replace_during_rerank_does_not_cite_new_chunks():
    class SlowReranker:
        def scores(self, query: str, passages: list[str]) -> list[float]:
            time.sleep(0.8)
            return [1.0 for _ in passages]

    settings = make_settings(rerank_enabled=True, timeout_s=5, max_concurrency=2)
    app = create_app(settings=settings, transport=httpx.MockTransport(default_handler), reranker=SlowReranker())

    async def run() -> dict[str, Any]:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=10) as client:
                assert (await client.post("/documents", files=_files("a.md", SAMPLE_MD))).status_code == 200
                assert (await client.post("/documents", files=_files("b.md", SEC_MD))).status_code == 200
                before = (await client.get("/health")).json()["chunks"]
                task = asyncio.create_task(
                    client.post("/search", json={"query": "연차휴가", "use_rerank": True, "top_k": 10})
                )
                await asyncio.sleep(0.15)
                replaced = await client.post("/documents", files=_files("a.md", LEAVE2))
                after = (await client.get("/health")).json()["chunks"]
                searched = await task
                return {
                    "before": before,
                    "after": after,
                    "replaced": replaced.status_code,
                    "status": searched.status_code,
                    "texts": " ".join(h.get("text", "") for h in (searched.json().get("hits") or [])),
                }

    result = asyncio.run(run())
    assert result["replaced"] == 200
    assert result["status"] == 200
    # 조각 수가 같아도 새 문서 문장을 인용하면 안 됨
    assert "5일" not in result["texts"]
    assert "3일" in result["texts"]


# --- 3. 바꾸는 작업은 한 번에 하나, 실패해도 다른 문서를 되돌리지 않음 ---


def test_review2_03_failed_ingest_does_not_drop_concurrent_document():
    started = asyncio.Event()
    armed = {"on": False}

    class RaceTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": []}, request=request)
            if request.url.path.endswith("/embeddings") and armed["on"]:
                payload = json.loads(request.content.decode("utf-8"))
                raw = payload.get("input")
                texts = raw if isinstance(raw, list) else [raw]
                joined = " ".join(texts)
                if "5일" in joined:
                    started.set()
                    await asyncio.sleep(0.35)
                    raise httpx.ConnectError("embed fail", request=request)
                if "보안" in joined:
                    await started.wait()
                    await asyncio.sleep(0.05)
            return default_handler(request)

    settings = make_settings(max_concurrency=2, timeout_s=5, retry_count=0)
    app = create_app(settings=settings, transport=RaceTransport())

    async def run() -> dict[str, Any]:
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=10) as client:
                assert (await client.post("/documents", files=_files("keep.md", SAMPLE_MD))).status_code == 200
                armed["on"] = True
                fail_task = asyncio.create_task(client.post("/documents", files=_files("fail.md", LEAVE2)))
                await asyncio.sleep(0.05)
                ok_task = asyncio.create_task(client.post("/documents", files=_files("ok.md", SEC_MD)))
                failed, ok = await asyncio.gather(fail_task, ok_task)
                listed = await client.get("/documents")
                found = await client.post("/search", json={"query": "화면을 잠근다", "top_k": 10})
                return {
                    "failed": failed.status_code,
                    "ok": ok.status_code,
                    "files": listed.json().get("files"),
                    "doc_ids": [h.get("doc_id") for h in (found.json().get("hits") or [])],
                }

    result = asyncio.run(run())
    files = set(result["files"] or [])
    assert "keep.md" in files
    assert "fail.md" not in files
    assert "ok.md" in files
    assert result["ok"] == 200
    assert result["failed"] in {502, 503}
    assert "ok.md" in result["doc_ids"] or "keep.md" in result["doc_ids"]


def test_review2_03_mutations_wait_or_429():
    class DelayDocs(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": []}, request=request)
            await asyncio.sleep(0.4)
            return default_handler(request)

    app = create_app(settings=make_settings(max_concurrency=2, timeout_s=0.2, retry_count=0), transport=DelayDocs())

    async def run() -> tuple[int, int]:
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                first = asyncio.create_task(client.post("/documents", files=_files("a.md", SAMPLE_MD)))
                await asyncio.sleep(0.05)
                second = await client.post("/documents", files=_files("b.md", SEC_MD))
                first_resp = await first
                return first_resp.status_code, second.status_code

    a, b = asyncio.run(run())
    assert 200 in {a, b}
    assert 429 in {a, b}


# --- 4. 묶음 인용 번호 ---


def test_review2_04_grouped_citation_numbers_are_kept():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        if request.url.path.endswith("/embeddings"):
            return default_handler(request)
        payload = json.loads(request.content.decode("utf-8")) if request.content else {}
        user = ""
        try:
            user = payload["messages"][0]["content"]
        except Exception:
            user = ""
        if "붙여씀" in user:
            content = "연차는 3일 전임 [1,2]"
        else:
            content = "연차는 3일 전임 [1, 2]"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with TestClient(create_app(settings=make_settings(), transport=httpx.MockTransport(handler))) as client:
        assert client.post("/documents", files=[("files", ("a.md", SAMPLE_MD, "text/markdown"))]).status_code == 200
        spaced = client.post("/ask", json={"question": "연차휴가는 며칠 전에 신청하나", "use_cache": False})
        tight = client.post("/ask", json={"question": "붙여씀 연차", "use_cache": False})
    assert spaced.status_code == 200
    assert tight.status_code == 200
    assert spaced.json()["refused"] is False
    assert tight.json()["refused"] is False
    assert "3일" in spaced.json()["answer"]
    assert "3일" in tight.json()["answer"]
    assert spaced.json()["citations"]
    assert tight.json()["citations"]
    cited_n = {c.get("n") for c in spaced.json()["citations"]}
    assert 1 in cited_n and 2 in cited_n


# --- 5. 생성 요청의 생각 끄기 값은 측정 뒤 시험에서 봄 ---


def test_review2_05_generation_payload_disables_thinking():
    seen: dict[str, Any] = {}

    def spy(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions") and request.content:
            seen["payload"] = json.loads(request.content.decode("utf-8"))
        return default_handler(request)

    with TestClient(create_app(settings=make_settings(), transport=httpx.MockTransport(spy))) as client:
        assert client.post("/documents", files=[("files", ("a.md", SAMPLE_MD, "text/markdown"))]).status_code == 200
        asked = client.post("/ask", json={"question": "연차", "use_cache": False})
        assert asked.status_code == 200
    payload = seen["payload"]
    # /v1 에서 듣는 쪽으로 바꿈. 측정 전에는 현재 값이 실패하게 둠
    assert payload.get("reasoning_effort") == "none"
    assert "think" not in payload


# --- 6. 스트림 생성기가 돌기 전에 끊겨도 자리를 반납함 ---


def test_review2_06_stream_disconnect_before_generator_releases_slot():
    settings = make_settings(max_concurrency=1, timeout_s=0.4)
    app = create_app(settings=settings, transport=httpx.MockTransport(default_handler))

    async def run() -> int:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                up = await client.post("/documents", files=_files("a.md", SAMPLE_MD))
                assert up.status_code == 200

            body = json.dumps({"question": "연차 신청", "stream": True, "use_cache": False}).encode("utf-8")
            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.4"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/ask",
                "raw_path": b"/ask",
                "query_string": b"",
                "headers": [
                    (b"host", b"test"),
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
                "client": ("127.0.0.1", 123),
                "server": ("127.0.0.1", 80),
            }
            got_body = {"n": 0}

            async def receive() -> dict[str, Any]:
                if got_body["n"] == 0:
                    got_body["n"] = 1
                    return {"type": "http.request", "body": body, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(message: dict[str, Any]) -> None:
                if message["type"] == "http.response.start":
                    raise OSError("client gone before generator")

            try:
                await app(scope, receive, send)
            except Exception:
                pass

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                nxt = await client.post("/ask", json={"question": "연차 신청", "use_cache": False})
                return nxt.status_code

    assert asyncio.run(run()) == 200
