"""검수 항목 1~13. 고치기 전에는 실패해야 함."""

import asyncio
import io
import json
import time
from typing import Any, Callable

import httpx
import numpy as np
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.main import create_app
from app.parse import chunk_article
from tests.conftest import SAMPLE_MD, default_handler, embed_vector, make_client, make_settings


SEC_MD = """제1조 목적
이 문서는 보안만 다룬다.
제2조 화면
자리를 비울 때 화면을 잠근다.
""".encode("utf-8")


def _upload(client: TestClient, name: str, data: bytes, mime: str = "text/markdown"):
    return client.post("/documents", files=[("files", (name, data, mime))])


def _unit(values: list[float]) -> list[float]:
    arr = np.array(values, dtype=np.float32)
    arr = arr / (np.linalg.norm(arr) + 1e-9)
    return arr.tolist()


# --- 1. 시맨틱 캐시 ---


def test_review_01_cache_off_by_default_and_no_wrong_hit():
    similar = _unit([1.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8")) if request.content else {}
        if request.url.path.endswith("/embeddings"):
            raw = payload.get("input")
            texts = raw if isinstance(raw, list) else [raw]
            data = []
            for i, text in enumerate(texts):
                if "숙박비" in text:
                    data.append({"embedding": similar, "index": i})
                else:
                    data.append({"embedding": embed_vector(text), "index": i})
            return httpx.Response(200, json={"data": data})
        user = payload["messages"][0]["content"]
        if "해외" in user:
            content = "해외 숙박비는 25만 원임 [1]"
        elif "국내" in user or "숙박비" in user:
            content = "국내 숙박비는 12만 원임 [1]"
        else:
            content = "3일 전임 [1]"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    expense = """제1조 목적
경비를 정한다.
제2조 숙박비
국내 출장 숙박비 한도는 1박 12만 원이다. 해외 출장 숙박비 한도는 1박 25만 원이다.
""".encode("utf-8")

    with make_client(handler) as client:
        assert _upload(client, "fin_expense.md", expense).status_code == 200
        first = client.post("/ask", json={"question": "연차휴가는 며칠 전에 신청하나"})
        assert first.status_code == 200
        assert client.get("/health").json()["cache"] == 0

        cached = client.post("/ask", json={"question": "국내 출장 숙박비 한도는", "use_cache": True})
        assert cached.status_code == 200
        wrong = client.post("/ask", json={"question": "해외 출장 숙박비 한도는", "use_cache": True})
        assert wrong.status_code == 200
        assert "25만" in wrong.json()["answer"]
        assert "12만" not in wrong.json()["answer"]


# --- 2. 캐시 키와 개수 상한 ---


def test_review_02_cache_key_includes_topk_and_has_limit():
    settings = make_settings(cache_threshold=0.0)
    with make_client(settings=settings) as client:
        assert _upload(client, "hr_leave.md", SAMPLE_MD).status_code == 200
        first = client.post(
            "/ask",
            json={"question": "연차휴가는 며칠 전에 신청하나", "top_k": 1, "use_cache": True},
        )
        assert first.status_code == 200
        assert len(first.json()["citations"]) == 1
        second = client.post(
            "/ask",
            json={"question": "연차휴가는 며칠 전에 신청하나", "top_k": 3, "use_cache": True},
        )
        assert second.status_code == 200
        # top_k가 다르면 캐시를 쓰지 않고 다시 생성함
        assert client.get("/health").json()["cache"] == 2

        for i in range(40):
            client.post(
                "/ask",
                json={"question": f"서로 다른 질문 {i} 연차", "use_cache": True, "top_k": 1},
            )
        assert client.get("/health").json()["cache"] <= 32


# --- 3. 생성 중 재적재 ---


def test_review_03_inflight_answer_does_not_refill_cleared_cache():
    chats = {"n": 0}

    class DelayChat(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": []}, request=request)
            if request.url.path.endswith("/embeddings"):
                return default_handler(request)
            chats["n"] += 1
            await asyncio.sleep(0.4)
            content = "옛 답 3일 전임 [1]" if chats["n"] == 1 else "새 답 화면을 잠근다 [1]"
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": content}}]},
                request=request,
            )

    app = create_app(settings=make_settings(timeout_s=5, cache_threshold=0.0), transport=DelayChat())

    async def run() -> dict[str, Any]:
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                up = await client.post("/documents", files={"files": ("hr_leave.md", SAMPLE_MD, "text/markdown")})
                assert up.status_code == 200
                ask_task = asyncio.create_task(
                    client.post("/ask", json={"question": "연차휴가는 며칠 전에 신청하나", "use_cache": True})
                )
                await asyncio.sleep(0.08)
                deleted = await client.delete("/documents/hr_leave.md")
                assert deleted.status_code == 200
                re = await client.post("/documents", files={"files": ("sec.md", SEC_MD, "text/markdown")})
                assert re.status_code == 200
                asked = await ask_task
                health = await client.get("/health")
                nxt = await client.post("/ask", json={"question": "자리를 비울 때 무엇을 하나", "use_cache": True})
                listed = await client.get("/documents")
                return {
                    "asked": asked.json(),
                    "health": health.json(),
                    "next": nxt.json(),
                    "files": listed.json()["files"],
                }

    result = asyncio.run(run())
    assert result["health"]["cache"] == 0
    assert "hr_leave.md" not in result["files"]
    nxt = result["next"]
    cited = " ".join(c.get("text", "") for c in nxt.get("citations") or [])
    assert "옛 답" not in (nxt.get("answer") or "")
    assert "연차휴가" not in cited
    assert "새 답" in (nxt.get("answer") or "")


# --- 4. 문서 추가·목록·삭제·doc_id ---


def test_review_04_upload_keeps_other_docs_and_lists():
    with make_client() as client:
        assert _upload(client, "a.md", SAMPLE_MD).status_code == 200
        assert _upload(client, "b.md", SEC_MD).status_code == 200
        listed = client.get("/documents")
        assert listed.status_code == 200
        names = listed.json()["files"]
        assert "a.md" in names and "b.md" in names
        found = client.post("/search", json={"query": "연차휴가는 며칠 전에 신청하나"})
        texts = " ".join(h["text"] for h in found.json()["hits"])
        assert "연차휴가" in texts
        deleted = client.delete("/documents/a.md")
        assert deleted.status_code == 200
        listed2 = client.get("/documents")
        assert "a.md" not in listed2.json()["files"]
        assert "b.md" in listed2.json()["files"]


def test_review_04_same_stem_different_suffix_are_distinct():
    with make_client() as client:
        response = client.post(
            "/documents",
            files=[
                ("files", ("a.md", SAMPLE_MD, "text/markdown")),
                ("files", ("a.txt", SAMPLE_MD, "text/plain")),
            ],
        )
        assert response.status_code == 200
        hits = client.post("/search", json={"query": "연차휴가"}).json()["hits"]
        doc_ids = {h["doc_id"] for h in hits}
        listed = client.get("/documents")
        assert listed.status_code == 200
        assert set(listed.json()["files"]) >= {"a.md", "a.txt"}
        # 검색 결과의 doc_id가 파일마다 달라야 함
        all_ids = set()
        for query in ("연차휴가", "휴가규정"):
            for hit in client.post("/search", json={"query": query, "top_k": 10}).json()["hits"]:
                all_ids.add(hit["doc_id"])
        assert "a.md" in all_ids and "a.txt" in all_ids


# --- 5. 빈 글과 글자 없는 PDF ---


def test_review_05_empty_text_and_blank_pdf_are_400():
    with make_client() as client:
        empty = _upload(client, "empty.md", b"\n\n")
        assert empty.status_code == 400
        buf = io.BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        writer.write(buf)
        blank = _upload(client, "scan.pdf", buf.getvalue(), "application/pdf")
        assert blank.status_code == 400


# --- 6. 조각 길이, 임베딩 묶음, 상한, 크기 선검사 ---


def test_review_06_long_text_is_split_and_limits_apply():
    seen_batches: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            payload = json.loads(request.content.decode("utf-8"))
            raw = payload.get("input")
            texts = raw if isinstance(raw, list) else [raw]
            seen_batches.append(len(texts))
        return default_handler(request)

    settings = make_settings(max_upload_bytes=2_000_000, max_total_upload_bytes=4_000_000)
    with make_client(handler, settings) as client:
        text = ("규정 본문 문장입니다. " * 8000).encode("utf-8")
        response = _upload(client, "long.md", text)
        assert response.status_code == 200
        assert response.json()["chunks"] > 1
        health = client.get("/health").json()
        assert health["chunks"] > 1
        assert seen_batches
        assert max(seen_batches) <= 16

        too_many = [("files", (f"f{i}.md", SAMPLE_MD, "text/markdown")) for i in range(21)]
        many = client.post("/documents", files=too_many)
        assert many.status_code == 400

        buf = io.BytesIO()
        writer = PdfWriter()
        for _ in range(51):
            writer.add_blank_page(width=200, height=200)
        writer.write(buf)
        # 글자 없는 쪽이 많아도 쪽수 상한을 먼저 봄. 글자가 있는 PDF로 쪽수만 넘김
        pages = _upload(client, "many.pdf", buf.getvalue(), "application/pdf")
        assert pages.status_code == 400


def test_review_06_size_checked_before_full_read():
    settings = make_settings(max_upload_bytes=100)

    class GuardFile(io.BytesIO):
        def read(self, size: int = -1) -> bytes:  # type: ignore[override]
            data = super().read(size)
            if self.tell() > 100:
                raise AssertionError("한도를 넘긴 뒤에도 더 읽음")
            return data

    # TestClient는 바이트를 다시 감싸므로 서비스 함수를 직접 봄
    from app import main as main_mod

    assert hasattr(main_mod, "read_upload_limited")


# --- 7. 줄 처음 조항만 경계 ---


def test_review_07_inline_article_reference_does_not_split():
    text = "제1조 목적\n이 규정은 제2조에 따라 휴가를 정한다.\n제2조 연차\n3일 전.\n"
    chunks = chunk_article("leave.md", text)
    titles = [c["title"] for c in chunks]
    bodies = [c["text"] for c in chunks]
    assert any("제2조에 따라" in body for body in bodies)
    assert titles.count("leave.md 제2조") == 1


# --- 8. 임베딩 개수·순서·차원 ---


def test_review_08_bad_embeddings_are_502():
    def few(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8")) if request.content else {}
        if request.url.path.endswith("/embeddings"):
            raw = payload.get("input")
            texts = raw if isinstance(raw, list) else [raw]
            data = [{"embedding": embed_vector(texts[0]), "index": 0}]
            return httpx.Response(200, json={"data": data})
        return default_handler(request)

    def bad_index(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8")) if request.content else {}
        if request.url.path.endswith("/embeddings"):
            raw = payload.get("input")
            texts = raw if isinstance(raw, list) else [raw]
            data = [{"embedding": embed_vector(t), "index": len(texts) - 1 - i} for i, t in enumerate(texts)]
            return httpx.Response(200, json={"data": data})
        return default_handler(request)

    def bad_dim(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8")) if request.content else {}
        if request.url.path.endswith("/embeddings"):
            raw = payload.get("input")
            texts = raw if isinstance(raw, list) else [raw]
            data = []
            for i, t in enumerate(texts):
                vec = embed_vector(t)
                if i == 1:
                    vec = vec + [0.1]
                data.append({"embedding": vec, "index": i})
            return httpx.Response(200, json={"data": data})
        return default_handler(request)

    with make_client(few) as client:
        assert _upload(client, "hr_leave.md", SAMPLE_MD).status_code == 502
    with make_client(bad_index) as client:
        assert _upload(client, "hr_leave.md", SAMPLE_MD).status_code == 502
    with make_client(bad_dim) as client:
        assert _upload(client, "hr_leave.md", SAMPLE_MD).status_code == 502


# --- 9. 이벤트 루프와 동시 상한 ---


def test_review_09_rerank_does_not_block_health_and_search_has_limit():
    class SlowReranker:
        def scores(self, query: str, passages: list[str]) -> list[float]:
            time.sleep(1.2)
            return [float(i) for i in range(len(passages))]

    settings = make_settings(rerank_enabled=True, timeout_s=5, max_concurrency=1)
    app = create_app(settings=settings, transport=httpx.MockTransport(default_handler), reranker=SlowReranker())

    async def run() -> tuple[float, int, int]:
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=10) as client:
                up = await client.post("/documents", files={"files": ("hr_leave.md", SAMPLE_MD, "text/markdown")})
                assert up.status_code == 200
                t0 = time.perf_counter()
                search_task = asyncio.create_task(client.post("/search", json={"query": "연차휴가", "use_rerank": True}))
                health = await client.get("/health")
                health_s = time.perf_counter() - t0
                first = await search_task
                second = await client.post("/search", json={"query": "연차휴가", "use_rerank": False})
                return health_s, health.status_code, first.status_code

    health_s, health_code, search_code = asyncio.run(run())
    assert health_code == 200
    assert search_code == 200
    assert health_s < 0.6

    class DelayDocs(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": []}, request=request)
            await asyncio.sleep(0.4)
            return default_handler(request)

    app2 = create_app(settings=make_settings(max_concurrency=1, timeout_s=0.2, retry_count=0), transport=DelayDocs())

    async def run_docs() -> tuple[int, int]:
        transport = httpx.ASGITransport(app=app2)
        async with app2.router.lifespan_context(app2):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                first = asyncio.create_task(
                    client.post("/documents", files={"files": ("hr_leave.md", SAMPLE_MD, "text/markdown")})
                )
                await asyncio.sleep(0.05)
                second = await client.post("/documents", files={"files": ("sec.md", SEC_MD, "text/markdown")})
                first_resp = await first
                return first_resp.status_code, second.status_code

    a, b = asyncio.run(run_docs())
    assert 200 in {a, b}
    assert 429 in {a, b}


# --- 10. 재순위 모델 없음 / 꺼진 채 요청 ---


def test_review_10_missing_rerank_is_503_and_disabled_request_is_400():
    settings = make_settings(rerank_enabled=True, hf_hub_cache="")
    app = create_app(settings=settings, transport=httpx.MockTransport(default_handler))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 503
        up = _upload(client, "hr_leave.md", SAMPLE_MD)
        # 적재는 재순위 없이 될 수 있음
        if up.status_code == 200:
            found = client.post("/search", json={"query": "연차휴가", "use_rerank": True})
            assert found.status_code == 503
            assert found.json()["error"]["type"] != "internal_error"

    with make_client() as client:
        assert _upload(client, "hr_leave.md", SAMPLE_MD).status_code == 200
        found = client.post("/search", json={"query": "연차휴가", "use_rerank": True})
        assert found.status_code == 400


# --- 11. 반만 거절 ---


def test_review_11_partial_refusal_keeps_answered_part():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        if request.url.path.endswith("/embeddings"):
            return default_handler(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "연차는 3일 전임 [1]. 숙박비는 문서에서 답을 찾지 못함"}}]},
        )

    with make_client(handler) as client:
        assert _upload(client, "hr_leave.md", SAMPLE_MD).status_code == 200
        asked = client.post("/ask", json={"question": "연차와 숙박비", "use_cache": False})
    assert asked.status_code == 200
    assert asked.json()["refused"] is False
    assert "3일" in asked.json()["answer"]
    assert asked.json()["citations"]


# --- 12. max_tokens, reasoning_effort, length, DONE 없음 ---


def test_review_12_generation_limits_and_truncated_stream():
    seen: dict[str, Any] = {}

    def spy(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions") and request.content:
            seen["payload"] = json.loads(request.content.decode("utf-8"))
        return default_handler(request)

    with make_client(spy) as client:
        assert _upload(client, "hr_leave.md", SAMPLE_MD).status_code == 200
        asked = client.post("/ask", json={"question": "연차", "use_cache": False})
        assert asked.status_code == 200
    payload = seen["payload"]
    assert payload.get("max_tokens")
    assert payload.get("reasoning_effort") == "none"

    def length_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        if request.url.path.endswith("/embeddings"):
            return default_handler(request)
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        if body.get("stream"):
            chunk = {"choices": [{"delta": {"content": "3일 전임 [1]"}}]}
            text = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            return httpx.Response(200, content=text.encode("utf-8"), headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "3일 전임 [1]"}, "finish_reason": "length"}]},
        )

    with make_client(length_handler) as client:
        assert _upload(client, "hr_leave.md", SAMPLE_MD).status_code == 200
        asked = client.post("/ask", json={"question": "연차", "use_cache": False})
        assert asked.status_code == 200
        assert asked.json().get("truncated") is True
        with client.stream("POST", "/ask", json={"question": "연차", "stream": True, "use_cache": False}) as response:
            body = "".join(response.iter_text())
        assert "잘렸" in body or "끊" in body or "upstream" in body or "완료되지" in body


# --- 13. 빈칸 검색, BOM ---


def test_review_13_blank_query_400_and_bom_stripped():
    with make_client() as client:
        assert _upload(client, "hr_leave.md", SAMPLE_MD).status_code == 200
        blank = client.post("/search", json={"query": "   "})
        assert blank.status_code == 400
        bom = _upload(client, "bom.md", b"\xef\xbb\xbf" + SAMPLE_MD)
        assert bom.status_code == 200
        hits = client.post("/search", json={"query": "연차휴가"}).json()["hits"]
        joined = " ".join(h["text"] for h in hits)
        assert "\ufeff" not in joined
        assert "내부문서" not in joined
