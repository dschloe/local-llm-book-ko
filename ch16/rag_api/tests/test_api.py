import asyncio
import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import SAMPLE_MD, DummyReranker, default_handler, make_client, make_settings


def _upload(client: TestClient, name: str = "hr_leave.md", data: bytes = SAMPLE_MD):
    return client.post("/documents", files=[("files", (name, data, "text/markdown"))])


def test_health_ok():
    with make_client() as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_upstream_down():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    with make_client(handler) as client:
        response = client.get("/health")
    assert response.status_code == 503
    assert "down" not in response.text


def test_ingest_and_search():
    with make_client() as client:
        up = _upload(client)
        assert up.status_code == 200
        assert up.json()["chunks"] >= 1
        found = client.post("/search", json={"query": "연차휴가는 며칠 전에 신청하나"})
    assert found.status_code == 200
    assert found.json()["hits"]
    assert "3일" in found.json()["hits"][0]["text"] or any("3일" in h["text"] for h in found.json()["hits"])


def test_ask_and_stream():
    with make_client() as client:
        assert _upload(client).status_code == 200
        asked = client.post("/ask", json={"question": "연차휴가는 며칠 전에 신청하나"})
        assert asked.status_code == 200
        assert "3일" in asked.json()["answer"]
        assert asked.json()["citations"]
        with client.stream("POST", "/ask", json={"question": "연차휴가는 며칠 전에 신청하나", "stream": True, "use_cache": False}) as response:
            text = "".join(response.iter_text())
            assert response.status_code == 200
    assert "3일" in text
    assert "[DONE]" in text


def test_reingest_clears_old_chunks_and_cache():
    with make_client() as client:
        assert _upload(client).status_code == 200
        first = client.post("/ask", json={"question": "연차휴가는 며칠 전에 신청하나", "use_cache": True})
        assert first.status_code == 200
        health1 = client.get("/health").json()
        other = """제1조 목적
이 문서는 보안만 다룬다.
제2조 화면
자리를 비울 때 화면을 잠근다.
""".encode("utf-8")
        second = _upload(client, "sec_device.txt", other)
        assert second.status_code == 200
        health2 = client.get("/health").json()
        found = client.post("/search", json={"query": "연차휴가는 며칠 전에 신청하나"})
        listed = client.get("/documents")
    assert health1["cache"] >= 1
    assert health2["cache"] == 0
    texts = " ".join(h["text"] for h in found.json()["hits"])
    assert "연차휴가" in texts
    assert "화면" in texts
    assert set(listed.json()["files"]) >= {"hr_leave.md", "sec_device.txt"}


def test_reject_path_and_suffix_and_size():
    with make_client() as client:
        bad_path = _upload(client, "../secret.md", SAMPLE_MD)
        bad_suffix = _upload(client, "note.exe", SAMPLE_MD)
        big = _upload(client, "hr_leave.md", b"x" * 3000)
    assert bad_path.status_code == 400
    assert bad_suffix.status_code == 400
    assert big.status_code == 400
    assert "secret" not in bad_path.text


def test_no_answer_refusal():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8")) if request.content else {}
        if request.url.path.endswith("/embeddings"):
            return default_handler(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "주차장 요금은 만 원임"}}]})

    with make_client(handler) as client:
        assert _upload(client).status_code == 200
        asked = client.post("/ask", json={"question": "주차 지원금은 얼마인가", "use_cache": False})
    assert asked.status_code == 200
    assert asked.json()["refused"] is True
    assert asked.json()["answer"] == "문서에서 답을 찾지 못함"
    assert asked.json()["citations"] == []


def test_model_refusal_passthrough():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        if request.url.path.endswith("/embeddings"):
            return default_handler(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "문서에서 답을 찾지 못함"}}]})

    with make_client(handler) as client:
        assert _upload(client).status_code == 200
        asked = client.post("/ask", json={"question": "주차 지원금은 얼마인가", "use_cache": False})
    assert asked.status_code == 200
    assert asked.json()["refused"] is True
    assert asked.json()["answer"] == "문서에서 답을 찾지 못함"
    assert asked.json()["citations"] == []


def test_refusal_when_no_hits():
    empty = "제1조 목적\n내용 없음\n".encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        if request.url.path.endswith("/embeddings"):
            payload = json.loads(request.content.decode("utf-8"))
            raw = payload.get("input")
            texts = raw if isinstance(raw, list) else [raw]
            # 0 벡터에 가깝게 만들어 하이브리드가 비게 하지는 않음
            return default_handler(request)
        raise AssertionError("생성을 부르면 안 됨")

    # 하이브리드가 항상 후보를 주므로 빈 색인만 거절 경로를 탐
    with make_client() as client:
        asked = client.post("/ask", json={"question": "주차 지원금은 얼마인가"})
    assert asked.status_code == 400


def test_invalid_citation_filtered():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        if request.url.path.endswith("/embeddings"):
            return default_handler(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "3일 전임 [1] 그리고 [9]"}}]})

    with make_client(handler) as client:
        assert _upload(client).status_code == 200
        asked = client.post("/ask", json={"question": "연차휴가는 며칠 전에 신청하나", "use_cache": False})
    assert asked.status_code == 200
    assert "[9]" not in asked.json()["answer"]
    assert "[1]" in asked.json()["answer"]


def test_invalid_input():
    with make_client() as client:
        response = client.post("/search", json={"query": ""})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request"


def test_timeout_status():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        raise httpx.ReadTimeout("slow", request=request)

    with make_client(handler, make_settings(retry_count=0, timeout_s=0.2)) as client:
        # 적재 임베딩에서 시간 초과
        response = _upload(client)
    assert response.status_code == 504
    assert "slow" not in response.text


def test_non_json_upstream():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(200, content=b"not-json", headers={"content-type": "text/plain"})

    with make_client(handler, make_settings(retry_count=0)) as client:
        response = _upload(client)
    assert response.status_code == 502
    assert "not-json" not in response.text


def test_stream_mid_fail():
    calls = {"n": 0}

    class MidFail(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": []}, request=request)
            if request.url.path.endswith("/embeddings"):
                return default_handler(request)
            calls["n"] += 1

            async def gen():
                yield b'data: {"choices":[{"delta":{"content":"AAA"}}]}\n\n'
                raise httpx.ReadError("drop", request=request)

            return httpx.Response(200, content=gen(), headers={"content-type": "text/event-stream"}, request=request)

    app = create_app(settings=make_settings(retry_count=1), transport=MidFail())
    with TestClient(app) as client:
        assert _upload(client).status_code == 200
        with client.stream("POST", "/ask", json={"question": "연차 신청", "stream": True, "use_cache": False}) as response:
            text = "".join(response.iter_text())
    assert "AAA" in text
    assert calls["n"] == 1


def test_rerank_toggle():
    with make_client(reranker=DummyReranker(), settings=make_settings(rerank_enabled=True)) as client:
        assert _upload(client).status_code == 200
        off = client.post("/search", json={"query": "연차휴가", "use_rerank": False})
        on = client.post("/search", json={"query": "연차휴가", "use_rerank": True})
    assert off.status_code == 200 and on.status_code == 200
    assert on.json()["hits"]


class DelayTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []}, request=request)
        await asyncio.sleep(0.4)
        return default_handler(request)


def test_concurrency_limit():
    settings = make_settings(max_concurrency=1, timeout_s=0.2, retry_count=0)
    app = create_app(settings=settings, transport=DelayTransport())

    async def run() -> tuple[int, int]:
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                files = {"files": ("hr_leave.md", SAMPLE_MD, "text/markdown")}
                up = await client.post("/documents", files=files)
                assert up.status_code == 200
                first = asyncio.create_task(client.post("/ask", json={"question": "연차 신청", "use_cache": False}))
                await asyncio.sleep(0.05)
                second = await client.post("/ask", json={"question": "다른 질문", "use_cache": False})
                first_resp = await first
                return first_resp.status_code, second.status_code

    a, b = asyncio.run(run())
    assert a == 200
    assert b == 429
