import json
from typing import Any, Callable

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings


class DummyReranker:
    def load(self) -> None:
        return None

    def scores(self, query: str, passages: list[str]) -> list[float]:
        # 질의 단어가 많이 겹칠수록 높게 줌
        q = set(query)
        return [float(len(q & set(p))) for p in passages]


def make_settings(**overrides: Any) -> Settings:
    values = dict(
        base_url="http://upstream.test/v1",
        chat_model="gemma4:e4b-it-qat",
        embed_model="embeddinggemma-2:270m",
        timeout_s=2.0,
        retry_count=1,
        max_concurrency=2,
        max_upload_bytes=2000,
        max_files=20,
        max_total_upload_bytes=8000,
        max_pdf_pages=50,
        max_chunk_chars=800,
        embed_batch_size=16,
        cache_threshold=0.99,
        cache_max_items=32,
        max_tokens=512,
        rerank_enabled=False,
        rerank_device="cpu",
        hf_hub_cache="",
    )
    values.update(overrides)
    return Settings(**values)


def embed_vector(text: str) -> list[float]:
    rng = np.random.default_rng(abs(hash(text)) % (2**32))
    vec = rng.normal(size=8).astype(np.float32)
    vec = vec / (np.linalg.norm(vec) + 1e-9)
    return vec.tolist()


def default_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/models"):
        return httpx.Response(200, json={"object": "list", "data": []})
    payload = json.loads(request.content.decode("utf-8")) if request.content else {}
    if request.url.path.endswith("/embeddings"):
        raw = payload.get("input")
        texts = raw if isinstance(raw, list) else [raw]
        data = [{"embedding": embed_vector(t), "index": i} for i, t in enumerate(texts)]
        return httpx.Response(200, json={"data": data})
    if payload.get("stream"):
        chunk = {"choices": [{"delta": {"content": "3일 전임 [1]"}}]}
        text = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n"
        return httpx.Response(200, content=text.encode("utf-8"), headers={"content-type": "text/event-stream"})
    content = "3일 전임 [1]"
    user = ""
    try:
        user = payload["messages"][0]["content"]
    except Exception:
        user = ""
    if "주차" in user or "문서에서 답을 찾지 못함" in user and "주차" in user:
        content = "문서에서 답을 찾지 못함"
    if "[9]" in user:
        content = "근거 [9]를 씀"
    return httpx.Response(
        200,
        json={"choices": [{"message": {"role": "assistant", "content": content}}]},
    )


def make_client(
    handler: Callable[[httpx.Request], httpx.Response] | None = None,
    settings: Settings | None = None,
    reranker: Any | None = None,
) -> TestClient:
    settings = settings or make_settings()
    transport = httpx.MockTransport(handler or default_handler)
    app = create_app(settings=settings, transport=transport, reranker=reranker)
    return TestClient(app)


SAMPLE_MD = """# 다온테크 내부문서 | 휴가규정 | 대외비
다온테크 휴가규정
제1조 목적
이 규정은 휴가를 정한다.
제2조 연차휴가
연차휴가는 사용 예정일 3일 전까지 신청한다.
다온테크 인사팀 | 1 / 1 | 2026-01-01
""".encode("utf-8")


@pytest.fixture
def sample_md() -> bytes:
    return SAMPLE_MD
