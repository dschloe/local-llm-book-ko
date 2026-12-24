import json
from typing import Any, Callable

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings


PROMPT = "비밀프롬프트_로그에_남기면_안됨"


def make_settings(**overrides: Any) -> Settings:
    values = dict(
        base_url="http://upstream.test/v1",
        model="gemma4:e4b-it-qat",
        timeout_s=2.0,
        retry_count=1,
        max_concurrency=4,
        cache_max_size=8,
        cache_ttl_s=30.0,
        keep_alive="5m",
        default_temperature=0.0,
        default_seed=42,
    )
    values.update(overrides)
    return Settings(**values)


def completion_body(content: str = "서울", prompt_tokens: int = 4, completion_tokens: int = 1) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "gemma4:e4b-it-qat",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def default_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/models"):
        return httpx.Response(200, json={"object": "list", "data": []})
    payload = json.loads(request.content.decode("utf-8"))
    if payload.get("stream"):
        chunk = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": "안녕"}, "finish_reason": None}],
        }
        done = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        text = (
            f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            f"data: {json.dumps(done, ensure_ascii=False)}\n\n"
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200,
            content=text.encode("utf-8"),
            headers={"content-type": "text/event-stream"},
        )
    return httpx.Response(200, json=completion_body())


@pytest.fixture
def prompt() -> str:
    return PROMPT


def make_client(
    handler: Callable[[httpx.Request], httpx.Response] | None = None,
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> TestClient:
    settings = settings or make_settings()
    if transport is None:
        transport = httpx.MockTransport(handler or default_handler)
    app = create_app(settings=settings, transport=transport)
    return TestClient(app)
