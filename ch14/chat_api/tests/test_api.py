import asyncio
import json
import logging
import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.cache import ResponseCache
from app.main import create_app
from tests.conftest import (
    PROMPT,
    completion_body,
    default_handler,
    make_client,
    make_settings,
)


def _chat_payload(**overrides: Any) -> dict[str, Any]:
    body = {
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": 16,
    }
    body.update(overrides)
    return body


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


def test_chat_completion():
    with make_client() as client:
        response = client.post("/v1/chat/completions", json=_chat_payload())
    assert response.status_code == 200
    data = response.json()
    assert data["choices"][0]["message"]["content"] == "서울"
    assert data["usage"]["completion_tokens"] == 1


def test_chat_stream():
    with make_client() as client:
        with client.stream("POST", "/v1/chat/completions", json=_chat_payload(stream=True)) as response:
            assert response.status_code == 200
            assert "text/event-stream" in response.headers.get("content-type", "")
            text = "".join(response.iter_text())
    assert "안녕" in text
    assert "[DONE]" in text


def test_invalid_input():
    with make_client() as client:
        response = client.post("/v1/chat/completions", json={"messages": []})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request"
    assert PROMPT not in response.text


def test_timeout_status():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        raise httpx.ReadTimeout("slow", request=request)

    with make_client(handler, make_settings(retry_count=0, timeout_s=0.2)) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload())
    assert response.status_code == 504
    assert "slow" not in response.text
    assert PROMPT not in response.text


def test_upstream_down_status():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        raise httpx.ConnectError("refused", request=request)

    with make_client(handler, make_settings(retry_count=0)) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload())
    assert response.status_code == 503
    assert "refused" not in response.text


def test_retry_then_success():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("once", request=request)
        return httpx.Response(200, json=completion_body("재시도성공"))

    with make_client(handler, make_settings(retry_count=1)) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload())
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "재시도성공"
    assert calls["n"] == 2


def test_cache_only_when_temperature_zero():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        calls["n"] += 1
        return httpx.Response(200, json=completion_body(f"n{calls['n']}"))

    with make_client(handler) as client:
        first = client.post("/v1/chat/completions", json=_chat_payload(temperature=0))
        second = client.post("/v1/chat/completions", json=_chat_payload(temperature=0))
        third = client.post("/v1/chat/completions", json=_chat_payload(temperature=0.7))
        fourth = client.post("/v1/chat/completions", json=_chat_payload(temperature=0.7))
    assert first.json()["choices"][0]["message"]["content"] == "n1"
    assert second.json()["choices"][0]["message"]["content"] == "n1"
    assert third.json()["choices"][0]["message"]["content"] == "n2"
    assert fourth.json()["choices"][0]["message"]["content"] == "n3"
    assert calls["n"] == 3


def test_cache_ttl_and_size():
    cache = ResponseCache(max_size=1, ttl_s=0.15)
    cache.set("a", {"v": 1})
    cache.set("b", {"v": 2})
    assert cache.get("a") is None
    assert cache.get("b") == {"v": 2}
    time.sleep(0.2)
    assert cache.get("b") is None


def test_structured_output_retry_once():
    calls = {"n": 0}
    payloads: list[dict[str, Any]] = []
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "capital",
            "schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        calls["n"] += 1
        payloads.append(json.loads(request.content.decode("utf-8")))
        if calls["n"] == 1:
            return httpx.Response(200, json=completion_body("not-json"))
        return httpx.Response(200, json=completion_body('{"city":"서울"}'))

    with make_client(handler) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_chat_payload(response_format=schema),
        )
    assert response.status_code == 200
    assert json.loads(response.json()["choices"][0]["message"]["content"])["city"] == "서울"
    assert calls["n"] == 2
    retry_messages = payloads[1]["messages"]
    assert retry_messages[-2]["role"] == "assistant"
    assert retry_messages[-2]["content"] == "not-json"
    assert retry_messages[-1]["role"] == "user"
    assert "스키마" in retry_messages[-1]["content"]
    assert payloads[0]["messages"] != retry_messages


def test_structured_output_fail_after_retry():
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "capital",
            "schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(200, json=completion_body("깨진값"))

    with make_client(handler) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_chat_payload(response_format=schema),
        )
    assert response.status_code == 502
    assert "깨진값" not in response.text
    assert PROMPT not in response.text


class DelayTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []}, request=request)
        await asyncio.sleep(0.4)
        return httpx.Response(200, json=completion_body(), request=request)


def test_concurrency_limit():
    settings = make_settings(max_concurrency=1, timeout_s=0.15, retry_count=0)
    app = create_app(settings=settings, transport=DelayTransport())

    async def run() -> tuple[int, int]:
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                first = asyncio.create_task(
                    client.post("/v1/chat/completions", json=_chat_payload())
                )
                await asyncio.sleep(0.05)
                second = await client.post(
                    "/v1/chat/completions",
                    json=_chat_payload(messages=[{"role": "user", "content": "다른질문"}]),
                )
                first_resp = await first
                return first_resp.status_code, second.status_code

    status_first, status_second = asyncio.run(run())
    assert status_first == 200
    assert status_second == 429


def test_prompt_not_in_logs(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.INFO, logger="chat_api")
    with make_client() as client:
        response = client.post("/v1/chat/completions", json=_chat_payload())
    assert response.status_code == 200
    joined = " ".join(record.getMessage() for record in caplog.records)
    assert PROMPT not in joined
    assert PROMPT not in response.text


class SlowStreamTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.cancelled = False
        self.closed = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})

        transport = self

        async def gen():
            try:
                yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
                await asyncio.sleep(2.0)
                yield b"data: [DONE]\n\n"
            except asyncio.CancelledError:
                transport.cancelled = True
                raise
            finally:
                transport.closed = True

        return httpx.Response(
            200,
            content=gen(),
            headers={"content-type": "text/event-stream"},
            request=request,
        )


def test_client_disconnect_closes_upstream():
    upstream = SlowStreamTransport()
    app = create_app(settings=make_settings(timeout_s=5.0), transport=upstream)

    async def run() -> None:
        asgi = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=asgi, base_url="http://test") as client:
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json=_chat_payload(stream=True),
                ) as response:
                    assert response.status_code == 200
                    async for _ in response.aiter_bytes():
                        break
                await asyncio.sleep(0.2)

    asyncio.run(run())
    assert upstream.closed or upstream.cancelled


def test_stream_retry_stops_after_first_chunk():
    calls = {"n": 0}

    class MidFailTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": []}, request=request)
            calls["n"] += 1
            n = calls["n"]

            async def gen():
                yield b'data: {"choices":[{"delta":{"content":"AAA"}}]}\n\n'
                if n == 1:
                    raise httpx.ReadError("drop", request=request)
                yield b"data: [DONE]\n\n"

            return httpx.Response(
                200,
                content=gen(),
                headers={"content-type": "text/event-stream"},
                request=request,
            )

    app = create_app(settings=make_settings(retry_count=1), transport=MidFailTransport())
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json=_chat_payload(stream=True),
        ) as response:
            text = "".join(response.iter_text())
            assert response.status_code == 200
    assert calls["n"] == 1
    assert text.count("AAA") == 1


def test_non_json_upstream_is_502():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(200, content=b"not-json-body", headers={"content-type": "text/plain"})

    with make_client(handler, make_settings(retry_count=0)) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload())
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_error"
    assert "not-json-body" not in response.text
    assert PROMPT not in response.text


def test_stream_upstream_down_before_first_chunk():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        raise httpx.ConnectError("down", request=request)

    with make_client(handler, make_settings(retry_count=0)) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload(stream=True))
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "upstream_unavailable"


def test_stream_timeout_before_first_chunk():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        raise httpx.ReadTimeout("slow", request=request)

    with make_client(handler, make_settings(retry_count=0, timeout_s=0.2)) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload(stream=True))
    assert response.status_code == 504
    assert response.json()["error"]["type"] == "timeout"


def test_stream_upstream_500_before_first_chunk():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(500, json={"error": "x"})

    with make_client(handler, make_settings(retry_count=0)) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload(stream=True))
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_error"


def test_payload_does_not_send_num_ctx():
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        seen.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=completion_body())

    with make_client(handler) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload())
    assert response.status_code == 200
    assert "options" not in seen
    assert "num_ctx" not in seen


def test_stream_slot_released_if_response_cancelled_before_body():
    class InstantStream(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": []}, request=request)
            payload = json.loads(request.content.decode("utf-8"))
            if payload.get("stream"):

                async def gen():
                    yield b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'
                    yield b"data: [DONE]\n\n"

                return httpx.Response(
                    200,
                    content=gen(),
                    headers={"content-type": "text/event-stream"},
                    request=request,
                )
            return httpx.Response(200, json=completion_body("ok"), request=request)

    settings = make_settings(max_concurrency=1, timeout_s=0.4, retry_count=0)
    app = create_app(settings=settings, transport=InstantStream())

    async def run() -> int:
        hold = asyncio.Event()
        got = {"v": False}

        async def receive():
            if not got["v"]:
                got["v"] = True
                body = json.dumps(_chat_payload(stream=True)).encode()
                return {"type": "http.request", "body": body, "more_body": False}
            await hold.wait()
            return {"type": "http.disconnect"}

        async def send(_message):
            await hold.wait()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [(b"host", b"test"), (b"content-type", b"application/json")],
            "client": ("127.0.0.1", 123),
            "server": ("127.0.0.1", 80),
        }
        async with app.router.lifespan_context(app):
            task = asyncio.create_task(app(scope, receive, send))
            await asyncio.sleep(0.1)
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
            hold.set()
            await asyncio.sleep(0.05)

            messages2: list[dict[str, Any]] = []
            body2_done = {"v": False}

            async def receive2():
                if not body2_done["v"]:
                    body2_done["v"] = True
                    body = json.dumps(_chat_payload()).encode()
                    return {"type": "http.request", "body": body, "more_body": False}
                await asyncio.sleep(10)
                return {"type": "http.disconnect"}

            async def send2(message):
                messages2.append(message)

            await asyncio.wait_for(app(scope, receive2, send2), timeout=2)
            for message in messages2:
                if message["type"] == "http.response.start":
                    return int(message["status"])
        return 0

    assert asyncio.run(run()) == 200
