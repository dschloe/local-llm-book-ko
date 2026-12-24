import asyncio
import json
import threading
import time
from typing import Any

import pytest

from app.generate import FakeChatGenerator
from app.main import create_app
from tests.conftest import make_settings

BODY = json.dumps(
    {"messages": [{"role": "user", "content": "안녕"}], "stream": True}
).encode()


def _scope(spec: str) -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec},
        "http_version": "1.1",
        "method": "POST",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "scheme": "http",
        "server": ("test", 80),
        "client": ("test", 1),
        "root_path": "",
    }


class Client:
    # ASGI로 앱을 바로 불러 끊기는 순간을 정함
    def __init__(self, fail_on: str | None = None, leave_after_first: bool = False) -> None:
        self.fail_on = fail_on
        self.leave_after_first = leave_after_first
        self.sent: list[dict[str, Any]] = []
        self.gone = asyncio.Event()
        self.asked = False

    async def receive(self) -> dict[str, Any]:
        if not self.asked:
            self.asked = True
            return {"type": "http.request", "body": BODY, "more_body": False}
        await self.gone.wait()
        return {"type": "http.disconnect"}

    async def send(self, message: dict[str, Any]) -> None:
        if message["type"] == self.fail_on:
            self.gone.set()
            raise OSError("끊김")
        self.sent.append(message)
        if self.leave_after_first and message["type"] == "http.response.body":
            self.gone.set()

    async def call(self, app, spec: str) -> None:
        try:
            await asyncio.wait_for(app(_scope(spec), self.receive, self.send), 10)
        except TimeoutError:
            raise
        except Exception:
            # 끊긴 요청의 오류는 서버가 처리하는 몫임
            pass

    def status(self) -> int | None:
        for message in self.sent:
            if message["type"] == "http.response.start":
                return message["status"]
        return None


class SlowGen(FakeChatGenerator):
    # 조각 사이가 느린 생성기. 두 생성이 겹치는지 셈
    def __init__(self) -> None:
        super().__init__()
        self.active = 0
        self.max_active = 0
        self.guard = threading.Lock()

    def stream(self, messages, max_new_tokens, temperature, adapter, cancel=None, seed=None):
        with self.guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            for piece in ["가", "나", "다"]:
                if cancel is not None and cancel.is_set():
                    self.cancelled = True
                    return
                yield piece
                time.sleep(0.3)
        finally:
            with self.guard:
                self.active -= 1


def _disconnect_then_retry(gen, spec: str, **client_kw: Any) -> tuple[Client, Client, int]:
    async def main() -> tuple[Client, Client, int]:
        app = create_app(settings=make_settings(wait_s=1.0), generator=gen)
        async with app.router.lifespan_context(app):
            first = Client(**client_kw)
            await first.call(app, spec)
            second = Client()
            await second.call(app, spec)
            await asyncio.sleep(0.1)
            # 끊김 감시 같은 작업이 남았는지 봄
            left = len(asyncio.all_tasks()) - 1
        return first, second, left

    return asyncio.run(main())


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
def test_slot_returns_when_response_start_fails(spec: str):
    gen = FakeChatGenerator()
    first, second, left = _disconnect_then_retry(gen, spec, fail_on="http.response.start")
    assert first.status() is None
    assert second.status() == 200
    assert left == 0


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
def test_slot_returns_when_body_send_fails(spec: str):
    gen = SlowGen()
    _, second, left = _disconnect_then_retry(gen, spec, fail_on="http.response.body")
    assert second.status() == 200
    assert gen.max_active == 1
    assert gen.active == 0
    assert left == 0


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
def test_slot_returns_when_client_leaves_mid_stream(spec: str):
    gen = SlowGen()
    _, second, left = _disconnect_then_retry(gen, spec, leave_after_first=True)
    assert second.status() == 200
    assert gen.cancelled is True
    assert gen.max_active == 1
    assert gen.active == 0
    assert left == 0
