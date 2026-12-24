import threading
import time
from typing import Any

from fastapi.testclient import TestClient

from app.generate import FakeChatGenerator
from app.main import create_app
from tests.conftest import make_client, make_settings


def _chat_payload(**overrides: Any) -> dict[str, Any]:
    body = {
        "messages": [{"role": "user", "content": "VPN이 안 됨"}],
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
    assert response.json()["adapter"] is True


def test_health_adapter_missing():
    gen = FakeChatGenerator(has_adapter=False)
    with make_client(gen) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["adapter"] is False


def test_chat_completion_adapter_on():
    gen = FakeChatGenerator()
    with make_client(gen) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload())
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "adapter-on"
    assert gen.last_adapter is True


def test_chat_completion_adapter_off():
    gen = FakeChatGenerator()
    with make_client(gen) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload(adapter=False))
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "adapter-off"


def test_chat_stream():
    with make_client() as client:
        with client.stream("POST", "/v1/chat/completions", json=_chat_payload(stream=True)) as response:
            assert response.status_code == 200
            assert "text/event-stream" in response.headers.get("content-type", "")
            text = "".join(response.iter_text())
    assert "안" in text
    assert "[DONE]" in text


def test_invalid_input():
    with make_client() as client:
        response = client.post("/v1/chat/completions", json={"messages": []})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request"


def test_invalid_role():
    with make_client() as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "tool", "content": "x"}]},
        )
    assert response.status_code == 400


def test_timeout_status():
    gen = FakeChatGenerator(fail="timeout")
    with make_client(gen) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload())
    assert response.status_code == 504
    assert "timeout" not in response.text.lower() or response.json()["error"]["type"] == "timeout"


def test_internal_error_hides_detail():
    gen = FakeChatGenerator(fail="error")
    with make_client(gen) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload())
    assert response.status_code == 500
    assert "가짜 생성 실패" not in response.text
    assert "Traceback" not in response.text


def test_stream_mid_error():
    gen = FakeChatGenerator(fail="midstream")
    with make_client(gen) as client:
        with client.stream("POST", "/v1/chat/completions", json=_chat_payload(stream=True)) as response:
            text = "".join(response.iter_text())
    assert "stream_error" in text
    assert "스트림 중간 끊김" not in text
    assert '"finish_reason": "stop"' not in text
    assert "[DONE]" not in text


def test_compare_adapter():
    with make_client() as client:
        response = client.post(
            "/v1/adapter/compare",
            json={"messages": [{"role": "user", "content": "VPN이 안 됨"}]},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["adapter_on"] == "adapter-on"
    assert data["adapter_off"] == "adapter-off"


def test_compare_second_generate_not_cancelled():
    class CancelAware(FakeChatGenerator):
        def generate(self, messages, max_new_tokens, temperature, adapter, cancel=None, seed=None):
            if cancel is not None and cancel.is_set():
                self.cancelled = True
                return ""
            return super().generate(messages, max_new_tokens, temperature, adapter, cancel, seed)

    gen = CancelAware()
    with make_client(gen) as client:
        response = client.post(
            "/v1/adapter/compare",
            json={"messages": [{"role": "user", "content": "VPN이 안 됨"}]},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["adapter_on"] == "adapter-on"
    assert data["adapter_off"] == "adapter-off"
    assert gen.calls == 2
    assert gen.cancelled is False


def test_concurrent_429():
    started = threading.Event()
    release = threading.Event()

    class SlowGen(FakeChatGenerator):
        def generate(self, messages, max_new_tokens, temperature, adapter, cancel=None, seed=None):
            started.set()
            release.wait(timeout=2)
            return super().generate(messages, max_new_tokens, temperature, adapter, cancel, seed)

    settings = make_settings(wait_s=0.1)
    app = create_app(settings=settings, generator=SlowGen())
    with TestClient(app) as client:
        results: list[int] = []

        def first() -> None:
            r = client.post("/v1/chat/completions", json=_chat_payload())
            results.append(r.status_code)

        t = threading.Thread(target=first)
        t.start()
        assert started.wait(timeout=2)
        second = client.post("/v1/chat/completions", json=_chat_payload())
        release.set()
        t.join(timeout=2)
    assert second.status_code == 429
    assert 200 in results


def test_prompt_not_in_error(prompt: str):
    with make_client() as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": prompt}], "max_tokens": 0},
        )
    assert response.status_code == 400
    assert prompt not in response.text


def test_finish_reason_length():
    with make_client() as client:
        response = client.post("/v1/chat/completions", json=_chat_payload(max_tokens=1))
    assert response.status_code == 200
    assert response.json()["choices"][0]["finish_reason"] == "length"
    assert response.json()["choices"][0]["message"]["content"] == "a"


def test_stream_finish_reason_length():
    with make_client() as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json=_chat_payload(stream=True, max_tokens=1),
        ) as response:
            text = "".join(response.iter_text())
    assert '"finish_reason": "length"' in text
    assert "[DONE]" in text


def test_seed_is_used():
    gen = FakeChatGenerator()
    with make_client(gen) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload(seed=123))
    assert response.status_code == 200
    assert gen.last_seed == 123


def test_prompt_too_long():
    settings = make_settings(max_prompt_chars=8)
    with make_client(settings=settings) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "123456789"}], "temperature": 0},
        )
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request"


def test_compare_without_adapter():
    gen = FakeChatGenerator(has_adapter=False)
    with make_client(gen) as client:
        response = client.post(
            "/v1/adapter/compare",
            json={"messages": [{"role": "user", "content": "VPN이 안 됨"}]},
        )
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "adapter_missing"


def test_compare_stops_when_cancelled():
    class CancelAfterFirst(FakeChatGenerator):
        def generate(self, messages, max_new_tokens, temperature, adapter, cancel=None, seed=None):
            text = super().generate(messages, max_new_tokens, temperature, adapter, cancel, seed)
            if self.calls == 1 and cancel is not None:
                cancel.set()
            return text

    gen = CancelAfterFirst()
    with make_client(gen) as client:
        response = client.post(
            "/v1/adapter/compare",
            json={"messages": [{"role": "user", "content": "VPN이 안 됨"}]},
        )
    assert response.status_code == 499
    assert gen.calls == 1


def test_missing_adapter_dir():
    from app.loader import check_adapter_dir

    try:
        check_adapter_dir("no_such_adapter_dir")
        raised = False
    except FileNotFoundError as exc:
        raised = True
        assert "어댑터 폴더가 없음" in str(exc)
    assert raised is True
