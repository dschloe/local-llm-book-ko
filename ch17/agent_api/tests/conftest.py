import inspect
import json
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings

SERVICE_DIR = Path(__file__).resolve().parent.parent
NOTICE_PATH = SERVICE_DIR / "data" / "allowed" / "notice.txt"
POLICY_PATH = SERVICE_DIR / "data" / "allowed" / "policy.txt"

_BOX: dict[str, Any] = {"handler": None}
_SHARED: dict[str, Any] = {"cm": None, "client": None, "base": None, "list_tools": None}


def make_settings(**overrides: Any) -> Settings:
    values = dict(
        base_url="http://upstream.test/v1",
        model="gemma4:e4b-it-qat",
        timeout_s=2.0,
        retry_count=1,
        max_concurrency=4,
        keep_alive="5m",
        default_temperature=0.0,
        default_seed=42,
        max_model_calls=6,
        max_tool_calls=6,
        max_run_s=20.0,
        max_tokens=512,
        mcp_timeout_s=5.0,
        max_write_chars=200,
        approval_ttl_s=30.0,
        approval_max_items=16,
        trace_max_runs=16,
        trace_ttl_s=60.0,
        service_dir=SERVICE_DIR,
        allow_dir=SERVICE_DIR / "data" / "allowed",
        mcp_server_path=SERVICE_DIR / "app" / "mcp_server.py",
        mcp_command=None,
        mcp_args=(),
    )
    values.update(overrides)
    return Settings(**values)


def completion_body(content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
        message["content"] = content or ""
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "gemma4:e4b-it-qat",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
    }


def tool_call(name: str, arguments: dict[str, Any], call_id: str = "call-1") -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


def final_json(answer: str, tools: list[str] | None = None, evidence: list[str] | None = None) -> str:
    return json.dumps(
        {
            "answer": answer,
            "tools_used": tools or ["model-said"],
            "evidence": evidence or ["model-evidence"],
        },
        ensure_ascii=False,
    )


def default_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/models"):
        return httpx.Response(200, json={"object": "list", "data": []})
    payload = json.loads(request.content.decode("utf-8"))
    messages = payload.get("messages") or []
    last = messages[-1] if messages else {}
    if last.get("role") == "tool":
        return httpx.Response(200, json=completion_body(final_json("남은 연차는 7일임")))
    user = ""
    for msg in messages:
        if msg.get("role") == "user":
            user = msg.get("content") or ""
    if "공지" in user or "적어" in user:
        return httpx.Response(
            200,
            json=completion_body(
                "",
                [tool_call("append_notice", {"filename": "notice.txt", "text": "내일 휴무"})],
            ),
        )
    if "연차" in user and "규정" in user:
        return httpx.Response(
            200,
            json=completion_body(
                "",
                [
                    tool_call("get_leave_balance", {"employee_id": "E102"}, "call-1"),
                    tool_call("read_policy_file", {"filename": "leave.txt"}, "call-2"),
                ],
            ),
        )
    if "파일" in user:
        return httpx.Response(
            200,
            json=completion_body("", [tool_call("read_policy_file", {"filename": "leave.txt"})]),
        )
    if "연차" in user:
        return httpx.Response(
            200,
            json=completion_body("", [tool_call("get_leave_balance", {"employee_id": "E102"})]),
        )
    return httpx.Response(200, json=completion_body(final_json("도구 없이 답함")))


async def _dispatch(request: httpx.Request) -> httpx.Response:
    # 시험마다 가짜 업스트림만 바꿈
    handler = _BOX["handler"] or default_handler
    result = handler(request)
    if inspect.isawaitable(result):
        return await result
    return result


def _needs_dedicated(settings: Settings | None, dedicated: bool, transport: Any) -> bool:
    if dedicated or transport is not None:
        return True
    if settings is None:
        return False
    base = make_settings()
    return (
        settings.mcp_command != base.mcp_command
        or settings.mcp_args != base.mcp_args
        or settings.max_concurrency != base.max_concurrency
    )


def _apply_settings(app: Any, settings: Settings) -> None:
    app.state.settings = settings
    app.state.runner.settings = settings
    app.state.mcp.settings = settings
    app.state.client.settings = settings
    app.state.runner.approvals.ttl_s = max(0.05, settings.approval_ttl_s)


def _restore_mcp_list(app: Any) -> None:
    mcp = app.state.mcp
    original = _SHARED.get("list_tools")
    if mcp._client is not None and original is not None:
        mcp._client.list_tools = original


def _ensure_shared() -> TestClient:
    if _SHARED["client"] is None:
        base = make_settings()
        _BOX["handler"] = default_handler
        app = create_app(settings=base, transport=httpx.MockTransport(_dispatch))
        cm = TestClient(app)
        client = cm.__enter__()
        _SHARED["cm"] = cm
        _SHARED["client"] = client
        _SHARED["base"] = base
        mcp_client = client.app.state.mcp._client
        _SHARED["list_tools"] = None if mcp_client is None else mcp_client.list_tools
    return _SHARED["client"]


class _SharedClient:
    def __init__(
        self,
        handler: Callable[[httpx.Request], httpx.Response] | None,
        settings: Settings | None,
    ) -> None:
        self.handler = handler
        self.settings = settings

    def __enter__(self) -> TestClient:
        client = _ensure_shared()
        _BOX["handler"] = self.handler or default_handler
        _apply_settings(client.app, self.settings or _SHARED["base"])
        return client

    def __exit__(self, *exc: Any) -> bool:
        client = _SHARED["client"]
        _BOX["handler"] = default_handler
        if client is not None:
            _apply_settings(client.app, _SHARED["base"])
            _restore_mcp_list(client.app)
        return False


@pytest.fixture
def notice_backup():
    original = NOTICE_PATH.read_text(encoding="utf-8")
    yield NOTICE_PATH
    NOTICE_PATH.write_text(original, encoding="utf-8")


@pytest.fixture
def policy_backup():
    original = POLICY_PATH.read_text(encoding="utf-8")
    yield POLICY_PATH
    POLICY_PATH.write_text(original, encoding="utf-8")


def make_client(
    handler: Callable[[httpx.Request], httpx.Response] | None = None,
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    dedicated: bool = False,
) -> Any:
    if _needs_dedicated(settings, dedicated, transport):
        settings = settings or make_settings()
        if transport is None:
            chosen = handler or default_handler
            transport = httpx.MockTransport(chosen)
        app = create_app(settings=settings, transport=transport)
        return TestClient(app)
    return _SharedClient(handler, settings)


def pytest_sessionfinish() -> None:
    cm = _SHARED.get("cm")
    if cm is not None:
        cm.__exit__(None, None, None)
        _SHARED["cm"] = None
        _SHARED["client"] = None
