import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from tests.conftest import (
    NOTICE_PATH,
    POLICY_PATH,
    SERVICE_DIR,
    completion_body,
    default_handler,
    final_json,
    make_client,
    make_settings,
    tool_call,
)


def _run(client, question: str):
    return client.post("/v1/agent/run", json={"question": question})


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


def test_direct_answer():
    with make_client() as client:
        response = _run(client, "안녕")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed"
    assert data["answer"] == "도구 없이 답함"
    assert data["tools_used"] == []


def test_one_read_tool():
    with make_client() as client:
        response = _run(client, "사번 E102 연차")
        data = response.json()
        trace = client.get(f"/v1/agent/trace/{data['run_id']}").json()
    assert response.status_code == 200
    assert data["status"] == "completed"
    assert data["tools_used"] == ["get_leave_balance"]
    assert "model-said" not in data["tools_used"]
    kinds = [step["kind"] for step in trace["steps"]]
    assert "model" in kinds and "tool" in kinds
    assert all("arguments" not in step for step in trace["steps"])
    assert all("payload" not in step for step in trace["steps"])


def test_two_read_tools():
    with make_client() as client:
        response = _run(client, "연차와 규정 파일을 같이 알려 줘")
    data = response.json()
    assert response.status_code == 200
    assert data["tools_used"] == ["get_leave_balance", "read_policy_file"]


def test_unknown_tool():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        last = (payload.get("messages") or [{}])[-1]
        if last.get("role") == "tool":
            assert "허용하지 않은 도구" in (last.get("content") or "")
            return httpx.Response(200, json=completion_body(final_json("모르는 도구를 막음")))
        return httpx.Response(
            200,
            json=completion_body("", [tool_call("drop_table", {"name": "x"})]),
        )

    with make_client(handler) as client:
        response = _run(client, "표 삭제")
    data = response.json()
    assert response.status_code == 200
    assert data["tools_used"] == []
    assert data["answer"] == "모르는 도구를 막음"


def test_bad_arguments():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        last = (payload.get("messages") or [{}])[-1]
        if last.get("role") == "tool":
            return httpx.Response(200, json=completion_body(final_json("인자 오류를 전달함")))
        return httpx.Response(
            200,
            json=completion_body("", [tool_call("get_leave_balance", {"employee_id": ""})]),
        )

    with make_client(handler) as client:
        response = _run(client, "연차")
    data = response.json()
    assert response.status_code == 200
    assert data["tools_used"] == ["get_leave_balance"]


def test_tool_error():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        last = (payload.get("messages") or [{}])[-1]
        if last.get("role") == "tool":
            assert "찾지 못함" in (last.get("content") or "")
            return httpx.Response(200, json=completion_body(final_json("사번이 없음")))
        return httpx.Response(
            200,
            json=completion_body("", [tool_call("get_leave_balance", {"employee_id": "E999"})]),
        )

    with make_client(handler) as client:
        response = _run(client, "연차")
    assert response.status_code == 200
    assert response.json()["answer"] == "사번이 없음"


def test_model_call_limit():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        n = sum(1 for msg in payload.get("messages") or [] if msg.get("role") == "tool")
        return httpx.Response(
            200,
            json=completion_body(
                "",
                [tool_call("get_leave_balance", {"employee_id": f"E{n}"}, f"call-{n}")],
            ),
        )

    settings = make_settings(max_model_calls=2, max_tool_calls=10)
    with make_client(handler, settings) as client:
        response = _run(client, "연차")
    data = response.json()
    assert data["status"] == "stopped"
    assert data["stop_reason"] == "모델 호출 수 상한에 도달함"


def test_tool_call_limit():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        n = sum(1 for msg in payload.get("messages") or [] if msg.get("role") == "tool")
        return httpx.Response(
            200,
            json=completion_body(
                "",
                [tool_call("get_leave_balance", {"employee_id": f"E{n}"}, f"call-{n}")],
            ),
        )

    settings = make_settings(max_model_calls=10, max_tool_calls=2)
    with make_client(handler, settings) as client:
        response = _run(client, "연차")
    data = response.json()
    assert data["status"] == "stopped"
    assert data["stop_reason"] == "도구 호출 수 상한에 도달함"


def test_total_time_limit():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        time.sleep(0.2)
        return httpx.Response(
            200,
            json=completion_body("", [tool_call("get_leave_balance", {"employee_id": "E102"})]),
        )

    settings = make_settings(max_run_s=0.05, timeout_s=2.0)
    with make_client(handler, settings) as client:
        response = _run(client, "연차")
    data = response.json()
    assert data["status"] == "stopped"
    assert data["stop_reason"] == "전체 시간 상한에 도달함"


def test_repeat_same_call():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(
            200,
            json=completion_body("", [tool_call("get_leave_balance", {"employee_id": "E102"})]),
        )

    with make_client(handler) as client:
        response = _run(client, "연차")
    data = response.json()
    assert data["status"] == "stopped"
    assert data["stop_reason"] == "같은 도구를 같은 인자로 반복함"


def test_write_not_executed_before_approval(notice_backup):
    before = NOTICE_PATH.read_text(encoding="utf-8")
    with make_client() as client:
        response = _run(client, "공지에 적어 줘")
    data = response.json()
    after = NOTICE_PATH.read_text(encoding="utf-8")
    assert data["status"] == "pending_approval"
    assert data["approval_id"]
    assert len(data["approval_id"]) >= 16
    assert after == before
    assert "내일 휴무" not in after


def test_approve_and_reject(notice_backup):
    with make_client() as client:
        pending = _run(client, "공지에 적어 줘").json()
        rejected = client.post(
            "/v1/agent/approve",
            json={"approval_id": pending["approval_id"], "decision": "reject"},
        )
        after_reject = NOTICE_PATH.read_text(encoding="utf-8")
        pending2 = _run(client, "공지에 적어 줘").json()
        approved = client.post(
            "/v1/agent/approve",
            json={"approval_id": pending2["approval_id"], "decision": "approve"},
        )
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"
    assert "내일 휴무" not in after_reject
    assert approved.status_code == 200
    assert approved.json()["status"] == "completed"
    assert "append_notice" in approved.json()["tools_used"]
    assert "내일 휴무" in NOTICE_PATH.read_text(encoding="utf-8")


def test_approval_reuse_and_expire(notice_backup):
    settings = make_settings(approval_ttl_s=0.08)
    with make_client(settings=settings) as client:
        pending = _run(client, "공지에 적어 줘").json()
        first = client.post(
            "/v1/agent/approve",
            json={"approval_id": pending["approval_id"], "decision": "approve"},
        )
        second = client.post(
            "/v1/agent/approve",
            json={"approval_id": pending["approval_id"], "decision": "approve"},
        )
        pending2 = _run(client, "공지에 적어 줘").json()
        time.sleep(0.08)
        expired = client.post(
            "/v1/agent/approve",
            json={"approval_id": pending2["approval_id"], "decision": "approve"},
        )
    assert first.status_code == 200
    assert second.status_code == 409
    assert expired.status_code == 410


def test_concurrent_approve(notice_backup):
    before = NOTICE_PATH.read_text(encoding="utf-8")
    with make_client() as client:
        pending = _run(client, "공지에 적어 줘").json()
        results: list[Any] = []

        def worker():
            results.append(
                client.post(
                    "/v1/agent/approve",
                    json={"approval_id": pending["approval_id"], "decision": "approve"},
                )
            )

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    codes = sorted(item.status_code for item in results)
    assert codes == [200, 409]
    text = NOTICE_PATH.read_text(encoding="utf-8")
    assert text.count("내일 휴무") == before.count("내일 휴무") + 1


def test_approve_ignores_body_arguments(notice_backup):
    with make_client() as client:
        pending = _run(client, "공지에 적어 줘").json()
        response = client.post(
            "/v1/agent/approve",
            json={
                "approval_id": pending["approval_id"],
                "decision": "approve",
                "arguments": {"filename": "notice.txt", "text": "다른 문장"},
                "filename": "policy.txt",
                "text": "다른 문장",
            },
        )
    text = NOTICE_PATH.read_text(encoding="utf-8")
    assert response.status_code == 200
    assert "내일 휴무" in text
    assert "다른 문장" not in text


def test_schema_retry_then_error():
    state = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        state["n"] += 1
        return httpx.Response(200, json=completion_body("형식이 아닌 답"))

    with make_client(handler) as client:
        response = _run(client, "안녕")
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "schema_error"
    assert state["n"] == 2


def test_run_upstream_down():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    with make_client(handler) as client:
        response = _run(client, "안녕")
    assert response.status_code == 503
    assert "down" not in response.text


def test_path_rules_block_bad_name():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        last = (payload.get("messages") or [{}])[-1]
        if last.get("role") == "tool":
            assert "오류:" in (last.get("content") or "")
            return httpx.Response(200, json=completion_body(final_json("경로를 막음")))
        return httpx.Response(
            200,
            json=completion_body("", [tool_call("read_policy_file", {"filename": "leave.txt:ads"})]),
        )

    with make_client(handler) as client:
        response = _run(client, "파일")
    data = response.json()
    assert response.status_code == 200
    assert data["answer"] == "경로를 막음"


def test_concurrent_runs():
    with make_client() as client:
        results: list[Any] = []

        def worker():
            results.append(_run(client, "사번 E102 연차"))

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert len(results) == 2
    assert all(item.status_code == 200 for item in results)
    assert all(item.json()["tools_used"] == ["get_leave_balance"] for item in results)


def test_upstream_timeout():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        raise httpx.ReadTimeout("slow", request=request)

    with make_client(handler) as client:
        response = _run(client, "안녕")
    assert response.status_code == 504
    assert "slow" not in response.text


def test_upstream_not_json():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(200, content=b"not-json", headers={"content-type": "text/plain"})

    with make_client(handler) as client:
        response = _run(client, "안녕")
    assert response.status_code == 502


def test_invalid_input():
    with make_client() as client:
        response = client.post("/v1/agent/run", json={"question": ""})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request"


def test_mcp_dead():
    settings = make_settings(mcp_command=sys.executable, mcp_args=("-c", "raise SystemExit(1)"))
    with make_client(settings=settings) as client:
        health = client.get("/health")
        response = _run(client, "연차")
    assert health.status_code == 503
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "mcp_unavailable"


def _mcp_pids() -> set[str]:
    script = (
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { "
        "if ($_.CommandLine -and $_.CommandLine.Contains('mcp_server.py')) "
        "{ $_.ProcessId } }"
    )
    out = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", script],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    pids = set()
    for line in out.splitlines():
        token = line.strip()
        if token.isdigit():
            pids.add(token)
    return pids


def test_shutdown_leaves_no_child():
    before = _mcp_pids()
    with make_client(dedicated=True) as client:
        assert client.get("/health").status_code == 200
        during = _mcp_pids()
    deadline = time.time() + 2
    after = _mcp_pids()
    while time.time() < deadline and (after - before):
        time.sleep(0.05)
        after = _mcp_pids()
    leftover = after - before
    assert leftover == set()
    assert during - before


def test_pending_shows_stored_write_args(notice_backup):
    with make_client() as client:
        data = _run(client, "공지에 적어 줘").json()
    assert data["status"] == "pending_approval"
    assert data["tool_name"] == "append_notice"
    args = data["arguments"]
    assert args["filename"] == "notice.txt"
    assert args["text"] == "내일 휴무"
    assert data["answer"] is None


def test_long_write_is_rejected_not_truncated(notice_backup):
    long_text = "가" * 500

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        last = (payload.get("messages") or [{}])[-1]
        if last.get("role") == "tool":
            assert "길이" in (last.get("content") or "")
            return httpx.Response(200, json=completion_body(final_json("긴 쓰기를 거절함")))
        return httpx.Response(
            200,
            json=completion_body(
                "",
                [tool_call("append_notice", {"filename": "notice.txt", "text": long_text})],
            ),
        )

    before = NOTICE_PATH.read_text(encoding="utf-8")
    with make_client(handler) as client:
        response = _run(client, "공지에 긴 글을 적어 줘")
    data = response.json()
    assert data["status"] != "pending_approval"
    assert NOTICE_PATH.read_text(encoding="utf-8") == before
    assert long_text not in NOTICE_PATH.read_text(encoding="utf-8")


def test_write_blocks_policy_file(policy_backup, notice_backup):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        last = (payload.get("messages") or [{}])[-1]
        if last.get("role") == "tool":
            return httpx.Response(200, json=completion_body(final_json("규정 파일 쓰기를 막음")))
        return httpx.Response(
            200,
            json=completion_body(
                "",
                [tool_call("append_notice", {"filename": "policy.txt", "text": "USB 허용"})],
            ),
        )

    before = POLICY_PATH.read_text(encoding="utf-8")
    with make_client(handler) as client:
        pending = _run(client, "규정을 바꿔 줘").json()
        if pending.get("status") == "pending_approval":
            client.post(
                "/v1/agent/approve",
                json={"approval_id": pending["approval_id"], "decision": "approve"},
            )
    after = POLICY_PATH.read_text(encoding="utf-8")
    assert pending.get("status") != "pending_approval"
    assert after == before
    assert "USB 허용" not in after


def test_mcp_server_rejects_policy_write(policy_backup):
    import asyncio

    from mcp import Client, StdioServerParameters

    before = POLICY_PATH.read_text(encoding="utf-8")

    async def _call():
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(SERVICE_DIR / "app" / "mcp_server.py")],
            cwd=str(SERVICE_DIR),
        )
        async with Client(params) as client:
            result = await client.call_tool(
                "append_notice",
                {"filename": "policy.txt", "text": "USB 허용"},
            )
            texts = [getattr(block, "text", "") for block in result.content]
            return "\n".join(texts)

    body = asyncio.run(_call())
    after = POLICY_PATH.read_text(encoding="utf-8")
    assert after == before
    assert "USB 허용" not in after
    assert "오류" in body or "허용" in body


def test_write_completed_when_model_dies_after_approve(notice_backup):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        last = (payload.get("messages") or [{}])[-1]
        if last.get("role") == "tool":
            raise httpx.ConnectError("model-down", request=request)
        return httpx.Response(
            200,
            json=completion_body(
                "",
                [tool_call("append_notice", {"filename": "notice.txt", "text": "내일 휴무"})],
            ),
        )

    settings = make_settings(retry_count=0)
    with make_client(handler, settings) as client:
        pending = _run(client, "공지에 적어 줘").json()
        approved = client.post(
            "/v1/agent/approve",
            json={"approval_id": pending["approval_id"], "decision": "approve"},
        )
    data = approved.json()
    text = NOTICE_PATH.read_text(encoding="utf-8")
    assert "내일 휴무" in text
    assert approved.status_code == 200
    assert data["status"] == "write_completed"
    assert data["tool_result"]
    assert "append_notice" in data["tools_used"]


def test_needs_check_when_mcp_dies_during_write(notice_backup):
    settings = make_settings(
        mcp_command=sys.executable,
        mcp_args=(str(SERVICE_DIR / "tests" / "die_on_write_mcp.py"),),
    )
    with make_client(settings=settings) as client:
        pending = _run(client, "공지에 적어 줘").json()
        approved = client.post(
            "/v1/agent/approve",
            json={"approval_id": pending["approval_id"], "decision": "approve"},
        )
    data = approved.json()
    assert approved.status_code == 200
    assert data["status"] == "needs_check"


def test_write_and_read_keep_original_tool_ids(notice_backup):
    seen = {"ids": []}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        messages = payload.get("messages") or []
        tool_msgs = [msg for msg in messages if msg.get("role") == "tool"]
        if tool_msgs:
            seen["ids"] = [msg.get("tool_call_id") for msg in tool_msgs]
            seen["contents"] = [msg.get("content") or "" for msg in tool_msgs]
            assistant = [msg for msg in messages if msg.get("role") == "assistant" and msg.get("tool_calls")]
            call_ids = [item.get("id") for item in (assistant[-1].get("tool_calls") or [])]
            assert set(seen["ids"]) == set(call_ids)
            assert len(seen["ids"]) == len(call_ids)
            return httpx.Response(200, json=completion_body(final_json("승인 뒤 답")))
        return httpx.Response(
            200,
            json=completion_body(
                "",
                [
                    tool_call("append_notice", {"filename": "notice.txt", "text": "내일 휴무"}, "c0"),
                    tool_call("get_leave_balance", {"employee_id": "E102"}, "c1"),
                ],
            ),
        )

    with make_client(handler) as client:
        pending = _run(client, "공지와 연차").json()
        approved = client.post(
            "/v1/agent/approve",
            json={"approval_id": pending["approval_id"], "decision": "approve"},
        )
    assert pending["status"] == "pending_approval"
    assert approved.status_code == 200
    assert "c0" in seen["ids"]
    assert "c1" in seen["ids"]
    assert "approved-write" not in seen["ids"]
    assert any("실행하지 않음" in text for text in seen["contents"])


def test_slow_model_call_respects_run_limit():
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        import asyncio

        await asyncio.sleep(1.2)
        return httpx.Response(200, json=completion_body(final_json("느린 답")))

    settings = make_settings(max_run_s=0.25, timeout_s=10.0)
    with make_client(handler, settings) as client:
        started = time.monotonic()
        response = _run(client, "안녕")
        elapsed = time.monotonic() - started
    data = response.json()
    assert elapsed < 1.0
    assert data["status"] == "stopped"
    assert data["stop_reason"] == "전체 시간 상한에 도달함"


def test_hung_mcp_tool_times_out():
    overrides = dict(
        mcp_command=sys.executable,
        mcp_args=(str(SERVICE_DIR / "tests" / "hang_mcp.py"),),
        timeout_s=8.0,
    )
    fields = getattr(make_settings(), "__dataclass_fields__", {})
    if "mcp_timeout_s" in fields:
        overrides["mcp_timeout_s"] = 0.3
    settings = make_settings(**overrides)
    started = time.monotonic()
    with make_client(settings=settings) as client:
        response = _run(client, "사번 E102 연차")
    elapsed = time.monotonic() - started
    assert elapsed < 8
    assert response.status_code in {200, 503, 504}
    if response.status_code == 200:
        assert response.json()["status"] in {"stopped", "needs_check"}
    else:
        assert response.json()["error"]["type"] in {"mcp_unavailable", "timeout"}


def test_health_detects_killed_mcp():
    before = _mcp_pids()
    with make_client(dedicated=True) as client:
        assert client.get("/health").status_code == 200
        during = _mcp_pids() - before
        for pid in during:
            subprocess.run(["taskkill", "/F", "/PID", pid], check=False, capture_output=True)
        time.sleep(0.15)
        health = client.get("/health")
    assert health.status_code == 503


def test_trace_has_no_payload_setting():
    from app.settings import Settings, load_settings

    assert not hasattr(Settings, "trace_store_payload") or "trace_store_payload" not in Settings.__dataclass_fields__
    loaded = load_settings(env_file=None)
    assert not hasattr(loaded, "trace_store_payload")
    with make_client() as client:
        data = _run(client, "사번 E102 연차").json()
        trace = client.get(f"/v1/agent/trace/{data['run_id']}").json()
    assert all("payload" not in step for step in trace["steps"])


def test_evidence_comes_from_tool_results():
    with make_client() as client:
        data = _run(client, "사번 E102 연차").json()
    assert data["status"] == "completed"
    assert "model-evidence" not in data["evidence"]
    assert any("남은 연차" in item or "7일" in item for item in data["evidence"])


def test_approve_uses_concurrency_limit(notice_backup):
    import asyncio

    from httpx import ASGITransport, AsyncClient

    from app.main import create_app

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        last = (payload.get("messages") or [{}])[-1]
        if last.get("role") == "tool":
            await asyncio.sleep(0.35)
            return httpx.Response(200, json=completion_body(final_json("승인 완료")))
        user = ""
        for msg in payload.get("messages") or []:
            if msg.get("role") == "user":
                user = msg.get("content") or ""
        text = "하나" if "1" in user else "둘"
        return httpx.Response(
            200,
            json=completion_body(
                "",
                [tool_call("append_notice", {"filename": "notice.txt", "text": text})],
            ),
        )

    async def _run_both() -> list[int]:
        settings = make_settings(max_concurrency=1, timeout_s=0.3)
        app = create_app(settings=settings, transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                first = (await client.post("/v1/agent/run", json={"question": "공지1"})).json()
                second = (await client.post("/v1/agent/run", json={"question": "공지2"})).json()
                responses = await asyncio.gather(
                    client.post(
                        "/v1/agent/approve",
                        json={"approval_id": first["approval_id"], "decision": "approve"},
                    ),
                    client.post(
                        "/v1/agent/approve",
                        json={"approval_id": second["approval_id"], "decision": "approve"},
                    ),
                )
                return [item.status_code for item in responses]

    codes = asyncio.run(_run_both())
    assert 429 in codes


def test_used_approval_drops_conversation(notice_backup):
    settings = make_settings(approval_ttl_s=30.0)
    with make_client(settings=settings) as client:
        pending = _run(client, "공지에 적어 줘").json()
        store = client.app.state.runner.approvals
        item = store.get(pending["approval_id"])
        assert item is not None
        assert item.messages
        client.post(
            "/v1/agent/approve",
            json={"approval_id": pending["approval_id"], "decision": "approve"},
        )
        used = store.get(pending["approval_id"])
    assert used is not None
    assert used.messages == []


def test_model_request_limits_tokens_and_thinking():
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        captured.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=completion_body(final_json("도구 없이 답함")))

    with make_client(handler) as client:
        response = _run(client, "안녕")
    assert response.status_code == 200
    assert "max_tokens" in captured
    assert captured["max_tokens"] > 0
    assert captured.get("reasoning_effort") == "none"


def test_write_failed_when_write_errors_then_model_dies(notice_backup):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        last = (payload.get("messages") or [{}])[-1]
        if last.get("role") == "tool":
            raise httpx.ConnectError("model-down", request=request)
        return httpx.Response(
            200,
            json=completion_body(
                "",
                [tool_call("append_notice", {"filename": "notice.txt", "text": "내일 휴무"})],
            ),
        )

    before = NOTICE_PATH.read_text(encoding="utf-8")
    settings = make_settings(
        retry_count=0,
        mcp_command=sys.executable,
        mcp_args=(str(SERVICE_DIR / "tests" / "fail_write_mcp.py"),),
    )
    with make_client(handler, settings) as client:
        pending = _run(client, "공지에 적어 줘").json()
        approved = client.post(
            "/v1/agent/approve",
            json={"approval_id": pending["approval_id"], "decision": "approve"},
        )
    data = approved.json()
    after = NOTICE_PATH.read_text(encoding="utf-8")
    assert approved.status_code == 200
    assert after == before
    assert data["status"] == "write_failed"
    assert "디스크가 가득 참" in (data.get("tool_result") or "")
    assert "append_notice" not in data["tools_used"]


def test_write_completed_when_model_hangs_after_approve(notice_backup):
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        last = (payload.get("messages") or [{}])[-1]
        if last.get("role") == "tool":
            import asyncio

            await asyncio.sleep(0.8)
            return httpx.Response(200, json=completion_body(final_json("느린 승인 뒤 답")))
        return httpx.Response(
            200,
            json=completion_body(
                "",
                [tool_call("append_notice", {"filename": "notice.txt", "text": "내일 휴무"})],
            ),
        )

    settings = make_settings(max_run_s=0.2, timeout_s=5.0)
    with make_client(handler, settings) as client:
        pending = _run(client, "공지에 적어 줘").json()
        approved = client.post(
            "/v1/agent/approve",
            json={"approval_id": pending["approval_id"], "decision": "approve"},
        )
    data = approved.json()
    assert "내일 휴무" in NOTICE_PATH.read_text(encoding="utf-8")
    assert approved.status_code == 200
    assert data["status"] == "write_completed"
    assert data["tool_result"]
    assert "append_notice" in data["tools_used"]


def test_write_completed_when_model_limit_after_approve(notice_backup):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        last = (payload.get("messages") or [{}])[-1]
        n = sum(1 for msg in payload.get("messages") or [] if msg.get("role") == "tool")
        if last.get("role") == "tool":
            return httpx.Response(
                200,
                json=completion_body(
                    "",
                    [tool_call("get_leave_balance", {"employee_id": f"E{n}"}, f"call-{n}")],
                ),
            )
        return httpx.Response(
            200,
            json=completion_body(
                "",
                [tool_call("append_notice", {"filename": "notice.txt", "text": "내일 휴무"})],
            ),
        )

    settings = make_settings(max_model_calls=1, max_tool_calls=10)
    with make_client(handler, settings) as client:
        pending = _run(client, "공지에 적어 줘").json()
        approved = client.post(
            "/v1/agent/approve",
            json={"approval_id": pending["approval_id"], "decision": "approve"},
        )
    data = approved.json()
    assert "내일 휴무" in NOTICE_PATH.read_text(encoding="utf-8")
    assert approved.status_code == 200
    assert data["status"] == "write_completed"
    assert data["tool_result"]


def test_write_completed_when_repeat_after_approve(notice_backup):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        last = (payload.get("messages") or [{}])[-1]
        if last.get("role") == "tool":
            return httpx.Response(
                200,
                json=completion_body(
                    "",
                    [tool_call("get_leave_balance", {"employee_id": "E102"})],
                ),
            )
        return httpx.Response(
            200,
            json=completion_body(
                "",
                [tool_call("append_notice", {"filename": "notice.txt", "text": "내일 휴무"})],
            ),
        )

    with make_client(handler) as client:
        pending = _run(client, "공지에 적어 줘").json()
        approved = client.post(
            "/v1/agent/approve",
            json={"approval_id": pending["approval_id"], "decision": "approve"},
        )
    data = approved.json()
    assert "내일 휴무" in NOTICE_PATH.read_text(encoding="utf-8")
    assert approved.status_code == 200
    assert data["status"] == "write_completed"
    assert data["tool_result"]


def test_health_timeout_keeps_mcp_connection():
    import asyncio

    settings = make_settings(mcp_timeout_s=0.3)
    with make_client(settings=settings) as client:
        mcp = client.app.state.mcp
        original = mcp._client.list_tools
        state = {"n": 0}

        async def slow_once(*args, **kwargs):
            state["n"] += 1
            if state["n"] == 1:
                await asyncio.sleep(0.5)
            return await original(*args, **kwargs)

        mcp._client.list_tools = slow_once
        try:
            first = client.get("/health")
            second = client.get("/health")
            run = _run(client, "사번 E102 연차")
            alive_client = mcp._client
        finally:
            if mcp._client is not None:
                mcp._client.list_tools = original
    assert first.status_code == 503
    assert alive_client is not None
    assert second.status_code == 200
    assert run.status_code == 200
    assert run.json()["tools_used"] == ["get_leave_balance"]


def test_expired_approval_drops_conversation(notice_backup):
    settings = make_settings(approval_ttl_s=0.08)
    with make_client(settings=settings) as client:
        pending = _run(client, "공지에 적어 줘").json()
        store = client.app.state.runner.approvals
        item = store.get(pending["approval_id"])
        assert item is not None
        assert item.messages
        time.sleep(0.08)
        expired = client.post(
            "/v1/agent/approve",
            json={"approval_id": pending["approval_id"], "decision": "approve"},
        )
        stored = store.get(pending["approval_id"])
    assert expired.status_code == 410
    assert stored is not None
    assert stored.messages == []
