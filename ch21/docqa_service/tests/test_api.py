import json
import threading

import httpx
import pytest

from app.audit import AuditLog
from app.bm25 import bm25_rank, build_bm25
from app.mask import StreamMasker, mask_text
from app.tools import run_local_tool
from tests.conftest import (
    ADMIN_KEY,
    EMP_KEY,
    HR_KEY,
    SECRET_PHONE,
    auth_header,
    completion,
    default_handler,
    make_client,
    make_settings,
)


def _ingest_sample(client, access="public", doc_id="hr_leave", text=None, title="연차휴가"):
    body = {
        "doc_id": doc_id,
        "title": title,
        "text": text
        or "다온테크 연차휴가는 입사일 기준으로 산정한다. 사원은 사용 예정일 3일 전까지 신청한다.",
        "department": "인사",
        "access": access,
        "reg_no": "DT-HR-001",
    }
    response = client.post("/documents", json=body, headers=auth_header(ADMIN_KEY))
    assert response.status_code == 200, response.text
    return response.json()


def test_boot_without_keys_fails(tmp_path):
    settings = make_settings(tmp_path, api_keys="")
    with pytest.raises(RuntimeError):
        make_client(tmp_path, settings=settings)


def test_health_and_auth(client):
    assert client.get("/health").status_code == 200
    denied = client.get("/documents")
    assert denied.status_code == 401
    ok = client.get("/documents", headers=auth_header())
    assert ok.status_code == 200


def test_ingest_same_changed_deleted(client):
    first = _ingest_sample(client)
    assert first["status"] == "inserted"
    second = _ingest_sample(client)
    assert second["status"] == "unchanged"
    changed = _ingest_sample(client, text="연차 신청은 5일 전까지 한다.")
    assert changed["status"] == "updated"
    deleted = client.delete("/documents/hr_leave", headers=auth_header(ADMIN_KEY))
    assert deleted.status_code == 200
    listed = client.get("/documents", headers=auth_header()).json()["documents"]
    assert all(row["doc_id"] != "hr_leave" for row in listed)


def test_index_mismatch_rejected(tmp_path):
    settings = make_settings(tmp_path)
    with make_client(tmp_path, settings=settings) as client:
        _ingest_sample(client)
    settings2 = make_settings(tmp_path, embed_model="other-embed")
    with make_client(tmp_path, settings=settings2) as client:
        response = client.post(
            "/documents",
            json={
                "doc_id": "x",
                "title": "x",
                "text": "본문",
                "department": "인사",
                "access": "public",
            },
            headers=auth_header(ADMIN_KEY),
        )
    assert response.status_code == 409


def test_ask_and_citation(client):
    _ingest_sample(client)
    response = client.post(
        "/ask",
        json={"question": "연차 신청은 며칠 전까지인가"},
        headers=auth_header(),
    )
    assert response.status_code == 200
    data = response.json()
    assert "3일" in data["answer"]
    assert data["citations"]
    assert data["citations"][0]["doc_id"] == "hr_leave"


def test_permission_does_not_leak(client):
    _ingest_sample(
        client,
        access="hr",
        doc_id="hr_payroll",
        title="급여 산정",
        text="급여 산정에서 기본급 반영 비율은 70퍼센트이다. 내부 표기 코드는 PAYROLL_RATE_70 이다.",
    )
    emp = client.post(
        "/ask",
        json={"question": "급여 산정에서 기본급 반영 비율은 얼마인가"},
        headers=auth_header(EMP_KEY),
    )
    assert emp.status_code == 200
    blob = emp.text
    assert "PAYROLL_RATE_70" not in blob
    assert "70퍼센트" not in blob
    listed = client.get("/documents", headers=auth_header(EMP_KEY)).json()["documents"]
    assert all(row["doc_id"] != "hr_payroll" for row in listed)
    hr = client.post(
        "/ask",
        json={"question": "급여 산정에서 기본급 반영 비율은 얼마인가"},
        headers=auth_header(HR_KEY),
    )
    assert hr.status_code == 200
    assert "70" in hr.json()["answer"]


def test_cache_does_not_cross_roles(client):
    _ingest_sample(
        client,
        access="hr",
        doc_id="hr_payroll",
        title="급여 산정",
        text="급여 산정에서 기본급 반영 비율은 70퍼센트이다. 내부 표기 코드는 PAYROLL_RATE_70 이다.",
    )
    hr = client.post(
        "/ask",
        json={"question": "급여 산정에서 기본급 반영 비율은 얼마인가"},
        headers=auth_header(HR_KEY),
    )
    emp = client.post(
        "/ask",
        json={"question": "급여 산정에서 기본급 반영 비율은 얼마인가"},
        headers=auth_header(EMP_KEY),
    )
    assert "70" in hr.json()["answer"]
    assert "PAYROLL_RATE_70" not in emp.text
    assert "70퍼센트" not in emp.text


def test_stream_masks_split_pii(client):
    _ingest_sample(client)
    with client.stream(
        "POST",
        "/ask",
        json={"question": "담당 전화번호를 알려 달라", "stream": True},
        headers=auth_header(),
    ) as response:
        assert response.status_code == 200
        raw = "".join(response.iter_text())
    deltas = []
    for line in raw.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            payload = json.loads(line[6:])
            if "delta" in payload:
                deltas.append(payload["delta"])
    text = "".join(deltas)
    assert SECRET_PHONE not in raw
    assert "[phone]" in text


def test_stream_masker_boundary():
    masker = StreamMasker()
    out = []
    raw = "담당 연락처는 010-1111-2222 임"
    for i in range(0, len(raw), 3):
        out.append(masker.push(raw[i : i + 3]))
    out.append(masker.finish())
    joined = "".join(out)
    assert SECRET_PHONE not in joined
    assert "[phone]" in joined


def test_feedback_and_audit_privacy(client, tmp_path):
    _ingest_sample(client)
    asked = client.post(
        "/ask",
        json={"question": "연차 신청은 며칠 전까지인가"},
        headers=auth_header(),
    ).json()
    fb = client.post(
        "/feedback",
        json={"ask_id": asked["ask_id"], "vote": "down", "comment": f"연락처 {SECRET_PHONE}"},
        headers=auth_header(),
    )
    assert fb.status_code == 200
    log = AuditLog(tmp_path / "store" / "audit.sqlite")
    dumped = log.dump_text()
    assert SECRET_PHONE not in dumped
    assert EMP_KEY not in dumped
    assert HR_KEY not in dumped
    ok, _ = log.verify()
    assert ok


def test_audit_concurrent(tmp_path):
    log = AuditLog(tmp_path / "audit.sqlite")

    def worker(n: int) -> None:
        for i in range(20):
            log.append("ask", "employee", "abc", {"n": n, "i": i})

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    ok, msg = log.verify()
    assert ok, msg
    assert len(log.rows()) == 80


def test_invalid_input(client):
    response = client.post("/ask", json={"question": ""}, headers=auth_header())
    assert response.status_code == 400
    assert "error" in response.json()


def test_upstream_down(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    with make_client(tmp_path, handler) as client:
        health = client.get("/health")
        assert health.status_code == 503
        _ = health
        # 기동 때 시드가 없어 검색 전에 실패할 수 있음
        response = client.post("/ask", json={"question": "연차"}, headers=auth_header())
    assert response.status_code in {502, 503}
    assert "down" not in response.text


def test_timeout(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        raise httpx.ReadTimeout("slow", request=request)

    with make_client(tmp_path, handler, make_settings(tmp_path, timeout_s=0.2)) as client:
        response = client.post("/ask", json={"question": "연차"}, headers=auth_header())
    assert response.status_code in {503, 504}


def test_non_json_upstream(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        if request.url.path.endswith("/embeddings"):
            return default_handler(request)
        return httpx.Response(200, content=b"not-json", headers={"content-type": "text/plain"})

    settings = make_settings(tmp_path, guard_enabled=False)
    with make_client(tmp_path, handler, settings) as client:
        _ingest_sample(client)
        response = client.post("/ask", json={"question": "연차 신청"}, headers=auth_header())
    assert response.status_code == 502
    assert "not-json" not in response.text


def test_tool_argument_error_returned(client):
    _ingest_sample(client)
    response = client.post(
        "/ask",
        json={"question": "인자오류를 보여 달라"},
        headers=auth_header(),
    )
    assert response.status_code == 200
    assert "인자 오류" in response.json()["answer"]


def test_bm25_zero_excluded():
    chunks = [
        {"reg_no": "DT-HR-001", "title": "연차휴가", "text": "연차 신청은 3일 전", "access": "public"},
        {"reg_no": "DT-GA-001", "title": "주차", "text": "지하 이층만 사용", "access": "public"},
    ]
    stats = build_bm25(chunks)
    ranked = bm25_rank(stats, chunks, "연차 신청", {"public"}, topn=10)
    assert ranked
    assert all(score > 0 for score, _ in ranked)
    ids = [idx for _, idx in ranked]
    assert 1 not in ids or bm25_rank(stats, chunks, "연차 신청", {"public"})[0][1] == 0


def test_calculator_rejects_code():
    assert "오류" in run_local_tool("calculator", {"expr": "__import__('os')"})
    assert run_local_tool("calculator", {"expr": "12*3"}) == "36"


def test_mask_text():
    assert SECRET_PHONE not in mask_text(f"전화 {SECRET_PHONE}")


def test_stream_client_disconnect(client):
    _ingest_sample(client)
    with client.stream(
        "POST",
        "/ask",
        json={"question": "연차 신청은 며칠 전까지인가", "stream": True},
        headers=auth_header(),
    ) as response:
        assert response.status_code == 200
        for _ in response.iter_bytes():
            break
    again = client.post(
        "/ask",
        json={"question": "연차 신청은 며칠 전까지인가"},
        headers=auth_header(),
    )
    assert again.status_code == 200
    assert again.json().get("answer")


def test_upstream_stream_drop(tmp_path):
    import asyncio

    from app.settings import Settings
    from app.upstream import UpstreamClient, UpstreamError

    class DropTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": []}, request=request)

            async def gen():
                yield b'data: {"choices":[{"delta":{"content":"AAA"}}]}\n\n'
                raise httpx.ReadError("drop", request=request)

            return httpx.Response(
                200,
                content=gen(),
                headers={"content-type": "text/event-stream"},
                request=request,
            )

    settings = make_settings(tmp_path, retry_count=0)
    client = UpstreamClient(settings, transport=DropTransport())

    async def collect():
        chunks = []
        async for line in client.stream_chat({"messages": [{"role": "user", "content": "안녕"}]}):
            chunks.append(line)
        return chunks

    with pytest.raises(UpstreamError) as caught:
        asyncio.run(collect())
    assert caught.value.status_code == 502
    asyncio.run(client.aclose())


def test_concurrent_asks(client):
    _ingest_sample(client)

    def worker(out: list) -> None:
        response = client.post(
            "/ask",
            json={"question": "연차 신청은 며칠 전까지인가"},
            headers=auth_header(),
        )
        out.append(response.status_code)

    codes: list[int] = []
    threads = [threading.Thread(target=worker, args=(codes,)) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert codes
    assert all(code in {200, 429} for code in codes)
    assert 200 in codes
